# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HF Trainer adapter for exact M4.9 optimizer-window execution."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import cast, ContextManager

import torch
from m41.batching import (
    epoch_update_windows,
    MicrobatchContract as M41MicrobatchContract,
)
from m41.checkpoint import capture_rng_state, restore_rng_state
from m41.config import BackboneRoute, Stage, TrainingConfig
from m41.data import ArrowRouteDataset, CollatedBatch
from m41.loss import ddp_sample_mean_loss, masked_bce_per_sample
from m41.stages import OptimizerBundle, StageModule
from m41.training import (
    _build_indexed_batch,
    _forward_stage,
    _move_batch,
    _raise_on_distributed_error,
    _rank_window_chunks,
    _training_batch_requests,
    _TrainingBatchRequest,
    BatchFactory,
    DistributedContext,
    effective_patch_counts,
    OneBatchPrefetcher,
    PrefetchedItem,
)
from stove.progress import report_safe
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from transformers.training_args import TrainingArguments

from .microbatch import MicrobatchContract
from .step_checkpoint import (
    latest_step_checkpoint,
    prune_step_checkpoints,
    publish_step_checkpoint,
    StepIdentity,
)


class WindowDataset(Dataset[dict[str, object]]):
    """Expose one deterministic global optimizer window per loader item.

    Attributes:
        windows (tuple[tuple[int, ...], ...]): Exact global update windows.
    """

    def __init__(self, windows: Sequence[Sequence[int]]) -> None:
        """Freeze non-empty global windows in optimizer-step order.

        Args:
            windows (Sequence[Sequence[int]]): Dataset indices by global update.

        Raises:
            ValueError: No window exists or any window is empty.
        """
        self.windows: tuple[tuple[int, ...], ...] = tuple(
            tuple(window) for window in windows
        )
        if not self.windows or any(not window for window in self.windows):
            raise ValueError("window dataset requires non-empty optimizer windows")

    def __len__(self) -> int:
        """Return the exact optimizer-step count.

        Returns:
            int: Number of global windows.
        """
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, object]:
        """Return one immutable window plus its expected order.

        Args:
            index (int): Zero-based optimizer-window index.

        Returns:
            dict[str, object]: Trainer input carrying index and sample indices.
        """
        return {"window_index": index, "indices": self.windows[index]}


def _single_item_collator(
    items: list[dict[str, object]],
) -> dict[str, object]:
    """Unwrap Trainer's size-one batch without altering the window payload.

    Args:
        items (list[dict[str, object]]): Size-one list from the DataLoader.

    Returns:
        dict[str, object]: The only window item.

    Raises:
        RuntimeError: The loader violated its fixed batch-size-one contract.
    """
    if len(items) != 1:
        raise RuntimeError("Trainer window loader requires batch size one")
    return items[0]


@contextmanager
def _synchronized_step_calls(
    optimizer_bundle: OptimizerBundle,
    context: DistributedContext,
) -> Iterator[None]:
    """Synchronize stock Trainer optimizer/scheduler failures across ranks.

    Trainer still decides when to call each step.  These temporary wrappers
    retain M4.1's fail-together boundary so a healthy rank cannot enter the
    next DDP backward after a peer failed while updating state.

    Args:
        optimizer_bundle (OptimizerBundle): Supplied optimizer and scheduler.
        context (DistributedContext): Rank topology for error synchronization.

    Yields:
        None.
    """
    original_optimizer_step: Callable[
        [Callable[[], float] | None], torch.Tensor | None
    ] = optimizer_bundle.optimizer.step
    original_scheduler_step: Callable[[int | None], None] = (
        optimizer_bundle.scheduler.step
    )
    optimizer_had_instance_step: bool = "step" in optimizer_bundle.optimizer.__dict__
    optimizer_instance_step: object | None = optimizer_bundle.optimizer.__dict__.get(
        "step"
    )
    scheduler_had_instance_step: bool = "step" in optimizer_bundle.scheduler.__dict__
    scheduler_instance_step: object | None = optimizer_bundle.scheduler.__dict__.get(
        "step"
    )

    @wraps(original_optimizer_step)
    def optimizer_step(
        closure: Callable[[], float] | None = None,
    ) -> torch.Tensor | None:
        """Run one AdamW step and publish a rank-wide failure boundary.

        Args:
            closure (Callable[[], float] | None): Optional loss closure.

        Returns:
            torch.Tensor | None: Optimizer closure result, when supplied.
        """
        result: torch.Tensor | None = None  # () or None
        local_error: str | None = None
        try:
            result = original_optimizer_step(closure)
        except Exception as error:  # noqa: BLE001 - synchronize rank failures.
            if isinstance(error, torch.OutOfMemoryError) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            local_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="training",
            phase="optimizer step",
            local_error=local_error,
        )
        return result

    @wraps(original_scheduler_step)
    def scheduler_step(epoch: int | None = None) -> None:
        """Run one schedule step and publish a rank-wide failure boundary.

        Args:
            epoch (int | None): Optional explicit schedule epoch.

        Returns:
            None.
        """
        local_error: str | None = None
        try:
            original_scheduler_step(epoch)
        except Exception as error:  # noqa: BLE001 - synchronize rank failures.
            local_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="training",
            phase="scheduler step",
            local_error=local_error,
        )

    setattr(optimizer_bundle.optimizer, "step", optimizer_step)
    setattr(optimizer_bundle.scheduler, "step", scheduler_step)
    try:
        yield
    finally:
        if optimizer_had_instance_step:
            setattr(optimizer_bundle.optimizer, "step", optimizer_instance_step)
        else:
            delattr(optimizer_bundle.optimizer, "step")
        if scheduler_had_instance_step:
            setattr(optimizer_bundle.scheduler, "step", scheduler_instance_step)
        else:
            delattr(optimizer_bundle.scheduler, "step")


class _RestoreRngCallback(TrainerCallback):
    """Restore caller-owned per-rank RNG after Trainer setup completes.

    Attributes:
        _state (Mapping[str, object]): Captured caller RNG payload.
        _device (torch.device): Rank-local device whose stream is restored.
    """

    def __init__(self, state: Mapping[str, object], device: torch.device) -> None:
        """Retain the exact stream captured before Trainer construction.

        Args:
            state (Mapping[str, object]): M4.1-compatible RNG payload.
            device (torch.device): Rank-local device whose stream is restored.
        """
        self._state: Mapping[str, object] = state
        self._device: torch.device = device

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> TrainerControl:
        """Restore after model/optimizer wrapping and before iteration.

        Args:
            args (TrainingArguments): Active immutable Trainer arguments.
            state (TrainerState): Fresh one-epoch Trainer state.
            control (TrainerControl): Active callback control.
            **kwargs (object): Unused dynamic Trainer callback payload.

        Returns:
            TrainerControl: Unchanged callback control.
        """
        del args, state, kwargs
        restore_rng_state(self._state, self._device)
        return control


class _ProgressCallback(TrainerCallback):
    """Report local one-epoch optimizer-window progress from rank zero.

    Attributes:
        _total (int): Optimizer windows in this local epoch job.
        _is_main (bool): Whether this rank publishes progress.
        _offset (int): Completed stage updates before the local epoch.
        _horizon (int): Local epoch or whole-stage progress total.
    """

    def __init__(
        self, total: int, is_main: bool, offset: int = 0, horizon: int | None = None
    ) -> None:
        """Retain the local job horizon and writer ownership.

        Args:
            total (int): Optimizer windows in this one-epoch job.
            is_main (bool): Whether this process owns progress publication.
            offset (int): Completed windows before this epoch.
            horizon (int | None): Whole-stage progress horizon, or local epoch.
        """
        self._total: int = total
        self._is_main: bool = is_main
        self._offset: int = offset
        self._horizon: int = total if horizon is None else horizon

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> TrainerControl:
        """Publish the just-completed window count.

        Args:
            args (TrainingArguments): Active immutable Trainer arguments.
            state (TrainerState): State after the optimizer step.
            control (TrainerControl): Active callback control.
            **kwargs (object): Unused dynamic Trainer callback payload.

        Returns:
            TrainerControl: Unchanged callback control.
        """
        del args, kwargs
        if self._is_main:
            completed: int = self._offset + min(state.global_step, self._total)
            report_safe(
                100.0 * completed / self._horizon,
                progress_total=(completed, self._horizon),
            )
        return control


class M49Trainer(Trainer):
    """Run exact variable-chunk M4.9 windows inside Trainer's step lifecycle.

    Attributes:
        windows (tuple[tuple[int, ...], ...]): Global optimizer windows.
        _window_dataset (WindowDataset): Frozen loader items.
        _stage (Stage): Active M4.1 training stage.
        _dataset (ArrowRouteDataset): Exact repeated training stream.
        _factory (BatchFactory): Stage-specific host batch builder.
        _contract (M41MicrobatchContract): Calibrated physical-batch policy.
        _context (DistributedContext): Rank topology and device.
        _pos_weight (float): Authenticated BCE positive weight.
        _counts (Sequence[int]): Effective patch count per dataset row.
        _chunk_counts (tuple[int, ...]): Rank-local chunks in each window.
        _prefetcher (OneBatchPrefetcher | None): Lazy physical-batch worker.
        _local_sample_count (int): Real samples processed by this rank.
        _loader_generator (torch.Generator): Private loader base-seed stream.
        _step_identity (StepIdentity | None): Optional authenticated native saving.
        _resume_window (int): Already completed native windows in this epoch.
        _optimizer_bundle (OptimizerBundle): Raw full-horizon optimizer/scheduler.
    """

    def __init__(
        self,
        *,
        model: StageModule,
        stage: Stage,
        dataset: ArrowRouteDataset,
        factory: BatchFactory,
        microbatch_contract: MicrobatchContract,
        optimizer_bundle: OptimizerBundle,
        pos_weight: float,
        context: DistributedContext,
        windows: Sequence[Sequence[int]],
        output_dir: Path,
        config: TrainingConfig,
        resume_rng_state: Mapping[str, object],
        progress_offset: int = 0,
        progress_horizon: int | None = None,
        step_identity: StepIdentity | None = None,
    ) -> None:
        """Configure one item and one Trainer optimizer step per global window.

        Args:
            model (StageModule): Unwrapped stage composition.
            stage (Stage): Active training stage.
            dataset (ArrowRouteDataset): Exact repeated training stream.
            factory (BatchFactory): Stage-specific host batch builder.
            microbatch_contract (MicrobatchContract): Calibrated bucket policy.
            optimizer_bundle (OptimizerBundle): Prebuilt full-horizon state.
            pos_weight (float): Authenticated BCE positive weight.
            context (DistributedContext): Existing torchrun/Gloo rank topology.
            windows (Sequence[Sequence[int]]): Exact global update windows.
            output_dir (Path): Native per-epoch checkpoint working directory.
            config (TrainingConfig): Fixed M4.1 optimization recipe.
            resume_rng_state (Mapping[str, object]): Caller RNG before Trainer.
            progress_offset (int): Completed stage updates for progress reporting.
            progress_horizon (int | None): Stage horizon, or local epoch.
            step_identity (StepIdentity | None): Enable quarter-epoch native saves.

        Raises:
            RuntimeError: Trainer selects another device, topology, or backend.
        """
        self._window_dataset: WindowDataset = WindowDataset(windows)
        self.windows: tuple[tuple[int, ...], ...] = self._window_dataset.windows
        self._stage: Stage = stage
        self._dataset: ArrowRouteDataset = dataset
        self._factory: BatchFactory = factory
        self._contract: M41MicrobatchContract = cast(
            M41MicrobatchContract, microbatch_contract
        )
        self._context: DistributedContext = context
        self._pos_weight: float = pos_weight
        self._counts: Sequence[int] = effective_patch_counts(dataset)
        self._chunk_counts: tuple[int, ...] = tuple(
            len(
                _rank_window_chunks(
                    window,
                    counts=self._counts,
                    microbatch_contract=self._contract,
                    context=context,
                )
            )
            for window in self.windows
        )
        self._prefetcher: (
            OneBatchPrefetcher[_TrainingBatchRequest, CollatedBatch] | None
        ) = None
        self._local_sample_count: int = 0
        self._loader_generator: torch.Generator = torch.Generator()
        self._loader_generator.manual_seed(config.seed)
        self._step_identity: StepIdentity | None = step_identity
        self._resume_window: int = 0
        self._optimizer_bundle: OptimizerBundle = optimizer_bundle

        arguments: TrainingArguments = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=1,
            num_train_epochs=1.0,
            gradient_accumulation_steps=1,
            average_tokens_across_devices=False,
            max_grad_norm=config.gradient_clip_norm,
            bf16=context.device.type == "cuda",
            use_cpu=context.device.type == "cpu",
            save_strategy="steps" if step_identity is not None else "no",
            save_steps=max(1, (len(self.windows) + 3) // 4),
            eval_strategy="no",
            logging_strategy="no",
            report_to="none",
            disable_tqdm=True,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            ddp_find_unused_parameters=True,
            ddp_broadcast_buffers=False,
            seed=config.seed,
        )
        callbacks: list[TrainerCallback] = [
            _RestoreRngCallback(resume_rng_state, context.device),
            _ProgressCallback(
                len(self.windows), context.is_main, progress_offset, progress_horizon
            ),
        ]
        super().__init__(
            model=model,
            args=arguments,
            train_dataset=self._window_dataset,
            data_collator=_single_item_collator,
            callbacks=callbacks,
            optimizers=(optimizer_bundle.optimizer, optimizer_bundle.scheduler),
        )
        self.remove_callback(PrinterCallback)
        if self.is_deepspeed_enabled or self.is_fsdp_enabled:
            raise RuntimeError("M4.9 Trainer supports DDP only, not DeepSpeed/FSDP")
        if self.args.torch_compile:
            raise RuntimeError("M4.9 training does not enable torch.compile")
        trainer_device: torch.device = self.args.device
        device_differs: bool = trainer_device.type != context.device.type or (
            trainer_device.type == "cuda"
            and trainer_device.index != context.device.index
        )
        if self.args.world_size != context.world_size or device_differs:
            raise RuntimeError("Trainer topology/device differs from M4.9 context")

    def get_train_dataloader(self) -> DataLoader[dict[str, object]]:
        """Return the same global window sequence on every rank without sharding.

        Returns:
            DataLoader[dict[str, object]]: Unprepared rank-aware window loader.
        """
        return DataLoader(
            self._window_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=cast(
                Callable[[list[dict[str, object]]], dict[str, object]],
                _single_item_collator,
            ),
            num_workers=0,
            pin_memory=False,
            generator=self._loader_generator,
        )

    def _build_host_batch(self, request: _TrainingBatchRequest) -> CollatedBatch:
        """Materialize one physical chunk for the persistent prefetcher.

        Args:
            request (_TrainingBatchRequest): Rank-local chunk request.

        Returns:
            CollatedBatch: Host-resident model batch.
        """
        return _build_indexed_batch(
            request, dataset=self._dataset, factory=self._factory
        )

    def _ensure_prefetcher(
        self,
    ) -> OneBatchPrefetcher[_TrainingBatchRequest, CollatedBatch]:
        """Start one lazy chunk stream spanning every optimizer window.

        Returns:
            OneBatchPrefetcher[_TrainingBatchRequest, CollatedBatch]: Active worker.
        """
        if self._prefetcher is None:
            requests: Iterator[_TrainingBatchRequest] = _training_batch_requests(
                self.windows,
                counts=self._counts,
                microbatch_contract=self._contract,
                context=self._context,
                start_window=self._resume_window,
            )
            self._prefetcher = OneBatchPrefetcher(
                requests, self._build_host_batch
            ).__enter__()
        return self._prefetcher

    def _save_checkpoint(self, model: nn.Module, trial: object) -> None:
        """Use native HF state saving, then publish the all-rank completion marker.

        Args:
            model (nn.Module): Trainer's active model.
            trial (object): Unused heterogeneous HF hyperparameter-search state.

        Returns:
            None.

        Raises:
            RuntimeError: Any rank cannot save or authenticate native state.
        """
        output_dir: Path = Path(cast(str, self.args.output_dir))
        destination: Path = output_dir / f"checkpoint-{self.state.global_step}"
        if (destination / "m494_step.json").is_file():
            if (
                self._step_identity is None
                or latest_step_checkpoint(output_dir, self._step_identity)
                != destination
            ):
                raise RuntimeError(
                    "completed native checkpoint conflicts with this save"
                )
            return  # Never overwrite authenticated state on final-step reentry.
        error: str | None = None
        scheduler: torch.optim.lr_scheduler.LRScheduler = (
            self._optimizer_bundle.scheduler
        )
        had_step: bool = "step" in scheduler.__dict__
        temporary_step: object | None = scheduler.__dict__.pop("step", None)
        try:
            # https://huggingface.co/docs/transformers/main_classes/trainer
            # Our fail-together wrapper is a transient instance method. Torch's
            # scheduler.state_dict otherwise includes/pickles that closure.
            super()._save_checkpoint(model, trial)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        finally:
            if had_step:
                setattr(scheduler, "step", temporary_step)
        _raise_on_distributed_error(
            self._context,
            operation="checkpoint",
            phase="native save",
            local_error=error,
        )
        error = None
        if self._context.is_main:
            try:
                if self._step_identity is None:
                    raise RuntimeError(
                        "native save lacks its immutable stream identity"
                    )
                publish_step_checkpoint(
                    destination, self._step_identity, self.state.global_step
                )
                prune_step_checkpoints(output_dir, keep=destination)
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
        _raise_on_distributed_error(
            self._context,
            operation="checkpoint",
            phase="completion publication",
            local_error=error,
        )

    def prepare_step_resume(self, checkpoint: Path, step: int) -> None:
        """Align the bridge's prefetch stream and coverage with native data skip.

        Args:
            checkpoint (Path): Fully authenticated native Trainer checkpoint.
            step (int): Already completed optimizer windows.

        Returns:
            None.
        """
        self._resume_window = step
        self._local_sample_count = sum(
            len(chunk.real_indices)
            for window in self.windows[:step]
            for chunk in _rank_window_chunks(
                window,
                counts=self._counts,
                microbatch_contract=self._contract,
                context=self._context,
            )
        )
        # Also restore at on_train_begin: an already-finished native epoch skips
        # HF's iteration-time RNG load, but still needs its exact final stream.
        self._load_rng_state(str(checkpoint))
        for callback in self.callback_handler.callbacks:
            if isinstance(callback, _RestoreRngCallback):
                callback._state = capture_rng_state(self._context.device)

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | object],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Backpropagate every calibrated physical chunk in one global window.

        Args:
            model (nn.Module): Trainer-owned DDP or local stage module.
            inputs (dict[str, torch.Tensor | object]): Window index and indices.
            num_items_in_batch (torch.Tensor | int | None): Unused Trainer count.

        Returns:
            torch.Tensor: Rank-local scaled loss whose rank mean is global loss.

        Raises:
            RuntimeError: Loader order, batch construction, or forward fails.
        """
        del num_items_in_batch
        model.train()
        window_index_raw: object = inputs.get("window_index")
        indices_raw: object = inputs.get("indices")
        if not isinstance(window_index_raw, int) or not isinstance(indices_raw, tuple):
            raise RuntimeError("Trainer window item is malformed")
        window_index: int = window_index_raw
        if not 0 <= window_index < len(self.windows):
            raise RuntimeError("Trainer window index is out of range")
        if indices_raw != self.windows[window_index]:
            raise RuntimeError("Trainer window order differs from the frozen plan")
        prefetcher: OneBatchPrefetcher[_TrainingBatchRequest, CollatedBatch] = (
            self._ensure_prefetcher()
        )
        step_loss: torch.Tensor = torch.zeros((), device=self._context.device)  # ()
        for chunk_position in range(self._chunk_counts[window_index]):
            prefetched: PrefetchedItem[_TrainingBatchRequest, CollatedBatch] | None = (
                None
            )
            batch: CollatedBatch | None = None
            prepare_error: str | None = None
            try:
                fetched: PrefetchedItem[_TrainingBatchRequest, CollatedBatch] = next(
                    prefetcher
                )
                prefetched = fetched
                host_batch: CollatedBatch | None = fetched.value
                if host_batch is None:
                    raise RuntimeError("prefetch worker returned no batch")
                batch = _move_batch(host_batch, self._context.device)
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and torch.cuda.is_available()
                ):
                    torch.cuda.empty_cache()
                prepare_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_error(
                self._context,
                operation="training",
                phase="batch preparation",
                local_error=prepare_error,
            )
            if prefetched is None or batch is None:
                raise AssertionError("successful training build lost its batch")
            request: _TrainingBatchRequest = prefetched.request
            if (
                request.update_index != window_index
                or request.chunk_index != chunk_position
            ):
                raise RuntimeError("prefetched chunk order differs from Trainer window")
            synchronizing: bool = chunk_position + 1 == self._chunk_counts[window_index]
            sync_context: ContextManager[object] = (
                nullcontext() if synchronizing else self.accelerator.no_sync(model)
            )
            sample_losses: torch.Tensor | None = None  # (B,) or None
            backward_loss: torch.Tensor | None = None  # () or None
            forward_error: str | None = None
            try:
                with sync_context, self.compute_loss_context_manager():
                    logits: torch.Tensor = _forward_stage(
                        model, self._stage, batch
                    )  # (B, P)
                    computed_losses: torch.Tensor = masked_bce_per_sample(
                        logits,
                        batch.labels,
                        batch.patch_attention_mask,
                        pos_weight=self._pos_weight,
                    )  # (B,)
                    weighted_losses: torch.Tensor = (
                        computed_losses
                        if request.real_indices
                        else computed_losses * 0.0
                    )  # (B,)
                    computed_backward: torch.Tensor = ddp_sample_mean_loss(
                        weighted_losses,
                        global_real_count=request.global_real_count,
                        world_size=self._context.world_size,
                    )  # ()
                    finite: torch.Tensor = torch.logical_and(
                        torch.isfinite(computed_losses).all(),
                        torch.isfinite(computed_backward),
                    )  # ()
                    if not bool(finite.item()):
                        raise FloatingPointError("non-finite training loss")
                    sample_losses = computed_losses
                    backward_loss = computed_backward
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and torch.cuda.is_available()
                ):
                    torch.cuda.empty_cache()
                forward_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_error(
                self._context,
                operation="training",
                phase="forward/loss",
                local_error=forward_error,
            )
            if sample_losses is None or backward_loss is None:
                raise AssertionError("successful training forward lost its loss")
            self.accelerator.backward(backward_loss)
            step_loss = step_loss + backward_loss.detach()
            if request.real_indices:
                self._local_sample_count += len(request.real_indices)
        return step_loss

    def _clip_grad_norm(self, model: nn.Module) -> torch.Tensor:
        """Clip once per global window and reject nonfinite norms on all ranks.

        Args:
            model (nn.Module): Trainer-owned wrapped stage module.

        Returns:
            torch.Tensor: Scalar pre-clip norm.
        """
        del model
        gradient_norm: torch.Tensor | None = None  # () or None
        local_error: str | None = None
        try:
            trainer_model: nn.Module | None = self.model
            if trainer_model is None:
                raise RuntimeError("Trainer lost its model before gradient clipping")
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainer_model.parameters(),
                self.args.max_grad_norm,
                error_if_nonfinite=True,
            )
        except Exception as error:  # noqa: BLE001 - synchronize rank failures.
            if isinstance(error, torch.OutOfMemoryError) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            local_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            self._context,
            operation="training",
            phase="gradient clipping",
            local_error=local_error,
        )
        if gradient_norm is None:
            raise AssertionError("successful gradient clipping lost its norm")
        return gradient_norm

    def close_prefetcher(self) -> None:
        """Close the bounded worker after success or failure.

        Returns:
            None.
        """
        if self._prefetcher is not None:
            self._prefetcher.close()

    def completed_updates(self) -> int:
        """Validate global sample coverage and return completed windows.

        Returns:
            int: Exact optimizer-window count completed by Trainer.

        Raises:
            RuntimeError: Trainer step count or global coverage differs.
        """
        global_samples: torch.Tensor = torch.tensor(
            self._local_sample_count,
            dtype=torch.int64,
            device=self._context.device,
        )  # ()
        if self._context.distributed:
            torch.distributed.all_reduce(
                global_samples, op=torch.distributed.ReduceOp.SUM
            )
        if int(global_samples.item()) != len(self._dataset):
            raise RuntimeError(
                f"training epoch coverage mismatch: expected {len(self._dataset)}, "
                f"got {int(global_samples.item())}"
            )
        updates: int = self.state.global_step
        if updates != len(self.windows):
            raise RuntimeError(
                f"Trainer update mismatch: expected {len(self.windows)}, got {updates}"
            )
        return updates


def run_epoch(
    module: StageModule,
    *,
    stage: Stage,
    route: BackboneRoute,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    microbatch_contract: MicrobatchContract,
    optimizer_bundle: OptimizerBundle,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    epoch: int,
    completed_updates_before_epoch: int,
    total_planned_updates: int,
    output_dir: Path,
    stage_progress: bool = False,
    training_plan_sha256: str | None = None,
) -> int:
    """Run one exact logical epoch while Trainer owns each optimizer step.

    Args:
        module (StageModule): Unwrapped stage composition on the rank device.
        stage (Stage): Active training stage.
        route (BackboneRoute): Fixed or variable patch geometry.
        dataset (ArrowRouteDataset): Exact repeated training stream.
        factory (BatchFactory): Stage-specific host batch builder.
        microbatch_contract (MicrobatchContract): Calibrated bucket policy.
        optimizer_bundle (OptimizerBundle): Preloaded full-horizon state.
        pos_weight (float): Authenticated BCE positive weight.
        context (DistributedContext): Existing torchrun/Gloo rank topology.
        config (TrainingConfig): Fixed optimization recipe.
        epoch (int): One-based logical epoch.
        completed_updates_before_epoch (int): Cumulative prior updates.
        total_planned_updates (int): Fixed all-epoch scheduler horizon.
        output_dir (Path): Trainer scratch root; canonical epoch save is external.
        stage_progress (bool): Report cumulative stage rather than local epoch progress.
        training_plan_sha256 (str | None): Enable authenticated quarter-epoch saves.

    Returns:
        int: Exact optimizer-window count completed in this local epoch job.

    Raises:
        ValueError: Epoch or update bounds are invalid.
    """
    if epoch <= 0:
        raise ValueError("epoch must be positive")
    if (
        completed_updates_before_epoch < 0
        or total_planned_updates <= completed_updates_before_epoch
    ):
        raise ValueError("planned update bounds are invalid")
    counts: Sequence[int] = effective_patch_counts(dataset)
    windows: tuple[tuple[int, ...], ...] = epoch_update_windows(
        counts,
        route=route,
        selected_patch_cap=microbatch_contract.selected_patch_cap,
        effective_batch=config.effective_batch,
        seed=config.seed,
        epoch=epoch,
    )
    expected_prior_updates: int = (epoch - 1) * len(windows)
    expected_total_updates: int = config.max_epochs * len(windows)
    if completed_updates_before_epoch != expected_prior_updates:
        raise ValueError("completed update count differs from the logical epoch")
    if total_planned_updates != expected_total_updates:
        raise ValueError("planned update count differs from the fixed epoch horizon")
    if optimizer_bundle.scheduler.last_epoch != completed_updates_before_epoch:
        raise ValueError("scheduler position differs from completed updates")
    resume_rng_state: Mapping[str, object] = capture_rng_state(context.device)
    identity: StepIdentity | None = None
    resume: Path | None = None
    if training_plan_sha256 is not None:
        output_dir = output_dir / f"epoch_{epoch:03d}"
        identity = StepIdentity(
            training_plan_sha256,
            int(stage),
            epoch,
            context.world_size,
            len(windows),
            completed_updates_before_epoch,
            total_planned_updates,
        )
        resume = latest_step_checkpoint(output_dir, identity)
    trainer: M49Trainer = M49Trainer(
        model=module,
        stage=stage,
        dataset=dataset,
        factory=factory,
        microbatch_contract=microbatch_contract,
        optimizer_bundle=optimizer_bundle,
        pos_weight=pos_weight,
        context=context,
        windows=windows,
        output_dir=output_dir,
        config=config,
        resume_rng_state=resume_rng_state,
        progress_offset=completed_updates_before_epoch if stage_progress else 0,
        progress_horizon=total_planned_updates if stage_progress else None,
        step_identity=identity,
    )
    # Trainer construction seeds globally. Restore now, then once more from the
    # callback after model/DDP preparation and immediately before iteration.
    restore_rng_state(resume_rng_state, context.device)
    if resume is not None:
        trainer.prepare_step_resume(
            resume, int(resume.name.removeprefix("checkpoint-"))
        )
    try:
        with _synchronized_step_calls(optimizer_bundle, context):
            trainer.train(
                resume_from_checkpoint=str(resume) if resume is not None else None
            )
        completed_updates: int = trainer.completed_updates()
        expected_scheduler_epoch: int = (
            completed_updates_before_epoch + completed_updates
        )
        if optimizer_bundle.scheduler.last_epoch != expected_scheduler_epoch:
            raise RuntimeError("scheduler did not advance exactly once per window")
        return completed_updates
    finally:
        trainer.close_prefetcher()


__all__: list[str] = ["M49Trainer", "WindowDataset", "run_epoch"]
