# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract one-token MCQA evidence through M2.4's exact multires packer."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import torch
from m242.verifier import (
    CoarseContext,
    LocalVerifier,
    PackedHardMaskInputs,
    VerifierInput,
)
from m721.artifact.rows import restricted_gold_log_probability
from m721.cached_policy import CachedNaFlexPolicy
from m721.contract import CONTRACT
from m721.inference.state import QwenObservation
from PIL import Image
from torch import nn
from training.data.distill_dataset import _configure_processor_noop

if TYPE_CHECKING:
    from transformers import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
    )


class ReferenceModelBundle(NamedTuple):
    """Frozen reference scorer and Qwen verifier shared within one worker.

    Attributes:
        policy (CachedNaFlexPolicy): Selected M4.9 binary-mask scorer with
            frozen tails and reusable tower-prefix inputs.
        verifier (LocalVerifier): Existing multiresolution Qwen packer/verifier.
        qwen (Qwen3_5ForConditionalGeneration): Frozen consequence labeler.
        video_processor (Any): Model-specific dynamic Hugging Face video processor.
    """

    policy: CachedNaFlexPolicy
    verifier: LocalVerifier
    qwen: Qwen3_5ForConditionalGeneration
    video_processor: Any


@dataclass(frozen=True)
class RuntimeModels:
    """Loaded frozen models and prompt processor for one worker.

    Attributes:
        bundle (ReferenceModelBundle): Frozen M4.9 policy and Qwen verifier.
        processor (Any): Pinned Qwen multimodal processor.
        im_end_id (int): Qwen chat-terminal token ID.
        reference_cache_parity_context_id (str | None): Smoke-only first context
            requiring full-tower/reference-cache parity before publication.
        prefix_cache_root (Path | None): Optional shared authenticated prefix
            cache, otherwise the worker derives it from its output lineage.
        reuse_source_run_roots (tuple[Path, ...]): Read-only old mask evidence roots.
        require_source_logits (bool): Reject repairs without saved reference logits.
    """

    bundle: ReferenceModelBundle
    processor: Any
    im_end_id: int
    reference_cache_parity_context_id: str | None = None
    prefix_cache_root: Path | None = None
    reuse_source_run_roots: tuple[Path, ...] = ()
    require_source_logits: bool = False


def load_runtime_models(device: torch.device) -> RuntimeModels:
    """Load pinned Qwen3.5-9B and AP-selected M4.9 reference weights.

    Args:
        device (torch.device): Rank-local CUDA device.

    Returns:
        RuntimeModels: Frozen models and configured processor.

    Raises:
        RuntimeError: If CUDA, verifier, processor, or terminal token is absent.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("M7.2.1 inference requires a SLURM CUDA allocation")
    torch.cuda.set_device(device)
    # Hugging Face processor construction API:
    # https://huggingface.co/docs/transformers/main_classes/processors
    from transformers import (
        AutoProcessor,
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
    )

    processor: Any = AutoProcessor.from_pretrained(
        CONTRACT.qwen_model_id,
        revision=CONTRACT.qwen_revision,
        local_files_only=True,
    )
    _configure_processor_noop(processor, max_frames_hint=CONTRACT.max_frames)
    im_end_value: object = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if type(im_end_value) is not int or im_end_value < 0:
        raise RuntimeError("Qwen tokenizer has no valid <|im_end|> token")
    # Match the original frozen M2.4 verifier load, without constructing its
    # M4.1-only trainable policy adapter. The exact sparse/multires packer stays
    # in LocalVerifier.
    # https://huggingface.co/docs/transformers/model_doc/qwen3_5
    qwen: Qwen3_5ForConditionalGeneration = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            CONTRACT.qwen_model_id,
            revision=CONTRACT.qwen_revision,
            torch_dtype=torch.bfloat16,
            attn_implementation=CONTRACT.attention_implementation,
            local_files_only=True,
        )
    )
    qwen = cast(Qwen3_5ForConditionalGeneration, cast(nn.Module, qwen).to(device))
    qwen_config: Qwen3_5Config = cast(Qwen3_5Config, qwen.config)
    text_config: Qwen3_5TextConfig = cast(Qwen3_5TextConfig, qwen_config.text_config)
    qwen_config.use_cache = False
    text_config.use_cache = False
    qwen.requires_grad_(False)
    qwen.eval()
    video_processor: Any = getattr(processor, "video_processor", None)
    if video_processor is None:
        raise RuntimeError("M7.2.1 requires a Qwen video processor for coarse tokens")
    video_processor.do_sample_frames = False
    verifier: LocalVerifier = LocalVerifier(
        qwen,
        int(qwen_config.video_token_id),
        max_visual_tokens=CONTRACT.max_visual_tokens,
        answer_projection_chunk_rows=16,
        video_processor=video_processor,
    )
    policy: CachedNaFlexPolicy = CachedNaFlexPolicy(
        device,
        frame_batch_size=CONTRACT.m41_frame_batch_size,
    )
    policy.requires_grad_(False)
    policy.eval()
    bundle: ReferenceModelBundle = ReferenceModelBundle(
        policy,
        verifier,
        qwen,
        video_processor,
    )
    return RuntimeModels(bundle=bundle, processor=processor, im_end_id=im_end_value)


class QwenLabeler:
    """Label exact masks with a frozen Qwen3.5 verifier.

    Attributes:
        verifier (LocalVerifier): Shared M2.4 sparse/multires implementation.
        tokenizer (Any): Dynamic Hugging Face tokenizer used for decoding.
    """

    def __init__(self, verifier: LocalVerifier, tokenizer: Any) -> None:
        """Bind the frozen verifier and tokenizer.

        Args:
            verifier (LocalVerifier): Loaded Qwen verifier.
            tokenizer (Any): Hugging Face tokenizer exposing ``decode``.
        """
        self.verifier: LocalVerifier = verifier
        # AutoProcessor chooses a model-specific tokenizer class dynamically.
        self.tokenizer: Any = tokenizer

    def prepare_coarse(
        self,
        inputs: VerifierInput,
        frames: Sequence[Image.Image] | torch.Tensor,
    ) -> CoarseContext:
        """Encode the always-kept ``coarse_m=2`` tier once per video.

        Args:
            inputs (VerifierInput): Any question from the prepared video.
            frames (Sequence[Image.Image] | torch.Tensor): Canonical video frames.

        Returns:
            CoarseContext: Encoded coarse tokens reusable across its questions.

        Raises:
            RuntimeError: If the verifier fails to produce the required tier.
        """
        coarse: CoarseContext | None = self.verifier.prepare_coarse(
            inputs,
            frames,
            CONTRACT.coarse_m,
        )
        if coarse is None:
            raise RuntimeError("coarse_m=2 unexpectedly produced no coarse tier")
        return coarse

    def observe(
        self,
        inputs: VerifierInput,
        fine_mask: torch.Tensor,
        coarse: CoarseContext,
        *,
        evaluation_id: str,
        option_labels: tuple[str, ...],
        option_token_ids: tuple[int, ...],
        gold_label: str,
        gold_only: bool = False,
    ) -> QwenObservation:
        """Evaluate one physical mask and retain answer evidence.

        The language model sees only the packed prompt. Its final hidden row is
        therefore the pre-LM state that predicts the first answer token.

        Args:
            inputs (VerifierInput): Question-specific Qwen tensors.
            fine_mask (torch.Tensor): Boolean fine grid ``(L,gh,gw)``.
            coarse (CoarseContext): Cached always-kept coarse tier.
            evaluation_id (str): Physical-mask identity.
            option_labels (tuple[str, ...]): Ordered MCQA labels.
            option_token_ids (tuple[int, ...]): Corresponding Qwen token IDs.
            gold_label (str): Ground-truth label.
            gold_only (bool): Save scalar gold evidence without answer vectors.

        Returns:
            QwenObservation: CPU logits, answer fields, hidden vector, and time.

        Raises:
            ValueError: If answer metadata is inconsistent.
            RuntimeError: If Qwen omits or mis-shapes its final hidden state.
        """
        _validate_options(option_labels, option_token_ids, gold_label)
        self.verifier.qwen.eval()
        device: torch.device = inputs.pixel_values.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started: float = time.perf_counter()
        with torch.inference_mode():
            packed: PackedHardMaskInputs = self.verifier.pack_hard_mask(
                inputs,
                fine_mask,
                coarse,
            )
            answer_position: int = _answer_position(packed.prompt.labels)
            output: Any = self.verifier.qwen.model(
                # Match LocalVerifier._first_answer_logits exactly. Causal
                # attention prevents the teacher-forced tail from changing the
                # answer predictor, and using the same sequence shape makes the
                # smoke a numerical as well as semantic parity check.
                inputs_embeds=packed.inputs_embeds,
                attention_mask=packed.prompt.attention_mask,
                position_ids=packed.prompt.position_ids,
                use_cache=False,
            )
            hidden_value: object = getattr(output, "last_hidden_state", None)
            if not isinstance(hidden_value, torch.Tensor) or hidden_value.ndim != 3:
                raise RuntimeError("Qwen did not return last_hidden_state (1,S,H)")
            if int(hidden_value.shape[0]) != 1 or int(hidden_value.shape[1]) != int(
                packed.inputs_embeds.shape[1]
            ):
                raise RuntimeError(
                    "Qwen hidden sequence differs from the packed prompt"
                )
            device_hidden: torch.Tensor = hidden_value[0, answer_position, :]  # (H,)
            device_logits: torch.Tensor = self.verifier.qwen.lm_head(  # (1,V)
                device_hidden.unsqueeze(0)
            )
        logits: torch.Tensor = (  # (V,)
            device_logits[0].detach().float().to(device="cpu").contiguous()
        )
        hidden: torch.Tensor = (  # (0,) when gold-only; otherwise (H,)
            torch.empty(0, dtype=torch.bfloat16)
            if gold_only
            else device_hidden.detach()
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous()
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed: float = time.perf_counter() - started
        option_index: torch.Tensor = torch.tensor(option_token_ids, dtype=torch.long)
        if int(option_index.max().item()) >= int(logits.shape[0]):
            raise ValueError("option token lies outside the Qwen vocabulary")
        option_logits_tensor: torch.Tensor = logits[option_index]  # (C,)
        selected_index: int = int(torch.argmax(option_logits_tensor).item())
        selected_label: str = option_labels[selected_index]
        gold_index: int = option_labels.index(gold_label)
        gold_token_id: int = option_token_ids[gold_index]
        gold_probability: float = float(
            torch.exp(logits[gold_token_id] - torch.logsumexp(logits, dim=0)).item()
        )
        output_token_id: int = int(torch.argmax(logits).item())
        output_token_text: str = str(
            self.tokenizer.decode(
                [output_token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
        if not output_token_text:
            output_token_text = f"<token:{output_token_id}>"
        option_logits: tuple[float, ...] = tuple(
            float(value) for value in option_logits_tensor.tolist()
        )
        return QwenObservation(
            evaluation_id=evaluation_id,
            option_token_ids=option_token_ids,
            option_logits=() if gold_only else option_logits,
            selected_label=selected_label,
            correct=selected_label == gold_label,
            gold_full_vocab_probability=gold_probability,
            output_token_id=output_token_id,
            output_token_text=output_token_text,
            answer_position=answer_position,
            hidden_bf16=hidden,
            qwen_forward_seconds=elapsed,
            gold_restricted_log_probability=(
                restricted_gold_log_probability(
                    option_labels, option_logits, gold_label
                )
                if gold_only
                else None
            ),
        )


def _answer_position(labels: torch.Tensor) -> int:
    """Locate the hidden row that predicts the first supervised token.

    Args:
        labels (torch.Tensor): Packed labels shaped ``(1,S)``.

    Returns:
        int: Zero-based hidden-state position immediately before the answer.

    Raises:
        ValueError: If labels contain no valid answer position.
    """
    if labels.ndim != 2 or int(labels.shape[0]) != 1:
        raise ValueError("labels must have shape (1,S)")
    positions: torch.Tensor = torch.nonzero(  # (A,)
        labels[0] != -100,
        as_tuple=False,
    ).flatten()
    if positions.numel() == 0:
        raise ValueError("labels contain no supervised answer token")
    answer_position: int = int(positions[0].item()) - 1
    if answer_position < 0:
        raise ValueError("answer token must follow a nonempty prompt")
    return answer_position


def _validate_options(
    labels: tuple[str, ...],
    token_ids: tuple[int, ...],
    gold_label: str,
) -> None:
    """Validate aligned option metadata.

    Args:
        labels (tuple[str, ...]): Ordered choice labels.
        token_ids (tuple[int, ...]): Ordered token IDs.
        gold_label (str): Ground-truth label.

    Returns:
        None.

    Raises:
        ValueError: If labels and tokens are empty, duplicated, or misaligned.
    """
    if (
        not labels
        or len(labels) != len(token_ids)
        or len(labels) != len(set(labels))
        or len(token_ids) != len(set(token_ids))
        or any(type(token_id) is not int or token_id < 0 for token_id in token_ids)
        or gold_label not in labels
    ):
        raise ValueError("option labels, token IDs, and gold label are inconsistent")


def assert_scorer_parity(
    observation: QwenObservation,
    *,
    gold_token_id: int,
    scorer_gold_probability: float,
    scorer_correct: float,
    absolute_tolerance: float = 1e-3,
) -> None:
    """Check one smoke observation against M2.4's hard-mask scorer.

    Args:
        observation (QwenObservation): Label-adapter result for the same mask.
        gold_token_id (int): Dataset-gold first-answer token ID.
        scorer_gold_probability (float): M2.4 ``RolloutResult`` probability.
        scorer_correct (float): M2.4 correctness encoded as zero or one.
        absolute_tolerance (float): Maximum probability difference.

    Returns:
        None.

    Raises:
        ValueError: If the tolerance or scorer values are invalid.
        RuntimeError: If correctness or probability differs.
    """
    if absolute_tolerance < 0.0 or not math.isfinite(absolute_tolerance):
        raise ValueError("absolute_tolerance must be finite and nonnegative")
    if scorer_correct not in (0.0, 1.0) or gold_token_id < 0:
        raise ValueError("scorer correctness/token inputs are invalid")
    unrestricted_correct: bool = observation.output_token_id == gold_token_id
    if unrestricted_correct != bool(scorer_correct):
        raise RuntimeError("label adapter correctness differs from M2.4 scorer")
    difference: float = abs(
        observation.gold_full_vocab_probability - scorer_gold_probability
    )
    if difference > absolute_tolerance:
        raise RuntimeError(
            "label adapter gold probability differs from M2.4 scorer: "
            f"{difference} > {absolute_tolerance}"
        )


__all__: list[str] = [
    "QwenLabeler",
    "RuntimeModels",
    "assert_scorer_parity",
    "load_runtime_models",
]
