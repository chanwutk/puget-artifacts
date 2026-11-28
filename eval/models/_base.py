"""Base class for video-LLM lmms-eval wrappers in ``eval/models/``.

Every wrapper in this directory used to re-implement the same
scaffolding: a ``_TimingCollector`` (two near-identical variants), the
nine ``lmms`` ``@property`` methods, ``Accelerator`` boilerplate, a
``generate_until`` outer loop, ``_frame_dir_to_mp4``, and empty
``loglikelihood`` / ``generate_until_multi_round`` stubs.  This module
lifts all of that into ``EvalModel``.  Subclasses now provide just two
things:

  * ``_init_model(**kwargs)`` -- load ``self._processor`` and
    ``self._model``.
  * ``_timed_inference(video_path, prompt, gen_kwargs) -> str`` -- run
    one sample, populate ``self._current_timing`` via the base
    helpers, return just the response string.  The base owns the
    timing dict; the wrapper doesn't need to hand it back.

Subclasses populate timing using a fixed vocabulary
(``CANONICAL_STAGES``) so the report no longer needs a
``TIMING_KEY_MAP`` per wrapper.  Keys not measured by a given wrapper
are simply absent.
"""

import contextlib
import shutil
import subprocess
import tempfile
import time
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any, cast, Iterable, List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, InitProcessGroupKwargs
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from loguru import logger as eval_logger
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Time-to-first-token instrument
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Canonical timing schema
# ---------------------------------------------------------------------------
#
# Every refactored wrapper emits a subset of these keys (in milliseconds).
# Stages not used by a given wrapper are simply absent from the timing
# dict; the report tolerates missing keys as NaN.  Adding a new stage
# here means updating CANONICAL_LABEL in the report too.
CANONICAL_STAGES: Tuple[str, ...] = (
    "decode_ms",  # video bytes -> frames (cv2/decord/ffmpeg)
    "preprocess_video_ms",  # tiling + normalize + resize (CPU or GPU)
    "prune_ms",  # AutoGaze / TRIM / FastSAM-prune
    "compute_token_padding_ms",  # NVILA video_token_padding_strategy
    "preprocess_text_ms",  # tokenizer + chat template
    "to_gpu_ms",  # explicit H2D for text tensors
    # ---- Generation buckets (all measured inside model.generate()) ----
    "generate_total_ms",  # wall-clock around model.generate(); upper bound
    "vit_preprocess_ms",  # vision_tower embeddings (resize/unfold/patch-embed/gather)
    "vit_ms",  # vision_tower transformer-layer stack (encoder)
    "vit_postprocess_ms",  # post-ViT/pre-merger work (densify + 2x2 reshape +
    # mean-pad partial-group fill).  Prune wrapper only;
    # vanilla has no equivalent stage since visual.forward
    # does the post-encoder work inline.
    "project_ms",  # mm_projector / visual.merger
    "prefill_ms",  # LLM iter-0 forward only (the prefill)
    "answer_ms",  # LLM iter-1..N forwards (per-token decode)
    "generate_residual_ms",  # generate_total_ms - sum(other generate buckets);
    # captures de-pad / scatter / sampling loop / Python overhead
    # ---- Sub-residual breakdown (HD: encode_vision; Qwen: video_features + MRoPE) ----
    "encode_vision_residual_ms",  # NVILA _encode_vision wall minus hooked sub-stages
    "post_vit_python_ms",  # NVILA: encode_vision_total - vision_tower_batched_total - project
    # (de-pad + frame-reorder + pad-to-9 Python loops + final cat)
    "vit_pre_gather_ms",  # NVILA SiglipVisionEmbeddings.get_gazed_patches_and_pos_embeddings
    # (multi-scale resize + unfold + concat + gazed gather)
    "video_features_residual_ms",  # Qwen get_video_features wall minus hooked sub-stages
    "position_id_ms",  # Qwen compute_3d_position_ids (MRoPE) per iter, summed
    "outer_forward_residual_ms",  # Qwen outer ForCG.forward minus inner Qwen3_5Model.forward
    "inner_forward_residual_ms",  # Qwen inner Qwen3_5Model.forward minus (visual + language_model + position_id)
    # ---- Legacy / per-wrapper (kept for back-compat with old logs) ----
    "encode_video_ms",  # legacy: vit_preprocess + vit lumped together
    "pre_project_ms",  # legacy: NVILA-HD de-pad + frame reorder
    "post_project_ms",  # legacy: Qwen3.5 model.forward minus visual & LLM
    "prefill_answer_ms",  # legacy: combined prefill+decode bucket
    "total_ms",  # wall-clock _timed_inference total
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.lower() not in ("false", "0", "no", "")
    return bool(v)


def _frame_dir_to_mp4(dir_path: str, framerate: int = 3) -> str:
    """Stitch ``00001.jpg, 00002.jpg, ...`` into a temp mp4.

    MVBench's ``episodic_reasoning`` task passes a frame directory
    rather than a video file path.  NVILA processors expect a video
    path, so we ffmpeg the frames into a one-shot mp4 first and
    delete it after inference.  ``framerate=3`` matches the TVQA
    convention historically used by every NVILA wrapper here.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to convert frame directories")
    out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(framerate),
        "-i",
        str(Path(dir_path) / "%05d.jpg"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        # Even-pad so libx264 doesn't refuse odd-sized frame dimensions.
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        out,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


# ---------------------------------------------------------------------------
# EvalModel base class
# ---------------------------------------------------------------------------


class EvalModel(lmms):
    """Shared scaffolding for video-LLM wrappers in ``eval/models/``.

    Subclasses must override ``_init_model`` and ``_timed_inference``.
    All other lmms-eval interface methods (properties, ``generate_until``,
    ``loglikelihood``, ``generate_until_multi_round``) live here.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        batch_size: Optional[Union[int, str]] = 1,
        device: Optional[str] = "cuda:0",
        enable_timing: Union[bool, str] = True,
        max_new_tokens: int = 16,
        **kwargs,
    ) -> None:
        super().__init__()

        self._batch_size = int(batch_size) if batch_size else 1
        self.enable_timing = _parse_bool(enable_timing)
        self.max_new_tokens_default = int(max_new_tokens)

        # Concrete subclasses initialize these shared lmms-facing attributes
        # in ``_init_model``. Declaring the dynamic boundary here keeps the
        # base properties type-safe without constraining heterogeneous HF
        # model and processor classes to one artificial protocol.
        self._model: Any
        self._processor: Any

        self._init_accelerator(device)

        # Per-sample timing storage.  ``timings`` is the long-lived list
        # the harness reads after each slice; ``_current_timing`` is the
        # scratch dict that ``self.timer(...)`` and hook helpers write
        # into during one ``_timed_inference`` call.
        self.timings: list[dict[str, Any]] = []
        # Mostly per-stage float timings, but subclasses also stash a little
        # metadata (e.g. group_alive shape/hex, timing_error) -- so Any, to
        # match the ``dict[str, Any]`` snapshots built from it below.
        self._current_timing: dict[str, Any] = {}

        # Hook bookkeeping.  Subclasses install hooks via
        # ``install_timed_hooks`` and call ``_flush_timing_hooks`` at
        # the end of ``_timed_inference`` to fold accumulated CUDA
        # event pairs into ``_current_timing``.
        self._hook_events: dict[
            str, list[Tuple[torch.cuda.Event, Optional[torch.cuda.Event]]]
        ] = {}
        self._hook_handles: list = []

        # Subclass-specific loading.
        self._init_model(**kwargs)

    def _init_accelerator(self, device: Optional[str]) -> None:
        kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=1800))
        accelerator = Accelerator(kwargs_handlers=[kwargs])
        self._rank = accelerator.local_process_index
        self._world_size = accelerator.num_processes
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
        else:
            self._device = torch.device(device if device else "cuda:0")

    # ------------------------------------------------------------------
    # Subclass extension points
    # ------------------------------------------------------------------

    def _init_model(self, **kwargs) -> None:  # pragma: no cover - subclass
        raise NotImplementedError

    def _timed_inference(  # pragma: no cover - subclass
        self,
        video_path: str,
        prompt: str,
        gen_kwargs: dict,
    ) -> str:
        raise NotImplementedError

    def _resolve_video_path(self, visuals) -> Optional[str]:
        """Pick a usable video path out of lmms-eval ``doc_to_visual`` output.

        Default handles the common ``list[str|Path]`` shape with the
        first entry being the video.  Wrappers that need different
        handling (e.g. Qwen with subtitle paths interleaved) can
        override.
        """
        if not isinstance(visuals, list) or not visuals:
            return None
        v = visuals[0]
        if isinstance(v, str):
            return v
        if isinstance(v, Path):
            return str(v)
        return None

    def _frame_dir_to_mp4(self, dir_path: str) -> str:
        """Stitch a JPEG frame directory into a temp mp4.

        Default uses ``framerate=3`` (TVQA convention) with libx264.
        Override for wrappers that need different ffmpeg flags.
        """
        return _frame_dir_to_mp4(dir_path)

    def _log_timing(self, doc_id, timing: dict[str, float]) -> None:
        """Emit a one-line per-sample timing record."""
        seen: set[str] = set()
        parts_list: list[str] = []
        for k in CANONICAL_STAGES:
            # ``total_ms`` is skipped here and emitted by the trailing block
            # below, so it renders last among the timings. Without the skip it
            # appears TWICE per line -- it is both a member of
            # CANONICAL_STAGES and explicitly appended afterwards.
            if k in timing and k != "total_ms":
                parts_list.append(f"{k}={timing[k]:.0f}")
                seen.add(k)
        # Also surface any extra ``*_ms`` buckets the wrapper produces
        # (e.g. ``vit_pre_ms`` / ``vit_encoder_ms`` split timers).
        # Kept after the canonical block so the log layout stays stable.
        for k in sorted(timing):
            if k in seen or k == "total_ms":
                continue
            if k.endswith("_ms") and not k.startswith("_"):
                parts_list.append(f"{k}={timing[k]:.0f}")
        if "total_ms" in timing:
            parts_list.append(f"total_ms={timing['total_ms']:.0f}")
        # Also surface ``*_count`` buckets (patches in/out, LLM tokens
        # at prefill, etc.).  Counts are integers in spirit but stored
        # as float in the same dict; format without decimals.
        for k in sorted(timing):
            if k.endswith("_count") and not k.startswith("_"):
                parts_list.append(f"{k}={int(timing[k])}")
        eval_logger.info(f"Timing [doc_id={doc_id}]: {' '.join(parts_list)}")

    def timings_log_mode(self) -> str:
        """File mode for the per-sample JSONL: truncate once, then append.

        The timings log used to be opened ``"a"`` unconditionally, which is
        wrong across a SLURM requeue. lmms-eval has no mid-slice resume, so a
        preempted task re-runs its slice from document 0 -- the partial the
        killed attempt left behind is SUPERSEDED, not continued. Appending
        stacked the second pass on top of the first, silently producing a slice
        with more records than documents and double-counting every document the
        first attempt reached.

        That is not hypothetical: 14 tasks in the M3.3.1 channels_last x
        compile 2x2 timed out at 388-495 of 500 documents, and the partials had
        to be quarantined by hand before the numbers could be trusted. Nothing
        in the pipeline would have flagged it -- the file is longer, not
        malformed, and the means it feeds just quietly weight some documents
        twice.

        Truncating on the FIRST write of each process (rather than at open of
        every record) keeps a single run's appends intact while making a
        requeued run start clean.

        Returns:
            str: ``"w"`` on this process's first write, ``"a"`` thereafter.
        """
        if getattr(self, "_timings_log_started", False):
            return "a"
        self._timings_log_started: bool = True
        return "w"

    def _on_timing_recorded(self, doc_id, timing: dict[str, float]) -> None:
        """Called after each per-sample timing is appended to ``self.timings``.

        Default no-op.  Override to persist timings to disk (e.g. Qwen
        wrapper writes JSONL when ``STOVE_TIMINGS_LOG`` is set).
        """
        return

    def _normalize_gen_kwargs(self, gen_kwargs: dict) -> dict:
        """Strip lmms-eval keys that HF ``generate()`` doesn't accept.

        Default removes ``"until"`` (lmms-eval stop string list).
        Subclasses can override to strip more.
        """
        if "until" in gen_kwargs:
            gen_kwargs = {k: v for k, v in gen_kwargs.items() if k != "until"}
        return gen_kwargs

    def _setup_timing_hooks(self) -> None:
        """Install hooks/wraps before each ``_timed_inference`` call.

        Called by ``generate_until`` when ``self.enable_timing`` is true,
        right before ``_timed_inference``.  Default no-op.  Override to
        keep all hook installation out of the pipeline body.

        Pair with ``_finalize_timing`` for any post-flush residual math.
        Hooks installed here are auto-flushed and restored by
        ``generate_until``'s ``finally`` block -- subclasses must not
        call ``_flush_timing_hooks`` themselves.
        """
        return

    def _finalize_timing(self) -> None:
        """Derive residuals from ``self._current_timing`` after flush.

        Called by ``generate_until`` after ``_flush_timing_hooks`` when
        ``self.enable_timing`` is true.  Default no-op.  Override to
        compute residual buckets via ``_derive_residual``.
        """
        return

    def _derive_residual(
        self,
        target_key: str,
        total_key: str,
        subtract_keys: Iterable[str],
        *,
        keep_total: bool = False,
        allow_negative: bool = False,
    ) -> None:
        """Write ``target_key = total - sum(subtract)`` to ``_current_timing``.

        By default the ``total_key`` is popped (its name is internal
        scaffolding) and the residual is only written if positive.

        Args:
            keep_total: If True, leave ``total_key`` in ``_current_timing``
                instead of popping it. Useful when ``total_key`` is itself
                a reportable bucket (e.g. ``generate_total_ms``).
            allow_negative: If True, write the residual even when it's
                <= 0. Useful for surfacing measurement-scope bugs that
                would otherwise be silently dropped.
        """
        if keep_total:
            total = self._current_timing.get(total_key, 0.0)
        else:
            total = self._current_timing.pop(total_key, 0.0)
        if total <= 0.0 and not allow_negative:
            return
        residual = total - sum(self._current_timing.get(k, 0.0) for k in subtract_keys)
        if residual > 0.0 or allow_negative:
            self._current_timing[target_key] = residual

    # ------------------------------------------------------------------
    # Timing helpers (subclass-facing API used inside _timed_inference)
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def timer(self, key: str):
        """Wall-clock + ``cuda.synchronize`` timer; accumulates ms into ``key``.

        Synchronizes the device on entry and exit so the measurement
        reflects actual GPU work, not just kernel launch latency.
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000
            self._current_timing[key] = self._current_timing.get(key, 0.0) + dt_ms

    def install_timed_hooks(self, module: torch.nn.Module, key: str) -> None:
        """Install forward pre/post hooks that record CUDA events under ``key``.

        Each forward() call is timed and accumulated; useful for
        modules that are called multiple times (e.g. SigLIP minibatched
        from ``_run_vision_tower_batched``).  Call
        ``_flush_timing_hooks`` at the end of ``_timed_inference`` to
        materialize the events into ``_current_timing``.
        """
        bucket = self._hook_events.setdefault(key, [])

        def pre_hook(module, args):
            s = torch.cuda.Event(enable_timing=True)
            s.record()
            bucket.append((s, None))

        def post_hook(module, args, output):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            s, _ = bucket[-1]
            bucket[-1] = (s, e)

        h1 = module.register_forward_pre_hook(pre_hook)
        h2 = module.register_forward_hook(post_hook)
        self._hook_handles.extend([h1, h2])

    def _flush_timing_hooks(self) -> None:
        """Synchronize, sum event pairs into ``_current_timing``, drop hooks."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for key, pairs in self._hook_events.items():
            total = 0.0
            for s, e in pairs:
                if e is not None:
                    total += s.elapsed_time(e)
            if total > 0.0:
                self._current_timing[key] = self._current_timing.get(key, 0.0) + total
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        self._hook_events.clear()

    # ------------------------------------------------------------------
    # lmms-eval interface
    # ------------------------------------------------------------------

    @property
    def config(self):
        return self._model.config

    @property
    def tokenizer(self):
        return self._processor.tokenizer

    @property
    def model(self):
        return self._model

    @property
    def eot_token_id(self):
        return self._processor.tokenizer.eos_token_id

    @property
    def max_length(self):
        return getattr(self.config, "max_position_embeddings", 4096)

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res: List[str] = []
        total: int = len(requests)
        pbar = tqdm(
            total=total,
            disable=(self.rank != 0),
            desc=f"{type(self).__name__} generate_until",
        )
        for req in requests:
            request_args: tuple[Any, Any, Any, Any, Any, Any] = cast(
                tuple[Any, Any, Any, Any, Any, Any], req.args
            )
            contexts, gen_kwargs, doc_to_visual, doc_id, task, split = request_args

            if callable(gen_kwargs):
                gen_kwargs = gen_kwargs(self.task_dict[task][split][doc_id])
            if not isinstance(gen_kwargs, dict):
                gen_kwargs: dict[str, Any] = {}
            gen_kwargs = self._normalize_gen_kwargs(gen_kwargs)

            visuals = doc_to_visual(self.task_dict[task][split][doc_id])
            video_path = self._resolve_video_path(visuals)
            if video_path is None:
                eval_logger.warning(
                    f"No video path for doc_id={doc_id}, returning empty"
                )
                res.append("")
                pbar.update(1)
                continue

            # MVBench episodic_reasoning ships frame directories.
            tmp_video: Optional[str] = None
            if Path(video_path).is_dir():
                tmp_video = self._frame_dir_to_mp4(video_path)
                video_path = tmp_video

            try:
                self._current_timing = {}
                self._current_task = task
                # Preserve the split-local row identity for authenticated
                # external artifacts such as M4.4 temporal-pruning policies.
                self._current_doc_id: int = int(doc_id)
                # The raw doc, for wrappers that must reproduce an upstream
                # prompt built from the doc's own fields rather than from
                # lmms-eval's already-formatted `contexts`. Vista's LLaVA arm
                # needs it twice: their MVBench prompt has a preamble and
                # suffix of their own, and their query embedding is the mean
                # over the BARE question, not the formatted prompt. Additive
                # and ignored by every other wrapper.
                self._current_doc: dict[str, Any] = self.task_dict[task][split][doc_id]
                if self.enable_timing:
                    self._setup_timing_hooks()
                t_total = time.perf_counter()
                try:
                    response = self._timed_inference(video_path, contexts, gen_kwargs)
                finally:
                    # Always flush/restore hooks, even on inference error,
                    # so the next sample starts with a clean module.
                    self._flush_timing_hooks()
                    if self.enable_timing:
                        # A timing-finalization error must not discard an
                        # already-computed response (it runs post-inference and
                        # does residual math only).  Keep the response, but flag
                        # the sample's timing so downstream aggregation can
                        # drop/mark it instead of silently trusting partial
                        # timing.
                        try:
                            self._finalize_timing()
                        except Exception as fe:
                            eval_logger.error(
                                f"_finalize_timing failed for doc_id={doc_id}: {fe}"
                            )
                            self._current_timing["timing_error"] = str(fe)
                # Subclass populated ``self._current_timing`` via the
                # base helpers (``self.timer``, hook installers, etc.).
                # If it forgot to record ``total_ms``, fill it.
                timing: "dict[str, Any]" = dict(self._current_timing)
                timing.setdefault("total_ms", (time.perf_counter() - t_total) * 1000)
                timing["doc_id"] = doc_id
                timing["task"] = task
                self.timings.append(timing)
                self._on_timing_recorded(doc_id, timing)
                if self.enable_timing:
                    self._log_timing(doc_id, timing)
            except Exception as e:
                eval_logger.error(f"Error processing doc_id={doc_id}: {e}")
                response = ""
                # Salvage whatever timing was recorded before the failure --
                # e.g. merger_out_tokens_count (set at end of _pack) and the
                # per-stage timings up to the OOM -- so a sample that dies in
                # encode/generate still contributes its token count for
                # cross-method comparison. ``error`` marks it as incomplete.
                err: "dict[str, Any]" = dict(self._current_timing)
                err.update({"doc_id": doc_id, "task": task, "error": str(e)})
                self.timings.append(err)
                self._on_timing_recorded(doc_id, err)
            finally:
                if tmp_video and Path(tmp_video).exists():
                    try:
                        Path(tmp_video).unlink()
                    except Exception:
                        pass

            res.append(response)
            self.cache_hook.add_partial(
                "generate_until", (contexts, gen_kwargs), response
            )
            pbar.update(1)

        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        # These are video-generation wrappers -- only generate_until is
        # implemented.  Returning [] would silently yield wrong scores if
        # lmms-eval ever routed a loglikelihood task here; fail loudly.
        raise NotImplementedError(
            f"{type(self).__name__} implements generate_until only, "
            "not loglikelihood."
        )

    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        raise NotImplementedError(
            f"{type(self).__name__} implements generate_until only, "
            "not generate_until_multi_round."
        )
