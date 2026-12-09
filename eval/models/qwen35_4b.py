# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""lmms-eval wrapper for Qwen3.5-4B with per-stage timing instrumentation.

Reimplements the Qwen3.5 inference pipeline using raw HuggingFace
transformers API, decomposing it into canonical stages: video decode,
preprocessing, vision encoder, prefill, and decode.

Knobs aligned with upstream lmms-eval ``Qwen3_VL`` / ``Qwen3_5``
(see upstream lmms-eval ``lmms_eval/models/simple/qwen3_vl.py``):
  - ``system_prompt`` (default ``None``): prepend a system message.
    Upstream defaults to ``"You are a helpful assistant."``.
  - ``enable_thinking`` (default ``False``): passed to
    ``apply_chat_template`` and triggers post-decode stripping of the
    ``<think>...</think>`` block.  When True, ``max_new_tokens`` is
    overridden to 1024 to leave room for the thinking trace.
  - Frame sampling: uniform ``linspace`` over the whole clip (NOT
    upstream's ``qwen_vl_utils.process_vision_info`` / ``smart_nframes``),
    delegated to the shared ``_video_decode.frame_indices`` selector.  See
    inline comment in ``_init_model`` for the trade-off.
  - ``fps`` (default ``None``) + ``frame_floor`` (default 2): opt into the
    M2.4 v6 duration-derived policy, where ``max_frames_num`` becomes a CAP
    and each clip decodes ``clamp(floor, cap, even(duration*fps))`` frames.
    Off by default, because on is not bit-identical to every prior run.
  - ``context_fit`` (default ``False``): opt into the M3.3 v2 per-video frame
    reduction that keeps the DENSE token bill inside the context window.
    See :func:`context_fit_frame_cap`.

Usage via lmms-eval CLI:
    python -m eval \\
        --model qwen35_4b \\
        --model_args pretrained=Qwen/Qwen3.5-4B,max_frames_num=128,enable_thinking=False \\
        --tasks videomme \\
        --batch_size 1
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, TYPE_CHECKING

# NOTE: numpy is no longer imported here -- frame SELECTION (the only thing
# this module used it for) now lives in the shared
# ``_video_decode.frame_indices``.
import torch
from loguru import logger as eval_logger
from stove.video_geometry import tokens_per_cube

from eval.models._base import _parse_bool, EvalModel
from eval.models._qwen_hooks import (
    _legacy_enabled as _qwen_legacy_enabled,
    derive_qwen35_canonical_residuals,
    derive_qwen35_residual_residuals_legacy,
    install_qwen35_canonical_hooks,
    install_qwen35_residual_hooks_legacy,
)
from eval.models._video_decode import (
    decode_video_at_resolution,
    decode_video_with_geometry,
    DEFAULT_FRAME_DIVISOR,
    DEFAULT_FRAME_FLOOR,
    FRAME_DIR_ASSUMED_FPS,
    frame_indices,
    FramePolicy,
    probe_native_hw,
    resolve_decode_geometry,
    resolve_decode_resize_mode,
    resolve_frame_policy,
)

# The 95%-of-window budget the ADAPTIVE multires arm already clamps to. Imported
# rather than restated so the dense anchor and the cells it anchors agree on one
# number: if dense admitted more tokens than a pruned cell is allowed, "dense
# fits" and "k=0.6 fits" would mean different things and the frontier's x-axis
# would not be comparable at its own endpoint. See that module's docstring for
# why the reserve is 5% and not ``video_geometry.TEXT_BUDGET_TOKENS`` (4,096):
# a visual-only check passed at 261,120 <= 262,144 and then died at runtime on
# 263,359 once the prompt was added.
from eval.models.multires.context_clamp import context_token_budget

if TYPE_CHECKING:  # pragma: no cover - import only for annotations
    from PIL.Image import Image as PILImage


torch.backends.cuda.matmul.allow_tf32 = True


# ---------------------------------------------------------------------------
# Dense context fit (M3.3 v2)
# ---------------------------------------------------------------------------


class ContextFitPlan(NamedTuple):
    """One video's decode target and the frame cap that keeps it in context.

    Computed BEFORE the decode so the cap can be handed to the decoder as
    ``max_frames_num``, rather than trimming a finished decode.

    Attributes:
        target_hw (tuple[int, int]): Decoded ``(H, W)`` for this video, after
            any ``source_cap`` and the 32 px quantum.
        frame_cap (int): Frame cap to decode with -- ``<= configured_cap``.
        configured_cap (int): ``max_frames_num`` as configured, kept so the
            recorded metrics can say whether the fit lowered anything.
    """

    target_hw: tuple[int, int]
    frame_cap: int
    configured_cap: int

    @property
    def reduced_cap(self) -> bool:
        """Whether the fit lowered the configured cap for this video.

        Returns:
            bool: True when ``frame_cap < configured_cap``.
        """
        return self.frame_cap < self.configured_cap


def context_fit_frame_cap(
    target_hw: tuple[int, int],
    *,
    cap: int,
    floor: int,
    divisor: int,
    budget_tokens: int,
    where: str = "",
) -> int:
    """Largest legal frame count at ``target_hw`` whose dense bill fits the window.

    Dense emits EVERY visual token, so at high resolution it is the arm that
    overflows first: M3.3 v1 measured HLVid dense at 518,400 tokens (1440p ->
    2560x1440 -> 3600 tokens/cube, 288 frames) against a 262,144 window. Pruned
    cells at the same geometry fit because they drop tokens; dense has no such
    lever, so the only knob left is FRAMES.

    The bill is ``tokens_per_cube(H, W) * (N / 2)`` -- the ``/2`` is Qwen's
    (f0, f1) temporal cube, and the 32 px quantum already folds in the 2x2
    spatial merge (:func:`stove.video_geometry.tokens_per_cube`). Since every
    admissible ``N`` is a multiple of ``divisor`` and ``divisor`` is even, the
    constraint ``per_cube * N/2 <= budget`` is exactly
    ``N <= 2 * (budget // per_cube)`` with no rounding slack.

    The result is a CAP, not a frame count: it is handed to the decoder as
    ``max_frames_num``, so a clip whose duration-derived count is already below
    it is untouched. Reducing the cap rather than trimming after the fact is the
    point -- a 288-frame decode that then throws 150 frames away pays the full
    decode cost for nothing.

    Args:
        target_hw (tuple[int, int]): Decoded ``(H, W)``, i.e. the size AFTER the
            source cap and the 32 px quantum. Both sides must be multiples of 32
            for the token count to be exact.
        cap (int): The configured ``max_frames_num``. The fit can only lower it;
            a video that already fits keeps this cap unchanged.
        floor (int): The frame policy's minimum. A fit below this is not a
            smaller run, it is an illegal one -- see Raises.
        divisor (int): The frame count must stay a multiple of this (16 under
            M3.3, so NVILA-HD can be handed the same frames).
        budget_tokens (int): Visual-token budget, typically
            :func:`context_token_budget` (249,036 = 95% of 262,144).
        where (str): Label (normally the video path) quoted in the error, so an
            infeasible clip can be identified without re-deriving it.

    Returns:
        int: Frame cap in ``[floor, cap]``, a multiple of ``divisor``.

    Raises:
        ValueError: If any bound is non-positive, if ``divisor`` does not divide
            ``floor`` (no legal count could then exist between them), or if
            ``target_hw`` is smaller than one merged group.
        RuntimeError: If even ``floor`` frames overflow the budget. Nothing
            legal exists for this clip, and silently returning ``floor`` anyway
            would hand the model a prompt it cannot hold -- the failure this
            function exists to prevent. Fix it with a smaller ``source_cap`` (a
            configuration decision), not at runtime.
    """
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if cap <= 0:
        raise ValueError(f"cap must be positive; got {cap}")
    if floor <= 0:
        raise ValueError(f"floor must be positive; got {floor}")
    if divisor <= 0:
        raise ValueError(f"divisor must be positive; got {divisor}")
    if floor % divisor:
        # Same rule ``resolve_frame_policy`` enforces on the policy itself: if
        # the floor is not a whole number of blocks, snapping down can land
        # below it and there is no count satisfying both.
        raise ValueError(
            f"frame floor {floor} must be a multiple of the divisor {divisor}; "
            "otherwise no legal frame count exists at the floor"
        )
    if budget_tokens <= 0:
        raise ValueError(f"budget_tokens must be positive; got {budget_tokens}")

    per_cube: int = tokens_per_cube(target_h, target_w)
    if per_cube <= 0:
        raise ValueError(
            f"target {target_w}x{target_h} is smaller than one 32 px merged "
            "group, so it would cost zero tokens -- the geometry is wrong, not "
            "the budget"
        )

    fit: int = min(cap, 2 * (budget_tokens // per_cube))
    fit -= fit % divisor
    if fit < floor:
        # ``floor`` is a multiple of ``divisor`` (checked above), so this is
        # genuinely "the floor overflows", never a snap artifact.
        floor_tokens: int = per_cube * (floor // 2)
        raise RuntimeError(
            f"even the frame floor overflows the context window"
            f"{f' ({where})' if where else ''}: {floor} frames at "
            f"{target_w}x{target_h} cost {floor_tokens} visual tokens against a "
            f"budget of {budget_tokens} ({per_cube} tokens/cube, "
            f"{per_cube / 2:g} per frame). No frame count satisfies both the "
            "policy and the window -- lower the source resolution "
            "(source_cap=) or the frame floor."
        )
    return fit


def _configure_context_fit(
    *,
    enabled: bool,
    resolution: tuple[int, int] | None,
    geometry_fn: Callable[[int, int], tuple[int, int]] | None,
    configured_cap: int,
    frame_policy: FramePolicy,
    budget_tokens: int,
) -> int | None:
    """Validate dense context fitting and precompute its fixed-grid cap.

    A geometry-driven target remains per-video and therefore returns ``None``;
    a fixed resolution can be checked once during model initialization.

    Args:
        enabled (bool): Whether the opt-in context fit is active.
        resolution (tuple[int, int] | None): Fixed decoded ``(H, W)`` target.
        geometry_fn (Callable[[int, int], tuple[int, int]] | None): Optional
            per-video target resolver.
        configured_cap (int): Configured maximum decoded frame count.
        frame_policy (FramePolicy): Resolved sampling floor and divisor.
        budget_tokens (int): Maximum visual-token bill.

    Returns:
        int | None: Fixed-grid frame cap, or ``None`` when disabled/per-video.

    Raises:
        ValueError: If fitting is enabled without a predictable decode target.
        RuntimeError: If a fixed target cannot fit the legal frame floor.
    """
    if not enabled:
        return None
    if resolution is None and geometry_fn is None:
        raise ValueError(
            "context_fit=true needs a decode target (geometry_mode= or "
            "resolution=): the token bill is derived from the DECODED "
            "grid, and without one the processor's smart_resize picks "
            "the grid from max_pixels, which this fit cannot see."
        )

    fixed_cap: int | None = None
    if resolution is not None:
        fixed_cap = context_fit_frame_cap(
            resolution,
            cap=configured_cap,
            floor=frame_policy.frame_floor,
            divisor=frame_policy.divisor,
            budget_tokens=budget_tokens,
            where="qwen35_4b/resolution",
        )
    target_description: str = (
        f"{fixed_cap} (fixed grid)"
        if fixed_cap is not None
        else "per video (geometry mode)"
    )
    eval_logger.info(
        f"[context_fit] (qwen35_4b) budget={budget_tokens} visual tokens; "
        f"frame cap {configured_cap} -> {target_description}"
    )
    return fixed_cap


def _load_video_decord(
    video_path: str,
    max_frames: int,
    *,
    target_fps: Optional[float] = None,
    frame_floor: int = DEFAULT_FRAME_FLOOR,
    frame_divisor: int = DEFAULT_FRAME_DIVISOR,
) -> tuple[list[PILImage], Any]:
    """Load video frames via decord, returning (frames, VideoMetadata).

    Uses numpy bridge to get (N, H, W, 3) uint8 arrays, then converts
    each frame to a PIL Image.  Frame SELECTION is delegated to the shared
    ``frame_indices`` selector (``eval/models/_video_decode.py``), so this
    path and the resolution / geometry paths cannot drift.

    The returned ``VideoMetadata`` carries the source video's real
    ``fps`` + ``total_num_frames`` + the ``frames_indices`` we sampled
    -- needed by Qwen3VLProcessor's chat template to stamp correct
    per-frame timestamp tokens.  Without it, the template falls back
    to ``fps=24`` and stamps every clip against a fake 5.3-second
    timeline regardless of duration (see
    ``transformers/models/qwen3_vl/processing_qwen3_vl.py:88-94``).

    Args:
        video_path (str): Video file to decode.
        max_frames (int): Frame cap.
        target_fps (float | None): Target sampling rate; ``None`` (default)
            keeps the historical cap-only policy bit-for-bit. Named
            ``target_fps`` rather than ``fps`` only because the local ``fps``
            already means the SOURCE rate here.
        frame_floor (int): Minimum frames under an fps policy.

    Returns:
        tuple[list[PIL.Image.Image], Any]: ``(frames, VideoMetadata)``.
    """
    from decord import cpu, VideoReader
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    vr = VideoReader(video_path, ctx=cpu(0))
    total = len(vr)
    fps = float(vr.get_avg_fps()) or 24.0
    indices = frame_indices(
        total,
        fps,
        fps=target_fps,
        cap=max_frames,
        floor=frame_floor,
        divisor=frame_divisor,
        where="qwen35_4b",
    )
    frames = vr.get_batch(indices.tolist()).asnumpy()
    pil = [Image.fromarray(f) for f in frames]
    metadata = VideoMetadata(
        total_num_frames=int(total),
        fps=fps,
        width=int(frames.shape[2]),
        height=int(frames.shape[1]),
        duration=float(total) / fps,
        video_backend="decord",
        frames_indices=indices.tolist(),
    )
    return pil, metadata


def _load_frame_directory(
    dir_path: str,
    max_frames: int,
    *,
    target_fps: Optional[float] = None,
    frame_floor: int = DEFAULT_FRAME_FLOOR,
    frame_divisor: int = DEFAULT_FRAME_DIVISOR,
) -> list[PILImage]:
    """Load frames from a directory of images (e.g. TVQA in MVBench).

    Args:
        dir_path (str): Directory of ``.jpg`` / ``.jpeg`` / ``.png`` frames.
        max_frames (int): Frame cap.
        target_fps (float | None): Target sampling rate; ``None`` (default)
            keeps the historical cap-only policy. A frame directory carries no
            frame rate, so :data:`FRAME_DIR_ASSUMED_FPS` stands in for it.
        frame_floor (int): Minimum frames under an fps policy.

    Returns:
        list[PIL.Image.Image]: The selected frames at native size.
    """
    from PIL import Image

    frame_files = sorted(
        f for f in os.listdir(dir_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    total = len(frame_files)
    if total:
        # Unconditional selection is identical to the old ``if total >
        # max_frames`` guard: at n == total the linspace is exactly
        # ``arange(total)``.
        indices = frame_indices(
            total,
            FRAME_DIR_ASSUMED_FPS,
            fps=target_fps,
            cap=max_frames,
            floor=frame_floor,
            divisor=frame_divisor,
            where="qwen35_4b/frame_dir",
        )
        frame_files = [frame_files[i] for i in indices]
    return [Image.open(os.path.join(dir_path, f)).convert("RGB") for f in frame_files]


class Qwen35_4B(EvalModel):
    """Qwen3.5-4B with per-stage timing instrumentation for lmms-eval."""

    def _init_model(
        self,
        pretrained: str = "Qwen/Qwen3.5-4B",
        pretrained_revision: Optional[str] = None,
        max_frames_num: int = 128,
        max_pixels: int = 200704,
        timings_log_path: Optional[str] = None,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = False,
        resolution: Optional[str] = None,
        geometry_mode: Optional[str] = None,
        fps: Optional[float] = None,
        frame_floor: Optional[int] = None,
        frame_divisor: Optional[int] = None,
        source_cap: Optional[str] = None,
        decode_resize_mode: Optional[str] = None,
        context_fit: bool = False,
        **kwargs,
    ) -> None:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        assert (
            self._batch_size == 1
        ), "Qwen35_4B timing wrapper supports batch_size=1 only."

        # Frame sampling: we keep our uniform ``linspace`` sampler (the shared
        # ``frame_indices``, called from ``_load_video_decord``) rather than
        # calling upstream's ``qwen_vl_utils.process_vision_info`` /
        # ``smart_nframes``.
        # The trade-off:
        #   - We get exact ``max_frames_num`` control (the experimental
        #     knob); upstream's heuristic interacts with fps /
        #     total_pixels and is harder to predict. With ``fps=`` set the cap
        #     stays exact but the per-clip count becomes duration-derived --
        #     our OWN explicit policy, shared with m242 training, not a
        #     heuristic hidden inside the processor.
        #   - We do NOT pass ``video_metadata`` to the processor, so
        #     Qwen3-VL's temporal RoPE uses processor defaults rather
        #     than real frame timing.  This may produce small accuracy
        #     deltas on time-aware tasks vs upstream.
        # Behavioural knobs aligned with upstream Qwen3_VL:
        #   - ``system_prompt``: prepended as a system message.
        #     Default ``None`` (off); upstream defaults to
        #     "You are a helpful assistant." for Qwen3_VL and inherits
        #     it for the Qwen3.5 subclass.
        #   - ``enable_thinking``: passed to ``apply_chat_template``.
        #     Default ``False``; upstream Qwen3_5 subclass defaults to
        #     ``True`` and strips ``<think>...</think>`` post-decode.
        self.system_prompt = system_prompt
        self.enable_thinking = _parse_bool(enable_thinking)

        # Resolve timings_log_path from kwarg or $STOVE_TIMINGS_LOG env var.
        # Env-var path is preferred so it doesn't end up in sanitized
        # model_args used to name result directories.
        if timings_log_path is None:
            timings_log_path = os.environ.get("STOVE_TIMINGS_LOG")
        self.timings_log_path = timings_log_path
        if self.timings_log_path:
            Path(self.timings_log_path).parent.mkdir(parents=True, exist_ok=True)

        self.max_frames_num = int(max_frames_num)
        self.max_pixels = int(max_pixels)

        # Cron-driven OOM downgrade: if STOVE_OVERRIDE_MAX_PIXELS / FRAMES
        # are set, they win over kwargs.  auto_resubmit.py uses this to
        # halve resolution (then frames) on OOM retry without
        # regenerating SLURM scripts.
        _ovr_px = os.environ.get("STOVE_OVERRIDE_MAX_PIXELS")
        if _ovr_px:
            self.max_pixels = int(_ovr_px)
            eval_logger.info(
                f"[OOM-downgrade] max_pixels overridden by env: {self.max_pixels}"
            )
        _ovr_nf = os.environ.get("STOVE_OVERRIDE_MAX_FRAMES")
        if _ovr_nf:
            self.max_frames_num = int(_ovr_nf)
            eval_logger.info(
                f"[OOM-downgrade] max_frames_num overridden by env: {self.max_frames_num}"
            )

        # Decode sizing: a fixed `resolution` grid, or a per-video
        # `geometry_mode`. Shared with the pruned + multires wrappers so all
        # three decode identically -- this is the `dense` anchor, and if it
        # sized differently from the cells it anchors the comparison would
        # measure the geometry gap as well as the pruning.
        _geo = resolve_decode_geometry(
            resolution, geometry_mode, where="qwen35_4b", source_cap=source_cap
        )
        self._resolution: Optional[tuple[int, int]] = _geo.resolution_hw
        self._geometry_mode: Optional[str] = _geo.geometry_mode
        self._geometry_fn: Optional[Callable[[int, int], tuple[int, int]]] = (
            _geo.geometry_fn
        )
        if _geo.max_pixels is not None:
            self.max_pixels = _geo.max_pixels

        # M2.4/M4.1 opts into native decode followed by Pillow BICUBIC so the
        # benchmark consumes the same canonical pixels as training. Omission is
        # deliberately the historical decord/BILINEAR path for every older run.
        self._decode_resize_mode: Optional[str] = resolve_decode_resize_mode(
            decode_resize_mode,
            where="qwen35_4b",
        )
        if (
            self._decode_resize_mode is not None
            and self._resolution is None
            and self._geometry_fn is None
        ):
            raise ValueError(
                "decode_resize_mode needs geometry_mode= or resolution=: "
                "without a resolved target, a post-decode resize would be inert"
            )

        # Frame policy (M2.4 v6). `fps` and `frame_floor` are NAMED parameters,
        # never **kwargs: this signature ends in **kwargs and never inspects it,
        # so an unsupported key is swallowed silently. Both default to "off",
        # which reproduces
        # the historical `min(total, max_frames_num)` selection exactly.
        self._frame_policy: FramePolicy = resolve_frame_policy(
            fps,
            frame_floor,
            cap=self.max_frames_num,
            where="qwen35_4b",
            frame_divisor=frame_divisor,
        )

        # Per-video context fit (M3.3 v2). OFF by default: turning it on can
        # lower a clip's frame count, so every pre-M3.3-v2 cell must keep the
        # historical behaviour untouched.
        self._context_fit: bool = _parse_bool(context_fit)
        self._context_budget_tokens: int = context_token_budget()
        # Cached only for the FIXED-grid case, where the target is the same for
        # every video and the fit is therefore a load-time constant. A per-video
        # geometry has no single target, so that path computes per sample.
        self._context_fit_cap: Optional[int] = _configure_context_fit(
            enabled=self._context_fit,
            resolution=self._resolution,
            geometry_fn=self._geometry_fn,
            configured_cap=self.max_frames_num,
            frame_policy=self._frame_policy,
            budget_tokens=self._context_budget_tokens,
        )

        # Shared dynamic kwargs for model and processor ``from_pretrained``
        # signatures, whose overloads expose different typed keyword sets.
        pretrained_source_kwargs: dict[str, Any] = {}
        if pretrained_revision is not None:
            revision: str = str(pretrained_revision)
            if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
                raise ValueError(
                    "pretrained_revision must be an immutable 40-character "
                    "lowercase hexadecimal commit"
                )
            pretrained_source_kwargs["revision"] = revision

        eval_logger.info(
            f"Loading Qwen3.5 model: {pretrained}"
            + (
                f" (revision {pretrained_source_kwargs['revision']})"
                if pretrained_source_kwargs
                else ""
            )
        )
        t0 = time.time()
        self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
            pretrained,
            torch_dtype=torch.bfloat16,
            device_map=str(self._device),
            # Default is SDPA which falls back to math on Qwen3-VL's
            # custom attention mask at decode time, making per-iter
            # decode ~5x slower than necessary. Force FA2 to keep the
            # flash kernel through both prefill and decode.
            attn_implementation="flash_attention_2",
            **pretrained_source_kwargs,
        )
        self._model.eval()
        eval_logger.info(f"Model loaded in {time.time() - t0:.1f}s")
        from eval.attn_verify import log_attn_impl

        log_attn_impl(self._model, label="Qwen3.5")

        # Fail fast if the fastest execution kernels (cuDNN / FA2 / fla /
        # causal-conv1d) aren't active -- a silent slow fallback (esp. the
        # linear-attn torch path) would degrade the runtime benchmark. Opt out
        # via STOVE_ALLOW_SLOW_IMPL (see eval/perf_preflight.py).
        from eval.perf_preflight import assert_fast_impls

        assert_fast_impls(self._model, label="qwen35_4b")

        self._processor = AutoProcessor.from_pretrained(
            pretrained,
            **pretrained_source_kwargs,
        )

        # Override max_pixels on the processor's image and video
        # processors.  max_pixels is a PER-FRAME pixel-area cap (e.g.
        # 200704 ~= 448x448).
        #
        # NAMING CAVEAT -- Qwen reuses Qwen2-VL's `size` dict keys
        # "shortest_edge" / "longest_edge", but in Qwen3-VL's processor
        # these keys do NOT mean edge lengths.  They are passed as
        # ``min_pixels`` / ``max_pixels`` to ``smart_resize``, i.e.
        # they're pixel-area budgets.  See:
        #   transformers/models/qwen3_vl/video_processing_qwen3_vl.py:201-202
        # The class defaults make this obvious:
        #   shortest_edge = 128 * 32 * 32 = 131072 (min token budget * patch^2)
        #   longest_edge  = 32 * 32 * 768 = 786432 (max token budget * patch^2)
        #
        # Two cases:
        #   - image_processor: longest_edge is per-image (H * W <= longest_edge).
        #   - video_processor: longest_edge is the TOTAL spacetime budget
        #     across all frames (T * H * W <= longest_edge).  Per Qwen3-VL
        #     README -- so we scale it by max_frames_num to honor the
        #     per-frame target uniformly with images.
        if self.max_pixels is not None:
            ip = self._processor.image_processor
            if hasattr(ip, "size"):
                ip.size["longest_edge"] = self.max_pixels
                ip.size["shortest_edge"] = min(
                    ip.size.get("shortest_edge", self.max_pixels),
                    self.max_pixels,
                )
            vp = self._processor.video_processor
            if hasattr(vp, "size"):
                video_total = self.max_pixels * self.max_frames_num
                vp.size["longest_edge"] = video_total
                vp.size["shortest_edge"] = min(
                    vp.size.get("shortest_edge", video_total),
                    video_total,
                )
            eval_logger.info(
                f"Image max_pixels={self.max_pixels}; "
                f"Video total_pixels={self.max_pixels * self.max_frames_num} "
                f"({self.max_pixels}/frame * {self.max_frames_num} frames)"
            )

        # Override max_frames on the video processor (fixed-frames strategy).
        if self.max_frames_num is not None and hasattr(
            self._processor, "video_processor"
        ):
            self._processor.video_processor.max_frames = self.max_frames_num
            self._processor.video_processor.min_frames = min(
                self._processor.video_processor.min_frames, self.max_frames_num
            )

            # NOTE: we always feed pre-decoded PIL frame lists to the
            # processor (via ``_load_video_decord`` or
            # ``_load_frame_directory``) and pass ``do_sample_frames=False``
            # at call time -- the wrapper does its own uniform-linspace
            # sampling and synthesizes a ``VideoMetadata`` carrying the
            # source video's real fps + the sampled indices, which gets
            # the chat-template timestamps right.  Letting the processor
            # decode from a path is unsafe: its ``fetch_videos`` falls
            # back to ``torchvision``, which hits an
            # ``av.error.BlockingIOError: ... [swscaler] Failed
            # initializing scaling graph`` on some VideoMME videos and the
            # outer try/except turns that into an empty response.
            eval_logger.info(
                f"Video processor max_frames overridden to {self.max_frames_num}"
            )

    # The model and tokenizer attributes are on standard slots, so the
    # base properties (config, tokenizer, model, ...) all work
    # unchanged.  Override only ``max_length`` to default to Qwen's
    # 32k context (the base default is 4k).
    @property
    def max_length(self) -> int:
        return int(getattr(self._model.config, "max_position_embeddings", 32768))

    # ------------------------------------------------------------------
    # Context fit (M3.3 v2) -- only reached when ``context_fit=true``
    # ------------------------------------------------------------------

    def _plan_context_fit(self, video_path: str) -> ContextFitPlan:
        """Resolve this video's decode target and its context-safe frame cap.

        Runs before the decode, so the reduction costs one cheap
        :func:`probe_native_hw` (one frame / one image header) rather than a
        full 288-frame decode that then discards most of what it produced.

        Args:
            video_path (str): Video file, or a directory of frame images.

        Returns:
            ContextFitPlan: The target size and the frame cap to decode with.

        Raises:
            RuntimeError: If even the frame floor overflows the window for this
                video -- see :func:`context_fit_frame_cap`.
            ValueError: If neither a fixed resolution nor a geometry function is
                configured. ``_init_model`` rejects that combination up front,
                so reaching it here means the state was mutated after load.
        """
        target_hw: tuple[int, int]
        fit_cap: Optional[int] = self._context_fit_cap
        if self._resolution is not None:
            # Fixed grid: same target for every video, so the cap was already
            # computed (and validated) at load.
            target_hw = self._resolution
        elif self._geometry_fn is not None:
            native_h, native_w = probe_native_hw(video_path)
            target_hw = self._geometry_fn(native_h, native_w)
        else:  # pragma: no cover - _init_model refuses this configuration
            raise ValueError(
                "context_fit is on but no decode target is configured; "
                "_init_model should have rejected this at load"
            )
        if fit_cap is None:
            fit_cap = context_fit_frame_cap(
                target_hw,
                cap=self.max_frames_num,
                floor=self._frame_policy.frame_floor,
                divisor=self._frame_policy.divisor,
                budget_tokens=self._context_budget_tokens,
                where=video_path,
            )
        return ContextFitPlan(
            target_hw=target_hw,
            frame_cap=fit_cap,
            configured_cap=self.max_frames_num,
        )

    def _record_context_fit_metrics(self, plan: ContextFitPlan, n_frames: int) -> None:
        """Record what the fit did to this video, as ``*_count`` timing metrics.

        Emitted ONLY under ``context_fit=true``, so a pre-M3.3-v2 cell's timing
        JSONL keeps exactly the keys it had. ``_log_timing`` renders any
        ``*_count`` key as an integer, so no schema change is needed.

        Keys:
            ``frames_count`` -- frames actually handed to the processor. Same
                name the Vista LLaVA arm uses, so a report can compare arms with
                one column.
            ``context_fit_cap_count`` -- the post-fit cap for this video.
            ``context_fit_tokens_count`` -- the visual-token bill implied by the
                realized frames at the realized geometry. A PREDICTION (dense at
                an uncapped ``max_pixels`` emits exactly this), and the number to
                check against the budget when auditing a run.
            ``context_fit_reduced_count`` -- 1 when the fit is what limited this
                video: the cap was lowered AND the clip's own duration-derived
                count reached it. A long clip whose count was already below the
                fit cap reports 0, because nothing was taken from it.

        Args:
            plan (ContextFitPlan): The plan the decode ran under.
            n_frames (int): Realized frame count (``len(pil_frames)``).

        Returns:
            None.
        """
        target_h, target_w = plan.target_hw
        # The decoder trims to an even count, so ``n_frames // 2`` is exact.
        tokens: int = tokens_per_cube(target_h, target_w) * (n_frames // 2)
        self._current_timing["frames_count"] = float(n_frames)
        self._current_timing["context_fit_cap_count"] = float(plan.frame_cap)
        self._current_timing["context_fit_tokens_count"] = float(tokens)
        self._current_timing["context_fit_reduced_count"] = float(
            plan.reduced_cap and n_frames >= plan.frame_cap
        )

    def _on_timing_recorded(self, doc_id, timing: dict) -> None:
        """Persist per-sample timing JSONL when ``STOVE_TIMINGS_LOG`` is set."""
        if not self.timings_log_path:
            return
        try:
            with open(self.timings_log_path, "a") as f:
                f.write(json.dumps(timing, default=str) + "\n")
        except Exception as e:
            eval_logger.warning(f"Failed to persist timing: {e}")

    @torch.inference_mode()
    def _timed_inference(
        self,
        video_path: str,
        prompt: str,
        gen_kwargs: dict,
    ) -> str:
        """Run one sample through the decomposed Qwen3.5 pipeline with timing.

        Pipeline stages (canonical schema):
          1. ``decode_ms``           -- decord / frame-dir load to PIL frames.
          2. ``preprocess_video_ms`` -- chat msg build + apply_chat_template
                                        (tokenize + vision preprocess, CPU).
          3. ``to_gpu_ms``           -- BatchFeature.to(device) H2D copy.
          4. ``encode_video_ms``     -- visual.forward excluding merger
                                        (patch_embed + ViT blocks + rotary).
                                        Derived: _visual_total_ms - project_ms.
          5. ``project_ms``          -- visual.merger forward (hook).
          6. ``post_project_ms``     -- Qwen3_5Model.forward minus visual &
                                        language_model: embed lookup +
                                        torch.cat + masked_scatter +
                                        compute_3d_position_ids, summed
                                        across all generate iters.  Derived:
                                        _inner_total_ms - _visual_total_ms
                                                        - prefill_ms - answer_ms.
          7. ``prefill_ms``          -- LLM iter-0 forward (the dominant
                                        prompt forward; O(N^2) attention).
          8. ``answer_ms``           -- LLM iter-1..N forwards (per-token
                                        decode); cheap, O(N) against KV cache.

        ``total_ms`` is filled by the base from wall-clock around
        ``_timed_inference``.  Residual (total - sum(buckets)) covers
        the per-step generate() loop overhead + batch_decode; these
        are <1% at max_new_tokens=16 and intentionally not bucketed
        to stay symmetric with the NVILA wrappers.
        """
        # Stage 1 - video decode.
        # Decode frames ourselves with decord (NOT via the processor's
        # path-based decode).  The processor's ``fetch_videos`` picks
        # ``torchcodec`` if installed else falls back to
        # ``torchvision``, which hits a ``swscaler`` BlockingIOError
        # on some VideoMME videos (yuv420p->rgb24 bt709 conversion
        # fails) and the wrapper's outer try/except turns that into
        # an empty response.  Decord avoids the swscale path entirely.
        #
        # We then attach a synthesized ``VideoMetadata`` so the chat
        # template can stamp correct per-frame timestamps -- see
        # ``_load_video_decord`` for the metadata fields used by
        # Qwen3VLProcessor.
        is_frame_dir = os.path.isdir(video_path)
        with self.timer("decode_ms"):
            # Every branch threads the SAME frame policy through, so the four
            # decode paths cannot sample differently from one another.
            target_fps: Optional[float] = self._frame_policy.fps
            frame_floor_n: int = self._frame_policy.frame_floor
            # M3.3 needs a multiple of 16 so NVILA can be handed the SAME
            # frames; 2 (the default) reproduces every earlier run.
            frame_divisor_n: int = self._frame_policy.divisor
            plan: Optional[ContextFitPlan] = None
            if self._context_fit:
                # Context fit owns BOTH sizing paths, because it needs the
                # decode target before the decode: the cap it computes is what
                # gets passed as ``max_frames_num``, so nothing is decoded and
                # then thrown away. For a geometry mode this reproduces
                # ``decode_video_with_geometry`` exactly (probe -> geometry ->
                # decode at that size) with the probe hoisted out so the target
                # is visible here.
                plan = self._plan_context_fit(video_path)
                pil_frames, video_metadata = decode_video_at_resolution(
                    video_path,
                    plan.frame_cap,
                    plan.target_hw,
                    fps=target_fps,
                    frame_floor=frame_floor_n,
                    frame_divisor=frame_divisor_n,
                    decode_resize_mode=self._decode_resize_mode,
                )
            elif self._resolution is not None:
                # Fixed decode resolution set -- shared mechanics with
                # Qwen35MultiRes so both wrappers stretch to the SAME target
                # pixel size (see eval/models/_video_decode.py).
                pil_frames, video_metadata = decode_video_at_resolution(
                    video_path,
                    self.max_frames_num,
                    self._resolution,
                    fps=target_fps,
                    frame_floor=frame_floor_n,
                    frame_divisor=frame_divisor_n,
                    decode_resize_mode=self._decode_resize_mode,
                )
            elif self._geometry_fn is not None:
                pil_frames, video_metadata = decode_video_with_geometry(
                    video_path,
                    self.max_frames_num,
                    self._geometry_fn,
                    fps=target_fps,
                    frame_floor=frame_floor_n,
                    frame_divisor=frame_divisor_n,
                    decode_resize_mode=self._decode_resize_mode,
                )
            elif is_frame_dir:
                pil_frames = _load_frame_directory(
                    video_path,
                    self.max_frames_num,
                    target_fps=target_fps,
                    frame_floor=frame_floor_n,
                    frame_divisor=frame_divisor_n,
                )
                video_metadata = None  # no source video to derive fps from
            else:
                pil_frames, video_metadata = _load_video_decord(
                    video_path,
                    self.max_frames_num,
                    target_fps=target_fps,
                    frame_floor=frame_floor_n,
                    frame_divisor=frame_divisor_n,
                )

        # Outside the decode timer: pure bookkeeping, and folding it into
        # ``decode_ms`` would make the fit look like decode cost.
        if plan is not None:
            self._record_context_fit_metrics(plan, len(pil_frames))

        # Stage 2 - build messages + tokenize + vision preprocess.
        # Does NOT include the GPU transfer -- that's bucketed
        # separately as ``to_gpu_ms`` to match ``nvila_video.py``'s
        # split (otherwise the H2D copy of pixel_values inflates the
        # CPU-side preprocessing number).
        with self.timer("preprocess_video_ms"):
            user_content = [
                {"type": "video", "video": pil_frames},
                {"type": "text", "text": prompt},
            ]
            messages: list[dict[str, Any]] = []
            if self.system_prompt is not None:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": user_content})
            # ``video_metadata`` MUST be passed via ``processor_kwargs``,
            # NOT inside the message content dict.  The chat-template
            # content extractor only pulls ``image/url/path/video/base64``
            # keys out of content blocks -- ``video_metadata`` placed
            # there is rendered into the prompt as JSON garbage and
            # silently ignored by ``replace_video_token``, triggering
            # the fps=24 fallback.  Confirmed empirically against
            # transformers 5.10.1 / Qwen3VLProcessor.
            processor_kwargs: dict[str, Any] = {"do_sample_frames": False}
            if video_metadata is not None:
                processor_kwargs["video_metadata"] = video_metadata
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=self.enable_thinking,
                processor_kwargs=processor_kwargs,
            )

        with self.timer("to_gpu_ms"):
            inputs = inputs.to(self._device)

        # Per-stage hooks installed in ``_setup_timing_hooks``.

        # Stage 3+4 - generate (vision encoder + LLM).
        # When thinking is enabled, override the per-task
        # ``max_new_tokens`` to 1024 -- the experiment's default
        # (typically 16 from the videomme yaml) doesn't leave room for
        # a thinking trace.  When thinking is off, respect the value
        # the experiment asked for.
        if self.enable_thinking:
            max_new_tokens = 1024
        else:
            max_new_tokens = gen_kwargs.get(
                "max_new_tokens", self.max_new_tokens_default
            )
        do_sample = gen_kwargs.get("do_sample", False)
        temperature = gen_kwargs.get("temperature", 0)
        if temperature == 0:
            do_sample = False
        num_beams = gen_kwargs.get("num_beams", 1)

        # _setup_timing_hooks installs the canonical 5-hook bundle:
        #   - hook on inner.visual.patch_embed -> vit_preprocess_ms
        #   - hook on each inner.visual.blocks[i] -> vit_ms (summed)
        #   - hook on inner.visual.merger -> project_ms
        #   - split hooks on inner.language_model -> prefill_ms / answer_ms
        # ``generate_total_ms`` is the wall-clock around generate();
        # ``generate_residual_ms`` captures masked_scatter, position-id
        # computation, sampling loop, and KV-cache append.
        with self.timer("generate_total_ms"):
            generated_ids = (
                self._model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    num_beams=num_beams,
                    **({"temperature": temperature} if do_sample else {}),
                )
            )

        # Stage 5 - strip prompt tokens, decode to text.
        input_len = inputs["input_ids"].shape[1]
        text_output = self._processor.batch_decode(
            generated_ids[:, input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        # Strip the thinking trace if it's present.  Upstream
        # ``Qwen3_VL._strip_thinking`` partitions on ``</think>`` and
        # takes the remainder; we do the same.  If ``</think>`` is
        # absent (model didn't emit thinking), the partition leaves
        # the output unchanged.
        if self.enable_thinking:
            _, sep, remainder = text_output.partition("</think>")
            if sep:
                text_output = remainder.strip()

        return text_output

    def _setup_timing_hooks(self) -> None:
        # Canonical 5-bucket scheme (vit_preprocess / vit / project /
        # prefill / answer) consumed by REPORT + AUTOGAZE_RUNTIME_ANALYZE.
        # Sub-residual decomposition (video_features / outer_forward /
        # inner_forward residuals + position_id / MRoPE) is opt-in
        # via STOVE_QWEN_LEGACY_HOOKS=1 -- no current consumer reads
        # those buckets, and they cost two forward-hooks per generate
        # iter on the inner + outer Qwen3_5 models.
        install_qwen35_canonical_hooks(self, self._model)
        if _qwen_legacy_enabled():
            install_qwen35_residual_hooks_legacy(self, self._model)

    def _finalize_timing(self) -> None:
        derive_qwen35_canonical_residuals(self)
        if _qwen_legacy_enabled():
            derive_qwen35_residual_residuals_legacy(self)
