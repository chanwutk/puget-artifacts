# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared fixed-resolution video decode helper (vanilla + multi-res Qwen3.5).

Both ``qwen35_4b.py`` (``Qwen35_4B``) and ``qwen35_multires.py``
(``Qwen35MultiRes``) support a ``resolution=`` model arg that decodes every
video to an EXPLICIT ``(H, W)`` pixel size at decode time, instead of decoding
at source resolution and letting the Qwen video processor's own
``smart_resize`` handle it (which preserves the source aspect ratio). This is
a controlled experimental variable across the M1.4.0 sweep (see
``exprs/M1.4.0_input_adapt/gen_slurm_bench.py``) -- comparing methods only
makes sense if they all decode to the SAME target pixel size.

Decode-time resize matters here for a subtle reason: decord's
``width=``/``height=`` resize (used below) is a plain **anisotropic stretch**,
NOT an aspect-preserving letterbox -- verified empirically (MSE against a
plain PIL stretch ~4, against a letterboxed/padded version ~1500, on a 16:9
source forced to a 5:3 target). Every clip in the M1.4.0 VideoMME/HLVid
allowlists is 16:9, so this induces a small (~6.7%) but CONSTANT vertical
stretch whenever ``resolution`` targets a 5:3 box -- a real, systematic
decode-path effect, not per-video noise. Both wrappers must call
:func:`decode_video_at_resolution` with the SAME ``target_hw`` to actually be
comparable; passing different resolutions (or letting one wrapper fall back to
its own smart_resize) defeats the controlled-variable point.

This module owns the mechanics of "decode N frames at this exact pixel size"
AND the decision of what that size should be -- see
:func:`resolve_decode_geometry`. It used to own only the mechanics, on the
reasoning that "only the wrapper knows its max_pixels policy"; in practice that
produced the same ~30-line block copy-pasted into three wrappers, one of which
(``qwen35_multires``) was missing it entirely until 2026-08-08 and silently
ignored ``geometry_mode`` as a result. The policy is identical in all three, so
it lives here once.

It also owns WHICH frames to decode -- see :func:`frame_indices`. Until M2.4 v6
every eval decode path independently ran ``n = min(len(vr), max_frames_num)``
with a uniform ``linspace`` and read ``get_avg_fps()`` only to fill
``VideoMetadata``, so the benchmark never implemented the 1-fps policy its docs
(and the training loop) assumed. Measured over 60 clips per corpus, the
EFFECTIVE decode rate was VideoMME 1.14 fps, HLVid 0.85, LongVideoBench 8.68 and
MVBench 23.98 -- the last wrong on 60/60 clips. ``frame_indices`` is the one
selector all of those paths now call; see PLAN_v6 3.3.
"""

from __future__ import annotations

import inspect
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
from loguru import logger as eval_logger
from PIL import Image as _PILImage
from stove.video_geometry import (
    cap_source_hw,
    resolve as geometry_resolve,
    UNCAPPED_PIXELS,
)

# ---------------------------------------------------------------------------
# v6 frame policy: ONE implementation shared with training
# ---------------------------------------------------------------------------

# ``frames_at_fps`` lives in the M2.4 experiment package because that is where
# the RL training loop which defined the policy lives. v6's premise is that
# training, validation and the benchmark decode the SAME frames, so eval
# IMPORTS the formula instead of re-deriving it (PLAN_v6 3.3, and the same
# reasoning as the single ``resolve_decode_geometry``). The module is torch-free
# and login-node importable; reaching into an ``exprs/`` dir for a sidecar
# mirrors ``eval/models/qwen35_prune/methods/qformer.py``, which bootstraps
# ``exprs/M1.5_pruner_perf`` the same way.
_M242_DIR: Path = (
    Path(__file__).resolve().parents[2] / "exprs" / "M2.4_rl_budget_accuracy"
)

# Cache for the imported callable. The import is LAZY and happens only on the
# opt-in ``fps`` path, deliberately: importing ``m242.config`` executes
# ``m242/__init__.py``, which pulls torch and (via ``m242.reward``) imports back
# into ``eval.models.multires`` -- a cycle that is fine at call time and a
# liability at module-import time. Keeping it lazy also means a missing /
# renamed experiment directory cannot break the ``fps=None`` default path that
# every in-flight v5 benchmark job runs.
_FRAMES_AT_FPS: Optional[Callable[..., int]] = None

# Mirror of ``m242.config.DEFAULT_FRAME_FLOOR``. Duplicated as a literal (rather
# than imported) so this module's signatures do not force the m242 import onto
# the default path; ``tests/eval/models/test_frame_indices.py`` asserts the two
# stay equal.
DEFAULT_FRAME_FLOOR: int = 2

# Frame counts must be a multiple of this. 2 is Qwen's temporal-cube pairing and
# is the historical (pre-M3.3) behaviour, so it stays the default.
#
# M3.3 passes 16. NVILA-HD chunks time into AutoGaze's ``max_num_frames=16``
# blocks and *asserts* ``num_frames % 16 == 0``
# (``third_party/nvila_8b_hd_video/processing_nvila.py``), so a count that is
# legal for Qwen alone would crash it. 16 is the LCM of the two constraints,
# which is what lets the cross-system benchmark hand every stack the SAME frames
# -- the property the whole comparison rests on.
DEFAULT_FRAME_DIVISOR: int = 2

# Frame DIRECTORIES (MVBench's tvqa source) carry no frame rate -- they are a
# folder of JPEGs. The rest of this pipeline already falls back to 24 fps for
# them (``VideoMetadata`` is returned as ``None``, and the Qwen chat template
# then stamps timestamps against its own fps=24 default), so an fps policy uses
# the same number rather than inventing a second one. It is a GUESS: if the
# frames were extracted at 3 fps, a 60 s clip looks like 7.5 s and the duration
# term collapses -- which is exactly the case the frame FLOOR rescues, since the
# floor then binds and the clip is sampled at the floor instead.
FRAME_DIR_ASSUMED_FPS: float = 24.0

# Opt-in decode-resize identity used by the M2.4/M4.1 benchmark.  The value is
# intentionally descriptive enough to stand on its own in ``model_args``: the
# decoder reads native RGB pixels first, then Pillow performs the one canonical
# resize with its BICUBIC kernel.  ``None`` remains the historical decord
# decode-time resize (plus a BILINEAR fallback), so existing M18 and other
# benchmark cells do not change.
NATIVE_PIL_BICUBIC_RESIZE: str = "native_pil_bicubic"


def resolve_decode_resize_mode(
    decode_resize_mode: Optional[str], *, where: str
) -> Optional[str]:
    """Validate one wrapper's opt-in decode-resize implementation.

    This is a named policy rather than a boolean because interpolation is part
    of the experiment's pixel identity.  A result path containing
    ``decode_resize_mode=native_pil_bicubic`` therefore says both where the
    resize occurs and which kernel produced the canonical pixels.

    Args:
        decode_resize_mode (str | None): Explicit mode name, or ``None`` for
            the historical decord/BILINEAR path.
        where (str): Wrapper label included in diagnostics.

    Returns:
        str | None: The validated mode.

    Raises:
        ValueError: If a nonempty unsupported mode is requested.
    """
    if decode_resize_mode is None:
        return None
    mode: str = str(decode_resize_mode)
    if mode != NATIVE_PIL_BICUBIC_RESIZE:
        raise ValueError(
            f"unsupported decode_resize_mode for {where}: {mode!r}; expected "
            f"{NATIVE_PIL_BICUBIC_RESIZE!r} or omission for the historical path"
        )
    eval_logger.info(
        f"[decode] ({where}) resize mode={mode}: decode native RGB, then "
        "Pillow BICUBIC to the resolved target"
    )
    return mode


def _resize_decoded_frames(
    frames: list[_PILImage.Image],
    target_hw: tuple[int, int],
    *,
    decode_resize_mode: Optional[str],
) -> list[_PILImage.Image]:
    """Resize decoded RGB frames under the selected pixel contract.

    The canonical mode resizes unconditionally, even when native and target
    dimensions happen to match, mirroring ``m242.data.resize_frames`` exactly.
    The default retains the old behavior: only repair a size mismatch, using
    BILINEAR.

    Args:
        frames (list[PIL.Image.Image]): Decoded native or decoder-resized RGB
            frames.
        target_hw (tuple[int, int]): Required output ``(height, width)``.
        decode_resize_mode (str | None): Validated resize policy.

    Returns:
        list[PIL.Image.Image]: Frames at the requested target dimensions.

    Raises:
        ValueError: If ``decode_resize_mode`` is unsupported.
    """
    target_h, target_w = target_hw
    if decode_resize_mode == NATIVE_PIL_BICUBIC_RESIZE:
        return [
            frame.resize(
                (target_w, target_h),
                _PILImage.Resampling.BICUBIC,
            )
            for frame in frames
        ]
    if decode_resize_mode is not None:
        raise ValueError(
            f"unsupported decode_resize_mode: {decode_resize_mode!r}; expected "
            f"{NATIVE_PIL_BICUBIC_RESIZE!r} or None"
        )
    if frames and (frames[0].height, frames[0].width) != (target_h, target_w):
        return [
            frame.resize(
                (target_w, target_h),
                _PILImage.Resampling.BILINEAR,
            )
            for frame in frames
        ]
    return frames


def _frames_at_fps() -> Callable[..., int]:
    """Import (once) and return ``m242.config.frames_at_fps``.

    Bootstraps the M2.4 experiment directory onto ``sys.path`` the first time an
    fps policy is actually used, then caches the callable.

    Returns:
        Callable[..., int]: ``frames_at_fps(duration_s, fps, cap, floor) -> int``.

    Raises:
        ImportError: If the M2.4 experiment package cannot be imported, with a
            pointer to where the shared implementation lives.
    """
    global _FRAMES_AT_FPS
    cached: Optional[Callable[..., int]] = _FRAMES_AT_FPS
    if cached is not None:
        return cached
    if _M242_DIR.is_dir() and str(_M242_DIR) not in sys.path:
        sys.path.insert(0, str(_M242_DIR))
    try:
        from m242.config import frames_at_fps
    except ImportError as exc:  # pragma: no cover - environment breakage
        raise ImportError(
            "an fps frame policy needs m242.config.frames_at_fps (the ONE "
            f"implementation shared with training); expected it under {_M242_DIR}"
        ) from exc
    resolved: Callable[..., int] = frames_at_fps
    _FRAMES_AT_FPS = resolved
    return resolved


# Containers whose decode is broken under decord's auto-threading. MVBench's
# ssv2 subset (action_antonym, fine_grained_action, ...) ships .webm, and
# decoding one with decord's default ``num_threads=0`` (auto) fails with
# ``avcodec_send_packet(...) >= 0 (-11 vs. 0)``. Measured on the cluster: 5/5
# ssv2 .webm files fail at num_threads 0 / 8 / 16 and 0/5 fail at 1, while every
# mp4-backed source decodes fine either way.
#
# Scoped to the affected container rather than forced everywhere on purpose:
# this module is shared with the in-flight M2.4 sweep, whose corpora are mp4, and
# pinning them to a single decode thread would slow every decode for no reason.
_SINGLE_THREAD_SUFFIXES: frozenset[str] = frozenset({".webm"})

# Decord 0.6.0 reads this variable once, when ``libdecord`` is loaded, and its
# own diagnostic recommends 20480 when a damaged trailer exhausts the default
# 10240 attempts.  Keep the workaround finite: an unbounded retry would hang a
# benchmark worker forever on a genuinely truncated source.
_DECORD_EOF_RETRY_ENV: str = "DECORD_EOF_RETRY_MAX"
_DECORD_EOF_RETRY_MAX: int = 20_480

# Only these two corpora have exhibited the damaged-tail failure.  Match path
# components rather than substrings so an unrelated filename cannot silently
# opt its whole process into the larger retry budget.
_DECORD_EOF_RETRY_CORPORA: frozenset[str] = frozenset({"videomme", "longvideobench"})


def _configure_decord_eof_retry(video_path: str) -> None:
    """Set Decord's finite damaged-EOF budget for affected benchmark corpora.

    Decord 0.6.0 stores ``DECORD_EOF_RETRY_MAX`` in a C++ static at library
    load, so this must run before the local ``import decord`` in
    :func:`open_video_reader`.  Raising the budget preserves benchmark
    semantics: Decord still returns the exact requested source indices through
    the same decoder, whereas a PyAV fallback would change decoded pixels and
    can observe a different source-frame population.

    The environment update is necessarily process-wide after Decord loads.
    Benchmark workers are task-isolated processes, and the guard below only
    activates for VideoMME and LongVideoBench paths.  An explicit caller value
    is retained so operators can reproduce or diagnose a different bounded
    budget deliberately.

    Args:
        video_path (str): Candidate source-video path.

    Returns:
        None.
    """
    path_components: frozenset[str] = frozenset(
        component.casefold() for component in Path(video_path).parts
    )
    if path_components.isdisjoint(_DECORD_EOF_RETRY_CORPORA):
        return
    if _DECORD_EOF_RETRY_ENV in os.environ:
        return
    os.environ[_DECORD_EOF_RETRY_ENV] = str(_DECORD_EOF_RETRY_MAX)
    eval_logger.info(
        f"[decode] {video_path}: {_DECORD_EOF_RETRY_ENV}="
        f"{_DECORD_EOF_RETRY_MAX} (finite damaged-tail retry budget)"
    )


def open_video_reader(video_path: str, **kwargs: Any) -> Any:
    """Open a decord ``VideoReader``, working around the webm threading bug.

    One constructor for every decode site in this module, so the workaround
    cannot be applied to two of three call sites and missed on the third --
    which is exactly what happened when this was first diagnosed
    (``probe_native_hw`` was overlooked, and it runs on the per-video geometry
    path that M3.3 depends on).

    Why it matters that this failure is quiet: lmms-eval catches per-sample
    exceptions and writes an EMPTY response, so a decode that dies on 2 of
    MVBench's 20 subsets still exits ``0:0`` and reports a plausible-looking
    accuracy roughly 8-10 points below the truth.

    Args:
        video_path (str): Path to the video file.
        **kwargs (Any): Passed through to ``VideoReader`` (e.g. ``width`` /
            ``height`` for decode-time resize).

    Returns:
        Any: The opened ``decord.VideoReader``.
    """
    # Must precede the import: Decord snapshots this environment variable into
    # a C++ static while loading ``libdecord``.
    _configure_decord_eof_retry(video_path)
    from decord import cpu, VideoReader

    if Path(video_path).suffix.lower() in _SINGLE_THREAD_SUFFIXES:
        return VideoReader(video_path, ctx=cpu(0), num_threads=1, **kwargs)
    return VideoReader(video_path, ctx=cpu(0), **kwargs)


def _build_video_metadata(cls: Any, **fields: Any) -> Any:
    """Construct a ``VideoMetadata`` with only the fields this version accepts.

    ``transformers.video_utils.VideoMetadata`` has gained fields over time:
    ``width`` / ``height`` exist on the 5.10.x our main stack runs, but NOT on
    the 4.52.4 that M3.3.1 pins for Vista-LLM (whose code was written against
    it). Passing them unconditionally raises ``TypeError: got an unexpected
    keyword argument 'width'`` and takes down every decode in that env.

    Filtering to the declared fields keeps one decode path across both versions
    instead of forking it. On 5.10 every field survives, so the construction is
    unchanged; on 4.52.4 the extras are dropped, which is correct -- a field the
    class does not have cannot be read by anything downstream either.

    Args:
        cls (Any): The ``VideoMetadata`` class from the installed transformers.
        **fields (Any): Candidate fields; unsupported ones are dropped.

    Returns:
        Any: The constructed metadata object.
    """
    # Read ``__dataclass_fields__`` rather than calling ``dataclasses.fields``:
    # ``is_dataclass()`` narrows ``cls`` to a DataclassInstance for the type
    # checker, which then rejects the ``cls(**kwargs)`` construction below.
    declared: Any = getattr(cls, "__dataclass_fields__", None)
    accepted: set[str] = (
        set(declared)
        if declared is not None
        # pragma: no cover - VideoMetadata has been a dataclass throughout
        else set(inspect.signature(cls).parameters)
    )
    dropped: list[str] = sorted(k for k in fields if k not in accepted)
    if dropped:
        eval_logger.debug(
            f"[decode] VideoMetadata on this transformers build has no "
            f"{dropped}; dropping (expected on the 4.52.4 Vista env)"
        )
    return cls(**{k: v for k, v in fields.items() if k in accepted})


def frame_indices(
    total_frames: int,
    source_fps: float,
    *,
    fps: Optional[float] = None,
    cap: int,
    floor: int = DEFAULT_FRAME_FLOOR,
    divisor: int = DEFAULT_FRAME_DIVISOR,
    where: str = "",
) -> np.ndarray:
    """Choose which source frame indices to decode -- the ONE eval selector.

    Two policies, and ``fps=None`` is the default because it must reproduce
    every pre-v6 benchmark run EXACTLY:

    * ``fps is None`` -- historical behaviour: ``n = min(total_frames, cap)``
      frames, uniformly spaced. The frame rate is ignored entirely, so a 25 s
      30 fps clip against a 512 cap decodes all 512 of its frames (~20 fps), not
      25. Reproducing this bit-for-bit is load-bearing: half of a multi-day
      benchmark sweep is already running under it, and a one-index change would
      silently break comparability against the other half.
    * ``fps`` set -- the v6 duration-derived policy shared with training:
      ``n = clamp(floor, cap, even(floor(duration * fps)))`` where
      ``duration = total_frames / source_fps``, computed by
      :func:`m242.config.frames_at_fps` (imported, never re-derived).

    Either way the chosen frames are uniformly spaced across the WHOLE clip, so
    a capped long video loses temporal density rather than its tail.

    Duplicate-frame guard: a floor above the clip's own frame count would make
    ``linspace`` emit repeated indices -- MVBench's ssv2 clips are 38-47 frames,
    so a 64-frame floor would ask for 64 samples out of 40 real ones. The rule is
    that extra frames must be real pixels, never duplicates, so the effective
    floor (and the final count) are capped at the frames the clip actually has.

    Args:
        total_frames (int): Frames present in the source (``len(VideoReader)``,
            or the image count of a frame directory).
        source_fps (float): The source's frame rate, used only to derive the
            duration under an fps policy. Ignored when ``fps`` is None.
        fps (float | None): Target sampling rate, or None for the historical
            cap-only policy. Keyword-only.
        cap (int): Maximum frames to decode. Keyword-only, required.
        floor (int): Minimum frames under an fps policy; even and >= 2. Defaults
            to :data:`DEFAULT_FRAME_FLOOR` (2), which is the v5 behaviour.
        divisor (int): The returned count is snapped DOWN to a multiple of this.
            Defaults to :data:`DEFAULT_FRAME_DIVISOR` (2), at which the snap is
            the identity and every pre-M3.3 run reproduces exactly. Applies only
            to the fps path; the historical ``fps=None`` path ignores it (and
            :func:`resolve_frame_policy` rejects the combination rather than
            letting an inert knob read as configured). Keyword-only.
        where (str): Caller label used in the debug log line, so a clipped floor
            can be attributed to the wrapper that hit it.

    Returns:
        np.ndarray: ``(n,)`` int array of strictly increasing source frame
        indices in ``[0, total_frames - 1]``.

    Raises:
        ValueError: If ``total_frames`` or ``cap`` is not positive, or if
            ``floor`` exceeds ``cap`` (an unsatisfiable configuration).
    """
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive; got {total_frames}")
    if cap <= 0:
        raise ValueError(f"cap must be positive; got {cap}")

    n: int
    if fps is None:
        # The historical path. Deliberately untouched by floor / source_fps.
        n = min(total_frames, cap)
    else:
        # Validate the CONFIGURED floor against the cap here rather than letting
        # the per-clip clip below hide it: on a short video the clipped floor
        # can fall under the cap, so an unsatisfiable config would raise for
        # some clips and pass for others.
        if floor > cap:
            raise ValueError(
                f"frame floor {floor} must not exceed the cap {cap}; there is "
                "no frame count satisfying both"
            )
        # Real, distinct frames available -- even, because Qwen pairs frames
        # into (f0, f1) temporal cubes and a half cube is unusable.
        distinct: int = total_frames - (total_frames % 2)
        effective_floor: int = floor
        if distinct < floor:
            effective_floor = max(2, distinct)
            eval_logger.debug(
                f"[frames]{f' ({where})' if where else ''} clip has only "
                f"{total_frames} frames; frame floor {floor} -> {effective_floor} "
                "(a higher floor would repeat frames, and extra frames must be "
                "real pixels)"
            )
        duration_s: float = float(total_frames) / float(source_fps)
        n = int(_frames_at_fps()(duration_s, float(fps), int(cap), effective_floor))
        # Second half of the duplicate guard: an fps ABOVE the source rate (or a
        # single-frame clip, where ``distinct`` is 0) would still over-request.
        n = min(n, max(1, distinct))
        # Snap DOWN to a whole number of divisor-blocks. Down, not up, because
        # the no-duplicates rule above outranks the divisor: a 38-frame ssv2 clip
        # at divisor=16 becomes 32 real frames, never 48 with 10 repeats.
        #
        # Bit-identical at divisor=2, which is why existing runs are unaffected:
        # ``frames_at_fps`` already returns an even n and ``distinct`` is even,
        # so ``n % 2 == 0`` and the snap is the identity -- except for the
        # single-frame clip where n == 1, which the ``>= divisor`` guard leaves
        # alone rather than collapsing to 0.
        if divisor > 1:
            snapped: int = n - (n % divisor)
            if snapped >= divisor:
                n = snapped
            elif divisor > 2:
                # Fewer real frames than one block. Nothing legal exists, and
                # silently returning an illegal count would trip NVILA's assert
                # thousands of samples later, inside a per-sample try/except that
                # turns it into a blank answer.
                raise ValueError(
                    f"clip has only {total_frames} frames ({distinct} usable), "
                    f"which cannot fill one {divisor}-frame block"
                    f"{f' ({where})' if where else ''}; a legal frame count does "
                    "not exist for this clip under this policy"
                )
            # else: divisor == 2 and n == 1 -- the historical single-frame clip.
            # Left exactly as it was rather than raising, because that behaviour
            # predates M3.3 and is asserted by
            # tests/eval/models/test_frame_indices.py.

    return np.linspace(0, total_frames - 1, n, dtype=int)  # (n,)


def planned_frame_count(
    total_frames: int,
    source_fps: float,
    *,
    fps: float,
    cap: int,
    floor: int,
    divisor: int = DEFAULT_FRAME_DIVISOR,
) -> int:
    """Return the duration-planned count before distinct-frame clipping.

    This is the spatial-sizing companion to :func:`frame_indices`. Training
    first sizes resolution from the configured duration count, then clips the
    actual decoded indices to real source frames. Keeping those operations in
    that order prevents a short clip from receiving a larger spatial grid than
    the one used to produce its offline masks.

    Args:
        total_frames (int): Positive source frame count.
        source_fps (float): Positive source frame rate.
        fps (float): Positive target sampling rate.
        cap (int): Maximum planned frames.
        floor (int): Minimum planned frames.
        divisor (int): Positive divisor applied by flooring the planned count.

    Returns:
        int: Planned count before clipping to distinct source frames.

    Raises:
        ValueError: If inputs or the snapped count are invalid.
    """
    if total_frames <= 0 or not math.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError("source frame count and fps must be positive")
    if divisor <= 0:
        raise ValueError("frame divisor must be positive")
    duration_seconds: float = float(total_frames) / float(source_fps)
    count: int = int(_frames_at_fps()(duration_seconds, fps, cap, floor))
    count -= count % divisor
    if count <= 0:
        raise ValueError("planned frame count is empty after divisor snapping")
    return count


def _load_frame_directory_at(
    dir_path: str,
    max_frames: int,
    target_hw: tuple[int, int],
    *,
    fps: Optional[float] = None,
    frame_floor: int = DEFAULT_FRAME_FLOOR,
    frame_divisor: int = DEFAULT_FRAME_DIVISOR,
    decode_resize_mode: Optional[str] = None,
) -> list[_PILImage.Image]:
    """Load a directory of frame images, PIL-resized to ``target_hw`` (H, W).

    Frame directories (e.g. MVBench's TVQA) have no decode-time resize knob,
    so this resizes each frame after loading -- a plain stretch, matching
    decord's ``width=``/``height=`` behavior for the video-file path below.

    Args:
        dir_path (str): Directory of ``.jpg`` / ``.jpeg`` / ``.png`` frames.
        max_frames (int): Frame cap.
        target_hw (tuple[int, int]): Target ``(H, W)`` for every frame.
        fps (float | None): Target sampling rate, or None for the historical
            cap-only policy. A frame directory carries no frame rate, so
            :data:`FRAME_DIR_ASSUMED_FPS` stands in for the source rate.
        frame_floor (int): Minimum frames under an fps policy.
        frame_divisor (int): Frame count is snapped down to a multiple of
            this under an fps policy. Defaults to
            :data:`DEFAULT_FRAME_DIVISOR` (2), the historical behaviour.
        decode_resize_mode (str | None): Optional post-decode resize identity.
            ``native_pil_bicubic`` matches M2.4 training; omission preserves
            the historical BILINEAR repair path.

    Returns:
        list[PIL.Image.Image]: The selected frames at ``target_hw``.
    """
    frame_files: list[str] = sorted(
        f for f in os.listdir(dir_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    total: int = len(frame_files)
    if total:
        # Note the historical shape this reproduces: the old code selected only
        # when ``total > max_frames`` and otherwise kept every file. Selecting
        # unconditionally is identical, because at ``n == total`` the linspace is
        # exactly ``arange(total)``.
        indices: np.ndarray = frame_indices(  # (n,)
            total,
            FRAME_DIR_ASSUMED_FPS,
            fps=fps,
            cap=max_frames,
            floor=frame_floor,
            divisor=frame_divisor,
            where="frame_dir",
        )
        frame_files = [frame_files[i] for i in indices]
    frames: list[_PILImage.Image] = [
        _PILImage.open(os.path.join(dir_path, f)).convert("RGB") for f in frame_files
    ]
    return _resize_decoded_frames(
        frames,
        target_hw,
        decode_resize_mode=decode_resize_mode,
    )


def decode_video_at_resolution(
    video_path: str,
    max_frames_num: int,
    target_hw: tuple[int, int],
    *,
    fps: Optional[float] = None,
    frame_floor: int = DEFAULT_FRAME_FLOOR,
    frame_divisor: int = DEFAULT_FRAME_DIVISOR,
    decode_resize_mode: Optional[str] = None,
) -> tuple[list[_PILImage.Image], Any]:
    """Decode ``video_path`` to at most ``max_frames_num`` frames at
    ``target_hw`` (H, W), even-count trimmed for Qwen's (f0, f1) cube pairing.

    By default, uses decord's decode-time resize (FFmpeg swscale via ``width=``/
    ``height=``), a plain anisotropic stretch to ``target_hw``, and falls back
    to Pillow BILINEAR if that build ignores the dimensions. The explicit
    ``native_pil_bicubic`` mode instead marshals native source pixels and then
    performs one Pillow BICUBIC stretch, exactly matching M2.4 training.

    Args:
        video_path (str): Video file, or a directory of frame images.
        max_frames_num (int): Frame cap.
        target_hw (tuple[int, int]): Target ``(H, W)``.
        fps (float | None): Target sampling rate. ``None`` (the default) keeps
            the historical cap-only policy bit-for-bit; see
            :func:`frame_indices`. Keyword-only so it can never be positionally
            confused with ``target_hw``.
        frame_floor (int): Minimum frames under an fps policy.
        frame_divisor (int): Frame count is snapped down to a multiple of
            this under an fps policy. Defaults to
            :data:`DEFAULT_FRAME_DIVISOR` (2), the historical behaviour.
        decode_resize_mode (str | None): Optional post-decode resize identity.
            ``native_pil_bicubic`` decodes at native resolution and applies
            Pillow BICUBIC afterward, matching M2.4 training. ``None`` retains
            decord's historical decode-time resize and BILINEAR fallback.

    Returns:
        tuple[list[PIL.Image.Image], Any]: ``(frames, metadata)``. ``metadata``
        is a ``VideoMetadata`` for file input (so the chat template stamps
        correct per-frame timestamps) or ``None`` for a frame-directory input
        (no source video to derive fps from).
    """
    th, tw = target_hw
    if os.path.isdir(video_path):
        frames: list[_PILImage.Image] = _load_frame_directory_at(
            video_path,
            max_frames_num,
            target_hw,
            fps=fps,
            frame_floor=frame_floor,
            frame_divisor=frame_divisor,
            decode_resize_mode=decode_resize_mode,
        )
        return frames, None

    from transformers.video_utils import VideoMetadata

    if decode_resize_mode == NATIVE_PIL_BICUBIC_RESIZE:
        # Load-bearing for M4.1 parity: passing width/height here lets decord /
        # FFmpeg interpolate before Pillow ever sees the source pixels. Training
        # instead decodes native RGB and performs exactly one BICUBIC resize.
        vr = open_video_reader(video_path)
    else:
        if decode_resize_mode is not None:
            raise ValueError(
                f"unsupported decode_resize_mode: {decode_resize_mode!r}; expected "
                f"{NATIVE_PIL_BICUBIC_RESIZE!r} or None"
            )
        try:
            vr = open_video_reader(video_path, width=int(tw), height=int(th))
        except (TypeError, RuntimeError):
            vr = open_video_reader(video_path)
    total: int = len(vr)
    # The source rate is read BEFORE selection now: under an fps policy it is
    # what turns a frame count into a duration. Pre-v6 it was read only to fill
    # VideoMetadata below, which is precisely why no eval path sampled by fps.
    fps_src: float = float(vr.get_avg_fps()) or 24.0
    indices: np.ndarray = frame_indices(  # (n,)
        total,
        fps_src,
        fps=fps,
        cap=max_frames_num,
        floor=frame_floor,
        divisor=frame_divisor,
        where="decode_at_resolution",
    )
    # ``decoded_h/w`` are native in canonical mode and usually target-sized on
    # the historical decord-resize path.
    arr: np.ndarray = vr.get_batch(
        indices.tolist()
    ).asnumpy()  # (n, decoded_h, decoded_w, 3) uint8
    frames = [_PILImage.fromarray(f) for f in arr]
    # In canonical mode this is the one and only resize. On the historical path
    # it remains merely a BILINEAR guard for decord builds that ignored H/W.
    frames = _resize_decoded_frames(
        frames,
        target_hw,
        decode_resize_mode=decode_resize_mode,
    )
    fps_src: float = float(vr.get_avg_fps()) or 24.0
    metadata: Any = _build_video_metadata(
        VideoMetadata,
        total_num_frames=int(total),
        fps=fps_src,
        width=int(frames[0].width) if frames else int(tw),
        height=int(frames[0].height) if frames else int(th),
        duration=float(total) / fps_src,
        video_backend="decord",
        frames_indices=indices.tolist(),
    )
    # Even-count so (f0, f1) cube pairing has no orphan.
    if len(frames) % 2 == 1:
        frames = frames[:-1]
        if getattr(metadata, "frames_indices", None) is not None:
            metadata.frames_indices = metadata.frames_indices[:-1]
    return frames, metadata


def parse_resolution_arg(resolution: str) -> tuple[int, int]:
    """Parse a ``"WxH"`` model-arg string into ``(H, W)``, asserting both
    dims are multiples of 32 (the Qwen patch(16) * merge(2) grid)."""
    wh: list[str] = str(resolution).lower().split("x")
    rw, rh = int(wh[0]), int(wh[1])  # "WxH"
    assert (
        rw % 32 == 0 and rh % 32 == 0
    ), f"resolution {rw}x{rh} must have both dims multiples of 32"
    return rh, rw  # (H, W)


class FramePolicy(NamedTuple):
    """How one wrapper should choose frames, resolved from its model args.

    Attributes:
        fps (float | None): Target sampling rate, or None for the historical
            cap-only policy (``n = min(total, max_frames_num)``).
        frame_floor (int): Minimum frames per clip under an fps policy; inert
            when ``fps`` is None.
        divisor (int): The frame count must be a multiple of this. 2 (the
            default) is Qwen's temporal-cube pairing and reproduces every
            pre-M3.3 run. M3.3 raises it to 16 so one frame set is legal for
            NVILA-HD too -- see :data:`DEFAULT_FRAME_DIVISOR`.
    """

    fps: Optional[float]
    frame_floor: int
    divisor: int = DEFAULT_FRAME_DIVISOR


def resolve_frame_policy(
    fps: Optional[float],
    frame_floor: Optional[int],
    *,
    cap: int,
    where: str,
    frame_divisor: Optional[int] = None,
) -> FramePolicy:
    """Resolve + validate a wrapper's frame policy from its two model args.

    Called once from ``_init_model`` rather than per sample, for two reasons.
    First, fail-fast: an unsatisfiable floor/cap pair must surface at model load
    instead of on the first decode, because ``eval/models/_base.py`` catches
    per-sample exceptions and writes ``response = ""`` -- a bad policy would
    otherwise blank thousands of questions and still exit ``0:0``. Second, it
    forces the ``m242.config`` import up front, so a broken sidecar path is a
    startup error, not a silent per-sample one.

    ``fps`` unset is the DEFAULT and must stay so: it reproduces every pre-v6
    run's frame selection exactly (see :func:`frame_indices`).

    Args:
        fps (float | None): ``fps=`` model arg. lmms-eval already coerces a
            numeric literal, but it is re-coerced here so a string cannot slip
            through.
        frame_floor (int | None): ``frame_floor=`` model arg; None means the
            default :data:`DEFAULT_FRAME_FLOOR`.
        cap (int): ``max_frames_num`` -- the ceiling the floor must fit under.
        where (str): Wrapper label for the log line.
        frame_divisor (int | None): ``frame_divisor=`` model arg; None keeps the
            historical implicit divisor of 2 without imposing new divisibility
            requirements on ``cap``. An explicit value must divide both bounds;
            M3.3 passes 16. Keyword-only.

    Returns:
        FramePolicy: The resolved policy.

    Raises:
        ValueError: If ``fps`` is not finite and positive, if ``frame_floor`` is
            odd / below 2 / above ``cap``, if ``frame_divisor`` is not positive
            and even, if an explicit ``frame_divisor`` does not divide the floor
            and cap, or if a floor / divisor is supplied without an fps policy
            (where it would be silently inert).
    """
    floor: int = DEFAULT_FRAME_FLOOR if frame_floor is None else int(frame_floor)
    divisor: int = (
        DEFAULT_FRAME_DIVISOR if frame_divisor is None else int(frame_divisor)
    )
    if fps is None:
        if frame_floor is not None and floor != DEFAULT_FRAME_FLOOR:
            # Inert without fps -- and an inert knob that reads as configured is
            # exactly the class of bug v6 exists to remove.
            raise ValueError(
                f"frame_floor={floor} was passed without fps=; the floor only "
                "applies to the duration-derived policy, so it would be "
                "silently ignored. Pass fps= too, or drop frame_floor."
            )
        if frame_divisor is not None and divisor != DEFAULT_FRAME_DIVISOR:
            # Same rule as the floor: the snap only runs on the fps path, so
            # accepting it here would let a configured-looking knob do nothing.
            raise ValueError(
                f"frame_divisor={divisor} was passed without fps=; the divisor "
                "snap only applies to the duration-derived policy, so it would "
                "be silently ignored. Pass fps= too, or drop frame_divisor."
            )
        return FramePolicy(None, DEFAULT_FRAME_FLOOR, DEFAULT_FRAME_DIVISOR)

    rate: float = float(fps)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"fps must be finite and positive; got {fps!r}")
    if floor % 2 or floor < 2:
        raise ValueError(
            f"frame_floor must be even and >= 2 (Qwen pairs frames into "
            f"temporal cubes); got {floor}"
        )
    if floor > cap:
        raise ValueError(
            f"frame_floor {floor} must not exceed max_frames_num {cap}; there "
            "is no frame count satisfying both. (If the cap looks too small, "
            "check $STOVE_OVERRIDE_MAX_FRAMES -- the OOM-downgrade ladder "
            "lowers it behind the model args, and silently clamping the floor "
            "would leave the run advertising a policy it is not applying.)"
        )
    if divisor < 2 or divisor % 2:
        # Odd or <2 would break Qwen's temporal-cube pairing regardless of what
        # any other stack wants.
        raise ValueError(
            f"frame_divisor must be even and >= 2 (Qwen pairs frames into "
            f"temporal cubes); got {divisor}"
        )
    if frame_divisor is not None and (floor % divisor or cap % divisor):
        # If either bound is not itself a multiple, the snap can land outside
        # [floor, cap] and the explicitly requested policy stops meaning what it
        # says. Omission retains the pre-divisor contract, where an odd cap was
        # legal because ``frames_at_fps`` simply rounded the selected count down
        # to an even number.
        raise ValueError(
            f"frame_divisor {divisor} must divide BOTH frame_floor {floor} and "
            f"max_frames_num {cap}; otherwise the snapped frame count can fall "
            "outside the policy's own bounds"
        )
    # Import now so a missing sidecar fails at load, not mid-sweep.
    _frames_at_fps()
    eval_logger.info(
        f"[frames] ({where}) fps={rate:g} floor={floor} cap={cap} "
        f"divisor={divisor} -- duration-derived frame policy (shared with m242 "
        "training)"
    )
    return FramePolicy(rate, floor, divisor)


class DecodeGeometry(NamedTuple):
    """How one wrapper should size its decode, resolved from its model args.

    Attributes:
        resolution_hw (tuple[int, int] | None): Fixed ``(H, W)`` grid, or None.
        geometry_mode (str | None): Per-video mode name, or None.
        geometry_fn (Callable | None): ``(src_h, src_w) -> (h, w)`` for that
            mode, or None. Takes precedence over ``resolution_hw`` (they are
            mutually exclusive, so at most one is ever set).
        max_pixels (int | None): Processor pixel budget the caller should adopt,
            or None to keep its own.
    """

    resolution_hw: Optional[tuple[int, int]]
    geometry_mode: Optional[str]
    geometry_fn: Optional[Callable[[int, int], tuple[int, int]]]
    max_pixels: Optional[int]


def resolve_decode_geometry(
    resolution: Optional[str],
    geometry_mode: Optional[str],
    *,
    where: str,
    source_cap: Optional[str] = None,
) -> DecodeGeometry:
    """Resolve a wrapper's decode-sizing policy from its two model args.

    One implementation for all three Qwen wrappers. Beyond DRY, this is what
    stops a wrapper from silently having NO geometry support: each now fails
    loudly on a bad combination instead of quietly falling through to
    ``smart_resize`` while still reporting a geometry mode.

    Order is load-bearing and matches what the wrappers did individually:
    a fixed ``resolution`` pins ``max_pixels`` to its own grid, while a
    per-video mode has no single grid to pin to, so the budget is REMOVED
    (``UNCAPPED_PIXELS``). Leaving it at the 200704 default is what made
    Benchmark v5.5 decode at 46,080 visual tokens instead of 235,520 -- the
    processor's own ``smart_resize`` re-shrinks frames the wrapper already
    sized correctly.

    Args:
        resolution (str | None): ``"WxH"`` fixed grid, or None. Falls back to
            ``$STOVE_OVERRIDE_RESOLUTION``.
        geometry_mode (str | None): ``ceil32`` / ``nearest32`` / ``exact``, or
            None. Falls back to ``$STOVE_OVERRIDE_GEOMETRY_MODE``.
        where (str): Wrapper label, used in the log lines so a run's geometry
            can be attributed to the wrapper that chose it.
        source_cap (str | None): ``"WxH"`` ceiling applied to each clip's NATIVE
            size before the quantum, preserving aspect ratio and never
            upscaling. M3.3 uses it to cap HLVid's 4K clips at 1440p while
            leaving its natively-1080p clips alone. Only meaningful with a
            per-video ``geometry_mode`` -- a fixed ``resolution`` already is
            the cap.

    Returns:
        DecodeGeometry: The resolved policy.

    Raises:
        ValueError: If both a resolution and a geometry mode are given -- a
            config mistake, rejected rather than silently ranked -- or if
            ``source_cap`` is passed without a geometry mode, where it would
            silently do nothing.
    """
    from eval.models._base import eval_logger

    resolution_hw: Optional[tuple[int, int]] = None
    max_pixels: Optional[int] = None
    _res: Optional[str] = resolution or os.environ.get("STOVE_OVERRIDE_RESOLUTION")
    if _res:
        rh, rw = parse_resolution_arg(_res)
        resolution_hw = (rh, rw)
        max_pixels = rw * rh  # resolution overrides the pixel budget
        eval_logger.info(
            f"[resolution] ({where}) fixed decode HxW={rh}x{rw} (max_pixels={rw * rh})"
        )

    mode: Optional[str] = geometry_mode or os.environ.get(
        "STOVE_OVERRIDE_GEOMETRY_MODE"
    )
    geometry_fn: Optional[Callable[[int, int], tuple[int, int]]] = None
    if mode:
        if resolution_hw is not None:
            raise ValueError(
                f"geometry_mode={mode!r} and resolution={_res!r} are mutually "
                "exclusive: the first computes a target per video, the second "
                "forces one grid on all of them. Pass exactly one."
            )
        geometry_fn = geometry_resolve(mode)
        max_pixels = UNCAPPED_PIXELS
        eval_logger.info(
            f"[geometry] ({where}) per-video mode={mode}; "
            f"max_pixels={UNCAPPED_PIXELS} (uncapped -- this code owns the "
            "geometry, smart_resize must not second-guess it)"
        )

    _cap: Optional[str] = source_cap or os.environ.get("STOVE_OVERRIDE_SOURCE_CAP")
    if _cap:
        if geometry_fn is None:
            raise ValueError(
                f"source_cap={_cap!r} needs a geometry_mode: it caps the NATIVE "
                "size before the per-system quantum, and a fixed resolution "
                "has no native size to cap."
            )
        cap_h, cap_w = parse_resolution_arg(_cap)
        quantum: Callable[[int, int], tuple[int, int]] = geometry_fn

        def _capped(native_h: int, native_w: int) -> tuple[int, int]:
            """Cap the source, then apply the system's quantum to the result."""
            return quantum(*cap_source_hw(native_h, native_w, cap_h, cap_w))

        geometry_fn = _capped
        eval_logger.info(
            f"[geometry] ({where}) source capped at {cap_w}x{cap_h} before the "
            f"{mode} quantum (aspect preserved; smaller clips untouched)"
        )
    return DecodeGeometry(resolution_hw, mode, geometry_fn, max_pixels)


def probe_native_hw(video_path: str) -> tuple[int, int]:
    """Return a source's native ``(H, W)`` cheaply, for per-video geometry.

    Deliberately avoids a full decode: reads one frame via decord for a video
    file, or opens the first image (without loading pixels) for a frame
    directory. ``stove.video_utils.decode.probe_native_hw`` exists too but
    full-decodes via torchvision, which is fine for tests and far too slow to
    run once per benchmark sample.

    Args:
        video_path (str): Path to a video file, or a directory of JPEG frames
            (MVBench's tvqa source ships the latter).

    Returns:
        tuple[int, int]: ``(native_height, native_width)``.

    Raises:
        ValueError: If a frame directory holds no readable image.
    """
    if os.path.isdir(video_path):
        names: list[str] = sorted(
            f
            for f in os.listdir(video_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not names:
            raise ValueError(f"frame directory has no images: {video_path}")
        with _PILImage.open(os.path.join(video_path, names[0])) as im:
            return int(im.height), int(im.width)

    vr = open_video_reader(video_path)
    frame = vr[0].asnumpy()  # (H, W, C)
    return int(frame.shape[0]), int(frame.shape[1])


def decode_video_with_geometry(
    video_path: str,
    max_frames_num: int,
    geometry: Callable[[int, int], tuple[int, int]],
    *,
    fps: Optional[float] = None,
    frame_floor: int = DEFAULT_FRAME_FLOOR,
    frame_divisor: int = DEFAULT_FRAME_DIVISOR,
    decode_resize_mode: Optional[str] = None,
) -> tuple[list[_PILImage.Image], Any]:
    """Decode at a target computed PER VIDEO from its own native size.

    The fixed-grid path (:func:`decode_video_at_resolution`) forces every video
    onto one grid, which upscales low-resolution sources -- VideoMME's 640x360
    clips get blown up 3.8x -- feeding the pruner interpolated pixels it never
    saw in training. This variant asks ``geometry`` what the target should be
    for THIS video, so a heterogeneous corpus (MVBench spans 224x224 to
    1920x1080, including portrait) is handled without a common grid.

    Args:
        video_path (str): Video file or frame directory.
        max_frames_num (int): Frame cap; the decoder trims to an even count.
        geometry (Callable[[int, int], tuple[int, int]]): Maps native
            ``(H, W)`` to target ``(H, W)``. Use
            ``stove.video_geometry.resolve(mode)``.
        fps (float | None): Target sampling rate; ``None`` (default) keeps the
            historical cap-only policy. Keyword-only.
        frame_floor (int): Minimum frames under an fps policy.
        frame_divisor (int): Frame count is snapped down to a multiple of
            this under an fps policy. Defaults to
            :data:`DEFAULT_FRAME_DIVISOR` (2), the historical behaviour.
        decode_resize_mode (str | None): Optional post-decode resize identity;
            forwarded to :func:`decode_video_at_resolution`.

    Returns:
        tuple[list[_PILImage.Image], Any]: ``(frames, metadata)``, same
            contract as :func:`decode_video_at_resolution`.
    """
    native_h, native_w = probe_native_hw(video_path)
    target_hw: tuple[int, int] = geometry(native_h, native_w)
    return decode_video_at_resolution(
        video_path,
        max_frames_num,
        target_hw,
        fps=fps,
        frame_floor=frame_floor,
        frame_divisor=frame_divisor,
        decode_resize_mode=decode_resize_mode,
    )
