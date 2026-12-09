# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M1.4 distillation dataset: (video, prompt) -> vanilla Qwen target.

Feeds the step-1 SFT loop. Each training example is one LLaVA-Video-178K
sample at one frame count T in {128, 256, 512}; the supervision target is
vanilla Qwen's precomputed greedy text at that (sample_id, T), stored as
raw ``target_token_ids`` in the distill shards (see
``precompute_vanilla.py``). The step-1 loss scores the assistant tokens
only; the DATA here is identical whether that loss is M1.4.2's hard CE on
the argmax or M1.4.3's forward-KL on the teacher's full distribution (this
fork) -- only train.py's objective differs. The ``target_token_ids`` also
double as the KL loop's teacher/student position-alignment key.

Why appending ``target_token_ids`` after an ``add_generation_prompt=True``
prompt is exact: precompute generated those tokens *immediately after the
same generation prompt* (no system prompt, ``enable_thinking=True``), so
``prompt_tokens + target_token_ids`` reconstructs precisely what vanilla
saw and produced. The video-pad count may differ from precompute (train
may use a different ``max_pixels``), but that only changes the prefix
length -- the appended text tokens remain a valid continuation, and the
LLM's job is exactly to produce that text under a *sparser* visual stream.
See DESIGN.md §2, §6, §7.

Data path per sample (all in the DataLoader worker, overlapping GPU):

  1. decord-decode T frames (uniform linspace, T even so cube pairing is
     clean).
  2. HF processor over native frames (add_generation_prompt=True,
     enable_thinking=True, do_sample_frames=False, max_pixels set like the
     eval wrapper) -> prompt input_ids + pixel_values (cast bf16 to halve
     IPC) + video_grid_thw.
  3. input_ids_full = prompt_ids ++ target_ids ; labels = [-100]*S_prompt
     ++ target_ids (assistant-only CE). A trailing <|im_end|> is appended
     when the target didn't already end in one (max_tokens_hit cases) so
     the model learns to stop.
  4. downscale the raw frames to a compact size for the FROZEN pruner
     (which re-resizes to the Qwen grid internally anyway -- so a modest
     cap is near-lossless for its keep decision) and hand them over as a
     uint8 tensor.

Shape legend: S_prompt = prompt token length; S_full = prompt + target;
P_full = grid_t*grid_h*grid_w raw patches; 1536 = raw patch feat dim.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

# Max random resample attempts in __getitem__ before declaring a systemic load
# failure. 15 random draws from ~74k samples (small bad fraction) all failing is
# effectively impossible unless the dataset/env is genuinely broken.
_MAX_LOAD_RETRIES: int = 15


class _SampleTargets(NamedTuple):
    """Per-sample locator: where each frame-count's distill record lives.

    ``ts`` maps each available frame count T to (shard_idx, byte_offset)
    so the record (prompt + target_token_ids) can be read lazily in the
    worker instead of held in RAM (225k token-lists would be GBs).
    """

    sample_id: "str"
    ts: "dict[int, tuple[int, int]]"  # T -> (shard_idx, byte_offset)


class TrainIndex(NamedTuple):
    """Lightweight index over the distill shards + extracted videos."""

    shard_paths: "list[Path]"
    entries: "list[_SampleTargets]"


def build_train_index(
    distill_dir: "Path",
    video_ids: "set[str]",
    *,
    frame_counts: "tuple[int, ...]" = (128, 256, 512),
    limit: "Optional[int]" = None,
) -> "TrainIndex":
    """Scan ``shard_*.jsonl`` recording per-(sample_id, T) byte offsets.

    Only samples whose extracted video is present (``sample_id`` in
    ``video_ids``) are kept. Returns a :class:`TrainIndex` with one
    :class:`_SampleTargets` per sample that has >=1 usable (T, video).

    Args:
        distill_dir: dir holding ``shard_NNNN.jsonl`` (the distill
            targets).
        video_ids: set of sample_ids with an extracted flat mp4 (from
            ``extract_videos.py``'s ``video_index.json``).
        frame_counts: which T values are eligible.
        limit: cap on number of samples (smoke). ``None`` = all.
    """
    shard_paths: "list[Path]" = sorted(distill_dir.glob("shard_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"no shard_*.jsonl under {distill_dir}")
    allowed_T: "set[int]" = set(frame_counts)

    by_sample: "dict[str, dict[int, tuple[int, int]]]" = {}
    for shard_idx, sp in enumerate(shard_paths):
        with sp.open() as f:
            while True:
                offset: "int" = f.tell()
                line: "str" = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    obj: "dict[str, Any]" = json.loads(line)
                except Exception:
                    continue  # partial write on a kill -- skip
                sid: "str" = str(obj.get("sample_id", ""))
                T: "int" = int(obj.get("frame_count", -1))
                if not sid or T not in allowed_T:
                    continue
                if sid not in video_ids:
                    continue
                by_sample.setdefault(sid, {})[T] = (shard_idx, offset)

    entries: "list[_SampleTargets]" = [
        _SampleTargets(sample_id=sid, ts=ts) for sid, ts in by_sample.items() if ts
    ]
    # Deterministic order (dict insertion order depends on shard scan,
    # which is stable) -> sort by sample_id for reproducibility.
    entries.sort(key=lambda e: e.sample_id)
    if limit is not None:
        entries = entries[:limit]
    return TrainIndex(shard_paths=shard_paths, entries=entries)


def round256_target(h: "int", w: "int") -> "tuple[int, int]":
    """Per-video training target dims: each side to the nearest multiple of 256.

    Exception: a 1080p source (short edge in [1080, 1440)) maps to the 1792x1024
    tier (orientation-aware) instead of the round-256 result 2048x1024, to
    preserve the ~16:9 ratio (round-256 would distort it toward 2:1). All targets
    are multiples of 256, so the SigLIP 256-tiling and the Qwen 32-grid are clean
    (no padding).

    Args:
        h (int): native frame height.
        w (int): native frame width.

    Returns:
        tuple[int, int]: (tw, th) -- target width, height.
    """
    short: "int" = min(h, w)
    if 1080 <= short < 1440:  # 1080p exception -> 1792x1024, ratio-preserving
        s_tgt, l_tgt = 1024, 1792
        return (l_tgt, s_tgt) if w >= h else (s_tgt, l_tgt)
    tw: "int" = max(256, round(w / 256) * 256)
    th: "int" = max(256, round(h / 256) * 256)
    return tw, th


def round256_eligible_frames(
    native_h: "int",
    native_w: "int",
    available: "list[int]",
    px_budget: "Optional[int]",
) -> "list[int]":
    """Frame counts whose round256 clip fits a per-video pixel budget.

    Implements the "auto-scale frames proportional to 1/pixels" memory policy:
    at the video's round256 target dims (``tw*th`` px/frame) a frame count T
    costs ~``T*tw*th`` px of activation, so only T with
    ``T*tw*th <= px_budget`` are kept. A high-res clip is thus capped to fewer
    frames than a low-res one, holding a roughly fixed activation envelope
    across the corpus. This keeps T on the precomputed {128,256,512} grid (the
    teacher top-k cache + KL position-alignment keys exist only there), so it
    picks the largest precomputed T that fits rather than a continuous count.

    Returns the eligible subset (possibly EMPTY -- the caller then SKIPS the
    sample rather than OOMing the whole run; e.g. a 1080p+ clip whose smallest
    precomputed T still overflows one H200 is dropped this way).
    ``px_budget=None`` disables the cap (returns ``available`` unchanged).

    Args:
        native_h (int): native frame height.
        native_w (int): native frame width.
        available (list[int]): frame counts with a precomputed target for this
            sample.
        px_budget (Optional[int]): per-clip pixel ceiling (``T*tw*th``); None
            disables the cap.

    Returns:
        list[int]: eligible frame counts, sorted ascending.
    """
    avail: "list[int]" = sorted(available)
    if px_budget is None:
        return avail
    tw, th = round256_target(native_h, native_w)
    per_frame: "int" = tw * th
    return [T for T in avail if T * per_frame <= px_budget]


def _probe_native_hw(video_path: "Path") -> "tuple[int, int]":
    """Cheap native (H, W) probe: decode only frame 0, not all T frames.

    The round256 frame budget needs the native dims *before* deciding how many
    frames to decode, so reading frame 0's shape is far cheaper than decoding
    all T. Opens the reader once for the probe; :func:`_decode_frames` re-opens
    for the real decode (a decord open is ~ms, negligible next to a T-frame
    decode).

    Args:
        video_path (Path): path to the mp4.

    Returns:
        tuple[int, int]: (height, width) of frame 0.

    Raises:
        RuntimeError: if the video is empty.
    """
    from decord import cpu as dec_cpu, VideoReader

    vr = VideoReader(str(video_path), ctx=dec_cpu(0))
    if len(vr) <= 0:
        raise RuntimeError(f"empty video: {video_path}")
    frame0: "np.ndarray" = vr[0].asnumpy()  # (H, W, 3) uint8
    return int(frame0.shape[0]), int(frame0.shape[1])


def _probe_duration_s(video_path: "Path") -> "float":
    """Cheap duration probe from container metadata (no frame decode).

    The v5 fps policy needs a clip's duration *before* deciding how many frames
    to decode, so this reads only ``len(vr)`` and the average frame rate rather
    than touching pixel data. Mirrors :func:`_probe_native_hw`, which the same
    call sites use for dims.

    Args:
        video_path (Path): path to the mp4.

    Returns:
        float: duration in seconds.

    Raises:
        RuntimeError: if the video is empty or reports a non-positive frame rate
            (either would silently yield a nonsense frame count downstream).
    """
    from decord import cpu as dec_cpu, VideoReader

    vr = VideoReader(str(video_path), ctx=dec_cpu(0))
    n_frames: "int" = len(vr)
    if n_frames <= 0:
        raise RuntimeError(f"empty video: {video_path}")
    fps: "float" = float(vr.get_avg_fps())
    if not (fps > 0.0):
        raise RuntimeError(f"non-positive frame rate for {video_path}: {fps}")
    return n_frames / fps


def _configure_processor_noop(processor: "Any", max_frames_hint: "int") -> "None":
    """Configure the video processor to NOT resize (round256 training path).

    Frames are pre-resized to exact x256 dims by the caller, so widen the
    spacetime pixel budget (shortest_edge low, longest_edge above the top
    per-clip total) so ``smart_resize`` passes them through unchanged and
    ``video_grid_thw`` reflects the exact dims. ``do_sample_frames`` off (we
    sample frames ourselves).
    """
    vp: "Any" = getattr(processor, "video_processor", None)
    if vp is not None and hasattr(vp, "size"):
        vp.size["shortest_edge"] = 1024
        vp.size["longest_edge"] = max_frames_hint * 2304 * 1280
    if vp is not None and hasattr(vp, "do_sample_frames"):
        vp.do_sample_frames = False


def _configure_processor(
    processor: "Any", max_pixels: "int", max_frames_hint: "int"
) -> "None":
    """Set the processor's per-frame + total video pixel budget.

    Mirrors ``_Qwen35PruneBase._init_model`` so training tokenizes the
    video with the same grid geometry the eval wrapper uses (keeps the
    pruner's 2x2 merge-group alignment + video-pad counts consistent).
    """
    ip: "Any" = getattr(processor, "image_processor", None)
    if ip is not None and hasattr(ip, "size"):
        ip.size["longest_edge"] = max_pixels
        ip.size["shortest_edge"] = min(
            ip.size.get("shortest_edge", max_pixels), max_pixels
        )
    vp: "Any" = getattr(processor, "video_processor", None)
    if vp is not None and hasattr(vp, "size"):
        video_total: "int" = max_pixels * max_frames_hint
        vp.size["longest_edge"] = video_total
        vp.size["shortest_edge"] = min(
            vp.size.get("shortest_edge", video_total), video_total
        )
    # We uniform-sample frames ourselves; disable the processor's internal
    # fps resampler so grid_thw matches our decoded frame count.
    if vp is not None and hasattr(vp, "do_sample_frames"):
        vp.do_sample_frames = False


def _decode_frames(video_path: "Path", num_frames: "int") -> "list[Any]":
    """Uniform-sample ``num_frames`` frames from a video -> list of PIL.

    Matches ``precompute_vanilla._decode_T_frames`` (linspace over all
    frames) so the prompt tokenization lines up with the precomputed
    target. ``num_frames`` is even (128/256/512) so Qwen's (f0,f1) cube
    pairing has no orphan.
    """
    from decord import cpu as dec_cpu, VideoReader
    from PIL import Image

    vr = VideoReader(str(video_path), ctx=dec_cpu(0))
    n: "int" = len(vr)
    if n <= 0:
        raise RuntimeError(f"empty video: {video_path}")
    idx: "np.ndarray" = np.linspace(0, n - 1, num=num_frames).astype(int)  # (T,)
    idx = np.clip(idx, 0, n - 1)
    frames: "np.ndarray" = vr.get_batch(idx.tolist()).asnumpy()  # (T, H, W, 3) uint8
    return [Image.fromarray(f) for f in frames]


def _pruner_frames_uint8(
    pil_frames: "list[Any]", short_px: "Optional[int]"
) -> "torch.Tensor":
    """Stack (optionally downscaled) frames into a uint8 (T,H,W,3) tensor.

    The frozen pruner re-resizes to the Qwen grid internally, so capping
    the shorter side here is near-lossless for its keep decision while
    cutting worker->main IPC several-fold. ``short_px=None`` keeps native
    resolution (used at eval for exact parity). A torch tensor (not numpy)
    so the DataLoader ships it via shared memory.
    """
    from PIL import Image

    out: "list[np.ndarray]" = []
    for im in pil_frames:
        if short_px is not None:
            w, h = im.size
            s: "int" = min(w, h)
            if s > short_px:
                scale: "float" = short_px / float(s)
                im = im.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    Image.Resampling.BICUBIC,
                )
        out.append(np.asarray(im, dtype=np.uint8))
    # Frames within a clip share a size after decode; np.stack asserts it.
    return torch.from_numpy(np.stack(out))  # (T, H, W, 3) uint8


def assemble_distill_sample(
    processor: "Any",
    im_end_id: "int",
    pil_frames: "list[Any]",
    prompt: "str",
    target_ids: "list[int]",
    frame_count: "int",
    sample_id: "str",
    pruner_frame_px: "Optional[int]",
    round256: "bool" = False,
) -> "dict[str, Any]":
    """Tokenize one distill sample -> the training batch dict.

    Shared by :meth:`DistillDataset._try_get` (training, random T) and the
    M1.4.3 teacher-logit precompute (explicit T) so BOTH build byte-identical
    ``input_ids`` / ``labels`` / ``pixel_values`` for a given
    ``(sample_id, T, prompt, target)`` -- the position alignment the cached-teacher
    KL relies on. Frames are decoded by the caller (:func:`_decode_frames`), so
    this stays pure tokenization + assembly.
    """
    if round256:
        from PIL import Image as _Image

        w0, h0 = pil_frames[0].size  # PIL .size is (width, height)
        tw, th = round256_target(h0, w0)
        pil_frames = [f.resize((tw, th), _Image.Resampling.BICUBIC) for f in pil_frames]
        pruner_frame_px = None  # pruner sees the round256 frames (no downscale)
    messages: "list[dict[str, Any]]" = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": pil_frames},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs: "Any" = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=True,
        processor_kwargs={"do_sample_frames": False},
    )
    prompt_ids: "torch.Tensor" = inputs["input_ids"][0]  # (S_prompt,)
    s_prompt: "int" = int(prompt_ids.shape[0])
    # Append the assistant target; teach stopping if it was truncated.
    tgt_ids: "list[int]" = list(target_ids)
    if tgt_ids[-1] != im_end_id:
        tgt_ids = tgt_ids + [int(im_end_id)]
    tgt: "torch.Tensor" = torch.tensor(tgt_ids, dtype=torch.long)  # (S_tgt,)
    input_ids: "torch.Tensor" = torch.cat([prompt_ids, tgt])  # (S_full,)
    labels: "torch.Tensor" = torch.cat(
        [torch.full((s_prompt,), -100, dtype=torch.long), tgt]  # (S_full,)
    )
    attn: "torch.Tensor" = torch.ones_like(input_ids)  # (S_full,)
    # Cast pixel_values to bf16 (encode_kept_patches uses bf16 anyway) to halve
    # worker->main IPC volume.
    pixel_values: "torch.Tensor" = inputs["pixel_values_videos"].to(
        torch.bfloat16
    )  # (P_full, 1536)
    return {
        "input_ids": input_ids.unsqueeze(0),  # (1, S_full)
        "attention_mask": attn.unsqueeze(0),  # (1, S_full)
        "labels": labels.unsqueeze(0),  # (1, S_full)
        "pixel_values": pixel_values,  # (P_full, 1536) bf16
        "video_grid_thw": inputs["video_grid_thw"],  # (1, 3)
        "pruner_frames": _pruner_frames_uint8(
            pil_frames, pruner_frame_px
        ),  # (T, H, W, 3) uint8
        "prompt": prompt,
        "sample_id": sample_id,
        "frame_count": int(frame_count),
    }


class DistillDataset(Dataset):
    """One example per LLaVA-Video-178K sample; T chosen uniformly.

    Batch size is 1 (variable-length sequences + per-sample grid_thw), so
    the training loop does gradient accumulation for its effective batch.
    """

    def __init__(
        self,
        index: "TrainIndex",
        video_dir: "Path",
        *,
        pretrained: "str" = "Qwen/Qwen3.5-4B",
        max_pixels: "int" = 200704,
        pruner_frame_px: "Optional[int]" = 448,
        round256: "bool" = False,
        px_budget: "Optional[int]" = None,
        seed: "int" = 42,
    ) -> None:
        self.index = index
        self.video_dir = Path(video_dir)
        self.pretrained = pretrained
        self.max_pixels = int(max_pixels)
        self.pruner_frame_px = pruner_frame_px
        self.round256 = bool(round256)
        # Per-video round256 memory budget (px/clip). Only consulted when
        # round256 is on; caps each video's eligible frame counts so a hi-res
        # clip is auto-scaled to fewer frames (or skipped) instead of OOMing.
        self.px_budget: "Optional[int]" = int(px_budget) if px_budget else None
        self.seed = int(seed)
        # Lazily built per worker (processors / RNG don't fork cleanly).
        self._processor: "Optional[Any]" = None
        self._im_end_id: "Optional[int]" = None
        self._rng: "Optional[random.Random]" = None
        self._shard_fhs: "dict[int, Any]" = {}

    def __len__(self) -> "int":
        return len(self.index.entries)

    def _ensure_worker(self) -> "None":
        if self._processor is not None:
            return
        from transformers import AutoProcessor

        proc: "Any" = AutoProcessor.from_pretrained(self.pretrained)
        # Frame-count hint = largest T so the video pixel budget is sized
        # for the biggest cell; per-sample grid_thw follows the actual T.
        if self.round256:
            _configure_processor_noop(proc, max_frames_hint=512)
        else:
            _configure_processor(proc, self.max_pixels, max_frames_hint=512)
        self._processor = proc
        self._im_end_id = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        wid: "int" = 0
        info: "Any" = torch.utils.data.get_worker_info()
        if info is not None:
            wid = int(info.id)
        self._rng = random.Random(self.seed + 1000 * wid)

    def _shard_fh(self, shard_idx: "int") -> "Any":
        fh: "Optional[Any]" = self._shard_fhs.get(shard_idx)
        if fh is None:
            fh = self.index.shard_paths[shard_idx].open()
            self._shard_fhs[shard_idx] = fh
        return fh

    def _read_record(self, shard_idx: "int", offset: "int") -> "dict[str, Any]":
        fh: "Any" = self._shard_fh(shard_idx)
        fh.seek(offset)
        return json.loads(fh.readline())

    def __getitem__(self, i: "int") -> "dict[str, Any]":
        """Return a valid sample, retrying RANDOM indices on load failure.

        Under DDP every rank must yield exactly one sample per step (a ``None``
        on one rank would desync the NCCL collective), so a sample that can't
        load falls back to another rather than returning nothing.

        The fallback must jump to a **random** index, NOT the contiguous
        neighbor ``(i+1)``: entries are sorted by ``sample_id``, so bad/skipped
        samples cluster in CONTIGUOUS blocks (e.g. a run of 1080p+ clips that
        round256's px-budget drops at every frame count -> ``_try_get`` returns
        None for the whole block). Contiguous retry walked straight through such
        a block and aborted the whole run after 8 skips (the v5 full-pool
        curricula died deterministically at the perceptiontest 1080p block);
        random retry escapes the block. ``_MAX_LOAD_RETRIES`` random draws from
        74k samples with a small bad fraction essentially never all fail, so a
        genuine all-fail is still a real systemic error.
        """
        self._ensure_worker()
        assert self._rng is not None
        n: "int" = len(self.index.entries)
        item: "Optional[dict[str, Any]]" = self._try_get(i)
        if item is not None:
            return item
        # First choice failed -> resample random indices (escape a bad block).
        for _ in range(_MAX_LOAD_RETRIES):
            item = self._try_get(self._rng.randrange(n))
            if item is not None:
                return item
        raise RuntimeError(
            f"{_MAX_LOAD_RETRIES + 1} samples failed to load (first index {i}) "
            "-- likely a systemic issue (missing videos / bad env)."
        )

    def _try_get(self, i: "int") -> "Optional[dict[str, Any]]":
        assert (
            self._processor is not None
            and self._rng is not None
            and self._im_end_id is not None
        )
        entry: "_SampleTargets" = self.index.entries[i]
        video_path: "Path" = self.video_dir / f"{entry.sample_id}.mp4"

        try:
            # Round256 memory policy: cap this video's eligible frame counts by
            # its native resolution so a hi-res clip doesn't OOM the run. Probe
            # inside the try so a bad video falls through to the None-skip path.
            available: "list[int]" = sorted(entry.ts.keys())
            if self.round256 and self.px_budget is not None:
                nh, nw = _probe_native_hw(video_path)
                available = round256_eligible_frames(nh, nw, available, self.px_budget)
                if not available:
                    return None  # too big to fit at any precomputed T -> skip
            # Uniform T over the (budget-capped) frame counts for this sample.
            T: "int" = self._rng.choice(available)
            shard_idx, offset = entry.ts[T]

            rec: "dict[str, Any]" = self._read_record(shard_idx, offset)
            prompt: "str" = str(rec["prompt"])
            target_ids: "list[int]" = [int(t) for t in rec["target_token_ids"]]
            if not prompt or not target_ids:
                return None

            pil_frames: "list[Any]" = _decode_frames(video_path, T)
            return assemble_distill_sample(
                self._processor,
                self._im_end_id,
                pil_frames,
                prompt,
                target_ids,
                T,
                entry.sample_id,
                self.pruner_frame_px,
                round256=self.round256,
            )
        except Exception as e:  # noqa: BLE001 -- one bad video shouldn't kill the run
            # decord decode failures, missing files, OOD grids, etc. The
            # loop treats None as "skip this sample".
            import sys

            print(
                f"[data][warn] sample {entry.sample_id} T={T}: "
                f"{type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            return None


def collate_distill(batch: "list[dict[str, Any]]") -> "dict[str, Any]":
    """Batch size is 1 -- return the single item.

    Variable-length sequences + per-sample grid_thw make real batching
    impractical; the loop accumulates gradients across single samples for
    its effective batch instead. ``__getitem__`` never yields None (it
    retries), so every rank stays in lockstep under DDP.
    """
    assert len(batch) == 1, "DistillDataset must run with batch_size=1"
    return batch[0]


def pruner_frames_to_pil(frames: "torch.Tensor") -> "list[Any]":
    """(T,H,W,3) uint8 tensor -> list of PIL (what the pruner expects).

    Called in the training step (main process) to reconstruct the PIL
    frames the frozen pruner tiles; the uint8 tensor form is only for
    cheap shared-memory transport out of the worker.
    """
    from PIL import Image

    # accelerate's prepared DataLoader auto-moves batch tensors to the GPU,
    # so ``frames`` may be on cuda -- bring it back for the PIL round-trip.
    arr: "np.ndarray" = frames.cpu().numpy()  # (T, H, W, 3)
    return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
