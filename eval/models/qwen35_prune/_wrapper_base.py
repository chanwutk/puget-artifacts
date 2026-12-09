# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5 + per-patch pruning framework: the wrapper base.

Pipeline (one ``_timed_inference`` call per sample):

  1. decode          -- video -> PIL frames (decord / frame-dir).
  2. preprocess      -- HF processor builds tokens + pixel_values (CPU).
  3. to_gpu          -- BatchFeature.to(device).
  4. prune           -- ``method.prune(...)`` returns per-patch keep mask.
  5. encode_video    -- ``encode_kept_patches`` runs ViT over kept rows.
  6. merge           -- ``method.merge(...)`` produces post-merger tokens.
  7. trim            -- delete ``<|video_pad|>`` rows for dead 2x2 groups.
  8. post_project    -- ``embed_tokens`` + masked_scatter splice.
  9. generate        -- LLM prefill + decode (hooks split into prefill/answer).
 10. batch_decode    -- + ``</think>`` strip if enabled.

Only stages 4 (``prune``) and 6 (``merge``) are user-pluggable -- the
``method=NAME`` model_arg selects a ``PrunerMerger`` from the
registry in ``eval/models/qwen35_prune/methods``.

Timing buckets (subset of ``_base.CANONICAL_STAGES``):
  decode_ms, preprocess_video_ms, to_gpu_ms, prune_ms,
  encode_video_ms (wall around ``encode_kept_patches``; decomposed
  into ``vit_preprocess_ms`` + ``vit_ms`` + ``encode_vision_residual_ms``
  via per-submodule hooks), merge_ms (wall around
  ``method.merge``; ``project_ms`` is the merger forward-hook slice
  inside it), post_project_ms, generate_total_ms (wall around
  ``model.generate``; decomposed into ``prefill_ms`` + ``answer_ms``
  + ``generate_residual_ms``), total_ms.

Method sub-buckets (populated via the ``timer`` kwarg threaded into
``prune`` / ``merge``): e.g. ``fastsam_ms`` / ``clip_score_ms`` from
``FastSamMeanPad``.
"""

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = True

warnings.filterwarnings("ignore")

from loguru import logger as eval_logger

from eval.models._base import _parse_bool, EvalModel
from eval.models._qwen_hooks import (
    derive_qwen35_prune_canonical_residuals,
    install_qwen35_prune_canonical_hooks,
)
from eval.models._video_decode import (
    decode_video_at_resolution,
    decode_video_with_geometry,
    frame_indices,
    FramePolicy,
    parse_resolution_arg,
    resolve_decode_geometry,
    resolve_frame_policy,
)
from eval.models.qwen35_4b import _load_frame_directory
from eval.models.qwen35_prune._vision_encoder import encode_kept_patches
from eval.models.qwen35_prune.methods import METHODS


class _TimerProxy:
    """Call-compatible wrapper around ``EvalModel.timer`` plus ``.record``.

    Existing methods call ``with timer("foo"):`` -- the proxy's
    ``__call__`` forwards to the underlying ``timer`` context manager
    so this code path is unchanged.  Methods that have an externally
    measured value (e.g. AutoGaze's inside-daemon timing returned over
    IPC) call ``timer.record("foo_ms", ms)`` to add it directly into
    ``_current_timing`` without re-measuring.
    """

    def __init__(self, wrapper: "EvalModel") -> None:
        self._wrapper = wrapper

    def __call__(self, key: str):
        return self._wrapper.timer(key)

    def record(self, key: str, ms: float) -> None:
        self._wrapper._current_timing[key] = self._wrapper._current_timing.get(
            key, 0.0
        ) + float(ms)


class _Qwen35PruneBase(EvalModel):
    """Qwen3.5 wrapper that delegates prune+merge to a swappable method."""

    def _init_model(
        self,
        pretrained: str = "Qwen/Qwen3.5-4B",
        max_frames_num: int = 128,
        max_pixels: int = 200704,
        resolution: Optional[str] = None,
        geometry_mode: Optional[str] = None,
        fps: Optional[float] = None,
        frame_floor: Optional[int] = None,
        method: str = "fastsam_meanpad",
        system_prompt: Optional[str] = None,
        enable_thinking: bool = False,
        timings_log_path: Optional[str] = None,
        **method_kwargs,
    ) -> None:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        assert self._batch_size == 1, "Pruned wrapper supports batch_size=1 only."

        # Upstream-aligned Qwen3_VL knobs -- see eval/models/qwen35_4b.py
        # for full rationale.  Default off so existing sweep results are
        # unaffected.
        self.system_prompt = system_prompt
        self.enable_thinking = _parse_bool(enable_thinking)
        self.max_frames_num = int(max_frames_num)
        self.max_pixels = int(max_pixels)

        # Cron-driven OOM downgrade -- see qwen35_4b.py for rationale.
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

        # Decode sizing: a fixed `resolution` grid (train parity with a
        # pruner trained under m242 GeometryMode.EXACT), or a per-video
        # `geometry_mode` (`ceil32` is what M2.4 v5 trained under; `nearest32`
        # is Qwen's own policy and the v6 target). Shared with qwen35_4b and
        # qwen35_multires so benchmark and training cannot drift apart.
        _geo = resolve_decode_geometry(
            resolution, geometry_mode, where="qwen35_4b_prune"
        )
        self._resolution: Optional[tuple[int, int]] = _geo.resolution_hw
        self._geometry_mode: Optional[str] = _geo.geometry_mode
        self._geometry_fn: Optional[Callable[[int, int], tuple[int, int]]] = (
            _geo.geometry_fn
        )
        if _geo.max_pixels is not None:
            self.max_pixels = _geo.max_pixels

        # Frame policy (M2.4 v6): `fps=None` (default) reproduces the historical
        # `min(len(vr), max_frames_num)` selection exactly; setting `fps` opts
        # into the duration-derived policy `frames_at_fps` that m242 training
        # already uses. NAMED parameters, not **method_kwargs -- this signature
        # ends in **method_kwargs, which is forwarded to the pruner method, so
        # an unnamed `fps=` would either be swallowed or blow up inside the
        # method constructor rather than configuring the decode.
        self._frame_policy: FramePolicy = resolve_frame_policy(
            fps, frame_floor, cap=self.max_frames_num, where="qwen35_4b_prune"
        )

        eval_logger.info(f"Loading Qwen3.5 model: {pretrained}")
        t0 = time.time()
        self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
            pretrained,
            torch_dtype=torch.bfloat16,
            device_map=str(self._device),
            # MUST match eval/models/qwen35_4b.py. Two reasons, and the first
            # is a correctness one:
            #
            # 1. COMPARABILITY. The `dense` baseline runs qwen35_4b (FA2) while
            #    every pruned cell runs this wrapper. FA2 and SDPA are
            #    mathematically equivalent but numerically different, and in
            #    bf16 the drift compounds with sequence length until greedy
            #    decoding flips a near-tie. Measured on VideoMME at keep=1.0,
            #    where the two paths are otherwise provably identical (merged
            #    embeddings bit-equal, prompts equal, inference deterministic):
            #    69/2700 answers differed, and the rate rose with video length
            #    -- short 1.67%, medium 2.44%, long 3.56%. That is the signature
            #    of an attention-kernel mismatch, not of pruning.
            # 2. SPEED. The SDPA default falls back to math on Qwen3-VL's custom
            #    attention mask at decode time (~5x slower per iteration).
            attn_implementation="flash_attention_2",
        )
        self._model.eval()
        eval_logger.info(f"Model loaded in {time.time() - t0:.1f}s")
        from eval.attn_verify import log_attn_impl

        log_attn_impl(self._model, label="Qwen3.5")

        # Fail fast if the fastest kernels (cuDNN / FA2 / fla / causal-conv1d)
        # are not active. Without this the wrapper silently ran on SDPA for the
        # entire v5 sweep -- nothing reported it, because this wrapper was the
        # only Qwen entrypoint with no preflight. Opt out via
        # STOVE_ALLOW_SLOW_IMPL (see eval/perf_preflight.py).
        from eval.perf_preflight import assert_fast_impls

        assert_fast_impls(self._model, label="qwen35_4b_prune")

        self._processor = AutoProcessor.from_pretrained(pretrained)
        # max_pixels override: per-frame for image, scaled to total
        # spacetime budget for video.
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
        # Disable the video processor's internal fps-based frame sampler
        # -- we've already sampled to max_frames_num via decord, and the
        # internal sampler would resample to ~fps*duration frames, which
        # makes the post-processor grid_thw mismatch our keep mask.
        if hasattr(self._processor, "video_processor"):
            self._processor.video_processor.do_sample_frames = False

        self._video_token_id = self._model.config.video_token_id

        if method not in METHODS:
            raise ValueError(
                f"Unknown prune method {method!r}; available: {sorted(METHODS)}"
            )
        self._method = METHODS[method](device=self._device, **method_kwargs)

        # Optional file path to append per-sample timings as JSONL.
        # Resolution order: explicit kwarg > $STOVE_TIMINGS_LOG env var.
        if timings_log_path is None:
            timings_log_path = os.environ.get("STOVE_TIMINGS_LOG")
        self.timings_log_path = timings_log_path
        if self.timings_log_path:
            Path(self.timings_log_path).parent.mkdir(parents=True, exist_ok=True)

    @property
    def max_length(self):
        return getattr(self._model.config, "max_position_embeddings", 32768)

    def _on_timing_recorded(self, doc_id, timing: dict) -> None:
        if not self.timings_log_path:
            return
        try:
            with open(self.timings_log_path, "a") as f:
                f.write(json.dumps(timing, default=str) + "\n")
        except Exception as e:
            eval_logger.warning(f"Failed to persist timing: {e}")

    # ------------------------------------------------------------------
    # Small helpers reused inside _timed_inference
    # ------------------------------------------------------------------

    def _decode(self, video_path: str):
        """Decode a video into PIL frames plus a VideoMetadata stub.

        Returns ``(pil_frames, metadata)`` where ``metadata`` is a
        ``transformers.video_utils.VideoMetadata`` describing the
        original video (real fps, frame_indices we sampled) so the
        Qwen3-VL chat template can interleave correct per-frame
        timestamp tokens.  Without metadata the processor falls back
        to ``fps=24``, stamping every frame against a fake 5.3-second
        timeline regardless of actual clip duration -- wrong for any
        VideoMME question that references absolute time.

        Frame-directory inputs (MVBench TVQA) have no original video
        to derive fps from, so we return ``metadata=None`` and accept
        the upstream fps=24 fallback for that path.

        When ``self._resolution`` is set (the ``resolution=`` model arg),
        decode to that EXACT (H, W) grid via the shared
        ``decode_video_at_resolution`` helper -- an anisotropic stretch matching
        the pruner's fixed-grid training geometry -- instead of the native-res +
        processor-smart_resize path used when it is unset.

        WHICH frames are decoded comes from ``self._frame_policy`` in every
        branch: ``fps=None`` (default) keeps ``min(total, max_frames_num)``
        uniformly spaced, and an ``fps=`` model arg switches to the
        duration-derived policy training uses.
        """
        # Per-video geometry (ceil32 / nearest32) takes precedence: the target
        # is computed from THIS video's native size, so a heterogeneous corpus
        # is handled without forcing every clip onto one grid.
        target_fps: Optional[float] = self._frame_policy.fps
        frame_floor_n: int = self._frame_policy.frame_floor
        if self._geometry_fn is not None:
            return decode_video_with_geometry(
                video_path,
                self.max_frames_num,
                self._geometry_fn,
                fps=target_fps,
                frame_floor=frame_floor_n,
            )
        if self._resolution is not None:
            return decode_video_at_resolution(
                video_path,
                self.max_frames_num,
                self._resolution,
                fps=target_fps,
                frame_floor=frame_floor_n,
            )

        from PIL import Image
        from transformers.video_utils import VideoMetadata

        if os.path.isdir(video_path):
            frames = _load_frame_directory(
                video_path,
                self.max_frames_num,
                target_fps=target_fps,
                frame_floor=frame_floor_n,
            )
            metadata = None
        else:
            from decord import cpu, VideoReader

            vr = VideoReader(video_path, ctx=cpu(0))
            total = len(vr)
            fps_src = float(vr.get_avg_fps()) or 24.0
            # Shared selector: same index math as the resolution / geometry
            # paths above, so this native-resolution fallback cannot drift.
            indices = frame_indices(
                total,
                fps_src,
                fps=target_fps,
                cap=self.max_frames_num,
                floor=frame_floor_n,
                where="qwen35_4b_prune",
            )
            arr = vr.get_batch(indices.tolist()).asnumpy()
            frames = [Image.fromarray(f) for f in arr]
            metadata = VideoMetadata(
                total_num_frames=int(total),
                fps=fps_src,
                width=int(arr.shape[2]),
                height=int(arr.shape[1]),
                duration=float(total) / fps_src,
                video_backend="decord",
                frames_indices=indices.tolist(),
            )
        # Even-count so the (f0, f1) cube pairing has no orphan.
        if len(frames) % 2 == 1:
            frames = frames[:-1]
            if metadata is not None and metadata.frames_indices is not None:
                metadata.frames_indices = metadata.frames_indices[:-1]
        return frames, metadata

    def _build_inputs(self, pil_frames, prompt, video_metadata=None):
        user_content = [
            {"type": "video", "video": pil_frames},
            {"type": "text", "text": prompt},
        ]
        messages: list[dict[str, Any]] = []
        if self.system_prompt is not None:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_content})
        # ``video_metadata`` MUST go through ``processor_kwargs``, NOT
        # inside the message content dict.  The chat-template content
        # extractor only pulls ``image/url/path/video/base64`` keys out
        # of content blocks; anything else placed there is rendered as
        # JSON garbage into the prompt and never reaches
        # ``replace_video_token``, triggering the fps=24 fallback.
        # Confirmed empirically against transformers 5.10.1.
        processor_kwargs = {"do_sample_frames": False}
        if video_metadata is not None:
            processor_kwargs["video_metadata"] = video_metadata
        return self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=self.enable_thinking,
            processor_kwargs=processor_kwargs,
        )

    def _trim(self, inputs, group_alive):
        """Delete ``<|video_pad|>`` rows for fully-pruned 2x2 groups +
        the corresponding rows of the 3D MRoPE position_ids.
        """
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        video_mask = input_ids == self._video_token_id

        alive_flat = group_alive.view(-1).to(self._device)
        n_placeholders = video_mask.sum().item()
        assert alive_flat.numel() == n_placeholders, (
            f"alive_flat={alive_flat.numel()} vs placeholders={n_placeholders} "
            "-- processor's video grid likely doesn't match our (T, gh, gw)."
        )

        flat_keep = torch.ones_like(input_ids[0], dtype=torch.bool)
        flat_video_idx = video_mask[0].nonzero(as_tuple=False).squeeze(-1)
        flat_keep[flat_video_idx] = alive_flat
        keep = flat_keep.unsqueeze(0)

        new_input_ids = input_ids[keep].unsqueeze(0)
        new_attention_mask = attention_mask[keep].unsqueeze(0)

        video_grid_thw = inputs.get("video_grid_thw", None)
        image_grid_thw = inputs.get("image_grid_thw", None)
        proc_mm_token_type_ids: "torch.Tensor | None" = inputs.get(
            "mm_token_type_ids", None
        )
        # We synthesize mm_token_type_ids (text=0, video=2) ourselves for the
        # 3D MRoPE position IDs.  The transformers 5.10.1 Qwen3.5 processor may
        # ALSO return one (it began doing so 2026-07-08 with no version bump).
        # When it does, verify it MATCHES our synthesis before trusting the
        # position IDs -- a mismatch means diverging semantics and
        # get_rope_index would be silently wrong, so still fail loudly.
        # When it agrees (or is absent), use our
        # synthesis, i.e. the exact pre-2026-07-08 behavior.
        mm_token_type_ids: "torch.Tensor" = torch.zeros_like(  # (1, S)
            input_ids, dtype=torch.int32
        )
        mm_token_type_ids[video_mask] = 2
        if proc_mm_token_type_ids is not None:
            proc_aligned: "torch.Tensor" = (  # (1, S) int32 on input_ids' device
                proc_mm_token_type_ids.to(device=input_ids.device)
                .reshape(mm_token_type_ids.shape)
                .to(torch.int32)
            )
            assert torch.equal(proc_aligned, mm_token_type_ids), (
                "Processor-returned mm_token_type_ids disagrees with our "
                "synthesis (text=0/video=2); MRoPE position IDs would be "
                "wrong -- check the transformers version / processor config."
            )

        position_ids_full, _ = self._model.model.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        position_ids_trimmed = position_ids_full[:, keep].view(3, 1, -1)
        return new_input_ids, new_attention_mask, position_ids_trimmed

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _timed_inference(self, video_path, prompt, gen_kwargs):
        # 1. decode
        with self.timer("decode_ms"):
            pil_frames, video_metadata = self._decode(video_path)

        # 2. preprocess + 3. to_gpu
        with self.timer("preprocess_video_ms"):
            inputs = self._build_inputs(pil_frames, prompt, video_metadata)
        with self.timer("to_gpu_ms"):
            inputs = inputs.to(self._device)

        video_grid_thw = inputs["video_grid_thw"]
        pixel_values = inputs["pixel_values_videos"].to(self._device)
        visual = self._model.model.visual

        # Count of raw post-resize patches the wrapper has at hand,
        # BEFORE the pruner runs. This is what the pruner is choosing
        # from and what would feed the dense ViT if no prune fired.
        # T x gh x gw, all from video_grid_thw.
        n_raw_patches = int(video_grid_thw.prod(dim=-1).sum().item())
        self._current_timing["pruner_in_patches_count"] = n_raw_patches

        # 4. prune (method)
        timer_proxy = _TimerProxy(self)
        with self.timer("prune_ms"):
            keep = self._method.prune(
                pil_frames=pil_frames,
                prompt=prompt,
                grid_thw=video_grid_thw,
                pixel_values=pixel_values,
                device=self._device,
                timer=timer_proxy,
            )

        # Count of patches that survived the pruner -- the row count fed
        # into the sparse ViT.
        n_kept_patches = int(keep.to(torch.bool).sum().item())
        self._current_timing["pruner_out_patches_count"] = n_kept_patches
        # Merger input = pruner output (same kept rows reach the merger
        # as ViT hidden states); recorded as its own key for symmetry
        # so downstream analysis can plot in/out per stage independently.
        self._current_timing["merger_in_patches_count"] = n_kept_patches

        # 5. vision encoder (fixed)
        with self.timer("encode_video_ms"):
            kept_hidden = encode_kept_patches(
                visual,
                pixel_values.type(visual.dtype),
                video_grid_thw,
                keep,
            )

        # 6. merge (method)
        with self.timer("merge_ms"):
            merged_embeds, group_alive = self._method.merge(
                kept_hidden=kept_hidden,
                keep_per_patch=keep,
                grid_thw=video_grid_thw,
                visual_module=visual,
                timer=timer_proxy,
            )

        # Count of post-merger tokens fed to the LLM prefill -- one per
        # 2x2 spatial group that survived merging. Equals merged_embeds
        # row count, which is also group_alive.sum().
        n_merged_tokens = int(merged_embeds.shape[0])
        self._current_timing["merger_out_tokens_count"] = n_merged_tokens

        # Save the per-(cube, 2x2-group) keep layout as a packed-bytes
        # hex string. Shape = (grid_t, gh_groups, gw_groups). At
        # 128F/448px this is ~1 KB packed; at 512F/896px ~16 KB.
        # Decoder:
        #   import numpy as np
        #   shape = obj["group_alive_shape"]
        #   raw = bytes.fromhex(obj["group_alive_packed_hex"])
        #   bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
        #   mask = bits[: int(np.prod(shape))].reshape(shape).astype(bool)
        ga_np = group_alive.detach().cpu().to(torch.bool).numpy()
        packed = np.packbits(ga_np.astype(np.uint8).reshape(-1))
        self._current_timing["group_alive_shape"] = list(ga_np.shape)
        self._current_timing["group_alive_packed_hex"] = packed.tobytes().hex()

        # 7. trim
        input_ids_t, attention_mask_t, position_ids_t = self._trim(inputs, group_alive)

        # 8. post_project: embed_tokens + dtype cast + masked_scatter splice.
        # Prune-side analogue of Qwen3_5Model's inline fusion; runs
        # outside generate() since we pre-build inputs_embeds.
        with self.timer("post_project_ms"):
            inputs_embeds = self._model.model.get_input_embeddings()(input_ids_t)
            video_slot_mask = input_ids_t == self._video_token_id
            inputs_embeds = inputs_embeds.to(merged_embeds.dtype)
            full_mask = video_slot_mask.unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                full_mask, merged_embeds.to(inputs_embeds.dtype)
            )

        # 9. generate -- max-tokens + sampling knobs.
        max_new_tokens = gen_kwargs.get("max_new_tokens", self.max_new_tokens_default)
        if self.enable_thinking:
            # videomme yaml's 16 is not enough for a thinking trace.
            max_new_tokens = 1024
        do_sample = gen_kwargs.get("do_sample", False)
        temperature = gen_kwargs.get("temperature", 0)
        if temperature == 0:
            do_sample = False
        num_beams = gen_kwargs.get("num_beams", 1)

        # ``generate_total_ms`` covers only the LLM-side work (prefill
        # + decode + GenerationMixin loop overhead), since vision/merger
        # ran earlier in the wrapper.  The canonical residual is then
        # derived as ``generate_total_ms - (prefill_ms + answer_ms)``.
        with self.timer("generate_total_ms"):
            generated_ids = self._model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask_t,
                position_ids=position_ids_t,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                num_beams=num_beams,
                **({"temperature": temperature} if do_sample else {}),
            )

        # 10. batch_decode -- when generating with inputs_embeds,
        # generate returns only the new tokens (no input prefix).
        text_output = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        if self.enable_thinking:
            _, sep, remainder = text_output.partition("</think>")
            if sep:
                text_output = remainder.strip()

        return text_output

    def _setup_timing_hooks(self) -> None:
        # Canonical 5-bucket scheme adapted to the prune control flow:
        # we drive ``patch_embed`` / blocks / ``merger`` ourselves
        # rather than letting ``visual.forward`` orchestrate them, so
        # hook each sub-module individually.  ``language_model`` is
        # split into ``prefill_ms`` / ``answer_ms``.  See
        # :func:`install_qwen35_prune_canonical_hooks` for the layout.
        install_qwen35_prune_canonical_hooks(self, self._model)

    def _finalize_timing(self) -> None:
        derive_qwen35_prune_canonical_residuals(self)
