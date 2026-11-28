"""Wire video decoding, Puget, sparse Qwen vision encoding, and generation."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, TYPE_CHECKING, TypeGuard, TypedDict, cast
from unittest.mock import patch

import numpy as np
import torch
from loguru import logger as eval_logger
from PIL import Image as _PILImage
from transformers.feature_extraction_utils import BatchFeature
from transformers.modeling_outputs import CausalLMOutputWithPast

from eval.models._base import EvalModel
from eval.models._video_decode import (
    decode_video_at_resolution, NATIVE_PIL_BICUBIC_RESIZE, open_video_reader,
    resolve_decode_geometry, resolve_frame_policy, FRAME_DIR_ASSUMED_FPS,
)
from eval.models.multires import geom
from eval.models.multires.encode import encode_scales
from eval.models.multires.pack import PackedScales, plan_and_gather
from eval.models.multires.patchify import frames_to_gpu
from eval.models.multires.pruner import PatchPruner

if TYPE_CHECKING:
    from transformers.generation.utils import GenerateDecoderOnlyOutput

QWEN_MODEL = "Qwen/Qwen3.5-9B"
QWEN_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


class Qwen35VideoInputs(TypedDict):
    """The processor outputs ``_build_inputs`` returns, moved to the model device.

    ``apply_chat_template(return_dict=True, return_tensors="pt")`` returns a
    transformers ``BatchFeature`` (a ``dict`` subclass) carrying more keys than
    this -- notably ``attention_mask``, which the adapter ignores (it builds its
    own all-ones mask). Only these three keys are read downstream, so the return
    is typed as exactly them. (Because the runtime object is a ``BatchFeature``,
    ``_build_inputs`` does its own device move -- callers must not ``.to()`` the
    bundle; a ``TypedDict`` has no ``.to()``.)
    """

    input_ids: "torch.Tensor"  # (1, S) prompt ids incl. <|video_pad|> slots
    pixel_values_videos: "torch.Tensor"  # (P_full, 1536) raw patch features
    video_grid_thw: "torch.Tensor"  # (1, 3) [grid_t, grid_h, grid_w] @ base res


def is_qwen35_video_inputs(obj: object) -> TypeGuard[Qwen35VideoInputs]:
    """Runtime check that a processor build carries the three keys we consume.

    A ``TypedDict`` has no runtime identity to ``isinstance`` against, so this
    is how the untyped HF build gets narrowed without a blind ``cast``: a
    missing key fails at the boundary instead of as a ``KeyError`` inside
    ``_pack``. Extra keys (``attention_mask``, ...) are fine -- the TypedDict is
    the subset read downstream, not the whole payload.

    Args:
        obj (object): candidate processor output, typically a ``BatchFeature``.

    Returns:
        TypeGuard[Qwen35VideoInputs]: True iff ``obj`` is a mapping whose
        ``input_ids`` / ``pixel_values_videos`` / ``video_grid_thw`` are all
        tensors.
    """
    if not isinstance(obj, Mapping):
        return False
    return all(
        isinstance(obj.get(k), torch.Tensor)
        for k in ("input_ids", "pixel_values_videos", "video_grid_thw")
    )


class MultiResTokenMetrics(NamedTuple):
    """Packed-stream token counts split by tier, plus the budget-axis keep.

    Attributes:
        fine (int): Tokens emitted by the FINEST scale (the pruned tier).
        coarse (int): Tokens emitted by every scale below the finest -- the
            always-kept coarse tier(s). ``0`` for a finest-only stream.
        total (int): ``fine + coarse``; equals the packed stream length ``N``.
        keep_ratio_budget (float): ``total / (L * (gh*gw + coarse_cells))`` --
            what fraction of the DENSE multi-scale grid actually got spent.
    """

    fine: int
    coarse: int
    total: int
    keep_ratio_budget: float


def scale_token_metrics(
    scale_ids: np.ndarray,  # (N,) int scale index per packed token
    scale_grids: np.ndarray,  # (S, 2) int; per scale (Rk, Ck), coarse -> fine
    *,
    grid_t: int,
    gh: int,
    gw: int,
) -> MultiResTokenMetrics:
    """Split a packed multi-res stream's token count by tier.

    ``merger_out_tokens_count`` (the only count this wrapper used to emit)
    CONFLATES the coarse and fine tiers, so an ``m=2`` cell cannot be plotted
    at matched tokens against a finest-only one -- which is the entire point of
    v6's m=2 arm (PLAN_v6.md 3.4: the coarse tokens "are genuinely kept and
    genuinely spent", so they belong in the numerator of the token axis but not
    in the reward's). This is the split.

    The finest scale is LAST: backends emit specs coarse->fine (see
    ``backends.QformerBackend.plan_scales``, which returns
    ``[coarse_spec, fine_spec]``), and ``encode_scales`` preserves that order
    into ``ScaleBundle.scale_grids``. Everything before the last index is
    always-kept context, so summing them generalises to the 4-scale AutoGaze
    backend without special-casing the 2-scale qformer one.

    Pure numpy on purpose -- no torch, no ``self`` -- so the arithmetic is
    testable without importing this module's lmms-eval dependency chain.

    Args:
        scale_ids (np.ndarray): ``(N,)`` scale index per packed token
            (``MultiResPlan.scale_ids``, i.e. ``PackedScales.order[:, 0]``).
        scale_grids (np.ndarray): ``(S, 2)`` per-scale whole-frame merged grid,
            coarse->fine (``ScaleBundle.scale_grids``). Its length is ``S``,
            which is what ``minlength`` needs so an EMPTY tier still counts 0
            rather than shortening the histogram.
        grid_t (int): Number of cubes ``L``.
        gh (int): Dense finest merged rows per frame (``grid_h // 2``).
        gw (int): Dense finest merged cols per frame (``grid_w // 2``).

    Returns:
        MultiResTokenMetrics: Per-tier counts and the dense-relative keep.

    Raises:
        ValueError: If ``scale_grids`` is empty -- there is then no finest
            scale, so "fine vs coarse" is undefined and a silent 0 would be
            indistinguishable from a fully-pruned stream.
    """
    num_scales: int = int(len(scale_grids))
    if num_scales < 1:
        raise ValueError("scale_token_metrics needs at least one scale")
    counts: np.ndarray = np.bincount(  # (S,)
        np.asarray(scale_ids, dtype=np.int64).reshape(-1), minlength=num_scales
    )
    fine: int = int(counts[-1])
    coarse: int = int(counts[:-1].sum())
    # Denominator = the DENSE multi-scale grid: every finest cell plus every
    # coarse cell, per cube. Deliberately NOT `total`-relative and not
    # fine-only -- reporting fine-only would credit the m=2 arm for accuracy
    # bought with tokens it never paid for (PLAN_v6.md 3.4).
    coarse_cells: int = int(sum(int(r) * int(c) for r, c in scale_grids[:-1]))
    dense_per_cube: int = int(gh) * int(gw) + coarse_cells
    denom: int = int(grid_t) * dense_per_cube
    return MultiResTokenMetrics(
        fine=fine,
        coarse=coarse,
        total=int(counts.sum()),
        keep_ratio_budget=(float(counts.sum()) / float(denom)) if denom > 0 else 0.0,
    )


# =====================================================================
# Scale embedding (zero-init learned granularity handle)
# =====================================================================


class PugetQwen(EvalModel):
    def _init_model(self, *, keep_ratio, checkpoint, timings, hlvid=False,
                    vision_sdpa=False, python_packing=False):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        from eval.perf_preflight import assert_fast_impls

        # The original evaluator enabled TF32 when registering its Qwen models.
        torch.backends.cuda.matmul.allow_tf32 = True

        self.max_frames_num = 512
        self.max_pixels = 1099511627776
        self.system_prompt = None
        self.enable_thinking = False
        self._geometry_fn = resolve_decode_geometry(
            None, "nearest32", where="puget", source_cap="2560x1440" if hlvid else None,
        ).geometry_fn
        self._frame_policy = resolve_frame_policy(1, 64, cap=512, where="puget", frame_divisor=2)
        self._geom = geom
        if not python_packing:
            from eval.models.multires.c import geom as compiled_geom

            self._geom = compiled_geom

        self._model = Qwen3_5ForConditionalGeneration.from_pretrained(
            QWEN_MODEL, revision=QWEN_REVISION, torch_dtype=torch.bfloat16,
            device_map=str(self._device), attn_implementation="flash_attention_2",
        ).eval()
        if vision_sdpa:
            self._model.config.vision_config._attn_implementation = "sdpa"
        assert_fast_impls(self._model, label="puget")
        self._processor = AutoProcessor.from_pretrained(QWEN_MODEL, revision=QWEN_REVISION)
        self._processor.video_processor.do_sample_frames = False
        self._video_token_id = self._model.config.video_token_id
        self._llm_hidden = self._model.model.get_input_embeddings().embedding_dim
        self._backend = PatchPruner(self._device, keep_ratio, self.timer, checkpoint)
        self.timings_log_path = timings

    def _decode(self, video_path):
        if os.path.isdir(video_path):
            first = sorted(
                path for path in Path(video_path).iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )[0]
            with _PILImage.open(first) as frame:
                src_h, src_w = frame.height, frame.width
        else:
            reader = open_video_reader(video_path)
            src_h, src_w = reader[0].shape[:2]
            del reader
        return decode_video_at_resolution(
            video_path, self.max_frames_num, self._geometry_fn(int(src_h), int(src_w)),
            fps=self._frame_policy.fps, frame_floor=self._frame_policy.frame_floor,
            frame_divisor=self._frame_policy.divisor, decode_resize_mode=NATIVE_PIL_BICUBIC_RESIZE,
        )

    @property
    def max_length(self) -> "int":
        return getattr(self._model.config, "max_position_embeddings", 32768)

    def _record_metric(self, key: str, value: float) -> None:
        """Record one non-timing scalar into this sample's timing row.

        The prune wrapper reaches its equivalent through ``_TimerProxy.record``
        (``qwen35_prune/_wrapper_base.py``), but that proxy exists only there --
        ``EvalModel.timer`` is a bare context manager with no ``.record``, and
        this wrapper hands ``self.timer`` straight to the backends. So the
        write goes to ``_current_timing`` directly, exactly as
        ``merger_out_tokens_count`` already does. ``_base.generate_until``
        copies that dict verbatim into the per-doc row (and salvages it even
        when inference then fails), so anything written here reaches
        ``$STOVE_TIMINGS_LOG``.

        Args:
            key (str): Metric name as it will appear in the timings row.
            value (float): The value; assigned, not accumulated (one write per
                doc, and the dict is reset per doc).

        Returns:
            None.
        """
        self._current_timing[key] = value

    def _on_timing_recorded(self, doc_id: "Any", timing: "dict[str, Any]") -> "None":
        if not self.timings_log_path:
            return
        try:
            with open(self.timings_log_path, self.timings_log_mode()) as f:
                f.write(json.dumps(timing, default=str) + "\n")
        except Exception as e:
            eval_logger.warning(f"Failed to persist timing: {e}")

    def _finalize_timing(self) -> None:
        """Derive packing overhead after the shared timing hooks are flushed.

        Returns:
            None.
        """
        # pack_overhead_ms = whole _pack minus the raw gaze round-trip
        # (prune_total_ms) -- i.e. tiling + per-scale encode + plan + gather
        # + splice. keep_total leaves pack_total_ms reportable; allow_negative
        # surfaces any measurement-scope mistake instead of hiding it.
        self._derive_residual(
            "pack_overhead_ms",
            "pack_total_ms",
            ("prune_total_ms",),
            keep_total=True,
            allow_negative=True,
        )

    # ------------------------------------------------------------------

    def _build_inputs(
        self,
        pil_frames: list[_PILImage.Image],
        prompt: str,
        video_metadata: Any = None,
        longest_edge: int | None = None,
    ) -> "Qwen35VideoInputs":
        """apply_chat_template; ``longest_edge`` overrides the video
        processor's pixel cap for this call (restored after). The result is
        moved to the model device before returning."""
        vp: "Any" = getattr(self._processor, "video_processor", None)
        saved: "Any" = None
        if vp is not None and longest_edge is not None:
            saved = vp.size.get("longest_edge")
            vp.size["longest_edge"] = int(longest_edge)
        try:
            user_content: "list[dict[str, Any]]" = [
                {"type": "video", "video": pil_frames},
                {"type": "text", "text": prompt},
            ]
            messages: "list[dict[str, Any]]" = []
            if self.system_prompt is not None:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": user_content})
            processor_kwargs: "dict[str, Any]" = {"do_sample_frames": False}
            if video_metadata is not None:
                processor_kwargs["video_metadata"] = video_metadata
            # apply_chat_template -> BatchFeature (dict subclass); HF's ``str``
            # return annotation only holds for ``tokenize=False``, so check it.
            # Move to the model device here so callers get an on-device
            # Qwen35VideoInputs and never .to() the whole bundle themselves.
            built: object = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=self.enable_thinking,
                processor_kwargs=processor_kwargs,
            )
            assert isinstance(built, BatchFeature), (
                "apply_chat_template(tokenize=True, return_dict=True) should "
                f"return a BatchFeature, got {type(built).__name__}"
            )
            moved = built.to(self._device)
            assert is_qwen35_video_inputs(moved), (
                "processor build is missing a tensor this adapter consumes; "
                f"got keys {sorted(built.keys())}"
            )
            return moved
        finally:
            if vp is not None and longest_edge is not None:
                vp.size["longest_edge"] = saved

    def _encode_specs(self, frames, base_inputs, specs):
        def encode_timer(key):
            # Count slicing/casting already-uploaded pixels as encoder work.
            return self.timer("encode_stage_ms" if key == "stage_ms" else key)

        return encode_scales(
            frames, specs, base_inputs["pixel_values_videos"], base_inputs["video_grid_thw"],
            visual=self._model.model.visual, video_processor=self._processor.video_processor,
            device=self._device, llm_hidden=self._llm_hidden, dtype=self._model.dtype,
            timer=encode_timer,
        )

    def _pack(
        self,
        frames: "list[_PILImage.Image]",
        prompt: "str",
        base_inputs: "Qwen35VideoInputs",
        metadata: Any,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]":
        """Run backend encode + shared packer -> (inputs_embeds, attn, pos_ids,
        input_ids, token_count)."""
        video_grid_thw: "torch.Tensor" = base_inputs["video_grid_thw"]  # (1, 3)
        grid_t: "int" = int(video_grid_thw[0, 0])
        grid_h: "int" = int(video_grid_thw[0, 1])
        grid_w: "int" = int(video_grid_thw[0, 2])
        gh, gw = grid_h // 2, grid_w // 2

        specs = self._backend.plan_scales(frames, prompt, video_grid_thw, metadata)
        fine_keep = specs[-1].keep
        self._record_metric("pruner_keep_ratio_groups", float(fine_keep.float().mean().item()))

        with self.timer("stage_ms"):
            enc_frames = frames_to_gpu(frames, self._device, dtype=torch.uint8)
        bundle = self._encode_specs(enc_frames, base_inputs, specs)
        packed: "PackedScales" = plan_and_gather(
            self._geom,
            bundle,
            base_inputs["input_ids"][0],  # (S_base,)
            grid_t=grid_t,
            gh=gh,
            gw=gw,
            video_token_id=self._video_token_id,
            llm_hidden=self._llm_hidden,
            device=self._device,
        )
        order: "np.ndarray" = packed.order  # (N, 2) int
        gathered: "torch.Tensor" = packed.gathered  # (N, llm_hidden)

        # 4b. Per-tier token accounting (M2.4 v6). ``merger_out_tokens_count``
        #     (recorded by _timed_inference) is the SUM over tiers, so on its
        #     own an m=2 cell cannot be placed on a matched-token axis against a
        #     finest-only one -- which is what the m=2 arm exists to measure.
        #     ``order[:, 0]`` is element-identical to ``MultiResPlan.scale_ids``
        #     (geom.plan_multires_tokens appends the same ``s`` to both), and it
        #     is already a numpy array on the host -- using it avoids the
        #     device->host sync that reading ``packed.scale_ids`` would cost on
        #     every sample.
        tier: MultiResTokenMetrics = scale_token_metrics(
            order[:, 0],
            bundle.scale_grids,
            grid_t=grid_t,
            gh=gh,
            gw=gw,
        )
        self._record_metric("mr_fine_tokens_count", tier.fine)
        self._record_metric("mr_coarse_tokens_count", tier.coarse)
        self._record_metric("mr_total_tokens_count", tier.total)
        self._record_metric("mr_keep_ratio_budget", tier.keep_ratio_budget)

        # Context clamp, if this sample went through a clamp check at all. The
        # counts above are POST-clamp -- i.e. what was actually packed -- so
        # without these a clamped sample is indistinguishable from a genuinely
        # cheaper one.
        #
        # Recorded on the fixed-k path TOO, since M3.3 v2: the clamp is no
        # longer threshold-only. A clamped fixed-k sample packs a keep BELOW its
        # rung label, so these three are what let the report plot the rung at
        # the keep it really packed -- or drop it -- instead of trusting `k`.
        # Absent only on the occlusion arms, which are exempt because they pack
        # the full dense grid and the mask picks what to occlude, not what to
        # keep (the backend sets the record to None there).
        _clamp = self._backend.last_clamp
        if _clamp is not None:
            self._record_metric("mr_context_clamped", float(_clamp.clamped))
            self._record_metric("mr_kept_before_clamp", float(_clamp.kept_before))
            self._record_metric("mr_tokens_before_clamp", float(_clamp.tokens_before))

        new_ids_t: "torch.Tensor" = packed.input_ids  # (1, S')
        pos_ids: "torch.Tensor" = packed.position_ids  # (3, 1, S')

        # 5. embed + splice.
        attn: "torch.Tensor" = torch.ones_like(new_ids_t)  # (1, S')
        inputs_embeds: "torch.Tensor" = self._model.model.get_input_embeddings()(
            new_ids_t
        )  # (1, S', llm_hidden)
        inputs_embeds = inputs_embeds.to(gathered.dtype)
        video_slot: "torch.Tensor" = new_ids_t == self._video_token_id  # (1, S') bool
        full_mask: "torch.Tensor" = video_slot.unsqueeze(-1).expand_as(
            inputs_embeds
        )  # (1, S', llm_hidden) bool
        inputs_embeds = inputs_embeds.masked_scatter(
            full_mask, gathered.to(inputs_embeds.dtype)
        )
        return inputs_embeds, attn, pos_ids, new_ids_t, gathered.shape[0]

    @torch.inference_mode()
    def _timed_inference(
        self, video_path: str, prompt: str, gen_kwargs: dict[str, Any]
    ) -> str:
        """Generate one answer, optionally reusing the isolated TTFT prefill.

        The cached path requires batch size one, one beam, caching enabled,
        and HF 5.10's prompt-only hybrid cache. The probe token is discarded.

        Args:
            video_path (str): Video to decode and prune.
            prompt (str): Full benchmark prompt, including choices.
            gen_kwargs (dict[str, Any]): Native answer-generation settings.

        Returns:
            str: Single decoded answer.

        Raises:
            AssertionError: The probe cache includes generated tokens or its
                raw logits are unavailable.
        """
        with self.timer("decode_ms"):
            pil_frames, video_metadata = self._decode(video_path)
        with self.timer("preprocess_video_ms"):
            base_inputs: Qwen35VideoInputs = self._build_inputs(
                pil_frames,
                prompt,
                video_metadata,
                longest_edge=self.max_pixels * self.max_frames_num,
            )

        # inputs_embeds: (1, S', llm_hidden); attn: (1, S'); pos_ids: (3, 1, S')
        with self.timer("pack_total_ms"):
            (
                inputs_embeds,
                attn,
                pos_ids,
                _ids,
                n_tok,
            ) = self._pack(pil_frames, prompt, base_inputs, video_metadata)
        # Kept for continuity with every earlier sweep: this is the TOTAL over
        # tiers (== mr_total_tokens_count). The coarse/fine split and the
        # dense-relative keep are recorded separately in _pack.
        self._current_timing["merger_out_tokens_count"] = int(n_tok)

        max_new_tokens: int = gen_kwargs.get(
            "max_new_tokens", self.max_new_tokens_default
        )
        if self.enable_thinking:
            max_new_tokens = 1024
        do_sample: bool = gen_kwargs.get("do_sample", False)
        temperature: float = gen_kwargs.get("temperature", 0)
        if temperature == 0:
            do_sample = False

        # Keep the packed prompt and decoding settings identical across calls.
        gen_common: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attn,
            "position_ids": pos_ids,
            "do_sample": do_sample,
            "num_beams": gen_kwargs.get("num_beams", 1),
            # Sampling-only (HF warns if temperature rides along with
            # do_sample=False).
            **({"temperature": temperature} if do_sample else {}),
        }

        generated: torch.Tensor  # (1, T_out)
        with self.timer("generate_ttft_ms"):
            # HF returns the prompt-only cache: the emitted token has not
            # been fed back into either KV or linear-attention state.
            # https://huggingface.co/docs/transformers/main_classes/text_generation
            # pyrefly: ignore[bad-argument-type]
            probe: GenerateDecoderOnlyOutput = (
                self._model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                    max_new_tokens=1,
                    return_dict_in_generate=True,
                    output_logits=True,
                    **gen_common,
                )
            )
        assert probe.past_key_values is not None
        assert (
            probe.past_key_values.get_seq_length() == inputs_embeds.shape[1]
        ), "TTFT cache must contain the prompt only"
        assert probe.logits is not None and len(probe.logits) == 1
        raw_logits: torch.Tensor = probe.logits[0]  # (1, vocab_size)
        cached_output: CausalLMOutputWithPast = CausalLMOutputWithPast(
            # (1, 1, vocab_size); HF's dtype alias confuses pyright.
            logits=raw_logits[:, None, :],  # pyright: ignore[reportArgumentType]
            past_key_values=probe.past_key_values,
        )
        self._current_timing["prefill_ms"] = self._current_timing[
            "generate_ttft_ms"
        ]
        # Immediate EOS requires no decode forward.
        self._current_timing["answer_ms"] = 0.0
        if self.enable_timing:
            self.install_timed_hooks(self._model.model.language_model, "answer_ms")
        # HF has no public input for saved prefill logits. Override only
        # this hook; native generation handles EOS/positions/token budgets,
        # and patch restores the method even if generation fails.
        with patch.object(self._model, "_prefill", return_value=cached_output):
            with self.timer("generate_total_ms"):
                # pyrefly: ignore[bad-argument-type]
                generated = self._model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                    past_key_values=probe.past_key_values,
                    max_new_tokens=max_new_tokens,
                    **gen_common,
                )
        # The shared generate_until finally flushes/removes all timing hooks.

        # The answer call returns IDs, unlike the structured TTFT probe.
        assert isinstance(
            generated, torch.Tensor
        ), f"expected generate() to return a tensor, got {type(generated).__name__}"
        generated_ids: torch.Tensor = generated  # (1, T_out)
        # Decode-step count = tokens - 1 (the first comes from the prefill), so
        # answer_ms / (n - 1) is ms-per-token. Without it answer_ms cannot be
        # compared across samples, since output length varies 3x on MVBench.
        self._record_metric("answer_tokens_count", float(generated_ids.shape[1]))
        text_output: str = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        if self.enable_thinking:
            _, sep, remainder = text_output.partition("</think>")
            if sep:
                text_output = remainder.strip()
        return text_output
