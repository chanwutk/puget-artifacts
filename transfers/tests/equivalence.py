"""Compare the converted weights with the original expr scorer."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

from puget.model import TemporalPrunerBatch as CurrentBatch

from ..load import load_pruner
from ..paths import LEGACY_SOURCE


def assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor, *, label: str) -> None:
    """Compare native tensor bytes, including the sign bit of zero."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{label} shape or dtype differs: {actual.shape}/{actual.dtype} "
            f"vs {expected.shape}/{expected.dtype}"
        )
    actual_bytes = actual.reshape(-1).contiguous().view(torch.uint8)
    expected_bytes = expected.reshape(-1).contiguous().view(torch.uint8)
    if not torch.equal(actual_bytes, expected_bytes):
        raise AssertionError(f"{label} has different tensor bytes")


def check_scores(name, converted, original_state, device="cpu"):
    expr = LEGACY_SOURCE
    sys.path[:0] = [str(expr), str(expr / "exprs/M4.9.1_model_designs")]
    from m491 import load_model
    from stove.pruner import NaFlexVisionInputs
    from stove.temporal_pruner._m41 import (
        M41PatchScoreHead, M41SpatialPrunerAdapter, M41TemporalPromptEncoder,
        _split_text_encoder,
    )
    from stove.temporal_pruner._model import SpatialEncoding, TemporalPrunerBatch
    from stove.temporal_pruner._scorer_fusion import ScorerFusionTrainingPruner
    from stove.temporal_pruner._separate_product import SeparateProductPruner

    class RawAdapter(M41SpatialPrunerAdapter):
        def encode_vision(self, batch):
            raw = super().encode_vision(batch).original_patches.to(torch.bfloat16)
            return SpatialEncoding(raw, raw)

    base = load_model("text_so400m").eval()
    if name == "spatial":
        base.head.load_state_dict(
            {key.removeprefix("head."): value for key, value in original_state.items()},
            strict=True,
        )
        legacy = base.to(device)
    else:
        prefix, tail = _split_text_encoder(base)
        adapter = RawAdapter(base, prefix)
        adapter.assume_no_patch_padding = True
        source = ScorerFusionTrainingPruner(
            adapter=adapter, text_tail=tail,
            spatial_head=M41PatchScoreHead(base.head.score_head),
            temporal_prompt=M41TemporalPromptEncoder(adapter.head),
        )
        missing, unexpected = source.load_state_dict(original_state, strict=False)
        expected = {key for key in source.state_dict()
                    if key.startswith(("adapter.vision_encoder.", "adapter.text_encoder."))
                    and key not in original_state}
        if set(missing) != expected or unexpected:
            raise AssertionError(f"Original scorer coverage differs: {missing}, {unexpected}")
        legacy = SeparateProductPruner(source).to(device).eval()
        del base

    generator = torch.Generator().manual_seed(613)
    cases = []
    for frames, height, width in ((2, 2, 2), (4, 2, 3)):
        patches = height * width
        cases.append(TemporalPrunerBatch(
            vision_inputs=torch.randn(1, frames, patches, 768, generator=generator).to(device),
            text_inputs=torch.arange(64, device=device).view(1, 1, 64),
            patch_mask=torch.ones(1, frames, patches, dtype=torch.bool, device=device),
            frame_timestamps=torch.arange(frames, device=device, dtype=torch.float32)[None] * 0.75,
            spatial_shapes=torch.tensor([height, width], device=device).repeat(1, frames, 1),
            text_attention_mask=(torch.arange(64, device=device) < 8).view(1, 1, 64),
        ))

    outputs = []
    with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        for batch in cases:
            if name == "spatial":
                vision = NaFlexVisionInputs(batch.vision_inputs[0], batch.patch_mask[0],
                                           batch.spatial_shapes[0])
                frames = legacy(vision, batch.text_inputs, batch.text_attention_mask)
                shape = (1, -1, 2, frames.shape[-1])
                outputs.append((frames, None, frames.float().reshape(shape).mean(2),
                                batch.patch_mask.reshape(shape).all(2)))
            else:
                frames = legacy.frame_logits(batch)
                joint = legacy(batch)
                outputs.append((frames.spatial_logits[0], frames.temporal_logits,
                                joint.joint_logits, joint.patch_mask))
    del legacy
    if name != "spatial":
        del source, adapter, tail, prefix
    else:
        del base
    gc.collect()

    current, _ = load_pruner(name, local_dir=converted, device=device)
    errors = {"spatial": 0., "temporal": 0., "joint": 0.}
    with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        for batch, (spatial, temporal, joint, mask) in zip(cases, outputs, strict=True):
            current_batch = CurrentBatch(**vars(batch)).to(device)
            frames = current.frame_logits(current_batch)
            out = current(current_batch)
            assert_bit_equal(out.patch_mask, mask, label="patch mask")
            assert_bit_equal(out.valid_cube_mask, mask.any(dim=-1), label="cube mask")
            values = [("spatial", frames.spatial_logits[0], spatial),
                      ("joint", out.joint_logits, joint)]
            if temporal is None:
                assert frames.temporal_logits is None
            else:
                values.append(("temporal", frames.temporal_logits, temporal))
            for head, actual, expected in values:
                if not torch.isfinite(actual).all():
                    raise AssertionError(f"{head} produced non-finite scores")
                assert_bit_equal(actual, expected, label=head)
                errors[head] = max(errors[head], float((actual.float() - expected.float()).abs().max()))
    return {"cases": len(cases), "dtype": "bfloat16 autocast", "device": device,
            "bitwise_equal": True, "max_absolute_logit_error": errors}
