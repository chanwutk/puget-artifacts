"""Run Puget and build thumbnail and retained patch scales."""

import torch

from puget.checkpoints import load_pruner
from puget.model import TemporalPrunerBatch, tokenize_prompt
from puget.topk import stable_frame_global_topk

from ._pruner_pixels import (
    _normalize_siglip2_uint8, _pack_naflex_batch,
    resize_uint8_bilinear, stage_rgb_frames,
)
from .context_clamp import clamp_keep_to_context
from .geom import ScaleSpec, coarse_scale_spec


def _frame_timestamps(
    metadata: object, frame_count: int, device: torch.device
) -> torch.Tensor:
    """Convert exact decoder indices and source FPS to physical seconds.

    Args:
        metadata (object): Transformers ``VideoMetadata`` from shared decoding.
        frame_count (int): Number of decoded frames presented to the pruner.
        device (torch.device): Scoring device.

    Returns:
        torch.Tensor: Decoder-clock seconds shaped ``(1, F)``.

    Raises:
        RuntimeError: Metadata lacks the exact sampled indices or source FPS.
    """
    indices_value: object = getattr(metadata, "frames_indices", None)
    fps_value: object = getattr(metadata, "fps", None)
    if (
        not isinstance(indices_value, list)
        or len(indices_value) != frame_count
        or any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in indices_value
        )
        or isinstance(fps_value, bool)
        or not isinstance(fps_value, (int, float))
        or float(fps_value) <= 0.0
    ):
        raise RuntimeError("M6.3 requires exact decoder frame indices and source FPS")
    indices: torch.Tensor = torch.tensor(  # (F,)
        indices_value,
        dtype=torch.float32,
        device=device,
    )
    return (indices / float(fps_value)).unsqueeze(0)  # (1,F)


class PatchPruner:
    def __init__(self, device, keep_ratio, timer, checkpoint=None):
        self.device = device
        self.keep_ratio = keep_ratio
        self.timer = timer
        self.model, self.tokenizer = load_pruner("temporal-pft", local_dir=checkpoint, device=device)

    def plan_scales(self, frames, prompt, video_grid, metadata):
        cubes, raw_h, raw_w = video_grid[0].tolist()
        gh, gw = raw_h // 2, raw_w // 2
        height, width = 32 * gh, 32 * gw
        if len(frames) != 2 * cubes or any(frame.size != (width, height) for frame in frames):
            raise ValueError("Decoded RGB frames must match Qwen's two-frame patch grid")
        coarse = coarse_scale_spec(height, width, 2, gh, gw)
        ids, text_mask = tokenize_prompt(self.tokenizer, prompt)
        with self.timer("prune_ms"), self.timer("prune_total_ms"):
            with self.timer("m41_vision_h2d_ms"):
                pixels = stage_rgb_frames(frames, self.device)
            with self.timer("m41_frame_prep_ms"):
                pixels = resize_uint8_bilinear(pixels, (height // 2, width // 2))
                patches = _pack_naflex_batch(_normalize_siglip2_uint8(pixels)).unsqueeze(0)
                patch_mask = torch.ones(patches.shape[:3], dtype=torch.bool, device=self.device)
                shapes = torch.tensor((gh, gw), device=self.device).expand(1, len(frames), 2).contiguous()
            batch = TemporalPrunerBatch(
                vision_inputs=patches,
                text_inputs=ids.unsqueeze(0).to(self.device),
                patch_mask=patch_mask,
                frame_timestamps=_frame_timestamps(metadata, len(frames), self.device),
                spatial_shapes=shapes,
                text_attention_mask=text_mask.unsqueeze(0).to(self.device),
            )
            output = self.model(batch)
        logits = output.joint_logits[0].float().reshape(cubes, gh, gw)
        valid = (output.patch_mask[0] & output.valid_cube_mask[0, :, None]).reshape_as(logits)
        keep = stable_frame_global_topk(logits.masked_fill(~valid, -torch.inf), self.keep_ratio) & valid
        self.last_clamp = clamp_keep_to_context(
            logits, keep, coarse_tokens=cubes * coarse.scale_grid[0] * coarse.scale_grid[1],
        )
        fine = ScaleSpec(
            resize_ops=None, keep=self.last_clamp.mask, all_kept=False,
            scale_grid=(gh, gw), finest=(gh, gw),
        )
        return [coarse, fine]
