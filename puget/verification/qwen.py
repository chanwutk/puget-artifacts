"""Verify a Puget fine mask with frozen Qwen3.5 and an always-kept coarse tier."""

import math
import re

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ._packing import build_position_ids, gather_merged_by_order, plan_multires_tokens, rebuild_input_ids
from ._vision import encode_all_patches, encode_kept_patches

MODEL_ID = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MAX_VISUAL_TOKENS = 249036


def pack_video(base_ids, pad_id, masks, merged):
    cubes, height, width = masks[-1].shape
    grids = np.array([mask.shape[1:] for mask in masks], dtype=np.int64)
    fine = np.tile((height, width), (len(masks), 1))
    plan = plan_multires_tokens(grids, masks, fine, height, width)
    run_lengths = np.full(cubes, height * width, dtype=np.int64)
    ids = rebuild_input_ids(base_ids, pad_id, plan.cube_counts, run_lengths)
    positions = build_position_ids(
        ids, pad_id, plan.hw, plan.cube_counts, np.full(cubes, max(height, width)),
        base_ids_row=base_ids, base_run_lens=run_lengths,
    )
    stream = gather_merged_by_order(merged, plan.order, merged[0].shape[-1])
    return ids, positions, stream


class QwenVerifier:
    def __init__(self, device, attention="sdpa"):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=torch.bfloat16, attn_implementation=attention,
        ).to(device).requires_grad_(False).eval()
        self.row = None
        self.prepared = None

    def _prepare(self, row, frames, coarse_m):
        processor = self.processor
        tokenizer = processor.tokenizer
        device = self.device
        height, width = row["grid"]
        cubes = len(frames) // 2
        fitted = [Image.fromarray(frame).resize((32 * width, 32 * height), Image.Resampling.BICUBIC)
                  for frame in frames]
        video = processor.video_processor(
            [[fitted]], do_sample_frames=False, do_resize=False, do_convert_rgb=False,
            return_metadata=True, return_tensors="pt",
            video_metadata={
                "total_num_frames": len(frames), "fps": 1., "frames_indices": list(range(len(frames))),
                "width": 32 * width, "height": 32 * height, "duration": float(len(frames)),
            },
        )
        grid = video["video_grid_thw"].to(device)
        if grid[0].tolist() != [cubes, 2 * height, 2 * width]:
            raise ValueError("Qwen fine patch grid differs from the selected frames")
        pixels = video["pixel_values_videos"].to(device=device, dtype=torch.bfloat16)
        pair_times = iter((left + right) / 2 for left, right in zip(
            row["timestamps"][::2], row["timestamps"][1::2], strict=True
        ))
        replacement = processor.replace_video_token(video, video_idx=0)
        time_format = r"<\d+\.\d seconds>"
        if len(re.findall(time_format, replacement)) != cubes:
            raise ValueError("Qwen temporal placeholder count differs from the sampled clock")
        replacement = re.sub(time_format, lambda _: f"<{next(pair_times):.1f} seconds>", replacement)

        prompt = row.get("question_with_choices", row["question"])
        rendered = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video", "video": fitted}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        expanded, _ = processor.get_text_with_replacements([rendered], videos_replacements=[replacement])
        bos = tokenizer.bos_token
        kwargs = {"add_special_tokens": False} if bos and rendered.startswith(bos) else {}
        tokens = processor(text=expanded, return_tensors="pt", **kwargs)["input_ids"][0].tolist()
        choice_labels = tuple(row["choices"])
        option_ids = [tokenizer(label, add_special_tokens=False).input_ids for label in choice_labels]
        if any(len(ids) != 1 for ids in option_ids) or len(set(ids[0] for ids in option_ids)) != len(option_ids):
            raise ValueError("Qwen choice labels must map to distinct single tokens")
        option_ids = [ids[0] for ids in option_ids]
        tokens.extend((option_ids[choice_labels.index(row["answer"])], tokenizer.convert_tokens_to_ids("<|im_end|>")))

        coarse_height = math.ceil(height / 8) * (coarse_m // 2)
        coarse_width = math.ceil(width / 8) * (coarse_m // 2)
        if not (1 <= coarse_height <= height and 1 <= coarse_width <= width):
            raise ValueError("Coarse grid must fit inside the fine grid")
        if cubes * (height * width + coarse_height * coarse_width) > MAX_VISUAL_TOKENS:
            raise ValueError("Dense video exceeds the verifier's visual token budget")
        coarse_pixels = []
        for start in range(0, len(fitted), 64):
            chunk = torch.from_numpy(np.stack(fitted[start:start + 64])).permute(0, 3, 1, 2)
            resized = F.interpolate(
                chunk.to(device=device, dtype=torch.float32), (coarse_height * 32, coarse_width * 32),
                mode="bilinear", align_corners=False, antialias=True,
            ).round().clamp_(0, 255)
            values = processor.video_processor(
                videos=[resized], do_resize=False, do_sample_frames=False,
                do_convert_rgb=False, return_tensors="pt", device=device,
            )
            coarse_pixels.append(values["pixel_values_videos"].to(device=device, dtype=torch.bfloat16))
        coarse_grid = torch.tensor([[cubes, coarse_height * 2, coarse_width * 2]], device=device)
        visual = self.qwen.model.visual
        coarse_hidden = encode_all_patches(visual, torch.cat(coarse_pixels), coarse_grid)
        coarse = visual.merger(coarse_hidden)
        coarse_mask = np.ones((cubes, coarse_height, coarse_width), dtype=bool)
        return np.asarray(tokens, dtype=np.int64), pixels, grid, choice_labels, option_ids, coarse, coarse_mask

    @torch.inference_mode()
    def __call__(self, *, row, frames, fine_mask, coarse_m):
        if self.row is not row:
            self.prepared = self._prepare(row, frames, coarse_m)
            self.row = row
        tokens, pixels, grid, labels, option_ids, coarse, coarse_mask = self.prepared
        if fine_mask.shape != (coarse_mask.shape[0], *row["grid"]):
            raise ValueError("Fine mask shape differs from the video grid")
        visual = self.qwen.model.visual
        keep = fine_mask.to(self.device).flatten().repeat_interleave(4)
        if bool(keep.any()):
            fine = visual.merger(encode_kept_patches(visual, pixels, grid, keep))
        else:
            fine = coarse.new_empty(0, coarse.shape[-1])
        pad_id = self.qwen.config.video_token_id
        token_ids, positions, stream = pack_video(tokens, pad_id, [coarse_mask, fine_mask.cpu().numpy()], [coarse, fine])
        ids = torch.from_numpy(token_ids).to(self.device)[None]
        embeds = self.qwen.model.get_input_embeddings()(ids)
        embeds[ids == pad_id] = stream.to(embeds.dtype)
        hidden = self.qwen.model(inputs_embeds=embeds, attention_mask=torch.ones_like(ids),
                                 position_ids=positions.to(self.device), use_cache=False).last_hidden_state
        logits = self.qwen.lm_head(hidden[0, -3:-2])[0].float()
        return labels[logits[option_ids].argmax().item()]
