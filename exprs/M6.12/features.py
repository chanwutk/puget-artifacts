# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract frozen V8 frame means, optionally with deployment patch logits.

Frames are stretched upward to exact 256-pixel tiles. Every tile's 64 patches
therefore covers equal frame area: an ordinary mean needs neither coverage
weights nor score-grid interpolation. Shapes use F frames, N tiles, eight
Q-Former layers, H=768 visual channels, and T<=1024 text positions of width1152.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
from eval.models.multires.tile_geom import batched_resize_and_tile, tile_fit_target
from PIL import Image
from stove.m18_scorer import M18Scorer, M18ScorerConfig
from stove.pruner._flash import (
    required_flash_attention_backend,
    required_flash_self_attention,
)
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._score_head import ScoreHead
from stove.qformer_v7._backbone import _QFormerLayerV7, QFormerBackboneV7
from stove.qformer_v7._scorer import QFormerScorerV7


class FrozenV8Features:
    """Reuse a trained V8 spatial path solely as a frozen feature producer.

    Attributes:
        model (M18Scorer): Restored frozen vision, text, bridge and spatial model.
        backbone (QFormerBackboneV7): V8's head-free K16 spatial backbone.
        layers (tuple[_QFormerLayerV7,...]): Typed spatial layers shared with backbone.
        score_head (ScoreHead): Original V8 head, used only for deployment scoring.
        device (torch.device): Model and output placement.
        dtype (torch.dtype): Native frozen computation precision, normally BF16.
    """

    def __init__(self, model: M18Scorer) -> None:
        """Freeze an already restored V8 model and its lazily built towers.

        Args:
            model (M18Scorer): V8 with all trained checkpoint subsets restored.
        Returns:
            None.
        Raises:
            ValueError: The model does not have the eight-layer V8 spatial path.
        """
        if (
            model.config.qformer_version != "v8"
            or model.config.num_qformer_layers != 8
            or not isinstance(model.scorer, QFormerScorerV7)
        ):
            raise ValueError("M6.12 requires the eight-layer V8 spatial backbone")
        model.build_vision()
        model.build_text()
        self.model: M18Scorer = model.requires_grad_(False).eval()
        self.backbone: QFormerBackboneV7 = model.scorer.backbone
        self.score_head: ScoreHead = model.scorer.score_head
        # ModuleList erases its element type; this is typing only, not a copy
        # of modules, tensor values, or their devices.
        self.layers: tuple[_QFormerLayerV7, ...] = cast(
            tuple[_QFormerLayerV7, ...], tuple(self.backbone.layers)
        )
        parameter: torch.Tensor = next(model.text_proj.parameters())  # (H,1152)
        self.device: torch.device = parameter.device
        self.dtype: torch.dtype = parameter.dtype

    @classmethod
    def load(cls, checkpoint_path: Path, device: torch.device) -> FrozenV8Features:
        """Restore the complete V8 Stage-3 checkpoint, including trained towers.

        The caller pins the checkpoint hash. Native chunk64 is a runtime policy,
        not a weight change; it preserves complete question+choices rather than
        silently truncating after64positions. HF's SDPA stays Flash-enforced.

        Args:
            checkpoint_path (Path): Selected Stage-3 epoch02 trainable.pt.
            device (torch.device): This producer's isolated CUDA device.
        Returns:
            FrozenV8Features: Fully restored, frozen, evaluation-only producer.
        Raises:
            ValueError: Checkpoint architecture differs from V8.
            OSError: Checkpoint or pretrained base resources cannot be read.
        """
        config: M18ScorerConfig = M18ScorerConfig(
            siglip_vision_id="google/siglip2-base-patch32-256",
            siglip_text_id="google/siglip-so400m-patch14-384",
            num_visual_layers=8,
            num_qformer_layers=8,
            num_qformer_heads=12,
            num_learned_queries=16,
            enable_patch_self_attn=True,
            qformer_version="v8",
            text_window_policy="chunk64",
            text_chunk_max_content_tokens=1008,
            attn_implementation="sdpa",
        )
        model: M18Scorer = M18Scorer(config, device=device, dtype=torch.bfloat16)
        # Unlike warm-start loading, this restores trained vision embeddings,
        # all retained vision blocks, and the trained text tower as well.
        model.load_trainable(checkpoint_path)
        return cls(model)

    def _prompt_queries(self, text: torch.Tensor) -> list[torch.Tensor]:
        """Prepare eight instruction-query banks once, independently of tiles.

        Args:
            text (torch.Tensor): Native full text states ``(1,T,1152)``; every
                position of each real chunk is spatial-valid, as in V8.
        Returns:
            list[torch.Tensor]: Eight post-FFN query banks ``(1,16,H)``.
        """
        projected: torch.Tensor = self.model.text_proj(text)  # (1,T,H)
        queries: torch.Tensor = self.backbone.queries(1)  # (1,16,H)
        query_states: list[torch.Tensor] = []
        for layer in self.layers:
            joined: torch.Tensor = torch.cat((queries, projected), dim=1)  # (1,16+T,H)
            normalized: torch.Tensor = layer.instruction_self_attn.layer_norm(
                joined
            )  # (1,16+T,H)
            joined = joined + layer.instruction_self_attn.dropout(
                required_flash_self_attention(
                    layer.instruction_self_attn.attn, normalized
                )
            )
            queries, projected = joined.split(
                (queries.shape[1], projected.shape[1]), dim=1
            )
            queries = layer.instruction_ffn(queries)
            if layer.text_ffn is not None:
                projected = layer.text_ffn(projected)
            query_states.append(queries)
        return query_states

    def _tile_means(
        self,
        tile_features: torch.Tensor,
        query_states: list[torch.Tensor],
        tile_chunk: int,
        spatial_logits: torch.Tensor | None = None,
        *,
        collect_means: bool = True,
    ) -> torch.Tensor | None:
        """Tap post-cross/pre-PSA patches and immediately reduce their64positions.

        Args:
            tile_features (torch.Tensor): Frozen native groups ``(N,64,H)``.
            query_states (list[torch.Tensor]): Shared eight query banks ``(1,16,H)``.
            tile_chunk (int): Positive maximum tiles per vision/spatial batch.
            spatial_logits (torch.Tensor | None): Optional FP32 output buffer
                ``(N,64)``; supplying it also executes the final refinement/head.
            collect_means (bool): Whether to collect temporal inputs; false for
                the frozen spatial-only benchmark.
        Returns:
            torch.Tensor | None: FP32 means ``(8,N,H)``, or None when omitted.
        """
        means: torch.Tensor | None = (  # (8,N,H), or absent for spatial-only
            torch.empty(
                (8, tile_features.shape[0], self.backbone.hidden_size),
                device=self.device,
                dtype=torch.float32,
            )
            if collect_means
            else None
        )
        for start in range(0, tile_features.shape[0], tile_chunk):
            groups: torch.Tensor = tile_features[start : start + tile_chunk]  # (C,64,H)
            count: int = groups.shape[0]
            for index, layer in enumerate(self.layers):
                groups = layer.group_cross_attn(
                    groups, query_states[index].expand(count, -1, -1)
                )
                if means is not None:
                    means[index, start : start + count] = groups.mean(
                        dim=1, dtype=torch.float32
                    )
                if index != 7 or spatial_logits is not None:
                    # Cache-only extraction skips the final PSA/FFN because its
                    # summary is already complete; deployment still needs them.
                    attention: PatchSelfAttn | None = layer.patch_self_attn
                    if attention is not None:
                        normalized: torch.Tensor = attention.layer_norm(
                            groups
                        )  # (C,64,H)
                        groups = groups + attention.dropout(
                            required_flash_self_attention(attention.attn, normalized)
                        )
                    groups = layer.group_ffn(groups)
            if spatial_logits is not None:
                # Deployment needs the original head after ALL eight refinements.
                # Its residual is the vision output, not the final cross-attn tap.
                spatial_logits[start : start + count] = (
                    self.score_head.forward_logits_batched(
                        groups, tile_features[start : start + count]
                    )
                )
        return means

    @torch.no_grad()
    def encode_frames(
        self,
        frames: list[Image.Image],
        target_hw: tuple[int, int],
        tile_chunk: int = 32,
    ) -> tuple[torch.Tensor, int]:
        """Encode one sampled video once for reuse across all of its questions.

        Frames share one RGB size and target_hw is their chosen base resolution.
        Native features stay on the isolated GPU until the caller finishes the
        video's question group. Pixel/vision chunks bound transient memory.

        Args:
            frames (list[Image.Image]): Already decoded, identically sized RGB frames.
            target_hw (tuple[int,int]): Base height/width, rounded up to256tiling.
            tile_chunk (int): Positive tiles per vision/spatial batch; defaults32.
        Returns:
            tuple[torch.Tensor,int]: Native groups ``(F*Nt,64,H)`` and tiles/frame.
        """
        score_hw: tuple[int, int] = tile_fit_target(*target_hw, "stretch")
        tiles_per_frame: int = (score_hw[0] // 256) * (score_hw[1] // 256)
        frames_per_chunk: int = max(1, tile_chunk // tiles_per_frame)
        tile_features: torch.Tensor = torch.empty(  # (F*Nt,64,H)
            (len(frames) * tiles_per_frame, 64, self.backbone.hidden_size),
            device=self.device,
            dtype=self.dtype,
        )
        with required_flash_attention_backend():
            for start in range(0, len(frames), frames_per_chunk):
                frame_chunk: list[Image.Image] = frames[
                    start : start + frames_per_chunk
                ]
                tiles, _, _ = batched_resize_and_tile(  # (C*Nt,3,256,256)
                    frame_chunk, score_hw, device=self.device, dtype=self.dtype
                )
                for tile_start in range(0, tiles.shape[0], tile_chunk):
                    groups: torch.Tensor = self.model.encode_image(
                        tiles[tile_start : tile_start + tile_chunk]
                    )  # (C,64,H)
                    output_start: int = start * tiles_per_frame + tile_start
                    tile_features[output_start : output_start + groups.shape[0]] = (
                        groups
                    )
        return tile_features, tiles_per_frame

    @torch.no_grad()
    def summarize(
        self,
        tile_features: torch.Tensor,
        frames_count: int,
        prompt: str,
        tile_chunk: int = 32,
        *,
        spatial_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute question-conditioned taps from a reused frozen vision encoding.

        Caching omits the patch scorer and final unused refinement. Deployment
        supplies an output buffer to obtain logits from the same spatial pass.
        Both paths retain identical eight post-cross/pre-PSA mean summaries.

        Args:
            tile_features (torch.Tensor): Native groups ``(F*Nt,64,H)`` on device.
            frames_count (int): Number of sampled frames F.
            prompt (str): Complete question plus answer choices.
            tile_chunk (int): Positive tiles per spatial batch; defaults32.
            spatial_logits (torch.Tensor | None): Optional output buffer ``(F*Nt,64)``
                on this model's device, filled only for deployment.
        Returns:
            tuple[torch.Tensor,torch.Tensor,torch.Tensor]: BF16 summaries ``(8,F,H)``,
            FP32 text ``(T,1152)`` and all-valid bool text mask ``(T,)``, on device.
        """
        with required_flash_attention_backend():
            full_text, _ = self.model.encode_text([prompt])  # (1,T,1152)
            query_states: list[torch.Tensor] = self._prompt_queries(full_text)
            means: torch.Tensor = cast(  # (8,F*Nt,H); collection is enabled
                torch.Tensor,
                self._tile_means(
                    tile_features, query_states, tile_chunk, spatial_logits
                ),
            )
            # Equal-area stretch tiles make tile means equally weighted.
            # Accumulate both patch and tile means in FP32, then store BF16.
            summaries: torch.Tensor = (
                means.reshape(8, frames_count, -1, self.backbone.hidden_size)  # (8,F,H)
                .mean(dim=2)
                .bfloat16()
            )
        text: torch.Tensor = full_text[0].float()  # (T,1152), native values stored FP32
        text_mask: torch.Tensor = torch.ones(  # (T,)
            text.shape[0], dtype=torch.bool, device=self.device
        )
        return summaries, text, text_mask

    def score(
        self,
        tile_features: torch.Tensor,
        frames_count: int,
        prompt: str,
        tile_chunk: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached-compatible summaries and original V8 patch logits together.

        Text, spatial prompt states and spatial layers execute once. Only this
        inference path runs the otherwise-unused final refinement and score head.

        Args:
            tile_features (torch.Tensor): Frozen vision groups ``(F*Nt,64,H)``.
            frames_count (int): Number of sampled frames F.
            prompt (str): Complete question and answer choices.
            tile_chunk (int): Positive tiles per spatial batch; defaults32.
        Returns:
            tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]: Summaries
                ``(8,F,H)``, text ``(T,1152)``, text mask ``(T,)`` and FP32
                tile logits ``(F*Nt,64)`` on the caller's isolated device.
        Requirements:
            The input satisfies summarize's cache geometry and device contract.
            No temporal model, pair pooling or score interpolation runs here.
        """
        logits: torch.Tensor = torch.empty(  # (F*Nt,64)
            tile_features.shape[:2], device=self.device, dtype=torch.float32
        )
        summaries, text, text_mask = self.summarize(
            tile_features, frames_count, prompt, tile_chunk, spatial_logits=logits
        )
        return summaries, text, text_mask, logits

    @torch.no_grad()
    def score_spatial(
        self,
        tile_features: torch.Tensor,
        prompt: str,
        tile_chunk: int = 32,
    ) -> torch.Tensor:
        """Score the identical frozen V8 path without temporal means or outputs.

        Args:
            tile_features (torch.Tensor): Native groups ``(F*Nt,64,H)``.
            prompt (str): Full benchmark question and answer choices.
            tile_chunk (int): Positive maximum spatial tiles per batch.
        Returns:
            torch.Tensor: Original FP32 tile logits ``(F*Nt,64)``.
        """
        logits: torch.Tensor = torch.empty(  # (F*Nt,64)
            tile_features.shape[:2], device=self.device, dtype=torch.float32
        )
        with required_flash_attention_backend():
            text, _ = self.model.encode_text([prompt])  # (1,T,1152)
            query_states: list[torch.Tensor] = self._prompt_queries(text)
            self._tile_means(
                tile_features, query_states, tile_chunk, logits, collect_means=False
            )
        return logits

    def extract(
        self,
        frames: list[Image.Image],
        prompt: str,
        target_hw: tuple[int, int],
        tile_chunk: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one video and summarize one question without full scorer work.

        For multiple questions, use encode_frames once and summarize per prompt.

        Args:
            frames (list[Image.Image]): Already decoded RGB video frames.
            prompt (str): Complete question plus answer choices.
            target_hw (tuple[int,int]): Base frame resolution before stretch.
            tile_chunk (int): Positive native tiles per batch; defaults32.
        Returns:
            tuple[torch.Tensor,torch.Tensor,torch.Tensor]: Summaries, text, text mask.
        """
        tile_features, _ = self.encode_frames(
            frames, target_hw, tile_chunk
        )  # (F*Nt,64,H)
        return self.summarize(tile_features, len(frames), prompt, tile_chunk)
