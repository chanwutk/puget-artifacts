# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Query-aware Q-Former pruner for Qwen3.5.

Pipeline (see ``stove/DESIGN.md`` for the full spec):

  Qwen3.5-4B vision tower (patch_embed + 8 blocks)  -> (P_full, 1024)
  2x2x2 mean-pool to groups                         -> (T_pair, gh, gw, 1024)
  SigLIP text encoder + Linear(text_dim -> 1024)    -> (L, 1024)
  Q-Former (K=32 learned + N_q layers) @ hidden=1024 -> per-group scores
  STE top-K + broadcast 2x2x2 -> per-patch          -> (P_full,) bool

v1 is forward-only: Q-Former weights are random; Qwen vision blocks +
SigLIP text encoder are pretrained. No training path -- when training
is needed, add a real STE backward.

We use Qwen's own vision blocks (not SigLIP visual) so the
patch_embed output distribution is in-distribution for the downstream
transformer blocks. The text encoder stays SigLIP because its
caption-pretraining gives a strong starting point for cross-modal
queries; the dimension mismatch (text=1152 vs vision=1024) is
bridged by a learned ``Linear(1152, 1024)`` before the Q-Former.

Timing sub-buckets emitted via ``timer(...)`` (flat names matching the
``autogaze_*_ms`` convention so REPORT.ipynb's parser doesn't change):

  qf_h2d_ms             -- pixel_values move/cast to (device, dtype)
  qf_patch_embed_ms     -- Qwen Conv3d patch_embed
  qf_visual_layers_ms   -- pos_embed add + N Qwen vision blocks
  qf_spatial_pool_ms    -- 2x2x2 mean-pool
  qf_text_encoder_ms    -- SigLIP text encoder + text->vision proj
  qf_qformer_ms         -- Q-Former self/cross-attn + scoring MLP
  qf_topk_ms            -- top-K + broadcast-to-per-patch

Shape glossary (used in per-function Args/Returns annotations below):

  grid_t / grid_h / grid_w
      Qwen patch-grid dims from ``video_grid_thw[0]``. Each ``grid_h x
      grid_w`` patch slab is one "cube" of two adjacent frames merged
      by Qwen's temporal_patch_size=2.
  P_full
      Total patch count = ``grid_t * grid_h * grid_w``. The packed
      sequence dim the vision blocks see.
  T_pair / gh / gw
      Half of grid_t / grid_h / grid_w (after the 2x2x2 group mean-pool).
  N_groups
      ``T_pair * gh * gw``. One score per group.
  L
      Tokenized prompt length (capped at SIGLIP_TEXT_MAX_LEN = 64).
  K
      Top-K group count = ``round(keep_ratio * N_groups)``.
  D / hidden
      Vision-block hidden size (1024 for Qwen3.5-4B).
  text_dim
      SigLIP text encoder hidden (1152 for so400m).
  tile_p
      Patches per tile side (``tile_size_px // 16``). None in whole-frame mode.
  n_th / n_tw
      Tile-grid dims: ``grid_h // tile_p`` and ``grid_w // tile_p``.
  n_segments
      Sequence segments seen by FlashAttention: ``grid_t`` cubes in
      whole-frame mode, ``grid_t * n_th * n_tw`` tiles in tile mode.
"""

from __future__ import annotations

import math
import sys as _sys
from pathlib import Path as _Path
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
from stove.qformer import QFormerScorer
from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_cu_seqlens,
    get_vision_position_ids,
)

from eval.models.qwen35_prune._group_keep import (
    group_aligned_merge,
    keep_per_patch_from_2x2x2_groups,
)

# Sidecar script lives under the M1.5 experiment dir; bootstrap path
# so the local import resolves without packaging.
_EXP_DIR = _Path(__file__).resolve().parents[4] / "exprs/M1.5_pruner_perf"
if _EXP_DIR.exists() and str(_EXP_DIR) not in _sys.path:
    _sys.path.insert(0, str(_EXP_DIR))
from export_qwen35_vision import (  # noqa: E402
    ensure_vision_weights,
    QWEN35_4B_MODEL_ID,
    QWEN35_4B_REVISION,
)

# SigLIP text encoder. SigLIP 2 so400m is the v2-pretrained variant
# (better captioning); SigLIP 1 so400m is the v1 variant. Both have
# text hidden_size = 1152 and a 64-token context cap.
SIGLIP_TEXT_ID = "google/siglip-so400m-patch14-384"

# SigLIP text encoder context cap. Both SigLIP 1 and 2 use 64.
SIGLIP_TEXT_MAX_LEN = 64


class _VisionPrep(NamedTuple):
    """Per-call inputs to the Qwen vision blocks, built fresh on every
    ``prune()`` call. In whole-frame mode ``tile_shape`` is ``None`` and
    the rest are in raster order; in tile mode the fields are in
    tile-major order so the per-tile ``cu_seqlens`` bounds are monotonic.

    All fields are ready to feed to the block forward; the run helpers
    just add ``pos_embeds`` and loop.

    Fields:
        pos_embeds:
            ``(P_full, hidden)``, dtype = pruner's working dtype (bf16
            by default). Additive learned positional embedding -- in
            tile mode, already in tile-major order to match the
            reordered ``hidden_states``.
        position_embeddings:
            Tuple ``(cos, sin)``, each ``(P_full, head_dim)`` float32.
            RoPE frequencies for the block attention. In tile mode
            these encode GLOBAL ``(h, w)`` positions, not tile-local.
        cu_seqlens:
            ``(n_segments + 1,)`` int32. FlashAttention's packed-format
            segment boundaries. ``n_segments = grid_t`` in whole-frame
            mode, ``grid_t * n_th * n_tw`` in tile mode.
        tile_shape:
            Tile-mode reshape factorization
            ``(grid_t, n_th, tile_p, n_tw, tile_p)``. ``None`` in
            whole-frame mode. Used by :func:`_tile_major` /
            :func:`_raster_major` to rearrange the seq axis.
    """

    pos_embeds: torch.Tensor
    position_embeddings: tuple
    cu_seqlens: torch.Tensor
    tile_shape: Optional[tuple]


def _tile_major(x: torch.Tensor, tile_shape: tuple) -> torch.Tensor:
    """Reorder ``x``'s leading axis from raster to tile-major.

    The reorder is the standard "block-tile a 2D grid" trick: factor
    the seq axis into ``(grid_t, n_th, tile_p, n_tw, tile_p)``, swap
    the ``tile_p`` and ``n_tw`` axes, flatten back. The swap is
    self-inverse, so :func:`_raster_major` re-applies the same
    permutation with the post-swap shape.

    Args:
        x:
            Tensor with leading axis = ``P_full = grid_t * grid_h * grid_w``,
            i.e. shape ``(P_full, *trailing)``. ``trailing`` may be empty
            (1D), ``(D,)`` for hidden states, ``(2,)`` for position_ids,
            or anything else as long as the leading dim factors cleanly.
        tile_shape:
            ``(grid_t, n_th, tile_p, n_tw, tile_p)``. ``prod(tile_shape)``
            must equal ``x.shape[0]``.

    Returns:
        Tensor of shape ``(P_full, *trailing)`` in tile-major order:
        all ``tile_p^2`` tokens of tile ``(t, i, j)`` contiguous, then
        tile ``(t, i, j+1)``, then ``(t, i+1, 0)``, ...
    """
    trailing = x.shape[1:]
    n_lead = len(tile_shape)
    perm = (0, 1, 3, 2, 4) + tuple(range(n_lead, n_lead + len(trailing)))
    return (
        x.view(*tile_shape, *trailing).permute(*perm).contiguous().view(-1, *trailing)
    )


def _raster_major(x: torch.Tensor, tile_shape: tuple) -> torch.Tensor:
    """Inverse of :func:`_tile_major`. After the tile-mode block loop
    the hidden state is in ``(grid_t, n_th, n_tw, tile_p, tile_p, D)``
    layout; this undoes the permute to get raster ``(grid_t, grid_h,
    grid_w, D)`` order back.

    Args:
        x:
            Tile-major tensor of shape ``(P_full, *trailing)``.
        tile_shape:
            Same ``(grid_t, n_th, tile_p, n_tw, tile_p)`` originally
            passed to :func:`_tile_major`. The unpacked dims are
            swapped internally (n_tw <-> tile_p) before re-applying
            the same permutation.

    Returns:
        Tensor of shape ``(P_full, *trailing)`` in raster order.
    """
    grid_t, n_th, tile_p, n_tw, _ = tile_shape
    inverse_shape = (grid_t, n_th, n_tw, tile_p, tile_p)
    return _tile_major(x, inverse_shape)


class QFormerPruner:
    """Query-aware Q-Former pruner using Qwen3.5-4B's vision blocks.

    Construction is light: vision weights load from a pre-extracted
    sidecar (~210 MB); SigLIP text encoder loads from HF cache. Both
    land on ``device`` lazily on first ``prune()``.
    """

    name = "qformer"

    def __init__(
        self,
        *,
        device: torch.device,
        keep_ratio: float = 0.25,
        qwen_id: str = QWEN35_4B_MODEL_ID,
        qwen_revision: str = QWEN35_4B_REVISION,
        siglip_text_id: str = SIGLIP_TEXT_ID,
        num_visual_layers: int = 8,
        num_qformer_layers: int = 2,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
        dtype: str = "bfloat16",
        max_cube_batch: Optional[int] = None,
        tile_size_px: Optional[int] = None,
        visual_chunk_tokens: int = 1_048_576,
    ) -> None:
        """Construct a pruner. No weights load here; that happens
        lazily on the first ``prune()`` via :meth:`_build`.

        Args:
            device:
                Target device for all weights and per-call tensors
                (typically ``torch.device("cuda:0")``).
            keep_ratio:
                Fraction of 2x2x2 groups to keep. ``K = round(
                keep_ratio * N_groups)``, clamped to ``[1, N_groups]``.
            qwen_id:
                HF model id for the Qwen vision tower sidecar source.
            qwen_revision:
                Pinned HF revision for ``qwen_id``. Bump when the
                upstream vision tower layout changes.
            siglip_text_id:
                HF model id for the SigLIP text encoder.
            num_visual_layers:
                Number of Qwen vision blocks to keep
                (``min(value, vision.config.depth)``).
            num_qformer_layers:
                Number of stacked Q-Former blocks in the scorer.
            num_learned_queries:
                Number of learned query slots K in the Q-Former.
            enable_patch_self_attn:
                Whether the Q-Former runs patch-self-attention between
                groups (Step 3 of the DESIGN scorer).
            dtype:
                ``"bfloat16"`` or ``"float32"``. Working dtype for all
                modules and per-call tensors.
            max_cube_batch:
                No-op for the Qwen vision path (kept for API stability;
                the packed format runs as a single forward). ``None``
                is the canonical value.
            tile_size_px:
                If set, vision blocks run per spatial tile of this many
                pixels per side (e.g. 256 -> tile_p = 16 patches per
                side). Must be a multiple of Qwen's patch size (16).
                ``None`` = whole-frame attention per cube.

        Raises:
            ValueError: if ``tile_size_px`` is set and not a multiple
                of 16.
        """
        self._device = device
        self.keep_ratio = float(keep_ratio)
        self._qwen_id = str(qwen_id)
        self._qwen_revision = str(qwen_revision)
        self._siglip_text_id = str(siglip_text_id)
        self.num_visual_layers = int(num_visual_layers)
        self.num_qformer_layers = int(num_qformer_layers)
        self.num_learned_queries = int(num_learned_queries)
        self.enable_patch_self_attn = bool(enable_patch_self_attn)
        self._dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32

        # Qwen vision blocks run as a single packed forward over the
        # whole sequence -- chunking would force us to split cu_seqlens
        # and rebuild position embeddings per chunk. Kept for API
        # stability; recorded as qf_n_forwards=1.
        self.max_cube_batch = None if max_cube_batch is None else int(max_cube_batch)
        # Visual chunk cap: max tokens fed to the Qwen vision blocks per
        # forward. Bounds RoPE's `rotate_half` cat at
        # (chunk_tokens, num_heads, head_dim) bf16 -- the OOM site at
        # F=1024 + 2048x1024 (P_full=4.2M > 140 GiB H200 budget).
        # Chunking respects cu_seqlens boundaries (no segment split),
        # so per-tile attn semantics are preserved.
        # Default 1M tokens => peak ~2 GB for the cat; tuned for H200.
        # Set to 0 to disable chunking (legacy behavior).
        self.visual_chunk_tokens = int(visual_chunk_tokens)

        if tile_size_px is None:
            self.tile_size_px: Optional[int] = None
        else:
            self.tile_size_px = int(tile_size_px)
            if self.tile_size_px % 16 != 0:
                raise ValueError(
                    f"tile_size_px={self.tile_size_px} must be a multiple of "
                    f"16 (Qwen patch_size)."
                )

        self._built = False
        self._vision = None
        self._vision_hidden: int = 0
        self._spatial_merge_size: int = 0
        self._num_grid_per_side: int = 0
        self._text_model = None
        self._text_processor = None
        self._text_proj: Optional[nn.Linear] = None
        self._scorer: Optional[QFormerScorer] = None
        # Prompts repeat within an lmms-eval task; cache the
        # *projected* text features. Invalidated if encoders change.
        self._text_cache: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Lazy build
    # ------------------------------------------------------------------

    def _build(self) -> None:
        """Load all weights to device (idempotent).

        Side effects:
            Populates ``self._vision``, ``self._text_model``,
            ``self._text_processor``, ``self._text_proj``,
            ``self._scorer``. Sets ``self._built = True``.

        Cold cost: ~5 s on H200 for the sidecar load + SigLIP text
        encoder fetch (cache hit) + Q-Former module init.
        """
        if self._built:
            return
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            Qwen3_5VisionModel,
            SiglipTextModel,
        )

        # Vision: build from config, load sidecar, truncate to N blocks.
        # Why not from_pretrained? Qwen3.5-4B stores vision weights
        # under model.visual.*; standalone Qwen3_5VisionModel expects
        # keys without the prefix, so from_pretrained reports every
        # weight as UNEXPECTED. The sidecar strips the prefix.
        cfg = AutoConfig.from_pretrained(self._qwen_id, revision=self._qwen_revision)
        # FA2 for the encoder-only vision tower: pure cu_seqlens-packed
        # forward, no .generate() loop, no 2D custom masks -- the case
        # FA2 is designed for. Saves the O(seq^2) attention-matrix
        # materialization that SDPA's math fallback otherwise carries
        # at F=1024 + 2048x1024 (where it OOMs on H200).
        cfg.vision_config._attn_implementation = "flash_attention_2"
        vision = Qwen3_5VisionModel(cfg.vision_config)
        state = torch.load(ensure_vision_weights(), map_location="cpu")
        # strict=False: sidecar has only blocks[0..7] + patch_embed
        # + pos_embed (no blocks[8..23], no merger).
        vision.load_state_dict(state, strict=False)
        n = min(self.num_visual_layers, vision.config.depth)
        vision.blocks = nn.ModuleList(list(vision.blocks[:n]))
        del vision.merger
        self._vision = vision.to(self._device).to(self._dtype).eval()
        self._vision_hidden = vision.config.hidden_size  # 1024
        self._spatial_merge_size = vision.config.spatial_merge_size
        self._num_grid_per_side = vision.num_grid_per_side

        # Text: SigLIP text branch + learned dim bridge to Q-Former.
        self._text_model = (
            SiglipTextModel.from_pretrained(self._siglip_text_id)
            .to(self._device)
            .to(self._dtype)
            .eval()
        )
        self._text_processor = AutoTokenizer.from_pretrained(self._siglip_text_id)
        text_hidden = self._text_model.config.hidden_size  # 1152
        self._text_proj = (
            nn.Linear(
                text_hidden,
                self._vision_hidden,
            )
            .to(self._device)
            .to(self._dtype)
        )
        nn.init.normal_(
            self._text_proj.weight,
            std=1.0 / math.sqrt(text_hidden),
        )
        nn.init.zeros_(self._text_proj.bias)

        # Q-Former scorer (random init in v1).
        self._scorer = (
            QFormerScorer(
                hidden_size=self._vision_hidden,
                num_layers=self.num_qformer_layers,
                num_heads=vision.config.num_heads,  # 16
                num_learned_queries=self.num_learned_queries,
                enable_patch_self_attn=self.enable_patch_self_attn,
            )
            .to(self._device)
            .to(self._dtype)
            .eval()
        )

        self._built = True

    # ------------------------------------------------------------------
    # Vision prep + per-mode run helpers
    # ------------------------------------------------------------------

    def _vision_prep(self, grid_thw: torch.Tensor) -> _VisionPrep:
        """Build the per-call ``_VisionPrep``.

        Whole-frame and tile mode both flow through here. Pos_embed
        lookup and the rotary ``(cos, sin)`` tuple are precomputed so
        the run helpers stay short and obviously linear.

        Args:
            grid_thw:
                Qwen's ``video_grid_thw`` tensor, shape ``(1, 3)`` with
                ``[grid_t, grid_h, grid_w]``. We read element ``[0]``;
                only single-cell calls are supported (per-call from the
                bench).

        Returns:
            A :class:`_VisionPrep`. See its docstring for field shapes.
            Whole-frame mode: ``tile_shape`` is ``None``,
            ``cu_seqlens.shape == (grid_t + 1,)``, all other tensors
            are in raster order. Tile mode: ``tile_shape`` is set,
            ``cu_seqlens.shape == (grid_t * n_th * n_tw + 1,)``, all
            tensors are in tile-major order.

        Raises:
            ValueError: in tile mode, if ``tile_p`` does not divide
                ``grid_h`` and ``grid_w`` evenly.
        """
        grid_t = int(grid_thw[0, 0])
        grid_h = int(grid_thw[0, 1])
        grid_w = int(grid_thw[0, 2])
        tile_p = None if self.tile_size_px is None else self.tile_size_px // 16

        device = grid_thw.device
        # Raster-order positional signals. Tile mode gathers these to
        # tile-major below; whole-frame uses them as-is.
        position_ids = get_vision_position_ids(
            grid_thw,
            self._spatial_merge_size,
        ).to(device)
        bilin_idx, bilin_w = get_vision_bilinear_indices_and_weights(
            grid_thw,
            num_grid_per_side=self._num_grid_per_side,
            spatial_merge_size=self._spatial_merge_size,
        )
        bilin_idx = bilin_idx.to(device)
        bilin_w = bilin_w.to(device)

        if tile_p is None:
            # Whole-frame: one cu_seqlens segment per cube, no reorder.
            cu_seqlens = get_vision_cu_seqlens(grid_thw).to(device)
            tile_shape = None
        else:
            # Tile mode: one segment per tile (size tile_p^2). Reshape
            # the seq axis so tile tokens are contiguous; positional
            # tensors get the same reshape so each patch keeps its
            # GLOBAL (h, w) -- RoPE/pos_embed then encode where the
            # tile sits in the frame.
            if grid_h % tile_p or grid_w % tile_p:
                raise ValueError(
                    f"tile_p={tile_p} doesn't divide grid " f"({grid_h}, {grid_w})"
                )
            n_th, n_tw = grid_h // tile_p, grid_w // tile_p
            tile_shape = (grid_t, n_th, tile_p, n_tw, tile_p)

            n_tiles = grid_t * n_th * n_tw
            cu_seqlens = torch.arange(n_tiles + 1, dtype=torch.int32, device=device) * (
                tile_p * tile_p
            )

            # Reorder positional signals to tile-major. bilin_idx /
            # bilin_w are (4, P_full): transpose to put P_full first,
            # reshape, transpose back.
            position_ids = _tile_major(position_ids, tile_shape)
            bilin_idx = _tile_major(bilin_idx.T.contiguous(), tile_shape).T
            bilin_w = _tile_major(bilin_w.T.contiguous(), tile_shape).T

        # Bilinear-interp the learned (2304, hidden) pos_embed table.
        # Cast to the model's working dtype since the table is bf16
        # but the interpolation runs in float.
        pos_embeds = (
            (self._vision.pos_embed(bilin_idx) * bilin_w[:, :, None])
            .sum(0)
            .to(self._dtype)
        )

        # RoPE (cos, sin) for the block forward.
        # rotary_pos_emb returns shape (seq_len, head_dim // 2); we
        # duplicate to head_dim so the standard rotate_half formula
        # rotates each (i, i + head_dim // 2) dim pair by the same
        # angle. Mirrors Qwen3_5VisionModel.forward upstream.
        rotary = self._vision.rotary_pos_emb(position_ids).reshape(
            pos_embeds.shape[0],
            -1,
        )
        emb = torch.cat((rotary, rotary), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        return _VisionPrep(
            pos_embeds=pos_embeds,
            position_embeddings=position_embeddings,
            cu_seqlens=cu_seqlens,
            tile_shape=tile_shape,
        )

    def _run_blocks(
        self,
        h: torch.Tensor,
        prep: _VisionPrep,
    ) -> torch.Tensor:
        """Run the N kept Qwen vision blocks; ``cu_seqlens`` +
        ``position_embeddings`` come from ``prep``. Shared by the
        whole-frame and tile-mode runners.

        Chunked over ``cu_seqlens`` segments to bound peak memory.
        Each cu_seqlens segment is independent (FA2-packed attn never
        mixes tokens across segment boundaries), so we can run all N
        blocks on a slice of segments at a time and concatenate. The
        OOM-prone tensor is RoPE's ``rotate_half`` cat at
        ``(chunk_tokens, num_heads, head_dim)`` -- chunking keeps it
        bounded by ``self.visual_chunk_tokens``.

        Args:
            h:
                Hidden states, shape ``(P_full, hidden)``. Already in
                whatever order the surrounding runner needs (raster for
                whole-frame, tile-major for tile mode).
            prep:
                Cached vision prep. ``cu_seqlens`` + ``position_embeddings``
                are sliced per chunk.

        Returns:
            ``(P_full, hidden)`` tensor in the same order as input
            ``h``.
        """
        cu = prep.cu_seqlens
        cos_full, sin_full = prep.position_embeddings
        P_full = h.shape[0]
        # If chunking is disabled or the whole tensor fits in one chunk,
        # take the original fast path.
        if self.visual_chunk_tokens <= 0 or P_full <= self.visual_chunk_tokens:
            for blk in self._vision.blocks:
                h = blk(h, cu_seqlens=cu, position_embeddings=prep.position_embeddings)
            return h

        # Build chunk boundaries: greedy-pack consecutive segments up to
        # `visual_chunk_tokens`. Edge case: a single segment larger than
        # the budget is its own chunk (we don't split inside a segment;
        # would break per-tile attn semantics).
        cu_cpu = cu.tolist()  # small (n_segments+1,), cheap
        chunk_starts = [0]
        for i in range(1, len(cu_cpu)):
            cur_start = cu_cpu[chunk_starts[-1]]
            cur_end = cu_cpu[i]
            if (
                cur_end - cur_start > self.visual_chunk_tokens
                and i - 1 > chunk_starts[-1]
            ):
                chunk_starts.append(i - 1)
        chunk_starts.append(len(cu_cpu) - 1)

        out_parts: list[torch.Tensor] = []
        for ci in range(len(chunk_starts) - 1):
            s_idx, e_idx = chunk_starts[ci], chunk_starts[ci + 1]
            tok_lo, tok_hi = cu_cpu[s_idx], cu_cpu[e_idx]
            h_chunk = h[tok_lo:tok_hi].contiguous()
            # Rebase cu_seqlens to start at 0 for this slice.
            cu_chunk = (cu[s_idx : e_idx + 1] - cu[s_idx]).to(torch.int32)
            pe_chunk = (cos_full[tok_lo:tok_hi], sin_full[tok_lo:tok_hi])
            for blk in self._vision.blocks:
                h_chunk = blk(
                    h_chunk, cu_seqlens=cu_chunk, position_embeddings=pe_chunk
                )
            out_parts.append(h_chunk)
        return torch.cat(out_parts, dim=0)

    def _run_visual_whole(
        self,
        h: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Whole-frame mode: one cu_seqlens segment per cube, no
        reorder. Returns ``h`` in raster order.

        Args:
            h:
                Patch features in raster order, shape ``(P_full, hidden)``.
            grid_thw:
                Qwen's video_grid_thw, shape ``(1, 3)``.

        Returns:
            ``(P_full, hidden)`` in raster order.
        """
        prep = self._vision_prep(grid_thw)
        h = h + prep.pos_embeds
        h = self._run_blocks(h, prep)
        return h

    def _run_visual_tiled(
        self,
        h: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Tile mode: reorder ``h`` to tile-major (so per-tile
        ``cu_seqlens`` bounds are contiguous), run blocks, reorder
        back to raster. The reorder is a ``view().permute().view()``
        since the seq axis factors cleanly into
        ``(grid_t, n_th, tile_p, n_tw, tile_p)``.

        Args:
            h:
                Patch features in raster order, shape ``(P_full, hidden)``.
            grid_thw:
                Qwen's video_grid_thw, shape ``(1, 3)``.

        Returns:
            ``(P_full, hidden)`` in raster order (the inverse reorder
            is applied before returning).
        """
        prep = self._vision_prep(grid_thw)
        h = _tile_major(h, prep.tile_shape) + prep.pos_embeds
        h = self._run_blocks(h, prep)
        return _raster_major(h, prep.tile_shape)

    # ------------------------------------------------------------------
    # Phase 1: prune
    # ------------------------------------------------------------------

    def prune(
        self,
        *,
        pil_frames,
        prompt: str,
        grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        device: torch.device,
        timer,
    ) -> torch.BoolTensor:
        """Score every 2x2x2 group with the Q-Former; return per-patch
        keep mask.

        ``prompt`` goes to the SigLIP text encoder, which caps at 64
        tokens. Pass the question stem only -- strip multi-choice
        options before calling (caller responsibility).

        Args:
            pil_frames:
                Ignored (kept for ``PrunerMerger`` protocol parity).
                We eat ``pixel_values`` directly since Qwen's
                patch_embed already digested the frames.
            prompt:
                Question string fed to the SigLIP text encoder. <= 64
                tokens after tokenization; longer prompts are truncated.
            grid_thw:
                Qwen's ``video_grid_thw``, shape ``(1, 3)`` int64 with
                ``[grid_t, grid_h, grid_w]``.
            pixel_values:
                Qwen's pre-patchified pixel grid, shape ``(P_full, 1536)``
                where ``1536 = temporal_patch_size * patch_size**2 * 3
                = 2 * 16**2 * 3``. May be on CPU or device; will be
                moved to ``self._device`` + cast to ``self._dtype``.
            device:
                Device for the returned mask. Should match
                ``self._device``.
            timer:
                Object with ``__call__(key) -> context manager`` and
                ``record(key, ms)`` methods. Accumulates per-bucket
                wall times into the bench's JSONL row.

        Returns:
            ``(P_full,)`` bool tensor on ``device``. True at indices
            corresponding to the kept patches; ``sum() == K * 8`` where
            ``K = round(keep_ratio * N_groups)`` (each kept group
            unmasks its 8 child patches).
        """
        del pil_frames  # we eat pixel_values directly (already patchified)
        with torch.inference_mode():
            return self._prune_impl(
                prompt=prompt,
                grid_thw=grid_thw,
                pixel_values=pixel_values,
                device=device,
                timer=timer,
            )

    def _prune_impl(
        self,
        *,
        prompt: str,
        grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        device: torch.device,
        timer,
    ) -> torch.BoolTensor:
        """Inner :meth:`prune` body, wrapped by ``torch.inference_mode``
        in the caller. Same args + return as :meth:`prune` minus
        ``pil_frames``; see that method for full annotations.
        """

        self._build()  # idempotent

        grid_t = int(grid_thw[0, 0].item())
        grid_h = int(grid_thw[0, 1].item())
        grid_w = int(grid_thw[0, 2].item())
        T_pair, gh, gw = grid_t // 2, grid_h // 2, grid_w // 2

        with timer("qf_h2d_ms"):
            pixel_values = pixel_values.to(self._device, dtype=self._dtype)

        # pixel_values (P_full, 1536) -> patch features (P_full, 1024).
        with timer("qf_patch_embed_ms"):
            h = self._vision.patch_embed(pixel_values)

        # pos_embed add + N Qwen vision blocks. Both helpers return
        # raster order, so the downstream pool stays mode-agnostic.
        with timer("qf_visual_layers_ms"):
            if self.tile_size_px is None:
                h = self._run_visual_whole(h, grid_thw)
            else:
                h = self._run_visual_tiled(h, grid_thw)
        timer.record("qf_n_forwards", 1.0)

        # 2x2x2 mean-pool to groups. Drop trailing slices if any axis
        # isn't 2-aligned (mirrors keep_per_patch_from_2x2x2_groups).
        with timer("qf_spatial_pool_ms"):
            x = h.view(grid_t, grid_h, grid_w, -1)
            x = x[: 2 * T_pair, : 2 * gh, : 2 * gw]
            x = x.view(T_pair, 2, gh, 2, gw, 2, -1)
            group_feats = x.mean(dim=(1, 3, 5)).reshape(T_pair * gh * gw, -1)

        # SigLIP text encoder + dim bridge to Q-Former. Cached by
        # prompt string (text_feats are stored post-projection).
        with timer("qf_text_encoder_ms"):
            text_feats = self._text_cache.get(prompt)
            if text_feats is None:
                tok = self._text_processor(
                    prompt,
                    padding="max_length",
                    truncation=True,
                    max_length=SIGLIP_TEXT_MAX_LEN,
                    return_tensors="pt",
                ).to(self._device)
                with torch.inference_mode():
                    text_out = self._text_model(**tok)
                # Per-token last_hidden_state (not pooled) for cross-attn.
                text_feats = self._text_proj(
                    text_out.last_hidden_state[0].to(self._dtype),
                )
                self._text_cache[prompt] = text_feats

        with timer("qf_qformer_ms"):
            scores = self._scorer(group_feats, text_feats)  # (N_groups,)

        # STE top-K + broadcast to per-patch.
        with timer("qf_topk_ms"):
            N_groups = scores.numel()
            K = min(max(1, int(round(self.keep_ratio * N_groups))), N_groups)
            topk_idx = torch.topk(scores, K).indices
            group_keep = torch.zeros_like(scores, dtype=torch.bool)
            group_keep[topk_idx] = True
            group_keep = group_keep.view(T_pair, gh, gw)
            # Tripwire for the off-by-2 region: any future edit to
            # T_pair/gh/gw computation or the view above would silently
            # broadcast wrong patches.
            assert group_keep.shape == (T_pair, gh, gw), (
                f"group_keep shape {tuple(group_keep.shape)} != "
                f"(T_pair={T_pair}, gh={gh}, gw={gw})"
            )
            keep_flat = keep_per_patch_from_2x2x2_groups(
                group_keep,
                grid_thw,
                device,
            )
        return keep_flat

    # ------------------------------------------------------------------
    # Phase 2: merge -- shared 2x2-aligned merger.
    # ------------------------------------------------------------------

    def merge(
        self,
        *,
        kept_hidden: torch.Tensor,
        keep_per_patch: torch.BoolTensor,
        grid_thw: torch.Tensor,
        visual_module: torch.nn.Module,
        timer,
    ) -> tuple:
        """Stitch the kept patches back into the LLM's expected layout.

        Args:
            kept_hidden:
                Qwen vision output restricted to the kept patches,
                shape ``(K * 8, qwen_llm_hidden)``. ``K * 8`` because
                each kept 2x2x2 group contributes its 8 child patches.
            keep_per_patch:
                The mask returned by :meth:`prune`, shape ``(P_full,)``
                bool.
            grid_thw:
                Qwen's ``video_grid_thw``, shape ``(1, 3)``.
            visual_module:
                Qwen's vision tower (used by :func:`group_aligned_merge`
                to call the merger MLP).
            timer:
                Ignored in v1 (no merge sub-buckets).

        Returns:
            Whatever :func:`group_aligned_merge` returns -- typically a
            tuple of (kept_after_merge, kept_grid_thw) the LLM expects.
        """
        del timer  # no sub-buckets for merge in v1
        return group_aligned_merge(
            kept_hidden,
            keep_per_patch,
            grid_thw,
            visual_module,
        )
