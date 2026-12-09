# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared plan / gather / MRoPE-position packing for the multi-res adapter.

This is the *packing half* of what used to be ``Qwen35MultiRes._pack``
(M2.4 v6 Phase 4), lifted out of the eval-only lmms-eval wrapper so the
**training** path (``exprs/M2.4_rl_budget_accuracy``) can CALL it instead of
growing a second copy.

Same dependency rule as :mod:`eval.models.multires.encode`: this module
imports **neither** ``eval/models/_base.py``, ``lmms_eval``, nor
``qwen35_multires`` (the first pulls in ``sqlitedict``, which may be absent in
a minimal environment), so the plan/gather/position math is importable and unit-testable
on a CPU-only box. Keep it that way.

What stays behind in the wrapper's ``_pack`` (deliberately NOT hoisted):

  * the **STE score gate** and the **leaky gate** -- eval-arm specific
    (``gate_mode``), and the STE branch is a forward-identity no-op whenever
    grad is off;
  * the ``ScaleEmbedding`` add -- zero-init, never checkpointed, never
    trained, so ``x + 0`` is an exact identity the training path skips;
  * the ``masked_scatter`` splice into the LLM embedding table -- needs the
    live model.

Shape legend:
  L        = cubes (frame pairs); grid_t == L
  S        = number of scales; N = total packed multi-res tokens
  S_base   = base (pre-prune) sequence length; S' = rebuilt sequence length
  llm_hidden = LLM hidden dim
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from eval.models.multires.geom import GeomModule, MultiResPlan, ScaleBundle


def gather_merged_by_order(
    merged_list: list[torch.Tensor],  # per-scale (n_groups_s, llm_hidden)
    order: np.ndarray,  # (N, 2) int; columns (scale_idx, row_in_scale)
    llm_hidden: int,
) -> torch.Tensor:  # (N, llm_hidden)
    """Gather per-scale merged token embeddings into final packed order.

    Vectorized per-scale ``index_select`` instead of a per-token Python
    loop -- ``order[:, 0]`` only takes S values (S=2 for qformer, S=4 for
    AutoGaze), so this issues O(S) GPU gathers instead of O(N) individual
    indexing calls. The per-token loop + ``torch.stack`` this replaces was
    the actual bottleneck behind "Rearrange Patch" in the M1.4.0 report:
    97.8% of that stage's time at the heaviest cell (~1.1s/sample at
    N=397312), vs under 1% combined for the geom.py/pyx packing helpers
    that stage's name suggested would be the target (they're O(N) index
    math on int arrays, already fast; this is O(N) Python-level GPU calls,
    which isn't -- see the M1.4.0 pack_other investigation, 2026-07-06).

    Args:
        merged_list (list[torch.Tensor]): per scale, the ``(Kg, llm_hidden)``
            encoded+merged tokens (``ScaleBundle.merged_list``).
        order (np.ndarray): ``(N, 2)`` int; per token ``(scale_idx,
            row_in_scale)`` -- the gather order == the final token order.
        llm_hidden (int): merged-token / LLM hidden dim.

    Returns:
        torch.Tensor: ``(N, llm_hidden)`` on ``merged_list[0]``'s device/dtype.
    """
    device: torch.device = merged_list[0].device
    dtype: torch.dtype = merged_list[0].dtype
    order_t: torch.Tensor = torch.from_numpy(  # (N, 2)
        np.ascontiguousarray(order, dtype=np.int64)
    ).to(device)
    n: int = order_t.shape[0]
    gathered: torch.Tensor = torch.empty(  # (N, llm_hidden)
        (n, llm_hidden), device=device, dtype=dtype
    )
    for s, merged_s in enumerate(merged_list):
        mask: torch.Tensor = order_t[:, 0] == s  # (N,) bool
        if mask.any():
            gathered[mask] = merged_s[order_t[mask, 1]]
    return gathered


class PackedScales(NamedTuple):
    """Output of :func:`plan_and_gather` -- everything downstream of the plan.

    Attributes:
        input_ids (torch.Tensor): ``(1, S')`` rebuilt ids, on ``device`` -- each
            cube's original ``<|video_pad|>`` run replaced by its kept-token
            count, everything else verbatim.
        position_ids (torch.Tensor): ``(3, 1, S')`` MRoPE ``(t, h, w)``, on
            ``device``.
        gathered (torch.Tensor): ``(N, llm_hidden)`` the packed visual stream in
            final token order (pre-gate, pre-scale-embedding).
        scale_ids (torch.Tensor): ``(N,)`` scale index per token, on
            ``gathered``'s device (what a ``ScaleEmbedding`` would index with).
        cube_counts (np.ndarray): ``(L,)`` kept tokens per cube.
        order (np.ndarray): ``(N, 2)`` int ``(scale_idx, row_in_scale)`` per
            token. Returned because the gates that stay in the eval wrapper
            (STE / leaky) index ``ScaleBundle.scores_list`` through it.
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    gathered: torch.Tensor
    scale_ids: torch.Tensor
    cube_counts: np.ndarray
    order: np.ndarray


def plan_and_gather(
    geom: GeomModule,
    bundle: ScaleBundle,
    base_input_ids: torch.Tensor,  # (S_base,) base prompt ids incl. <|video_pad|>
    *,
    grid_t: int,
    gh: int,
    gw: int,
    video_token_id: int,
    llm_hidden: int,
    device: torch.device,
    allow_empty_video: bool = False,
) -> PackedScales:
    """Plan the coarse->fine token order, gather the stream, build the ids +
    MRoPE positions.

    The three steps, unchanged from the pre-hoist ``Qwen35MultiRes._pack``:

      1. ``plan_multires_tokens`` -- order kept tokens coarse->fine within each
         cube and assign each a **coverage-center** ``(h, w)`` in the finest
         grid (a coarse patch gets the center of the fine-grid region it
         covers). Tokens whose center lands in tile padding are dropped.
      2. ``gather_merged_by_order`` -- materialize the ``(N, llm_hidden)``
         stream in that order (vectorized per scale).
      3. ``rebuild_input_ids`` + ``build_position_ids`` -- resize each cube's
         ``<|video_pad|>`` run to its kept count and lay out MRoPE.

    Args:
        geom (GeomModule): the packing implementation -- the pure-Python
            reference (``multires.geom``) or its compiled Cython twin
            (``multires.c.geom``); ``multires.loader.load_geom`` picks one.
            Passed in rather than imported so this module stays free of
            ``loader``'s loguru dependency and either impl can be tested.
        bundle (ScaleBundle): the encoded per-scale output from
            ``encode.encode_scales``.
        base_input_ids (torch.Tensor): ``(S_base,)`` 1-D base prompt ids from
            the standard processor (one maximal video-pad run per cube).
        grid_t (int): number of cubes L (== ``video_grid_thw[0, 0]``).
        gh (int): finest merged rows, ``grid_h // 2``.
        gw (int): finest merged cols, ``grid_w // 2``.
        video_token_id (int): the ``<|video_pad|>`` token id.
        llm_hidden (int): LLM hidden dim.
        device (torch.device): device for the rebuilt ids / positions.
        allow_empty_video (bool): Permit an explicitly fine-only mask to remove
            all visual tokens. Defaults to False; text and cube gaps survive.

    Returns:
        PackedScales: rebuilt ids, MRoPE positions, the gathered visual stream,
        per-token scale ids, per-cube counts, and the gather ``order``.

    Raises:
        RuntimeError: If the pruner kept zero tokens without explicit permission.
    """
    # 1. plan token order + positions (coverage-center, coarse->fine).
    #    Both impls take identical args; the cython twin returns the 4 arrays
    #    as a bare tuple, the python reference a MultiResPlan (itself a
    #    4-tuple). Rebuild MultiResPlan here so the rest is impl-agnostic
    #    (works for either geom). bundle.scale_grids/finest_list are already
    #    real int64 arrays (built as such in encode_scales) -- no conversion
    #    needed at this call site.
    plan: MultiResPlan = MultiResPlan(
        *geom.plan_multires_tokens(
            bundle.scale_grids, bundle.alive_list, bundle.finest_list, gh, gw
        )
    )
    order: np.ndarray = plan.order  # (N, 2) int
    if len(order) == 0 and not allow_empty_video:
        raise RuntimeError("multi-res pruner produced zero tokens")

    # 2. Gather merged embeds in token order (vectorized per-scale; see
    #    gather_merged_by_order's docstring for why this replaced a
    #    per-token Python loop).
    gathered: torch.Tensor = gather_merged_by_order(  # (N, llm_hidden)
        bundle.merged_list, order, llm_hidden
    )
    # Built on the gathered stream's device (not `device`) so a caller that
    # keeps the visual stream off the id/position device still gets a usable
    # index tensor -- in practice they are the same device.
    scale_ids: torch.Tensor = torch.tensor(  # (N,)
        plan.scale_ids, device=gathered.device, dtype=torch.long
    )

    # 3. rebuild input_ids with per-cube counts + build MRoPE positions.
    #    ascontiguousarray guarantees the exact C-contiguous int64 buffer
    #    the cython twin's memoryview param requires (input_ids is already
    #    int64/contiguous in practice; this makes it a hard guarantee).
    base_ids: np.ndarray = np.ascontiguousarray(  # (S_base,)
        base_input_ids.cpu().numpy(), dtype=np.int64
    )
    # Every cube's ORIGINAL (pre-prune) video-pad run in base_ids is
    # gh*gw -- decode resolution is fixed for the whole video, so spatial
    # dims never vary across cubes (grid_t == L). Lets rebuild_input_ids
    # jump to each run's end instead of scanning it token-by-token.
    base_run_lens: np.ndarray = np.full(grid_t, gh * gw, dtype=np.int64)  # (L,)
    new_ids: np.ndarray = geom.rebuild_input_ids(  # (S',)
        base_ids, video_token_id, plan.cube_counts, base_run_lens
    )
    new_ids_t: torch.Tensor = torch.tensor(new_ids, device=device).unsqueeze(
        0
    )  # (1,S')

    advance: int = max(gh, gw)
    # build_position_ids consumes the flat plan.hw + plan.cube_counts directly
    # (no per-cube regrouping); one advance per cube (grid_t == L). The base
    # row and original run lengths are also required to retain the position of
    # a cube whose rebuilt run is empty: new_ids contains no marker for it.
    # The Cython twin requires real contiguous int64 arrays, not Python lists.
    advance_arr: np.ndarray = np.full(grid_t, advance, dtype=np.int64)  # (L,)
    pos_ids: torch.Tensor = geom.build_position_ids(  # (3, 1, S')
        new_ids,
        video_token_id,
        plan.hw,
        plan.cube_counts,
        advance_arr,
        base_ids_row=base_ids,
        base_run_lens=base_run_lens,
    ).to(device)

    return PackedScales(
        input_ids=new_ids_t,
        position_ids=pos_ids,
        gathered=gathered,
        scale_ids=scale_ids,
        cube_counts=plan.cube_counts,
        order=order,
    )
