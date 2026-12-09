# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse (pruned) Qwen3.5 forward primitives for training + generation.

The inference wrapper (``_wrapper_base._timed_inference``) is wrapped in
``@torch.inference_mode()`` and ends in ``model.generate()`` -- neither can
backprop. M1.4 step-1 SFT (and M2.1's inverted-freeze pruner training) needs a
forward that returns loss with gradients flowing into the trainable half. This
module provides the sparse forward primitives, factored so the frozen half
(decode-time prune + frozen vision tower + frozen merger) is shared across the
callers:

  * :func:`pruned_forward` -- single-shot logits/loss (M1.4.0 tests).
  * :func:`sparse_prepare` -- runs the frozen half under ``no_grad`` and returns
    the trimmed token tensors + detached visual embeds. The trainable step that
    consumes it (``legacy.training.steps.unified_step.UnifiedStep``, which
    subsumed the ``SparseTrainStep`` named here before it was retired) owns the
    trainable embed-lookup + splice + LLM call; keeping those inside one
    ``nn.Module.forward`` is what makes DDP's gradient reduction correct.
  * ``legacy.training.eval.pruned_generate.pruned_generate`` -- eval-time
    generation (in-training VideoMME/HLVid), mirroring the inference wrapper
    minus timing.

The frozen half runs under ``torch.no_grad()`` and its visual output is a
constant; only the trainable half's input embeddings + weights carry gradient.

Shape legend (used in the trailing comments below):
  S_base = base (pre-prune) prompt token length; S' = length after repacking
  P_full = total raw patches in the video (grid_t * grid_h * grid_w)
  K      = kept raw patches; G = alive 2x2 groups (= merged tokens)
  L      = cubes (frame pairs); grid_t == L
  Sc     = number of resolution scales (coarse -> fine); N = packed visual tokens
  Rk/Ck  = scale k's whole-frame merged-group grid; gh/gw = the FINEST one
  llm_hidden / vit_hidden = LLM / ViT hidden dims; 1536 = raw patch feat dim

The existing inference path (``_wrapper_base``) is intentionally left untouched.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, NamedTuple, Optional, Sequence

import numpy as np
import torch

# The token rearrangement (input-id rebuild + coverage-center MRoPE) is shared
# with the M1.4.0 multi-res adapter -- CPU-unit-tested in
# tests/eval/models/multires/test_geom.py and hardened by a merge-reorder
# fix. Importing the module (not just its functions) lets us hand
# it to ``plan_and_gather``, whose first parameter is the ``GeomModule``
# Protocol; training always uses the pure-Python reference (the compiled Cython
# twin is an eval-throughput concern, and ``rebuild_row`` has no twin anyway).
from eval.models.multires import geom as geom_ref
from eval.models.multires.geom import (
    build_position_ids,
    rebuild_input_ids,
    rebuild_row,
    ScaleBundle,
)

# The plan/gather/rebuild half of the eval multi-res adapter, hoisted in M2.4 v6
# Phase 4 precisely so training calls it instead of growing a second copy. It
# imports neither ``_base`` nor ``lmms_eval``, so this stays CPU-importable.
from eval.models.multires.pack import PackedScales, plan_and_gather
from eval.models.qwen35_prune._vision_encoder import encode_kept_patches


class NullTimer:
    """No-op stand-in for ``EvalModel.timer`` used during training / eval.

    ``PrunerMerger`` methods call ``with timer("foo"):`` and some call
    ``timer.record("foo_ms", ms)``. Training doesn't collect per-stage
    timings, so both are no-ops here.
    """

    @contextmanager
    def __call__(self, _key: "str") -> "Iterator[None]":
        yield

    def record(self, _key: "str", _ms: "float") -> "None":
        pass


class SparsePrep(NamedTuple):
    """Output of :func:`sparse_prepare` -- everything the trainable /
    generation forward needs, with the frozen visual path already run.

    All tensors are on the model device. ``merged_embeds`` is a constant
    (computed under ``no_grad``); the token/position/label tensors are
    integer index tensors (never carry grad).
    """

    input_ids: "torch.Tensor"  # (1, S') trimmed
    attention_mask: "torch.Tensor"  # (1, S') trimmed
    position_ids: "torch.Tensor"  # (3, 1, S') trimmed 3D MRoPE
    merged_embeds: "torch.Tensor"  # (G, llm_hidden) frozen visual tokens
    labels: "Optional[torch.Tensor]"  # (1, S') CE targets (-100 masked) or None


def _build_inputs(
    processor: "Any",
    pil_frames: "list[Any]",
    prompt: "str",
    *,
    enable_thinking: "bool",
    system_prompt: "Optional[str]",
    video_metadata: "Optional[Any]" = None,
) -> "Any":
    """Apply the Qwen3-VL chat template -> BatchFeature (prompt only).

    Mirrors ``_Qwen35PruneBase._build_inputs`` (kept in lockstep so the
    trainable / eval paths tokenize identically to inference).
    ``video_metadata`` must go through ``processor_kwargs`` (see that
    method's comment for the transformers 5.10.1 rationale).
    """
    user_content: "list[dict[str, Any]]" = [
        {"type": "video", "video": pil_frames},
        {"type": "text", "text": prompt},
    ]
    messages: "list[dict[str, Any]]" = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    processor_kwargs: "dict[str, Any]" = {"do_sample_frames": False}
    if video_metadata is not None:
        processor_kwargs["video_metadata"] = video_metadata
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
        processor_kwargs=processor_kwargs,
    )


def _trim(
    model: "Any",
    input_ids: "torch.Tensor",  # (1, S)
    attention_mask: "torch.Tensor",  # (1, S)
    group_alive: "torch.Tensor",  # (grid_t, gh, gw) alive 2x2 groups
    video_token_id: "int",
    device: "torch.device",
    *,
    labels: "Optional[torch.Tensor]" = None,  # (1, S) or None
    video_grid_thw: "Optional[torch.Tensor]" = None,  # (1, 3)
    image_grid_thw: "Optional[torch.Tensor]" = None,  # (1, 3)
    mm_token_type_ids: "Optional[torch.Tensor]" = None,  # (1, S)
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]":
    """Delete ``<|video_pad|>`` rows for fully-pruned 2x2 groups + the
    matching rows of the 3D MRoPE position_ids (and of ``labels``, if
    given).

    Mirrors ``_Qwen35PruneBase._trim`` but tensor-in / tensor-out (so it
    works for both the BatchFeature inference path and the pre-tokenized
    SFT path) and additionally trims ``labels`` in lockstep. position_ids
    are integer index tensors (no gradient).

    Returns ``(input_ids', attention_mask', position_ids', labels')``.
    """
    video_mask: "torch.Tensor" = input_ids == video_token_id  # (1, S) bool

    alive_flat: "torch.Tensor" = group_alive.reshape(-1).to(device)  # (G,) bool
    n_placeholders: "int" = int(video_mask.sum().item())
    assert alive_flat.numel() == n_placeholders, (
        f"alive_flat={alive_flat.numel()} vs placeholders={n_placeholders} "
        "-- processor's video grid likely doesn't match our (T, gh, gw)."
    )

    flat_keep: "torch.Tensor" = torch.ones_like(input_ids[0], dtype=torch.bool)  # (S,)
    flat_video_idx: "torch.Tensor" = (
        video_mask[0].nonzero(as_tuple=False).squeeze(-1)  # (P,)
    )
    flat_keep[flat_video_idx] = alive_flat
    keep: "torch.Tensor" = flat_keep.unsqueeze(0)  # (1, S) bool

    new_input_ids: "torch.Tensor" = input_ids[keep].unsqueeze(0)  # (1, S')
    new_attention_mask: "torch.Tensor" = attention_mask[keep].unsqueeze(0)  # (1, S')
    new_labels: "Optional[torch.Tensor]" = (
        labels[keep].unsqueeze(0) if labels is not None else None  # (1, S')
    )

    if mm_token_type_ids is None:
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)  # (1, S)
        mm_token_type_ids[video_mask] = 2

    position_ids_full, _ = model.model.get_rope_index(  # (3, 1, S)
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
    )
    position_ids_trimmed: "torch.Tensor" = position_ids_full[:, keep].view(
        3, 1, -1
    )  # (3, 1, S')
    return new_input_ids, new_attention_mask, position_ids_trimmed, new_labels


class PackedSparse(NamedTuple):
    """Output of :func:`_pack_scales` -- the repacked prompt for any scale count.

    The first four fields are the historical ``_trim`` / :func:`_pack_single_scale`
    4-tuple (and are returned in that order by the one-scale wrapper); the rest
    are the multi-scale bookkeeping a coarse+fine caller needs to splice and to
    account tokens per tier.

    Attributes:
        input_ids (torch.Tensor): ``(1, S')`` rebuilt ids on ``device`` -- each
            cube's ``<|video_pad|>`` run resized to its kept-token count.
        attention_mask (torch.Tensor): ``(1, S')`` index-aligned with
            ``input_ids`` (video slots forced to 1; everything else verbatim).
        position_ids (torch.Tensor): ``(3, 1, S')`` coverage-center MRoPE.
        labels (Optional[torch.Tensor]): ``(1, S')`` CE targets with every video
            slot ``-100``, or ``None`` when the caller passed no labels.
        merged (Optional[torch.Tensor]): ``(N, llm_hidden)`` the packed visual
            stream in final token order, or ``None`` in plan-only mode (no
            ``merged_list`` given -- see :func:`_pack_scales`).
        scale_ids (torch.Tensor): ``(N,)`` scale index per packed visual token --
            0 = coarsest. The per-tier token accounting PLAN_v6 §3.4 charges the
            budget with reads this.
        cube_counts (np.ndarray): ``(L,)`` packed visual tokens per cube, summed
            over ALL scales.
        order (np.ndarray): ``(N, 2)`` per token ``(scale_idx, row_in_scale)``.
    """

    input_ids: torch.Tensor  # (1, S')
    attention_mask: torch.Tensor  # (1, S')
    position_ids: torch.Tensor  # (3, 1, S')
    labels: Optional[torch.Tensor]  # (1, S') or None
    merged: Optional[torch.Tensor]  # (N, llm_hidden) or None (plan-only)
    scale_ids: torch.Tensor  # (N,)
    cube_counts: np.ndarray  # (L,)
    order: np.ndarray  # (N, 2)


def _pack_scales(
    input_ids: torch.Tensor,  # (1, S_base)
    attention_mask: torch.Tensor,  # (1, S_base)
    alive_list: Sequence[np.ndarray | torch.Tensor],  # per scale (L,Rk,Ck) bool
    scale_grids: np.ndarray,  # (Sc, 2) per scale (Rk, Ck)
    video_token_id: int,
    device: torch.device,
    *,
    gh: int,
    gw: int,
    labels: Optional[torch.Tensor] = None,  # (1, S_base) or None
    finest_list: Optional[np.ndarray] = None,  # (Sc, 2) or None -> all (gh, gw)
    merged_list: Optional[list[torch.Tensor]] = None,  # per scale (Kg, llm_hidden)
    llm_hidden: int = 0,
) -> PackedSparse:
    """Repack a prompt for **N resolution scales** (M2.4 v6 coarse tier).

    The generalisation of :func:`_pack_single_scale`. The scale geometry now
    comes from the CALLER (``alive_list`` + ``scale_grids``) instead of being
    inferred from one ``group_alive.shape``, which is what lets a coarse
    whole-frame tier (``geom.coarse_scale_spec``) ride alongside the pruned
    finest grid. Scales are ordered **coarse -> fine**, and within every cube the
    packer emits them in that order (PLAN_v6 §3.4).

    Delegates the plan / gather / id-rebuild / MRoPE to
    ``multires.pack.plan_and_gather`` -- the SAME function the eval wrapper
    (``Qwen35MultiRes._pack``) calls -- so training and deployment cannot drift
    in how they lay out a coarse+fine stream. The pieces added on top are the two
    parallel rows (``attention_mask`` / ``labels``) and the arithmetic asserts.

    **Why labels/attention go through ``geom.rebuild_row`` and not a keep mask.**
    They used to be built as ``base_row[keep]`` with ``keep`` the FINE
    per-merged-group keep mask. That mask has exactly one entry per finest group,
    so with a second (coarse) scale the rows come out the WRONG LENGTH -- and
    silently, since nothing downstream cross-checks them against ``cube_counts``.
    ``rebuild_row`` instead resizes each cube's video run to ``cube_counts[ci]``,
    so the rows are index-aligned with ``input_ids`` for any number of scales.

    **Why that is still byte-identical at one scale** (hard requirement:
    ``coarse_m=0`` must not move): ``rebuild_row`` writes a CONSTANT ``fill`` at
    every video slot, whereas ``base_row[keep]`` copied the base row's value at
    each *surviving* video slot. The two agree only because of two properties of
    this codebase's callers, both pinned by the asserts below --

      * ``attention_mask`` is ``torch.ones_like(input_ids)``
        (``training/data/distill_dataset.py``), so every video slot is already
        ``1 == fill``; and
      * ``labels`` is ``[-100] * S_prompt ++ target`` and the video pads live in
        the prompt, so every video slot is already ``-100 == fill``.

    Do NOT "simplify" either rebuild back into a boolean index on the strength of
    that identity: it holds for the *inputs*, not for the operation.

    Args:
        input_ids (torch.Tensor): ``(1, S_base)`` base processor ids, containing
            one maximal ``<|video_pad|>`` run of ``gh * gw`` per cube.
        attention_mask (torch.Tensor): ``(1, S_base)`` parallel attention mask.
        alive_list (Sequence[np.ndarray | torch.Tensor]): per scale, the
            ``(L, Rk, Ck)`` bool keep mask, coarse -> fine. ``Sequence`` (not
            ``list``) because ``list`` is invariant: a caller holding a
            ``list[np.ndarray]`` -- e.g. ``ScaleBundle.alive_list`` -- could not
            otherwise pass it. Accepts a device
            tensor (the pruner keeps its finest mask on-GPU) or numpy (what
            ``encode.encode_scales`` returns); normalized to numpy bool here.
        scale_grids (np.ndarray): ``(Sc, 2)`` per-scale ``(Rk, Ck)``; must match
            each ``alive_list`` entry's trailing dims.
        video_token_id (int): the ``<|video_pad|>`` id.
        device (torch.device): device for all four returned index tensors.
        gh (int): finest merged rows (``grid_h // 2``) -- the coverage-center crop
            bound AND the per-cube base run length (with ``gw``).
        gw (int): finest merged columns (``grid_w // 2``).
        labels (Optional[torch.Tensor]): ``(1, S_base)`` CE targets, or ``None``.
        finest_list (Optional[np.ndarray]): ``(Sc, 2)`` per-scale coverage-center
            target grid. ``None`` (the default) means ``(gh, gw)`` for every
            scale, which is exactly what ``geom.coarse_scale_spec`` emits; pass
            ``ScaleBundle.finest_list`` through when a backend disagrees.
        merged_list (Optional[list[torch.Tensor]]): per scale, the
            ``(Kg, llm_hidden)`` encoded+merged tokens. ``None`` selects
            **plan-only mode**: no visual stream is gathered and ``merged`` comes
            back ``None``. That is only sound when the caller splices its own
            merged tensor AND the plan order is the identity, i.e. a single scale
            -- which is why :func:`_pack_single_scale` (one scale, caller-owned
            splice) is the only user of it.
        llm_hidden (int): merged-token width; ignored in plan-only mode.

    Returns:
        PackedSparse: the repacked prompt + the multi-scale bookkeeping.

    Raises:
        AssertionError: on any structural disagreement -- scale-grid vs
            alive-mask shape, a base video-pad count that isn't ``L * gh * gw``,
            an attention/label row whose video slots aren't already the fill
            value, a planned token count that doesn't match the alive count
            (a coverage-center crop, which must not happen), or a rebuilt row
            length that disagrees with ``S'``.
    """
    n_scales: int = len(alive_list)
    assert n_scales >= 1, "_pack_scales needs at least one scale"
    sg: np.ndarray = np.ascontiguousarray(scale_grids, dtype=np.int64)  # (Sc, 2)
    assert sg.shape == (
        n_scales,
        2,
    ), f"scale_grids {sg.shape} != ({n_scales}, 2) -- one (Rk, Ck) row per scale"
    # Every scale's coverage centre maps into the FINEST grid unless the caller
    # says otherwise (AutoGaze's per-tile grids are the only exception in-repo).
    fl: np.ndarray = (  # (Sc, 2)
        np.tile(np.asarray([gh, gw], dtype=np.int64), (n_scales, 1))
        if finest_list is None
        else np.ascontiguousarray(finest_list, dtype=np.int64)
    )
    assert fl.shape == (n_scales, 2), f"finest_list {fl.shape} != ({n_scales}, 2)"

    # Normalize the ragged keep masks to CPU numpy bool -- the packer, the
    # rebuilds and the position math are all numpy, and this is the single
    # GPU->CPU hop for the finest mask (mirrors encode_scales' alive_t.cpu()).
    alive_np: list[np.ndarray] = [
        np.asarray(
            a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a, dtype=bool
        )  # (L, Rk, Ck)
        for a in alive_list
    ]
    L: int = int(alive_np[0].shape[0])
    for i, a in enumerate(alive_np):
        assert a.ndim == 3, f"scale {i} alive mask must be (L, Rk, Ck), got {a.shape}"
        assert int(a.shape[0]) == L, (
            f"scale {i} has {int(a.shape[0])} cubes but scale 0 has {L} -- every "
            "scale is a resize of the SAME frames, so L must agree"
        )
        assert (int(a.shape[1]), int(a.shape[2])) == (int(sg[i, 0]), int(sg[i, 1])), (
            f"scale {i} alive grid {a.shape[1:]} != scale_grids[{i}]="
            f"{(int(sg[i, 0]), int(sg[i, 1]))}"
        )

    # Rows we need on the CPU anyway (rebuild_row is numpy). Doing the
    # video-slot bookkeeping here rather than with a GPU bool mask also drops a
    # device sync the old single-scale path paid on every call.
    base_ids: np.ndarray = np.ascontiguousarray(  # (S_base,)
        input_ids[0].detach().cpu().numpy(), dtype=np.int64
    )
    base_video: np.ndarray = base_ids == video_token_id  # (S_base,) bool
    n_placeholders: int = int(base_video.sum())
    assert n_placeholders == L * gh * gw, (
        f"base video-pad slots={n_placeholders} vs L*gh*gw={L * gh * gw} "
        "-- the processor's video grid doesn't match our (L, gh, gw)."
    )
    base_run_lens: np.ndarray = np.full(  # (L,) pre-prune runs, one per cube
        L, gh * gw, dtype=np.int64
    )

    attn_row: np.ndarray = np.asarray(  # (S_base,)
        attention_mask[0].detach().cpu().numpy(), dtype=np.int64
    )
    assert bool(np.all(attn_row[base_video] == 1)), (
        "attention_mask must be 1 at every <|video_pad|> slot -- rebuild_row "
        "writes fill=1 there, so a 0 would be silently flipped"
    )
    labels_row: Optional[np.ndarray] = None  # (S_base,)
    if labels is not None:
        labels_row = np.asarray(labels[0].detach().cpu().numpy(), dtype=np.int64)
        assert bool(np.all(labels_row[base_video] == -100)), (
            "labels must be -100 at every <|video_pad|> slot (a video row is "
            "never a CE target) -- rebuild_row writes fill=-100 there"
        )

    total_alive: int = int(sum(int(a.sum()) for a in alive_np))

    cube_counts: np.ndarray  # (L,)
    new_input_ids: torch.Tensor  # (1, S')
    position_ids: torch.Tensor  # (3, 1, S')
    merged: Optional[torch.Tensor]  # (N, llm_hidden) or None
    scale_ids: torch.Tensor  # (N,)
    order: np.ndarray  # (N, 2)
    if total_alive == 0:
        # DEGENERATE: every group pruned. ``plan_and_gather`` deliberately
        # RAISES here (an eval prompt with no video tokens would splice nothing
        # and answer blind) -- but M2.4's LocalVerifier.score_hard_mask packs an
        # all-dead mask ON PURPOSE as its zero-keep rollout, so this path must
        # keep returning a video-free prompt exactly as it did before v6.
        # Reached only with a finest-only config: a coarse tier is always kept,
        # so ``total_alive >= L * cgh * cgw > 0`` whenever one is present.
        cube_counts = np.zeros(L, dtype=np.int64)
        new_ids: np.ndarray = rebuild_input_ids(  # (S',)
            base_ids, video_token_id, cube_counts, base_run_lens
        )
        new_input_ids = (
            torch.from_numpy(new_ids).to(input_ids.dtype).view(1, -1).to(device)
        )
        # No video run survives, so build_position_ids degenerates to a plain
        # 0..S'-1 ramp on all three MRoPE axes and never reads ``hw``.
        position_ids = build_position_ids(
            new_ids,
            video_token_id,
            np.zeros((0, 2), dtype=np.int64),  # (0, 2) no coverage centres
            cube_counts,
            np.full(L, max(gh, gw), dtype=np.int64),  # (L,) per-cube advance
        ).to(device)
        merged = None
        scale_ids = torch.zeros(0, dtype=torch.int64, device=device)  # (0,)
        order = np.zeros((0, 2), dtype=np.int64)  # (0, 2)
    else:
        # Plan-only mode: hand ``plan_and_gather`` zero-WIDTH merged blocks (one
        # per scale, correctly sized in rows) so the plan / rebuild / MRoPE work
        # runs through the one shared implementation while the gather itself
        # copies nothing. Cheaper and far less error-prone than forking a
        # "plan but don't gather" twin of that function here.
        gather_hidden: int = llm_hidden if merged_list is not None else 0
        merged_in: list[torch.Tensor] = (  # per scale (Kg, llm_hidden | 0)
            merged_list
            if merged_list is not None
            else [torch.empty((int(a.sum()), 0), device=device) for a in alive_np]
        )
        assert (
            len(merged_in) == n_scales
        ), f"merged_list has {len(merged_in)} scales, alive_list has {n_scales}"
        bundle: ScaleBundle = ScaleBundle(
            scale_grids=sg,
            merged_list=merged_in,
            alive_list=alive_np,
            finest_list=fl,
            scores_list=[None] * n_scales,  # gates stay in the eval wrapper
        )
        packed: PackedScales = plan_and_gather(
            geom_ref,
            bundle,
            input_ids[0],  # (S_base,) 1-D, as plan_and_gather expects
            grid_t=L,
            gh=gh,
            gw=gw,
            video_token_id=video_token_id,
            llm_hidden=gather_hidden,
            device=device,
        )
        cube_counts = packed.cube_counts
        new_input_ids = packed.input_ids.to(input_ids.dtype)
        position_ids = packed.position_ids
        merged = packed.gathered if merged_list is not None else None
        scale_ids = packed.scale_ids
        order = packed.order
        # Summed over ALL scales now (the single-scale form compared against one
        # mask's popcount). A shortfall means the coverage-centre crop dropped
        # tokens -- impossible while every ``finest`` is the real (gh, gw), and a
        # budget-accounting bug the moment it isn't (PLAN_v6 §3.4).
        assert int(cube_counts.sum()) == total_alive, (
            f"packer planned {int(cube_counts.sum())} tokens but the scales keep "
            f"{total_alive} -- coverage-centre crop? check finest_list vs "
            f"(gh, gw)=({gh}, {gw})"
        )

    # ---- the two parallel rows, index-aligned with input_ids by construction ----
    new_attention_mask: torch.Tensor = (  # (1, S')
        torch.from_numpy(
            rebuild_row(
                attn_row,
                base_ids,
                video_token_id,
                cube_counts,
                base_run_lens,
                fill=1,  # a kept visual token is always attended
            )
        )
        .to(attention_mask.dtype)
        .view(1, -1)
        .to(device)
    )
    new_labels: Optional[torch.Tensor] = None  # (1, S')
    if labels_row is not None and labels is not None:
        new_labels = (
            torch.from_numpy(
                rebuild_row(
                    labels_row,
                    base_ids,
                    video_token_id,
                    cube_counts,
                    base_run_lens,
                    fill=-100,  # never score a video row
                )
            )
            .to(labels.dtype)
            .view(1, -1)
            .to(device)
        )

    # ---- arithmetic cross-checks ----
    # S' = S_base - (all base video pads) + (all packed visual tokens). At one
    # scale this is the old ``S' == keep.sum()``; with a coarse tier S' can now
    # be LARGER than the fine alive count, which is exactly the case a keep-mask
    # boolean index would have got wrong.
    s_prime: int = int(new_input_ids.shape[1])
    expected: int = int(input_ids.shape[1]) - L * gh * gw + int(cube_counts.sum())
    assert s_prime == expected, (
        f"rebuilt S'={s_prime} != S_base({int(input_ids.shape[1])}) - "
        f"L*gh*gw({L * gh * gw}) + packed({int(cube_counts.sum())})={expected}"
    )
    assert (
        int(new_attention_mask.shape[1]) == s_prime
    ), f"attention_mask S'={int(new_attention_mask.shape[1])} != ids S'={s_prime}"
    assert (
        new_labels is None or int(new_labels.shape[1]) == s_prime
    ), "labels row is not index-aligned with input_ids"

    return PackedSparse(
        input_ids=new_input_ids,
        attention_mask=new_attention_mask,
        position_ids=position_ids,
        labels=new_labels,
        merged=merged,
        scale_ids=scale_ids,
        cube_counts=cube_counts,
        order=order,
    )


def _pack_single_scale(
    model: Any,
    input_ids: torch.Tensor,  # (1, S_base)
    attention_mask: torch.Tensor,  # (1, S_base)
    group_alive: torch.Tensor,  # (grid_t, gh, gw) alive 2x2 groups
    video_token_id: int,
    device: torch.device,
    *,
    labels: Optional[torch.Tensor] = None,  # (1, S_base) or None
    video_grid_thw: Optional[torch.Tensor] = None,  # (1, 3)
    image_grid_thw: Optional[torch.Tensor] = None,  # (1, 3)
    mm_token_type_ids: Optional[torch.Tensor] = None,  # (1, S_base)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Single-scale token rearrangement -- the one-scale case of
    :func:`_pack_scales`.

    Drop-in replacement for :func:`_trim` that routes the (error-prone)
    input-id rebuild + coverage-center MRoPE through the CPU-unit-tested
    ``multires`` packer at a SINGLE (fine) scale, so all of M1.4.x rides one
    tested rearrangement path (M1.4.0 inference, M1.4.2 step-1 SFT, M2.4's
    ``LocalVerifier``).

    ``coverage_center`` is the identity when ``scale == finest`` (geom.py), so
    for a single-resolution keep mask this is OUTPUT-IDENTICAL to :func:`_trim`
    (native ``get_rope_index`` + drop) -- given the two caller properties
    :func:`_pack_scales` asserts (all-ones attention, ``-100`` video labels).
    That byte-for-byte equivalence is the regression gate in
    ``tests/eval/models/qwen35_prune/test_train_forward_pack.py`` (GPU) and
    ``tests/training/forward/test_pack_scales.py`` (CPU).

    It stays a **thin wrapper** rather than its own implementation so the
    coarse-tier work cannot fork the finest-only path that 12 live M2.4 v6
    training jobs run: whatever ``_pack_scales`` does at ``Sc=1`` is what they get.

    ``model`` / ``image_grid_thw`` are accepted for signature-parity with
    :func:`_trim` but unused -- the packer needs neither the model nor native
    ``get_rope_index``. ``video_grid_thw`` is likewise implied by
    ``group_alive``'s shape. When the processor supplies
    ``mm_token_type_ids``, the row is checked against the video-placeholder
    layout before the shared packer constructs coverage-centre positions.

    Args:
        model (Any): unused; signature parity with :func:`_trim`.
        input_ids (torch.Tensor): ``(1, S_base)`` base processor ids.
        attention_mask (torch.Tensor): ``(1, S_base)`` parallel attention mask.
        group_alive (torch.Tensor): ``(grid_t, gh, gw)`` bool keep-per-2x2-group;
            its shape IS the finest grid.
        video_token_id (int): the ``<|video_pad|>`` id.
        device (torch.device): device for the four returned tensors.
        labels (Optional[torch.Tensor]): ``(1, S_base)`` CE targets, or ``None``.
        video_grid_thw (Optional[torch.Tensor]): unused; parity only.
        image_grid_thw (Optional[torch.Tensor]): unused; parity only.
        mm_token_type_ids (Optional[torch.Tensor]): Processor modality row,
            validated as text=0/video=2 when present.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        ``(input_ids', attention_mask', position_ids', labels')`` with shapes
        ``(1, S')``, ``(1, S')``, ``(3, 1, S')`` and ``(1, S')``/``None``.

    Raises:
        AssertionError: propagated from :func:`_pack_scales`.
    """
    del model, image_grid_thw, video_grid_thw  # packer needs none

    if mm_token_type_ids is not None:
        expected_mm_token_type_ids: torch.Tensor = torch.zeros_like(  # (1,S_base)
            input_ids,
            dtype=torch.int32,
        )
        expected_mm_token_type_ids[input_ids == video_token_id] = 2
        processor_mm_token_type_ids: torch.Tensor = mm_token_type_ids.to(
            device=input_ids.device,
            dtype=torch.int32,
        )
        assert processor_mm_token_type_ids.shape == input_ids.shape, (
            "processor mm_token_type_ids shape differs from input_ids: "
            f"{tuple(processor_mm_token_type_ids.shape)} != {tuple(input_ids.shape)}"
        )
        assert torch.equal(
            processor_mm_token_type_ids,
            expected_mm_token_type_ids,
        ), (
            "processor mm_token_type_ids disagrees with text=0/video=2 "
            "input-token layout"
        )

    # The one scale IS the finest grid, so group_alive's trailing dims give the
    # crop bounds / base run length; the cube count L is re-derived downstream.
    gh, gw = (int(x) for x in group_alive.shape[1:])
    packed: PackedSparse = _pack_scales(
        input_ids,
        attention_mask,
        [group_alive],
        np.asarray([[gh, gw]], dtype=np.int64),  # (1, 2)
        video_token_id,
        device,
        gh=gh,
        gw=gw,
        labels=labels,
        # Plan-only: the caller (sparse_prepare / LocalVerifier) splices the
        # merged tensor it already holds. Safe at ONE scale because the plan
        # order is then the identity -- argwhere's row-major (t, R, C) walk is
        # exactly the order merge_alive_groups emitted the rows in.
        merged_list=None,
    )
    return (
        packed.input_ids,
        packed.attention_mask,
        packed.position_ids,
        packed.labels,
    )


def sparse_prepare(
    model: "Any",
    method: "Any",
    video_token_id: "int",
    device: "torch.device",
    *,
    input_ids: "torch.Tensor",  # (1, S)
    attention_mask: "torch.Tensor",  # (1, S)
    pixel_values: "torch.Tensor",  # (P_full, 1536)
    video_grid_thw: "torch.Tensor",  # (1, 3)
    pil_frames: "list[Any]",
    prompt: "str",
    labels: "Optional[torch.Tensor]" = None,  # (1, S) or None
    image_grid_thw: "Optional[torch.Tensor]" = None,
    mm_token_type_ids: "Optional[torch.Tensor]" = None,
) -> "SparsePrep":
    """Run the FROZEN half: prune -> sparse ViT -> merge -> pack.

    The final step (input-id rebuild + MRoPE) goes through the shared,
    CPU-tested single-scale packer (:func:`_pack_single_scale`), which is
    output-identical to the older :func:`_trim` but on the same code path
    M1.4.0 / step-2 use.

    Everything here runs under ``torch.no_grad()`` -- the pruner, the
    vision tower, and the merger are all frozen in step 1, so their
    output is a constant. The returned ``merged_embeds`` is spliced into
    a (grad-carrying) ``inputs_embeds`` by the *caller* (SparseTrainStep
    / pruned_forward / pruned_generate), which is where the trainable
    embedding lookup happens.

    Args mirror the pieces the training data loader produces per sample
    (``input_ids`` may be prompt-only for generation, or prompt+target
    for SFT -- the trim only touches video-pad rows, which are always in
    the user turn, so both work).
    """
    timer: "NullTimer" = NullTimer()
    visual: "Any" = model.model.visual

    with torch.no_grad():
        keep: "torch.BoolTensor" = method.prune(  # (P_full,) bool keep-per-patch
            pil_frames=pil_frames,
            prompt=prompt,
            grid_thw=video_grid_thw,
            pixel_values=pixel_values,
            device=device,
            timer=timer,
        )
        kept_hidden: "torch.Tensor" = encode_kept_patches(  # (K, vit_hidden)
            visual, pixel_values.type(visual.dtype), video_grid_thw, keep
        )
        # merged_embeds: (G, llm_hidden); group_alive: (grid_t, gh, gw) bool
        merged_embeds, group_alive = method.merge(
            kept_hidden=kept_hidden,
            keep_per_patch=keep,
            grid_thw=video_grid_thw,
            visual_module=visual,
            timer=timer,
        )
        input_ids_t, attn_t, pos_t, labels_t = _pack_single_scale(
            model,
            input_ids,
            attention_mask,
            group_alive,
            video_token_id,
            device,
            labels=labels,
            video_grid_thw=video_grid_thw,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )
    return SparsePrep(
        input_ids=input_ids_t,
        attention_mask=attn_t,
        position_ids=pos_t,
        merged_embeds=merged_embeds,
        labels=labels_t,
    )


def _splice_visual(
    model: "Any",
    input_ids: "torch.Tensor",  # (1, S')
    merged_embeds: "torch.Tensor",  # (G, llm_hidden)
    video_token_id: "int",
) -> "torch.Tensor":
    """Trainable embed-lookup + frozen-visual splice -> ``inputs_embeds``.

    ``get_input_embeddings()`` is the LLM's *trainable* embedding table,
    so the returned ``inputs_embeds`` carries gradient for the text
    positions. ``merged_embeds`` is detached (frozen visual path), so it
    contributes as a constant; grad reaches only the text embeddings.
    """
    inputs_embeds: "torch.Tensor" = model.model.get_input_embeddings()(
        input_ids
    )  # (1, S', llm_hidden)
    video_slot_mask: "torch.Tensor" = input_ids == video_token_id  # (1, S') bool
    full_mask: "torch.Tensor" = video_slot_mask.unsqueeze(-1).expand_as(
        inputs_embeds
    )  # (1, S', llm_hidden) bool
    # Cast the frozen visual constant to the *trainable* text-embedding dtype
    # (never the reverse): masked_scatter needs matching dtypes, and downcasting
    # the text embeddings would silently lose precision on the only path that
    # carries gradient -- e.g. if the embedding table is ever held in fp32 under
    # mixed precision. In the uniform-bf16 setup this is a no-op either way.
    inputs_embeds = inputs_embeds.masked_scatter(
        full_mask, merged_embeds.to(inputs_embeds.dtype)
    )
    return inputs_embeds


def pruned_forward(
    *,
    model: "Any",
    processor: "Any",
    method: "Any",
    video_token_id: "int",
    device: "torch.device",
    pil_frames: "list[Any]",
    prompt: "str",
    labels: "Optional[torch.Tensor]" = None,  # (1, S') CE targets or None
    enable_thinking: "bool" = False,
    system_prompt: "Optional[str]" = None,
    video_metadata: "Optional[Any]" = None,
) -> "Any":
    """Backprop-capable single-shot sparse forward: prune -> encode ->
    merge -> LLM. Builds prompt-only inputs internally.

    Kept for the M1.4.0 equivalence/grad tests
    (``tests/eval/models/test_multires.py``): returns the HF
    ``CausalLMOutputWithPast`` (``.logits`` always, ``.loss`` when
    ``labels`` is given); gradients flow into the LLM embeddings +
    transformer weights, the spliced visual tokens are detached.

    The training loop does NOT use this (it uses :func:`sparse_prepare` +
    ``SparseTrainStep`` for DDP-correct gradient sync); this is the
    convenient single-process entry point.
    """
    with torch.no_grad():
        inputs: "Any" = _build_inputs(
            processor,
            pil_frames,
            prompt,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
            video_metadata=video_metadata,
        ).to(device)
        pixel_values: "torch.Tensor" = inputs["pixel_values_videos"].to(
            device
        )  # (P_full, 1536)

    prep: "SparsePrep" = sparse_prepare(
        model,
        method,
        video_token_id,
        device,
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=pixel_values,
        video_grid_thw=inputs["video_grid_thw"],
        pil_frames=pil_frames,
        prompt=prompt,
        labels=None,
        image_grid_thw=inputs.get("image_grid_thw", None),
        mm_token_type_ids=inputs.get("mm_token_type_ids", None),
    )

    # Trainable half: text embeddings (grad) + frozen visual splice.
    inputs_embeds: "torch.Tensor" = _splice_visual(
        model, prep.input_ids, prep.merged_embeds, video_token_id
    )  # (1, S', llm_hidden)
    return model(
        inputs_embeds=inputs_embeds,
        attention_mask=prep.attention_mask,
        position_ids=prep.position_ids,
        labels=labels,
    )
