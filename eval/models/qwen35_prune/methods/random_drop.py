# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Random per-2x2x2-group drop with adjustable retention rate.

A question-agnostic baseline: each 2x2x2 group (= 2 cubes x 2 spatial
rows x 2 spatial cols = 8 patches) is kept with probability
``retention_rate``, independently of every other group.  The draw
is deterministic across runs: a single ``torch.Generator`` is
seeded in ``__init__`` and reused for every sample.

Three concrete subclasses are registered (one per retention rate)
so the CLI can pick them by name -- ``method=random_drop_04`` -- and
each ends up in its own ``results_config.yaml`` row.

Geometry helper + group-aligned merger live in
``eval/models/qwen35_prune/_group_keep.py``; see that file for the
``(T_pair, gi, gj)`` group axis convention.
"""

import torch

from eval.models.qwen35_prune._group_keep import (
    group_aligned_merge,
    keep_per_patch_from_2x2x2_groups,
)


class _RandomDropBase:
    """Random per-2x2x2-group drop at a fixed retention rate.

    Deterministic across runs given the same seed.  Same group geometry
    yields the same keep mask every time, so the cache below makes the
    prune phase ~free after the first sample of a given grid shape.
    """

    retention_rate: float  # subclass sets

    def __init__(self, *, device: torch.device, seed: int = 42) -> None:
        self._device = device
        # CUDA RNG state for reproducibility.  Generator state advances
        # each draw; cache keys by (T_pair, gh, gw, rate) so a given
        # grid only triggers a draw once per process lifetime.
        self._gen = torch.Generator(device=device).manual_seed(int(seed))
        self._cache: dict[tuple, torch.BoolTensor] = {}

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
        """Draw a random keep mask on 2x2x2 groups, broadcast to per-patch."""
        del pil_frames, prompt, pixel_values  # not used; protocol-required

        grid_t = int(grid_thw[0, 0].item())
        grid_h = int(grid_thw[0, 1].item())
        grid_w = int(grid_thw[0, 2].item())
        T_pair = grid_t // 2
        gh = grid_h // 2
        gw = grid_w // 2

        key = (T_pair, gh, gw, float(self.retention_rate))
        if key not in self._cache:
            with timer("random_draw_ms"):
                u = torch.rand(
                    (T_pair, gh, gw),
                    generator=self._gen,
                    device=device,
                )
                self._cache[key] = u < float(self.retention_rate)
        group_keep = self._cache[key]
        return keep_per_patch_from_2x2x2_groups(group_keep, grid_thw, device)

    # ------------------------------------------------------------------
    # Phase 2: merge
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
        """Shared group-aligned merge (mean-pad is a no-op here)."""
        del timer  # no sub-buckets in merge for this method
        return group_aligned_merge(kept_hidden, keep_per_patch, grid_thw, visual_module)


class RandomDrop02(_RandomDropBase):
    name = "random_drop_02"
    retention_rate = 0.20


class RandomDrop04(_RandomDropBase):
    name = "random_drop_04"
    retention_rate = 0.40


class RandomDrop08(_RandomDropBase):
    name = "random_drop_08"
    retention_rate = 0.80
