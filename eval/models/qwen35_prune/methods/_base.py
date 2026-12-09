# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""PrunerMerger protocol -- the one swappable axis of the Qwen3.5
prune framework.

A method bundles two phases that run at different points in the
pipeline:

  prune()  -- after the HF processor, before the vision encoder.
              Decides which pre-merger patches survive.
  merge()  -- after the vision encoder (which sees only kept rows).
              Produces post-merger tokens for the LLM.

State (cached scores, learned weights, segmenter handles, ...) lives
on ``self`` so prune() and merge() can share information.

Sub-bucket timing: the wrapper passes its ``self.timer`` context
manager in via the ``timer`` kwarg.  Methods that want to break out
their internals (e.g. fastsam_ms vs clip_score_ms) call
``with timer("fastsam_ms"):`` etc.; methods that don't simply ignore
the kwarg.
"""

from typing import Callable, ContextManager, Protocol, runtime_checkable

import torch

TimerFn = Callable[[str], ContextManager]


@runtime_checkable
class PrunerMerger(Protocol):
    """Two-phase prune+merge method."""

    name: str  # registry key; methods/__init__.py uses this

    def prune(
        self,
        *,
        pil_frames: list,
        prompt: str,
        grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        device: torch.device,
        timer: TimerFn,
    ) -> torch.BoolTensor:
        """Return a ``(grid_t * grid_h * grid_w,)`` bool keep-per-patch
        tensor on ``device``.
        """
        ...

    def merge(
        self,
        *,
        kept_hidden: torch.Tensor,
        keep_per_patch: torch.BoolTensor,
        grid_thw: torch.Tensor,
        visual_module: torch.nn.Module,
        timer: TimerFn,
    ) -> tuple:
        """Return ``(merged_tokens, group_alive)``.

        ``merged_tokens``: ``(K_groups, llm_hidden_size)`` post-merger
            tokens to splice into ``inputs_embeds`` at the video-pad
            slots.
        ``group_alive``: ``(T, gh, gw)`` bool indicating which 2x2
            groups survived.  The wrapper uses this to trim
            ``<|video_pad|>`` placeholders + the corresponding rows of
            the 3D MRoPE position_ids.
        """
        ...
