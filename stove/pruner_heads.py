# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pruner-head taxonomy: which M1.8 scorer heads fuse both cube frames natively.

Single source of truth for the single-frame vs native-2-frame head split, so the
``score_every_frame`` default can be **derived from the head version** at every
call site instead of being hardcoded. Hardcoded ``score_every_frame=False``
defaults are the recurring "leader-only" bug: a single-frame v8 head silently
scoring only the cube leader (see ``exprs/M2.4_rl_budget_accuracy/
SCORE_EVERY_FRAME_AUDIT.md``). Kept torch-free so it is importable on the login
node and inside light config modules (``m242.config``, the SLURM generators).
"""

from __future__ import annotations

# M1.8 scorer heads that fuse BOTH frames of each temporal cube *natively* -- v11/
# v12 fuse late (ScoreHead2), v13 fuses early (LinearFrameMerge), v14-v19 add a
# cross-cube temporal window. They see both frames by construction, so
# ``score_every_frame`` is moot and is ignored (``Siglip2TilePruner._score_leaders``
# short-circuits these before reading the flag). The single-frame heads (v1..v10,
# incl. v8) DO honor the flag, and scoring every cube frame (True) is the correct
# project-wide setting for them. This is the one place the split is defined.
NATIVE_2FRAME_HEADS: frozenset[str] = frozenset(
    {"v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19"}
)


def derive_score_every_frame(qformer_version: str) -> bool:
    """Return the correct ``score_every_frame`` for a pruner head version.

    Use this to resolve a ``None``-sentinel default rather than hardcoding False.
    Single-frame heads (v1..v10, incl. v8) must score every cube frame; native
    2-frame heads fuse both frames themselves and ignore the flag, so False is the
    semantically-null value recorded for them.

    Args:
        qformer_version (str): M1.8 scorer head version, e.g. ``"v8"`` / ``"v11"``
            / ``"v15"``.

    Returns:
        bool: ``False`` for a native 2-frame head (:data:`NATIVE_2FRAME_HEADS`),
            ``True`` otherwise (single-frame head scores every cube frame).
    """
    return qformer_version not in NATIVE_2FRAME_HEADS
