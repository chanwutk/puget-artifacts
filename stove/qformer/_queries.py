# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""K=32 learnable query tokens -- the Q-Former's "what to look for" slots.

DESIGN (``stove/DESIGN.md`` Section 2.4, "The Three Players" / item 1):

  Q_learn in R^(K x D), K=32.  Randomly initialised, trained end-to-end.
  Each slot specialises into a different aspect of the retrieval task
  (e.g. "color-relevant patches", "object boundaries").

In v1 (perf-only) these stay random.  The class is a thin
``nn.Module`` wrapper around a single parameter so that:

  * ``self.parameters()`` picks it up for ``.to(device)`` propagation.
  * Future ablations (different K, different init scheme, prefix tuning
    from a frozen tokenizer, etc.) can swap this module without
    touching the orchestrator.
"""

import torch
import torch.nn as nn


class LearnedQueries(nn.Module):
    """Holder for the K x D learnable query parameter."""

    def __init__(self, num_queries: int = 32, hidden_size: int = 768) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.hidden_size = hidden_size
        # std=0.02 mirrors the BERT/Q-Former init convention.
        self.weight = nn.Parameter(torch.randn(num_queries, hidden_size) * 0.02)

    def forward(self, batch_size: "int" = 1) -> torch.Tensor:
        """Return ``(batch_size, K, D)`` -- a batched view of the parameter.

        ``batch_size`` defaults to 1 (the per-sample contract). Larger
        values broadcast the same learned queries across the batch via
        ``expand`` (a view, no copy), so the batched Q-Former forward
        shares one query bank across all samples.
        """
        return self.weight.unsqueeze(0).expand(batch_size, -1, -1)
