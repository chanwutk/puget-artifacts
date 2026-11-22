"""Mean pooling from post-cross-attention patches to frame summaries."""

from __future__ import annotations

import torch
from torch import nn

class MeanFrameSummary(nn.Module):
    """Preserve the parameter-free FP32 per-frame mean without RNG draws."""

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Summarize each unpadded frame independently.

        Args:
            patches (torch.Tensor): Post-cross-attention patches ``(B,F,P,H)``.

        Returns:
            torch.Tensor: Frame summaries ``(B,F,H)`` in the input dtype.
        """
        return (patches.sum(dim=-2, dtype=torch.float32) / patches.shape[-2]).to(
            dtype=patches.dtype
        )
