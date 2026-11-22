"""The paper's optional FlashAttention execution policy."""

import os
from contextlib import contextmanager

from torch.nn.attention import SDPBackend, sdpa_kernel

from .model import FrameRelevanceOutput, PugetPruner, TemporalPrunerBatch
from .model.common._attention import attention_backend


@contextmanager
def flash_attention():
    """Require FlashAttention for unmasked calls unless STOVE_ENFORCE_FA=0."""
    if os.environ.get("STOVE_ENFORCE_FA", "1").strip() == "0":
        yield
        return
    token = attention_backend.set(lambda: sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]))
    try:
        yield
    finally:
        attention_backend.reset(token)


class FlashAttentionPruner(PugetPruner):
    """Apply the runtime policy around the shared model's scoring method."""

    def frame_logits(self, batch: TemporalPrunerBatch) -> FrameRelevanceOutput:
        with flash_attention():
            return super().frame_logits(batch)
