"""The paper's optional FlashAttention execution policy."""

import os
from contextlib import contextmanager, nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .model import FrameRelevanceOutput, PugetPruner, TemporalPrunerBatch
from .model.common._attention import attention_backend


@contextmanager
def flash_attention():
    """Require FlashAttention for unmasked calls unless PUGET_ENFORCE_FA=0."""
    if os.environ.get("PUGET_ENFORCE_FA", "1").strip() == "0":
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
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if batch.vision_inputs.is_cuda else nullcontext()
        with torch.inference_mode(), flash_attention(), autocast:
            return super().frame_logits(batch)
