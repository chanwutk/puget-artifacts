# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""FastSAM + (lazy) CLIP segmenter used to pick keep-patches per frame.

Extracted verbatim from the original ``qwen35_4b_prune.py``; the only
change is the move into its own module.
"""

import os
from typing import List, Optional

import numpy as np
import torch
from loguru import logger as eval_logger


class _FastSAMSegmenter:
    """Lazy-loaded FastSAM + question-conditioned mask scoring.

    Returns binary masks at original frame resolution. ultralytics'
    FastSAM ``__call__(..., texts=...)`` returns text-CLIP-filtered masks
    per frame.

    Default weights: ``FastSAM-s.pt`` -- the small variant (~23 MB),
    much faster than ``-x`` (~138 MB) with marginal accuracy difference
    for our coarse 14x14-patch-grid coverage use case. Override via the
    ``fastsam_weights`` model arg.
    """

    def __init__(
        self,
        device: torch.device,
        weights: str = "FastSAM-s.pt",
        batch_size: int = 32,
    ):
        from ultralytics import FastSAM  # noqa: F401 - import-time check

        self.device = device
        self.weights = weights
        self.batch_size = int(batch_size)
        self._model = None
        self._clip_model = None
        self._clip_preprocess = None

    @property
    def model(self):
        if self._model is None:
            from ultralytics import FastSAM

            # Resolve to an absolute path under $STOVE_ULTRALYTICS_CACHE
            # (if set). This both honors
            # the cache layout and avoids ultralytics' download bug
            # where missing weights get written to CWD instead of
            # weights_dir.
            weights = self.weights
            cache_dir = os.environ.get("STOVE_ULTRALYTICS_CACHE")
            if cache_dir and not os.path.isabs(weights):
                resolved = os.path.join(cache_dir, weights)
                if os.path.exists(resolved) or not os.path.exists(weights):
                    weights = resolved
            eval_logger.info(f"Loading FastSAM weights ({weights})")
            self._model = FastSAM(weights)
        return self._model

    def _ensure_clip(self):
        """Load a CLIP model for the empty-mask fallback (patch-scoring).

        Optional: only used when FastSAM returns no mask for a frame.
        If openai-clip isn't installed, the fallback degrades to
        center-K patch selection (free, deterministic).
        """
        if self._clip_model is not None:
            return
        try:
            import clip  # type: ignore - openai-clip (optional)

            # Honor $STOVE_CLIP_CACHE if set;
            # falls back to clip's default (~/.cache/clip) if unset.
            download_root = os.environ.get("STOVE_CLIP_CACHE") or None
            eval_logger.info(
                f"Loading OpenAI CLIP (ViT-B/32) for patch fallback "
                f"(download_root={download_root or 'default'})"
            )
            self._clip_model, self._clip_preprocess = clip.load(
                "ViT-B/32",
                device=str(self.device),
                download_root=download_root,
            )
        except ImportError:
            # openai-clip not installed -> use center-K fallback
            self._clip_model = None
            self._clip_preprocess = None
        except Exception as e:
            eval_logger.warning(f"CLIP load failed ({e}); falling back to center-K")
            self._clip_model = None
            self._clip_preprocess = None

    def segment_frames(
        self,
        pil_frames: List,
        question: str,
        conf: float = 0.25,
        iou: float = 0.7,
    ) -> List[Optional[np.ndarray]]:
        """Run FastSAM on each frame, return list of binary masks.

        Batched: feeds up to ``self.batch_size`` frames per ultralytics
        call.  Returns one entry per input frame: an ``(H, W)`` bool
        numpy mask, or ``None`` if FastSAM found nothing matching the
        prompt.
        """
        masks: List[Optional[np.ndarray]] = [None] * len(pil_frames)
        for start in range(0, len(pil_frames), self.batch_size):
            batch = pil_frames[start : start + self.batch_size]
            try:
                results = self.model(
                    batch,
                    device=str(self.device),
                    conf=conf,
                    iou=iou,
                    texts=question,
                    verbose=False,
                )
            except Exception as e:
                eval_logger.warning(
                    f"FastSAM batch [{start}:{start + len(batch)}] failed: {e}"
                )
                continue
            for i, r in enumerate(results):
                if r is None or r.masks is None or len(r.masks) == 0:
                    continue
                m_arr = r.masks.data.detach().cpu().numpy()  # (N, H, W) float
                masks[start + i] = m_arr.sum(axis=0) > 0
        return masks
