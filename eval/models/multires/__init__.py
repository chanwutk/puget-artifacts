# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-resolution input-adapter package for ``qwen35_multires``.

Consolidates the pieces the Qwen3.5-VL multi-res adapter is built from,
split by concern so each stays small and independently testable:

  * ``geom``     -- pure geometry / packing: coverage-center MRoPE,
                    ``plan_multires_tokens``, ``rebuild_input_ids``,
                    ``build_position_ids`` + the ``ScaleSpec`` / ``ScaleBundle`` /
                    ``MultiResPlan`` contracts and grid constants (CPU-only,
                    unit-testable without the lmms-eval stack).
  * ``resize``   -- PIL resize recipes (``apply_resize_ops`` /
                    ``resize_pad_leader``).
  * ``patchify`` -- on-GPU resize + Qwen patchify (``frames_to_gpu`` /
                    ``build_pixels_gpu`` / ``build_pixels_gpu_chunked``).
  * ``backends`` -- the pluggable pruner backends (qformer / autogaze / none)
                    that emit per-scale ``ScaleSpec`` decisions.

The wrapper (``eval/models/qwen35_multires.py``) owns the shared
resize -> build -> ViT encode -> merge -> pack -> generate pipeline and
imports these submodules explicitly. No re-exports here, so importing the
package is side-effect free (no torch / daemon spawn at import time).
"""
