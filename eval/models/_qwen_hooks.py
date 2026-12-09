# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-specific hook installers for ``eval/models/qwen35_4b.py``.

Mirrors the structure of ``_nvila_hooks.py``: a canonical bundle that
populates the unified 7-bucket schema (consumed by REPORT.ipynb +
AUTOGAZE_RUNTIME_ANALYZE.ipynb), and an opt-in "legacy" bundle that
adds three Qwen-specific sub-residuals (``video_features_residual_ms``,
``outer_forward_residual_ms``, ``inner_forward_residual_ms``).

Why the legacy split exists.  The sub-residuals were added during the
original generate_residual_ms decomposition (when we first noticed
~170 ms unaccounted for per Qwen sample), and they're still useful for
debugging that residual -- but no consumer reads them, so installing
them by default costs two forward-hooks per generate iter
(``_outer_forward_total_ms`` + ``_inner_forward_total_ms``) plus
``wrap_timed_method`` on ``compute_3d_position_ids`` for free.

The legacy hooks are opt-in via the ``STOVE_QWEN_LEGACY_HOOKS`` env
var, mirroring ``STOVE_COUNT_HOOKS`` / ``STOVE_DETAILED_VIT_PRE`` in
``_nvila_hooks.py``.
"""

import os
from typing import Any

from eval.models._base import EvalModel


def _legacy_enabled() -> bool:
    return os.environ.get("STOVE_QWEN_LEGACY_HOOKS", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def install_qwen35_canonical_hooks(
    eval_model: EvalModel, model: Any, *, split_llm: bool = True
) -> None:
    """Install the canonical 5-bucket scheme for Qwen3.5.

    Qwen3.5 (``Qwen3_5ForConditionalGeneration``) layer layout::

        self._model                  -- top-level (LM head)
          .model                     -- Qwen3_5Model (multimodal fusion)
            .visual                  -- Qwen3_5VisionModel
              .patch_embed           -- single patch-embed conv
              .blocks (ModuleList)   -- ViT transformer layers
              .merger                -- PatchMerger (mm projector)
            .language_model          -- Qwen3 LLM backbone

    Hooks installed:
      - ``visual`` (total, scaffolding for ``vit_ms`` derivation),
      - ``patch_embed`` -> ``vit_preprocess_ms``,
      - ``merger`` -> ``project_ms``,
      - ``language_model`` -> ``prefill_ms`` / ``answer_ms`` via
        :py:meth:`EvalModel.install_prefill_answer_split_hooks`.

    Derive ``vit_ms`` and ``generate_residual_ms`` afterwards via
    :func:`derive_qwen35_canonical_residuals`.

    ``split_llm=False`` installs everything EXCEPT the prefill/answer split, for
    a caller that runs ``generate`` more than once per document (a
    time-to-first-token probe capped at one token, then the answering call).
    The split buckets by forward-call index within the DOCUMENT, not within a
    ``generate``, so with the hooks live from here the probe's forward would
    take index 0 and the ANSWERING call's prefill would be billed to
    ``answer_ms`` -- decode inflated by a whole prefill, silently. Such a caller
    installs the split itself, after its probe. Default True keeps every
    existing caller byte-identical.

    Hooks ``visual`` (total) + ``patch_embed`` + ``merger`` and
    derives ``vit_ms`` as the residual rather than hooking the 27
    encoder blocks individually -- both correct; the residual saves
    26 cuda-event pairs per visual forward.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        return
    if hasattr(inner, "visual"):
        eval_model.install_timed_hooks(inner.visual, "_visual_total_ms")
        if hasattr(inner.visual, "patch_embed"):
            eval_model.install_timed_hooks(
                inner.visual.patch_embed, "vit_preprocess_ms"
            )
        if hasattr(inner.visual, "merger"):
            eval_model.install_timed_hooks(inner.visual.merger, "project_ms")
    if split_llm and hasattr(inner, "language_model"):
        eval_model.install_prefill_answer_split_hooks(inner.language_model)


def derive_qwen35_canonical_residuals(eval_model: EvalModel) -> None:
    """Compute ``vit_ms`` = ``_visual_total_ms`` minus
    (``vit_preprocess_ms`` + ``project_ms``) and the umbrella
    ``generate_residual_ms``.

    Call from ``_finalize_timing`` after the canonical hooks fire.
    """
    eval_model._derive_residual(
        "vit_ms",
        "_visual_total_ms",
        ("vit_preprocess_ms", "project_ms"),
    )
    eval_model.derive_generate_residual_ms()


def install_qwen35_residual_hooks_legacy(eval_model: EvalModel, model: Any) -> None:
    """Opt-in: three extra Qwen sub-residuals on top of the canonical bundle.

    Adds:
      - ``video_features_total_ms`` -- wrap on ``inner.get_video_features``,
        fires once per inference (iter 0).  Residual captures dtype
        cast on ``pixel_values``, ``pooler_output`` access, and
        ``cat(video_embeds).to(device, dtype)``.
      - ``position_id_ms`` -- wrap on ``inner.compute_3d_position_ids``
        (Qwen3-VL's MRoPE position computation), fires every iter.
      - ``_outer_forward_total_ms`` / ``_inner_forward_total_ms`` --
        hooks on ``self._model`` and ``inner``, summed across all
        generate iters.  Used to derive
        ``outer_forward_residual_ms = outer - inner``, which bounds
        the lm_head matmul + outer-forward Python wrapper cost per
        iter; and ``inner_forward_residual_ms = inner - (visual + LM +
        position_id)``, the dominant slice of Qwen's
        ``generate_residual_ms``.

    These were the original sub-residuals used to decompose Qwen's
    ~170 ms ``generate_residual_ms``.  No current consumer (REPORT +
    AUTOGAZE_RUNTIME_ANALYZE notebooks) reads them, so they're opt-in
    via ``STOVE_QWEN_LEGACY_HOOKS=1``.

    Pair with :func:`derive_qwen35_residual_residuals_legacy` in
    ``_finalize_timing``.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        return
    # Both fire on the inner Qwen3_5Model and are real methods on the
    # upstream class.  ``get_video_features`` runs only on iter 0
    # (when pixel_values_videos is present).  ``compute_3d_position_ids``
    # runs every iter (non-trivial per-iter cost).
    if hasattr(inner, "get_video_features"):
        eval_model.wrap_timed_method(
            inner, "get_video_features", "video_features_total_ms"
        )
    if hasattr(inner, "compute_3d_position_ids"):
        eval_model.wrap_timed_method(inner, "compute_3d_position_ids", "position_id_ms")
    # Outer Qwen3_5ForConditionalGeneration.forward, summed across
    # all generate iters.  Used to derive
    # ``outer_forward_residual_ms = outer - inner`` (lm_head + outer
    # Python overhead).  Also hook ``inner`` (Qwen3_5Model) for the
    # residual base of ``inner_forward_residual_ms``.
    eval_model.install_timed_hooks(model, "_outer_forward_total_ms")
    eval_model.install_timed_hooks(inner, "_inner_forward_total_ms")


def install_qwen35_prune_canonical_hooks(eval_model: EvalModel, model: Any) -> None:
    """Canonical hooks for the Qwen3.5 prune wrapper (sparse vision path).

    The prune wrapper (``eval/models/qwen35_prune/_wrapper_base.py``)
    drives the vision encoder directly via ``encode_kept_patches``
    (``patch_embed`` -> per-block ``forward`` -> merger), bypassing
    ``visual.forward`` entirely.  Likewise the merger is invoked from
    ``method.merge`` outside of ``visual.forward``.  So the dense
    installer's hook on ``visual`` would never fire here.

    Hooks installed (same canonical keys as
    :func:`install_qwen35_canonical_hooks`, just measured at finer
    granularity to match the control flow):

      - ``inner.visual.patch_embed`` -> ``vit_preprocess_ms`` (1 call/sample)
      - ``inner.visual.blocks[i]`` for each i -> ``vit_ms`` (N calls
        summed into the one bucket; relies on serial block execution
        so the post-hook always pairs with the latest pre-hook event)
      - ``inner.visual.merger`` -> ``project_ms`` (1 call/sample)
      - ``inner.language_model`` split -> ``prefill_ms`` / ``answer_ms``

    Pair with :func:`derive_qwen35_prune_canonical_residuals` in
    ``_finalize_timing``.  The wrapper is also expected to wrap
    ``model.generate(...)`` in ``self.timer("generate_total_ms")``.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        return
    if hasattr(inner, "visual"):
        if hasattr(inner.visual, "patch_embed"):
            eval_model.install_timed_hooks(
                inner.visual.patch_embed, "vit_preprocess_ms"
            )
        if hasattr(inner.visual, "blocks"):
            for blk in inner.visual.blocks:
                eval_model.install_timed_hooks(blk, "vit_ms")
        if hasattr(inner.visual, "merger"):
            eval_model.install_timed_hooks(inner.visual.merger, "project_ms")
    if hasattr(inner, "language_model"):
        eval_model.install_prefill_answer_split_hooks(inner.language_model)


def derive_qwen35_prune_canonical_residuals(eval_model: EvalModel) -> None:
    """Derive residuals for the Qwen3.5 prune wrapper.

    Unlike :func:`derive_qwen35_canonical_residuals` (which subtracts
    five buckets from ``generate_total_ms``), here only the LLM runs
    inside ``generate(...)`` -- vision/merger happen earlier in the
    wrapper.  So ``generate_residual_ms`` subtracts only the two LLM
    buckets and captures whatever ``generate``'s loop adds on top
    (sampling, KV-cache append, position-id math, the per-iter outer
    ``ForCG.forward`` wrapper).

    Also derives:

      - ``encode_vision_residual_ms`` from the wrapper-side
        ``encode_video_ms`` wall (the wall-clock around
        ``encode_kept_patches``).  Captures the pos-embed lookup,
        rotary computation, the ``keep_per_patch`` indexing,
        ``cu_seqlens`` setup, and any Python overhead in
        ``encode_kept_patches`` that isn't ``patch_embed`` or a ViT
        block forward.

      - ``vit_postprocess_ms`` from the wrapper-side ``merge_ms`` wall
        (the wall-clock around ``method.merge``) minus the merger
        forward's ``project_ms``.  Captures the densify-kept-rows
        scatter, 2x2 reshape/permute, mean-pad fill of partial groups,
        and any Python in ``method.merge`` outside the merger forward.
    """
    eval_model._derive_residual(
        "generate_residual_ms",
        "generate_total_ms",
        ("prefill_ms", "answer_ms"),
        keep_total=True,
        allow_negative=True,
    )
    if "encode_video_ms" in eval_model._current_timing:
        eval_model._derive_residual(
            "encode_vision_residual_ms",
            "encode_video_ms",
            ("vit_preprocess_ms", "vit_ms"),
            keep_total=True,
            allow_negative=True,
        )
    if "merge_ms" in eval_model._current_timing:
        eval_model._derive_residual(
            "vit_postprocess_ms",
            "merge_ms",
            ("project_ms",),
            keep_total=True,
            allow_negative=True,
        )


def derive_qwen35_residual_residuals_legacy(eval_model: EvalModel) -> None:
    """Derive the three opt-in Qwen sub-residuals.

    Must be called from ``_finalize_timing`` AFTER
    :func:`derive_qwen35_canonical_residuals` (it consumes ``vit_ms``).
    """
    # video_features_residual_ms = get_video_features wall-clock minus
    # the hooked sub-stages.  Captures the dtype cast on pixel_values,
    # pooler_output access, and cat+.to() of video embeds.  Fires once
    # per inference (only iter 0 has pixel values).
    eval_model._derive_residual(
        "video_features_residual_ms",
        "video_features_total_ms",
        ("vit_preprocess_ms", "vit_ms", "project_ms"),
        allow_negative=True,
    )
    # outer_forward_residual_ms = outer Qwen3_5ForCG.forward total
    # minus inner Qwen3_5Model.forward total.  Summed across all
    # generate iters.  Bounds the cost of lm_head + outer-forward
    # Python wrapper per iter; what remains in generate_residual_ms
    # after subtracting this is GenerationMixin loop overhead
    # (sampling / KV-cache append).
    eval_model._derive_residual(
        "outer_forward_residual_ms",
        "_outer_forward_total_ms",
        ("_inner_forward_total_ms",),
        allow_negative=True,
    )
    # inner_forward_residual_ms = Qwen3_5Model.forward total minus
    # the hooked sub-stages it contains: visual (= vit_preprocess +
    # vit + project + video_features_residual), language_model
    # (= prefill + answer), and compute_3d_position_ids.  Captures
    # the per-iter Qwen3_5Model overhead BETWEEN our outer-generate
    # hook and the innermost language_model hook -- embed_tokens
    # lookup, position-id arithmetic (repeat_interleave + arange +
    # delta), the masked_scatter at iter 0, and any Python in
    # Qwen3_5Model.forward not captured elsewhere.  Historically the
    # dominant slice of Qwen's generate_residual_ms.
    eval_model._derive_residual(
        "inner_forward_residual_ms",
        "_inner_forward_total_ms",
        (
            "vit_preprocess_ms",
            "vit_ms",
            "project_ms",
            "video_features_residual_ms",
            "position_id_ms",
            "prefill_ms",
            "answer_ms",
        ),
        allow_negative=True,
    )
