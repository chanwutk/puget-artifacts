# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fail-fast preflight: assert the *fastest* execution kernels are actually
active before a benchmark run, so runtime numbers are never silently degraded
by a missing optimization (a slow fallback kernel).

Motivation
----------
A "runtime" benchmark is only meaningful if every cell runs the same, fastest
available kernels. Several optimizations fall back **silently** when their
library is absent -- most dangerously ``flash-linear-attention`` (fla): without
it, Qwen3.5's 24 linear-attention layers use a pure-torch path that is both far
slower AND OOMs at long sequences. cuDNN mismatches and a missing ``flash-attn``
are other silent-degradation traps. This module turns those silent fallbacks
into a **hard failure at model-load time**.

Policy
------
By default (no env set) a missing optimization **raises** ``RuntimeError`` and
the job dies immediately -- better a loud failure than a quietly slow result.
Opt out via ``STOVE_ALLOW_SLOW_IMPL``:

* ``STOVE_ALLOW_SLOW_IMPL=1`` (or ``true``/``all``/``*``) -- allow ALL slow
  fallbacks (downgrade every failure to a warning).
* ``STOVE_ALLOW_SLOW_IMPL=fla,causal_conv1d`` -- allow only the named checks to
  fall back; any OTHER missing optimization still fails hard.

Checks (each is a named, individually opt-out-able unit):

* ``cudnn``          -- cuDNN available + enabled + a tiny conv runs (catches the
  CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH trap).
* ``fa2``            -- ``flash-attn`` importable AND the model resolved every
  attention submodule (root/vision/text) to ``flash_attention_2`` (no eager/sdpa).
* ``fla``            -- ``flash-linear-attention`` present (Qwen3.5 linear-attn
  fast delta-rule kernel). N/A (auto-pass) for models with no linear-attn layers.
* ``causal_conv1d``  -- the other half of Qwen3.5's linear-attn fast path
  (accelerates the short causal conv; flips ``is_fast_path_available`` True).
  N/A for models with no linear-attn layers.

Adding a future check: append a ``check_*`` producing a :class:`CheckResult`
into :func:`run_checks`; it is enforced-by-default and opt-out-able by its name.
"""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass
from typing import Any, Optional

OPT_OUT_ENV = "STOVE_ALLOW_SLOW_IMPL"
_ALLOW_ALL = "*"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one preflight check.

    ``name`` is the stable, lowercase opt-out key (matched against
    ``STOVE_ALLOW_SLOW_IMPL``). ``ok`` True = the fast path is active.
    ``detail`` describes what was observed; ``fix`` is the remediation hint.
    """

    name: str
    ok: bool
    detail: str
    fix: str = ""


# =====================================================================
# Pure logic (unit-tested on CPU) -- opt-out parsing + fail/warn split
# =====================================================================


def parse_opt_out(env_val: "Optional[str]") -> "set[str]":
    """Parse ``STOVE_ALLOW_SLOW_IMPL`` into a set of allowed check-names.

    ``None``/empty -> ``set()`` (nothing allowed; every failure is hard).
    A truthy scalar (``1``/``true``/``yes``/``all``/``*``) -> ``{"*"}`` (allow
    all). Otherwise a comma/space-separated, case-insensitive list of names.
    """
    if not env_val or not env_val.strip():
        return set()
    v: "str" = env_val.strip().lower()
    if v in ("1", "true", "yes", "all", _ALLOW_ALL):
        return {_ALLOW_ALL}
    return {tok for tok in re.split(r"[,\s]+", v) if tok}


def _allowed(name: "str", allow: "set[str]") -> "bool":
    """True if ``name`` is opted out (explicitly or via the ``*`` wildcard)."""
    return _ALLOW_ALL in allow or name in allow


def classify(
    results: "list[CheckResult]", allow: "set[str]"
) -> "tuple[list[CheckResult], list[CheckResult]]":
    """Split failed checks into (hard, soft).

    A failed check is **hard** (fails the run) unless its name is opted out via
    ``allow``, in which case it is **soft** (warn-only). Passing checks are
    ignored. Order is preserved.
    """
    failed: "list[CheckResult]" = [r for r in results if not r.ok]
    hard: "list[CheckResult]" = [r for r in failed if not _allowed(r.name, allow)]
    soft: "list[CheckResult]" = [r for r in failed if _allowed(r.name, allow)]
    return hard, soft


def _format(results: "list[CheckResult]") -> "str":
    """Multi-line 'name: detail (fix: ...)' block for a list of results."""
    lines: "list[str]" = []
    for r in results:
        fix: "str" = f"  [fix: {r.fix}]" if r.fix else ""
        lines.append(f"  - {r.name}: {r.detail}{fix}")
    return "\n".join(lines)


# =====================================================================
# The individual probes (need a live torch / CUDA env)
# =====================================================================


def _has_linear_attn(model: "Any") -> "bool":
    """True if ``model`` has Qwen3.5-style linear-attention layers (so the fla /
    causal_conv1d fast-path checks apply). Detected structurally (a module with
    the swappable ``chunk_gated_delta_rule`` attr) with a model_type fallback."""
    if model is None:
        return False
    try:
        for mod in model.modules():
            if hasattr(mod, "chunk_gated_delta_rule"):
                return True
    except Exception:
        pass
    mt: "str" = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    return "qwen3_5" in mt or "qwen3.5" in mt


def check_cudnn() -> "CheckResult":
    """cuDNN available + enabled + a tiny conv actually runs on the GPU."""
    import torch

    if not torch.cuda.is_available():
        # No GPU -> the benchmark can't run its fast kernels at all; flag it.
        return CheckResult("cudnn", False, "CUDA not available", "run on a GPU node")
    avail: "bool" = bool(torch.backends.cudnn.is_available())
    enabled: "bool" = bool(torch.backends.cudnn.enabled)
    ver: "Optional[int]" = torch.backends.cudnn.version()
    if not (avail and enabled):
        return CheckResult(
            "cudnn",
            False,
            f"available={avail}, enabled={enabled}, version={ver}",
            "ensure torch was built with cuDNN and it is not disabled",
        )
    # Smoke a tiny conv: catches CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH (a
    # bundled-vs-system cuDNN skew that only surfaces on the first cuDNN call).
    try:
        x: "torch.Tensor" = torch.randn(1, 1, 8, 8, device="cuda", dtype=torch.float16)
        w: "torch.Tensor" = torch.randn(1, 1, 3, 3, device="cuda", dtype=torch.float16)
        with torch.no_grad():
            torch.nn.functional.conv2d(x, w)
        torch.cuda.synchronize()
    except Exception as e:  # sublibrary mismatch, etc.
        return CheckResult(
            "cudnn",
            False,
            f"conv smoke failed: {type(e).__name__}: {e}",
            "fix the cuDNN version skew",
        )
    return CheckResult("cudnn", True, f"enabled, version={ver}, conv smoke OK")


def _collect_attn_impls(model: "Any") -> "list[tuple[str, str]]":
    """Walk the config tree collecting (component, _attn_implementation)."""
    impls: "list[tuple[str, str]]" = []
    seen: "set[int]" = set()

    def _walk(prefix: "str", obj: "Any") -> "None":
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        impl: "Any" = getattr(obj, "_attn_implementation", None)
        if impl is not None:
            impls.append((prefix or "root", str(impl)))
        for child_attr in ("vision_config", "text_config", "llm_config"):
            child: "Any" = getattr(obj, child_attr, None)
            if hasattr(child, "config"):
                child = child.config
            _walk(f"{prefix}.{child_attr}" if prefix else child_attr, child)

    _walk("", getattr(model, "config", None))
    return impls


def check_fa2(model: "Any") -> "CheckResult":
    """``flash-attn`` importable AND every attention submodule is FA2."""
    try:
        import flash_attn  # noqa: F401  (Tri Dao package)
        import flash_attn_2_cuda  # noqa: F401  (C ext -- fails on bad wheels)
    except Exception as e:
        return CheckResult(
            "fa2",
            False,
            f"flash-attn import failed: {type(e).__name__}: {e}",
            "install the flash-attn 2 wheel matching torch/cuda/abi",
        )
    if model is None:
        return CheckResult("fa2", True, "flash-attn importable (model not inspected)")
    impls: "list[tuple[str, str]]" = _collect_attn_impls(model)
    bad: "list[tuple[str, str]]" = [
        (k, v) for k, v in impls if v != "flash_attention_2"
    ]
    if bad:
        return CheckResult(
            "fa2",
            False,
            "non-FA2 attention: " + ", ".join(f"{k}={v}" for k, v in bad),
            "pass attn_implementation='flash_attention_2' for all submodules",
        )
    got: "str" = ", ".join(f"{k}={v}" for k, v in impls) or "flash-attn importable"
    return CheckResult("fa2", True, got)


def check_fla(model: "Any") -> "CheckResult":
    """flash-linear-attention present (Qwen3.5 delta-rule fast kernel)."""
    if not _has_linear_attn(model):
        return CheckResult("fla", True, "n/a (no linear-attn layers)")
    try:
        from transformers.utils.import_utils import is_flash_linear_attention_available

        ok: "bool" = bool(is_flash_linear_attention_available())
    except Exception as e:
        return CheckResult(
            "fla", False, f"probe failed: {e}", "pip install flash-linear-attention"
        )
    if not ok:
        return CheckResult(
            "fla",
            False,
            "flash-linear-attention NOT available (linear-attn uses "
            "the slow torch fallback that OOMs at long sequences)",
            "pip install flash-linear-attention",
        )
    return CheckResult("fla", True, "flash-linear-attention available")


def check_causal_conv1d(model: "Any") -> "CheckResult":
    """causal-conv1d present (other half of Qwen3.5's linear-attn fast path)."""
    if not _has_linear_attn(model):
        return CheckResult("causal_conv1d", True, "n/a (no linear-attn layers)")
    try:
        from transformers.utils.import_utils import is_causal_conv1d_available

        ok: "bool" = bool(is_causal_conv1d_available())
    except Exception as e:
        return CheckResult(
            "causal_conv1d", False, f"probe failed: {e}", "pip install causal-conv1d"
        )
    if not ok:
        return CheckResult(
            "causal_conv1d",
            False,
            "causal-conv1d NOT available (short conv uses the torch fallback; "
            "is_fast_path_available stays False)",
            "pip install causal-conv1d",
        )
    return CheckResult("causal_conv1d", True, "causal-conv1d available")


def run_checks(model: "Any") -> "list[CheckResult]":
    """Run every preflight check. Extend here to enforce a new optimization."""
    return [
        check_cudnn(),
        check_fa2(model),
        check_fla(model),
        check_causal_conv1d(model),
    ]


# =====================================================================
# Entry point -- call once at model-load time
# =====================================================================


def assert_fast_impls(model: "Any" = None, *, label: "str" = "model") -> "None":
    """Assert all fast-impl checks pass; raise unless opted out.

    Call once right after loading the model (GPU present). Logs a one-line PASS
    summary; on failure raises ``RuntimeError`` listing what's missing + fixes,
    unless the failing checks are opted out via ``STOVE_ALLOW_SLOW_IMPL`` (in
    which case they downgrade to a ``warnings.warn`` / log line).
    """
    from loguru import logger as eval_logger

    allow: "set[str]" = parse_opt_out(os.environ.get(OPT_OUT_ENV))
    results: "list[CheckResult]" = run_checks(model)
    hard, soft = classify(results, allow)

    passed: "list[str]" = [f"{r.name}({r.detail})" for r in results if r.ok]
    eval_logger.info(f"[perf-preflight] {label}: PASS " + " | ".join(passed))

    if soft:
        msg_soft: "str" = (
            f"[perf-preflight] {label}: {len(soft)} slow fallback(s) ALLOWED via "
            f"{OPT_OUT_ENV} -- runtime may be degraded:\n{_format(soft)}"
        )
        eval_logger.warning(msg_soft)
        warnings.warn(msg_soft, RuntimeWarning, stacklevel=2)

    if hard:
        raise RuntimeError(
            f"[perf-preflight] {label}: {len(hard)} required optimization(s) "
            f"unavailable -- benchmark runtime would be silently degraded:\n"
            f"{_format(hard)}\n"
            f"Install the missing piece(s), or set {OPT_OUT_ENV}="
            + ",".join(r.name for r in hard)
            + f" (or {OPT_OUT_ENV}=1 to allow all) to run anyway."
        )
