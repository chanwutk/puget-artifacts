"""
Custom model registration for the eval harness.

Models defined in this package are registered into lmms_eval's
AVAILABLE_MODELS dict on import, so they can be referenced via
``--model <name>`` on the CLI.

To add a new model/technique:
  1. Create a new module under eval/models/ (e.g. eval/models/my_technique.py)
  2. Define a model class that inherits from lmms_eval.api.model.lmms
  3. Add an entry to CUSTOM_MODELS below mapping the CLI name to
     (module_name, class_name)

Example:
    # eval/models/llava_dycoke.py
    from lmms_eval.models.llava_onevision import Llava_OneVision

    class LlavaDyCoke(Llava_OneVision):
        # ... override generate_until / loglikelihood ...
        pass

    # Then in CUSTOM_MODELS:
    CUSTOM_MODELS = {
        "llava_dycoke": ("llava_dycoke", "LlavaDyCoke"),
    }
"""

from __future__ import annotations

import importlib

# MediaLog (Meta-internal media logger) is unavailable in this GitHub-mirrored
# project; stdlib ``logging`` is the project standard (see CLAUDE.md "Logging").
# lint-ignore: MediaLogEverywhere
import logging
import sys
from types import ModuleType

# Module logger; failed model registrations are surfaced here instead of
# being silently swallowed (see register_custom_models).
# lint-ignore: MediaLogEverywhere
logger: logging.Logger = logging.getLogger(__name__)

# Map of CLI model name -> (module_name, class_name).
# module_name is relative to eval.models (this package).
CUSTOM_MODELS: dict[str, tuple[str, str]] = {
    "llava_trim": ("llava_trim", "LlavaTrim"),
    # Literal port of the NVlabs Quick Start example
    # (https://github.com/NVlabs/VILA/tree/main/vila_hd/nvila_hd_video)
    # with per-stage timing instrumentation.  Use as baseline.
    "nvila_hd_video": ("nvila_hd_video", "NvilaHdVideo"),
    # HD-Video weights as-is, AutoGaze + spatial tiling disabled at
    # inference (gazing_ratio=1.0, max_tiles_video=1).  Measures
    # AutoGaze selection's contribution within HD-Video's pipeline.
    "nvila_video": ("nvila_video", "NvilaVideo"),
    # Vanilla NVILA-8B-Video (Efficient-Large-Model weights) via VILA
    # 2.0's load_pretrained_model.  Different model family from
    # ``nvila_video`` (which is HD-Video weights w/ AutoGaze disabled).
    "nvila_video_old": ("nvila_video_old", "NvilaVideoOld"),
    "qwen35_4b": ("qwen35_4b", "Qwen35_4B"),
    # 9B shares the Qwen35_4B wrapper class; the actual model size is
    # selected at load time via the ``pretrained=`` model_arg, so both 4B
    # and 9B route through the same module/class (not a copy-paste error).
    "qwen35_9b": ("qwen35_4b", "Qwen35_4B"),
    "qwen35_4b_prune": ("qwen35_4b_prune", "Qwen35_4B_Prune"),
    # M1.4.0 (B): AutoGaze multi-resolution (coarse+fine) -> Qwen3.5-VL via
    # per-scale forward + coverage-center MRoPE packing.
    "qwen35_multires": ("qwen35_multires", "Qwen35MultiRes"),
    # M3.3.1 stage 2 / M3.3 baseline: Vista-LLM's query-guided pruner on its
    # as-published Qwen2.5-VL-7B host. Runs THEIR code from the
    # third_party/vista_llm submodule, pinned to the audited commit ec4e4a1e.
    # Needs the stove-m331-vista env -- transformers 4.52.4, not our 5.10.x.
    "qwen35_multires_m331": ("qwen35_multires_m331", "Qwen35MultiResM331"),
    "qwen35_multires_m63": ("qwen35_multires_m63", "Qwen35MultiResM63"),
    "qwen35_multires_m612": ("qwen35_multires_m612", "Qwen35MultiResM612"),
    "qwen35_multires_m49": ("qwen35_multires_m49", "Qwen35MultiResM49"),
    "vista_qwen25vl": ("vista_qwen25vl", "VistaQwen25VL"),
    # M3.3.1 stage 3 / M3.3 cell: the same pruner ported to OUR Qwen3.5-4B host.
    # Reuses their scout + three helpers verbatim from the same submodule and
    # writes only the splice, which is host-bound (Qwen3.5 breaks the visual
    # span into per-cube runs, so their stride arithmetic does not transfer).
    # Needs an env with transformers 5.10 + FA2 + fla/causal_conv1d, e.g.
    # stove-m21 -- NOT stove-m331-vista.
    "vista_qwen35_4b": ("vista_qwen35_4b", "VistaQwen35_4B"),
    # M3.3.1 stage 3, arm 3: the same host as vista_qwen35_4b, but running
    # THEIR _process_dynamic_video_tokens in forward instead of our splice
    # before generate -- a fork of stock Qwen3.5 carried in the same submodule
    # (third_party/vista_llm/Qwen35/). Exists so the arm-1-vs-arm-2 latency gap
    # stops conflating "Qwen2.5-VL vs Qwen3.5" with "their splice vs ours".
    # Same env as vista_qwen35_4b. See exprs/M3.3.1_vista_llm/REPORT.md,
    # "Appendix -- the Qwen3.5 port".
    "vista_qwen35_native": ("vista_qwen35_native", "VistaQwen35Native"),
    # Same native Vista path, with cube-aligned vision batches for HLVid.
    "vista_qwen35_4b_hlvid": ("vista_qwen35_4b_hlvid", "VistaQwen35_4B_HLVid"),
}


def register_custom_models() -> None:
    """Register all custom models into lmms_eval's AVAILABLE_MODELS.

    Returns:
        None.
    """
    from lmms_eval.models import AVAILABLE_MODELS

    for model_name, (module_name, class_name) in CUSTOM_MODELS.items():
        if model_name in AVAILABLE_MODELS:
            continue

        # Alias the module so lmms_eval's get_model() can find it
        # via __import__("lmms_eval.models.<name>", ...).
        full_module: str = f"eval.models.{module_name}"
        try:
            mod: ModuleType = importlib.import_module(full_module)
            sys.modules[f"lmms_eval.models.{model_name}"] = mod
        except ImportError as exc:
            # Model deps may legitimately be absent in this env (e.g. NVILA
            # models in a Qwen-only env) -- skip, but warn so a genuine
            # import bug (typo, syntax error) isn't silently swallowed into a
            # confusing downstream "model not found".
            logger.warning(
                "Skipping model %r: import of %s failed: %s",
                model_name,
                full_module,
                exc,
            )
            continue

        AVAILABLE_MODELS[model_name] = class_name
