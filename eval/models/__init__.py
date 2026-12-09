# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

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
import logging
import sys
from types import ModuleType

# Module logger; failed model registrations are surfaced here instead of
# being silently swallowed (see register_custom_models).
logger: logging.Logger = logging.getLogger(__name__)

# Map of CLI model name -> (module_name, class_name).
# module_name is relative to eval.models (this package).
CUSTOM_MODELS: dict[str, tuple[str, str]] = {
    "qwen35_4b": ("qwen35_4b", "Qwen35_4B"),
    # 9B shares the Qwen35_4B wrapper class; the actual model size is
    # selected at load time via the ``pretrained=`` model_arg, so both 4B
    # and 9B route through the same module/class (not a copy-paste error).
    "qwen35_9b": ("qwen35_4b", "Qwen35_4B"),
    "qwen35_4b_prune": ("qwen35_4b_prune", "Qwen35_4B_Prune"),
    # Multi-resolution (coarse+fine) Qwen3.5-VL host with pluggable pruner
    # backends: per-scale forward + coverage-center MRoPE packing.
    "qwen35_multires": ("qwen35_multires", "Qwen35MultiRes"),
    "qwen35_multires_m331": ("qwen35_multires_m331", "Qwen35MultiResM331"),
    "qwen35_multires_m63": ("qwen35_multires_m63", "Qwen35MultiResM63"),
    "qwen35_multires_m612": ("qwen35_multires_m612", "Qwen35MultiResM612"),
    "qwen35_multires_m49": ("qwen35_multires_m49", "Qwen35MultiResM49"),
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
