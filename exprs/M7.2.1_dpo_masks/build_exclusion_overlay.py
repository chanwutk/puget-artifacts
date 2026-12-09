#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate an explicit exclusion inventory and publish a canonical overlay."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for import_root in (REPO_ROOT, EXPERIMENT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m721.exclusions import (  # noqa: E402
    exclusion_overlay_from_payload,
    ExclusionOverlay,
    reconcile_exclusion_overlay,
    ReconciledOverlay,
    write_exclusion_overlay,
)
from m721.plan import load_run_plan, RunPlan  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the strict overlay-construction CLI.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument(
        "--inventory",
        type=Path,
        required=True,
        help="JSON payload with schema_version, base_plan_sha256, and exclusions",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Reconcile explicit inventory against a plan and publish its overlay.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after publication or identical-file validation.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    plan: RunPlan = load_run_plan(args.plan_dir, args.expected_plan_sha256)
    if args.inventory.is_symlink() or not args.inventory.is_file():
        raise ValueError("exclusion inventory must be a regular non-symlink file")
    try:
        raw: object = json.loads(args.inventory.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("cannot parse exclusion inventory") from error
    overlay: ExclusionOverlay = exclusion_overlay_from_payload(raw)
    reconciled: ReconciledOverlay = reconcile_exclusion_overlay(plan, overlay)
    published: bool = write_exclusion_overlay(args.output, overlay)
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("m721.build_exclusion_overlay").info(
        "overlay=%s videos=%d contexts=%d published=%s output=%s",
        overlay.sha256(),
        len(overlay.exclusions),
        len(reconciled.excluded_context_ids),
        published,
        args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
