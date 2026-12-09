#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish an immutable M4.9.5 validation plan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]
HERE: Path = Path(__file__).resolve().parent
for root in (ROOT, HERE):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from m495.plan import write_plan  # noqa: E402


def main() -> int:
    """Parse arguments and publish a plan.

    Returns:
        int: Zero after publication.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-plan", type=Path, required=True)
    parser.add_argument(
        "--validation-vision-cache-completion", type=Path, required=True
    )
    parser.add_argument("--validation-text-cache-completion", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=32)
    args: argparse.Namespace = parser.parse_args()
    write_plan(
        args.output,
        training_plan=args.training_plan,
        validation_vision_cache_completion=args.validation_vision_cache_completion,
        validation_text_cache_completion=args.validation_text_cache_completion,
        num_shards=args.num_shards,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
