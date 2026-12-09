#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train all remaining epochs of one stage without waiting for validation."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from train_epoch import _run, report_safe


def _parser() -> argparse.ArgumentParser:
    """Build the long-stage command-line contract.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.set_defaults(all_epochs=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one restart-safe stage allocation with epoch-boundary publication.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.

    Returns:
        int: Zero after natural completion or an authenticated completed no-op.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    log_dir: Path = args.output_root.expanduser().resolve() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rank: int = int(os.environ.get("RANK", "0"))
    logging.basicConfig(
        filename=log_dir / f"train_stage{args.stage}_rank{rank}.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("starting all-epoch stage training")
    report_safe(0.0)
    _run(args)
    report_safe(100.0)
    logging.info("completed all-epoch stage training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
