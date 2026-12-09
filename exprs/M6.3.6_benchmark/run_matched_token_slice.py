# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Serialize duplicate launchers of one native slice before either loads its model.

An idle allocation may be reused while the same one-GPU slice is queued. A shared
POSIX lock lets both launchers retain the original sample-resume contract without
concurrent output writers or cancelling the queued job.
"""

from __future__ import annotations

import argparse
import fcntl
import sys
from collections.abc import Sequence
from pathlib import Path

import run_full_slice as full


def main(argv: Sequence[str] | None = None) -> int:
    """Acquire this slice's shared lock, then run the unchanged native entrypoint.

    Args:
        argv (Sequence[str] | None): Native full-slice CLI arguments.
    Returns:
        int: Existing worker result; authenticated completed slices are no-ops.
    Raises:
        OSError: The shared filesystem cannot open or lock the claim file.
    """
    arguments: list[str] = list(argv) if argv is not None else sys.argv[1:]
    parser: argparse.ArgumentParser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--slice-id", type=int, required=True)
    parser.add_argument("--num-slices", type=int, required=True)
    args, _ = parser.parse_known_args(arguments)
    claim: Path = (
        args.output_dir / "_claims" / f"slice_{args.slice_id}_of_{args.num_slices}.lock"
    )
    claim.parent.mkdir(parents=True, exist_ok=True)
    with claim.open("a") as descriptor:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        return full.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
