# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the M4.3 routing input from every LLaVA-Video-178K multiple-choice file.

Each LLaVA record is one conversation about one video. Only its first human
turn (and the GPT answer right after it) is kept, so a multi-turn conversation
contributes exactly one question. Questions that an earlier routing run already
classified are skipped, so their routes are not paid for twice.

Question text follows the first M6.2 manifest (``m62_muse_input_v1``): the
``<image>`` placeholder and the trailing "Please ..." answer-format instruction
are removed, and the lettered choices stay in the text. ``run_muse.py`` strips
the choices again before anything is sent to Muse.

Sample IDs are ``<subset>-<record id>-<record index:05d>-00``. The subset prefix
is needed because record IDs and list indices repeat across files. The first
routing run used the same form without the prefix, and skipping compares against
that form.

Usage:
    python exprs/M4.3_temporal_pruning/prepare_llava_mcqa.py \\
        --qa-dir /path/to/datasets/llava_video_178k_mc_qa \\
        --routed /path/to/artifacts/M4.3_temporal_pruning/full_max_v1/routes.jsonl \\
        --output /path/to/datasets/m43_llava_mcqa_first_turn_v1/input.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from stove.datasets.llava_video_178k import (
    clean_question as clean_question,
    FirstTurn,
    parse_first_turn,
)

JsonObject = dict[str, Any]

# The only subset whose records the first routing run used; its IDs had no prefix.
LEGACY_SUBSET: str = "0_30_s_academic_v0_1"


def legacy_sample_id(record_id: str, index: int) -> str:
    """Return the unprefixed ID the first routing run used for a first turn.

    Args:
        record_id (str): LLaVA record ``id``.
        index (int): Record position in its JSON file.

    Returns:
        str: ``<record id>-<index:05d>-00``.
    """
    return f"{record_id}-{index:05d}-00"


def sha256_file(path: Path) -> str:
    """Hash a file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Hex SHA-256 digest.
    """
    digest: Any = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_routed_ids(path: Path) -> set[str]:
    """Load sample IDs that already have a route.

    Args:
        path (Path): An earlier run's ``routes.jsonl``.

    Returns:
        set[str]: Routed sample IDs.
    """
    with path.open("r", encoding="utf-8") as source:
        return {json.loads(line)["sample_id"] for line in source if line.strip()}


def write_atomic(path: Path, text: str) -> None:
    """Write a file through a temporary sibling and rename it into place.

    Args:
        path (Path): Destination.
        text (str): UTF-8 content.

    Returns:
        None.
    """
    temporary: Path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build(qa_dir: Path, routed_path: Path, output: Path) -> JsonObject:
    """Write the routing input and its manifest.

    Args:
        qa_dir (Path): Directory holding ``<subset>/*_mc_*.json`` files.
        routed_path (Path): Earlier run's ``routes.jsonl``; its IDs are skipped.
        output (Path): Input JSONL path; the manifest is written beside it.

    Returns:
        JsonObject: The manifest that was written.

    Raises:
        ValueError: If a file is missing, a record is malformed, or an ID repeats.
    """
    question_files: list[Path] = sorted(qa_dir.glob("*/*_mc_*.json"))
    if not question_files:
        raise ValueError(f"no multiple-choice files under {qa_dir}")
    routed: set[str] = load_routed_ids(routed_path)
    rows: list[str] = []
    seen: set[str] = set()
    files: list[JsonObject] = []
    skipped: int = 0
    for path in question_files:
        subset: str = path.parent.name
        records: list[JsonObject] = json.loads(path.read_text(encoding="utf-8"))
        kept: int = 0
        for index, record in enumerate(records):
            record_id: str = str(record["id"])
            if subset == LEGACY_SUBSET and legacy_sample_id(record_id, index) in routed:
                skipped += 1
                continue
            try:
                turn: FirstTurn = parse_first_turn(record["conversations"])
            except ValueError as error:
                raise ValueError(f"{path.name} record {index}: {error}") from error
            sample_id: str = f"{subset}-{legacy_sample_id(record_id, index)}"
            if sample_id in seen:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            seen.add(sample_id)
            row: JsonObject = {
                "sample_id": sample_id,
                "question": turn.question,
                "choices": turn.choices,
                "answer": turn.answer,
                # Video paths are unique per record across subsets, so this also
                # groups each video's questions onto one routing process.
                "video_path": f"media/{record['video']}",
                "data_source": record["data_source"],
            }
            rows.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
            kept += 1
        files.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "records": len(records),
                "kept": kept,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(output, "".join(f"{row}\n" for row in rows))
    manifest: JsonObject = {
        "count": len(rows),
        "skipped_already_routed": skipped,
        "routed_path": str(routed_path),
        "routed_sha256": sha256_file(routed_path),
        "input_sha256": sha256_file(output),
        "files": files,
    }
    write_atomic(
        output.with_suffix(".manifest.json"), json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv (list[str] | None): Optional explicit argument vector.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-dir", type=Path, required=True)
    parser.add_argument("--routed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build the routing input.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        None.
    """
    logging.basicConfig(level=logging.INFO)
    args: argparse.Namespace = parse_args(argv)
    manifest: JsonObject = build(args.qa_dir, args.routed, args.output)
    logging.getLogger("m43_prepare").info(
        "wrote %s count=%d skipped_already_routed=%d",
        args.output,
        manifest["count"],
        manifest["skipped_already_routed"],
    )


if __name__ == "__main__":
    main()
