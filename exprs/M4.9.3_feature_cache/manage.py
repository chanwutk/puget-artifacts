#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plan, produce, and finalize an immutable M4.9 raw-tower feature cache."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
for import_root in (
    REPO_ROOT,
    REPO_ROOT / "exprs" / "M4.1_pruner_pretrain",
    REPO_ROOT / "exprs" / "M4.9.1_model_designs",
    REPO_ROOT / "exprs" / "M4.9.2_training_roster",
):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m41.config import M40_NATIVE_MULTISCALE_SCHEMA_VERSION  # noqa: E402
from m41.data import CorpusManifest, load_corpus_manifest  # noqa: E402
from m491 import BASE_REVISION, get_design, ModelDesign  # noqa: E402
from m491.artifact import json_sha256  # noqa: E402
from m491.design import BASE_MODEL_ID, SO400M_MODEL_ID  # noqa: E402
from m492 import load_roster, TrainingRoster  # noqa: E402
from m493 import (  # noqa: E402
    build_plan,
    CacheIdentity,
    CachePlan,
    canonical_producer_design,
    load_plan,
    produce_part,
    publish_completion,
)
from stove.logging import setup_logger  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the three-command parser.

    Returns:
        argparse.ArgumentParser: Complete command-line parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser] = (
        parser.add_subparsers(dest="command", required=True)
    )
    plan: argparse.ArgumentParser = subparsers.add_parser("plan")
    plan.add_argument("--roster-root", type=Path, required=True)
    plan.add_argument("--roster-sha256", required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    plan.add_argument("--design-name", required=True)
    plan.add_argument("--kind", choices=("vision", "text"), required=True)
    plan.add_argument("--split", choices=("train", "val"), required=True)
    plan.add_argument("--so400m-revision", required=True)
    plan.add_argument("--worker-count", type=int, required=True)

    worker: argparse.ArgumentParser = subparsers.add_parser("worker")
    worker.add_argument("--roster-root", type=Path, required=True)
    worker.add_argument("--roster-sha256", required=True)
    worker.add_argument("--cache-root", type=Path, required=True)
    worker.add_argument("--design-name", required=True)
    worker.add_argument("--so400m-revision", required=True)
    worker.add_argument("--part-id", type=int)
    worker.add_argument("--log-file", type=Path, required=True)

    finish: argparse.ArgumentParser = subparsers.add_parser("finish")
    finish.add_argument("--cache-root", type=Path, required=True)
    finish.add_argument("--log-file", type=Path, required=True)
    return parser


def _roster(root: Path, sha256: str) -> TrainingRoster:
    """Load one semantic-pinned roster.

    Args:
        root (Path): M4.9.2 roster root.
        sha256 (str): Expected semantic digest.

    Returns:
        TrainingRoster: Authenticated roster.
    """
    return load_roster(root, expected_semantic_sha256=sha256)


def _corpus(roster: TrainingRoster) -> CorpusManifest:
    """Load the exact corpus manifest bound by a roster.

    Args:
        roster (TrainingRoster): Authenticated roster.

    Returns:
        CorpusManifest: Verified corpus source mapping.

    Raises:
        RuntimeError: The corpus identity differs from the roster binding.
    """
    raw_corpus: object = roster.manifest.get("corpus")
    if not isinstance(raw_corpus, dict):
        raise RuntimeError("roster corpus binding is malformed")
    corpus_fields: dict[str, object] = cast(dict[str, object], raw_corpus)
    corpus: CorpusManifest = load_corpus_manifest(
        Path(cast(str, corpus_fields["root"])),
        verify_files=True,
        required_schema=M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    )
    if corpus.digest != corpus_fields.get("manifest_sha256"):
        raise RuntimeError("roster-bound corpus identity differs")
    return corpus


def _plan(args: argparse.Namespace) -> None:
    """Publish one cache work plan.

    Args:
        args (argparse.Namespace): Parsed plan arguments.

    Returns:
        None.
    """
    roster: TrainingRoster = _roster(args.roster_root, args.roster_sha256)
    design: ModelDesign = get_design(args.design_name)
    repository: str = (
        design.vision_model_id if args.kind == "vision" else design.text_model_id
    )
    if args.design_name != canonical_producer_design(args.kind, repository):
        raise ValueError("use the canonical producer design for this reusable tower")
    width: int = design.vision_width if args.kind == "vision" else design.text_width
    revision: str = (
        BASE_REVISION if repository == BASE_MODEL_ID else args.so400m_revision
    )
    if repository not in {BASE_MODEL_ID, SO400M_MODEL_ID}:
        raise ValueError("M4.9 cache source repository is unsupported")
    inventory: dict[str, object] = cast(dict[str, object], roster.manifest["files"])
    split_inventory: dict[str, object] = cast(
        dict[str, object], inventory[f"{args.split}.parquet"]
    )
    preprocessing: dict[str, object] = (
        {
            "route": "naflex",
            "patch_size": 16,
            "pixel_normalization": "siglip_minus_one_to_one",
            "reconstruction": "m4.0-corpus-v5-native-view",
        }
        if args.kind == "vision"
        else {
            "tokenization": "untruncated_content_plus_eos",
            "chunk_length": 64,
            "max_chunks": 16,
            "padding": "eos_or_tokenizer_pad",
        }
    )
    identity: CacheIdentity = CacheIdentity(
        kind=args.kind,
        split=args.split,
        roster_sha256=roster.semantic_sha256,
        roster_file_sha256=cast(str, split_inventory["sha256"]),
        repository=repository,
        revision=revision,
        output_boundary=(
            "naflex_vision_blocks_0_7_no_terminal_norm"
            if args.kind == "vision"
            else "full_text_tower_final_layer_norm"
        ),
        hidden_width=width,
        preprocessing_sha256=json_sha256(preprocessing),
        position_contract=(
            "native_local_interpolated" if args.kind == "vision" else "native_chunk64"
        ),
        producer_contract="eval_inference_bf16_storage_v1",
        inference_batch_size=1 if args.kind == "vision" else 32,
    )
    build_plan(
        args.output_root,
        roster=roster,
        identity=identity,
        worker_count=args.worker_count,
    )


def _worker(args: argparse.Namespace) -> None:
    """Produce one GPU array part.

    Args:
        args (argparse.Namespace): Parsed worker arguments.

    Returns:
        None.
    """
    raw_part: int | str | None = args.part_id
    if raw_part is None:
        raw_part = os.environ.get("SLURM_ARRAY_TASK_ID")
    if raw_part is None:
        raise RuntimeError("part ID or SLURM_ARRAY_TASK_ID is required")
    part_id: int = int(raw_part)
    logger: logging.Logger = setup_logger(f"m493_part_{part_id}", args.log_file)
    roster: TrainingRoster = _roster(args.roster_root, args.roster_sha256)
    plan: CachePlan = load_plan(args.cache_root)
    if plan.identity.roster_sha256 != roster.semantic_sha256:
        raise RuntimeError("cache plan binds a different roster")
    produce_part(
        plan,
        part_id=part_id,
        roster_table=roster.table(plan.identity.split),
        corpus=_corpus(roster),
        design_name=args.design_name,
        so400m_revision=args.so400m_revision,
        device=torch.device("cuda"),
        logger=logger,
    )


def _finish(args: argparse.Namespace) -> None:
    """Publish completion after authenticating every part.

    Args:
        args (argparse.Namespace): Parsed finalizer arguments.

    Returns:
        None.
    """
    logger: logging.Logger = setup_logger("m493_finish", args.log_file)
    path: Path
    file_digest: str
    semantic_digest: str
    path, file_digest, semantic_digest = publish_completion(load_plan(args.cache_root))
    logger.info(
        "published completion path=%s file_sha256=%s sha256=%s",
        path,
        file_digest,
        semantic_digest,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one cache lifecycle command.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        int: Zero after success.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    if args.command == "plan":
        _plan(args)
    elif args.command == "worker":
        _worker(args)
    else:
        _finish(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
