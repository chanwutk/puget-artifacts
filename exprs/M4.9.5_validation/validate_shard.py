#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run idempotent M4.9 validation shards with one model load per GPU job."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch

HERE: Path = Path(__file__).resolve().parent
ROOT: Path = HERE.parents[1]
for root in (
    ROOT,
    HERE,
    ROOT / "exprs/M4.1_pruner_pretrain",
    ROOT / "exprs/M4.9.1_model_designs",
    ROOT / "exprs/M4.9.2_training_roster",
    ROOT / "exprs/M4.9.3_feature_cache",
    ROOT / "exprs/M4.9.4_pretraining",
):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from m41.config import (  # noqa: E402
    BackboneRoute,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    Stage,
)
from m41.data import ArrowRouteDataset, load_corpus_manifest, RouteSample  # noqa: E402
from m41.stages import compose_stage, StageModule  # noqa: E402
from m41.training import (  # noqa: E402
    DistributedContext,
    validate,
    ValidationResult as KernelValidationResult,
)
from m491 import (  # noqa: E402
    get_design,
    load_model,
    load_tokenizer,
    M49Pruner,
    ModelDesign,
)
from m491.artifact import file_sha256, read_json  # noqa: E402
from m492 import load_roster, open_dataset, TrainingRoster  # noqa: E402
from m493 import (  # noqa: E402
    CacheBatchFactory,
    CachePlan,
    FeatureCacheReader,
    load_completion,
)
from m494 import (  # noqa: E402
    ArtifactIdentity,
    load_checkpoint_policy,
    load_training_plan,
    TrainingPlan,
    verify_checkpoint_payload_integrity,
)
from m494.microbatch import load_microbatch_contract, MicrobatchContract  # noqa: E402
from m495 import load_shard, publish_shard, ValidationShard  # noqa: E402
from m495.plan import load_plan, ValidationPlan  # noqa: E402
from stove.progress import report_safe  # noqa: E402


class _ShardDataset:
    """Index-preserving disjoint view over an authenticated validation set.

    Attributes:
        source (ArrowRouteDataset): Complete validation set.
        indices (tuple[int, ...]): Exact source indices in this shard.
        patch_counts (tuple[int, ...]): Patch counts used by bucketed batching.
    """

    def __init__(self, source: ArrowRouteDataset, indices: tuple[int, ...]) -> None:
        """Retain one stable stride partition.

        Args:
            source (ArrowRouteDataset): Complete validation set.
            indices (tuple[int, ...]): Exact source indices.
        """
        self.source: ArrowRouteDataset = source
        self.indices: tuple[int, ...] = indices
        self.patch_counts: tuple[int, ...] = tuple(
            source.patch_counts[index] for index in indices
        )

    def __len__(self) -> int:
        """Return shard row count.

        Returns:
            int: Number of rows.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> RouteSample:
        """Return one source row.

        Args:
            index (int): Shard-local index.

        Returns:
            RouteSample: Source sample.
        """
        return self.source[self.indices[index]]


def _semantic(path: Path) -> str:
    """Read an authenticated artifact's self digest.

    Args:
        path (Path): JSON artifact.

    Returns:
        str: Semantic digest.
    """
    value: object = read_json(path).get("sha256")
    if not isinstance(value, str):
        raise ValueError(f"artifact lacks sha256: {path}")
    return value


def _cache(
    identity: ArtifactIdentity,
    *,
    kind: str,
    roster_sha256: str,
    repository: str,
    revision: str,
    hidden_width: int,
) -> FeatureCacheReader:
    """Open and cross-check one validation cache.

    Args:
        identity (ArtifactIdentity): Plan artifact identity.
        kind (str): Expected vision or text kind.
        roster_sha256 (str): Expected roster semantic identity.
        repository (str): Exact tower repository.
        revision (str): Exact immutable tower revision.
        hidden_width (int): Exact cached tower output width.

    Returns:
        FeatureCacheReader: Lazy cache reader.
    """
    path: Path = identity.authenticate()
    plan: CachePlan = load_completion(
        path,
        expected_file_sha256=identity.sha256,
        expected_completion_sha256=_semantic(path),
    )
    reader: FeatureCacheReader = FeatureCacheReader(plan)
    if (
        reader.identity.kind != kind
        or reader.identity.split != "val"
        or reader.identity.roster_sha256 != roster_sha256
        or reader.identity.repository != repository
        or reader.identity.revision != revision
        or reader.identity.hidden_width != hidden_width
    ):
        raise RuntimeError("validation cache kind/split/roster differs")
    return reader


def _parser() -> argparse.ArgumentParser:
    """Build the shard CLI.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, action="append", required=True)
    parser.add_argument("--validation-source-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate one or more stride shards, loading the checkpoint only once.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after publication or authenticated skip.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    plan: ValidationPlan = load_plan(args.plan, args.plan_sha256)
    training: TrainingPlan = load_training_plan(plan.training_plan.authenticate())
    shard_ids: list[int] = args.shard_id
    directories: list[Path] = args.output_dir
    if (
        len(shard_ids) != len(directories)
        or len(set(shard_ids)) != len(shard_ids)
        or len({path.resolve() for path in directories}) != len(directories)
        or any(not 0 <= shard < plan.num_shards for shard in shard_ids)
    ):
        raise ValueError(
            "validation requires distinct paired shard IDs/output directories"
        )
    verify_checkpoint_payload_integrity(
        args.checkpoint,
        expected_plan_sha256=training.plan_sha256,
        expected_stage=args.stage,
        expected_epoch=args.epoch,
    )
    marker_sha256: str = file_sha256(args.checkpoint / "checkpoint.json")
    policy_sha256: str = file_sha256(args.checkpoint / "policy.pt")
    pending: list[tuple[int, Path]] = []
    for shard_id, directory in zip(shard_ids, directories, strict=True):
        manifest_path: Path = directory / "shard.json"
        if not manifest_path.is_file():
            pending.append((shard_id, directory))
            continue
        completed: ValidationShard = load_shard(manifest_path)
        if (
            completed.stage != args.stage
            or completed.epoch != args.epoch
            or completed.shard_id != shard_id
            or completed.num_shards != plan.num_shards
            or completed.training_plan_sha256 != training.plan_sha256
            or completed.validation_plan_sha256 != plan.sha256
            or Path(completed.checkpoint) != args.checkpoint.resolve()
            or completed.checkpoint_marker_sha256 != marker_sha256
            or completed.policy_sha256 != policy_sha256
            or completed.validation_source_sha256 != args.validation_source_sha256
        ):
            raise RuntimeError("completed validation shard identity differs")
    if not pending:
        report_safe(100.0, progress_total=(len(shard_ids), len(shard_ids)))
        return 0
    done: int = len(shard_ids) - len(pending)
    report_safe(100.0 * done / len(shard_ids), progress_total=(done, len(shard_ids)))
    roster_manifest: Path = training.roster_manifest.authenticate()
    roster: TrainingRoster = load_roster(
        roster_manifest.parent,
        expected_manifest_file_sha256=training.roster_manifest.sha256,
    )
    complete: ArrowRouteDataset = open_dataset(roster, "val")
    if plan.num_shards > len(complete):
        raise ValueError("validation shard index/count is invalid")
    stage: Stage = Stage(args.stage)
    design: ModelDesign = get_design(training.design_name)
    vision_revision: str = (
        training.base_revision
        if design.vision_model_id.endswith("base-patch16-naflex")
        else training.so400m_revision
    )
    text_revision: str = (
        training.base_revision
        if design.text_model_id.endswith("base-patch16-naflex")
        else training.so400m_revision
    )
    model: M49Pruner = load_model(
        training.design_name,
        base_revision=training.base_revision,
        so400m_revision=training.so400m_revision,
    )
    module: StageModule = compose_stage(model, stage)
    module.load_state_dict(load_checkpoint_policy(args.checkpoint), strict=True)
    device: torch.device = torch.device("cuda", 0)
    if not torch.cuda.is_available():
        raise RuntimeError("validation shard requires CUDA")
    torch.cuda.set_device(0)
    module.to(device)
    vision_cache: FeatureCacheReader | None = (
        _cache(
            plan.validation_vision_cache_completion,
            kind="vision",
            roster_sha256=roster.semantic_sha256,
            repository=design.vision_model_id,
            revision=vision_revision,
            hidden_width=design.vision_width,
        )
        if stage is Stage.HEAD
        else None
    )
    text_cache: FeatureCacheReader | None = (
        _cache(
            plan.validation_text_cache_completion,
            kind="text",
            roster_sha256=roster.semantic_sha256,
            repository=design.text_model_id,
            revision=text_revision,
            hidden_width=design.text_width,
        )
        if stage in {Stage.HEAD, Stage.VISION_HEAD}
        else None
    )
    tokenizer: object | None = (
        load_tokenizer(
            training.design_name,
            base_revision=training.base_revision,
            so400m_revision=training.so400m_revision,
        )
        if stage is Stage.FULL
        else None
    )
    corpus_raw: object = roster.manifest["corpus"]
    if not isinstance(corpus_raw, dict) or not isinstance(corpus_raw.get("root"), str):
        raise RuntimeError("roster corpus root is malformed")
    factory: CacheBatchFactory = CacheBatchFactory(
        stage=stage,
        route=BackboneRoute.NAFLEX,
        corpus=load_corpus_manifest(
            Path(corpus_raw["root"]),
            required_schema=M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
        ),
        tokenizer=tokenizer,
        vision_cache=vision_cache,
        text_cache=text_cache,
    )
    contract: MicrobatchContract = load_microbatch_contract(
        training.microbatch_contract(args.stage).authenticate()
    )
    # Keep the exact logical partitions/results; only allocation granularity changes.
    for shard_id, directory in pending:
        indices: tuple[int, ...] = tuple(
            range(shard_id, len(complete), plan.num_shards)
        )
        dataset: _ShardDataset = _ShardDataset(complete, indices)
        work: Path = directory / (
            f".shard_{shard_id:03d}.{os.environ.get('SLURM_JOB_ID', 'local')}."
            f"r{os.environ.get('SLURM_RESTART_COUNT', '0')}.incomplete"
        )
        result: KernelValidationResult = validate(
            module,
            stage=stage,
            dataset=cast(ArrowRouteDataset, dataset),
            factory=factory,
            microbatch_contract=contract,
            pos_weight=roster.pos_weight,
            context=DistributedContext(0, 0, 1, device, False),
            output_dir=work,
            epoch=args.epoch,
        )
        records: Path = directory / "records.parquet"
        records.parent.mkdir(parents=True, exist_ok=True)
        os.replace(cast(Path, result.records_path), records)
        shutil.rmtree(work, ignore_errors=True)
        publish_shard(
            directory / "shard.json",
            ValidationShard(
                stage=args.stage,
                epoch=args.epoch,
                shard_id=shard_id,
                num_shards=plan.num_shards,
                training_plan_sha256=training.plan_sha256,
                validation_plan_sha256=plan.sha256,
                checkpoint=str(args.checkpoint.resolve()),
                checkpoint_marker_sha256=marker_sha256,
                policy_sha256=policy_sha256,
                validation_source_sha256=args.validation_source_sha256,
                records=str(records.resolve()),
                records_sha256=file_sha256(records),
                sample_count=result.sample_count,
                loss_sum=result.loss * result.sample_count,
            ),
        )
        done += 1
        report_safe(
            100.0 * done / len(shard_ids), progress_total=(done, len(shard_ids))
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
