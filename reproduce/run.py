"""Run original data and training steps at their pinned experiment revision."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

EXPR_REVISION = "aaac6a9ecc5ee844d741767637a718d1d36a88b5"
HUB = {
    "categories": ("puget/question-categories-llava-video-178k-core",
                   "fb7c7edfad428c82b8a53cce39aa1a6d50122ac6"),
    "categories-full": ("puget/question-categories-llava-video-178k-full",
                        "70453a96d3ebc21911dcc927126a1f5e789b14eb"),
    "ranges": ("puget/temporal-training-data-core", "6ba6b187f091b1eea24711750b6fc0566c294658"),
    "llava-qa": ("lmms-lab/LLaVA-Video-178K", "6d8c562dc26d70042a0d9704d1cae58c94b89098"),
    "videomarathon-qa": ("jylins/videomarathon", "7eb05991065527da8c76eb3c4250423ce456f09c"),
}
STEPS = {
    "spatial-roster": "M4.9.2_training_roster/build_roster.py",
    "spatial-cache": "M4.9.3_feature_cache/manage.py",
    "spatial-plan": "M4.9.4_pretraining/prepare_plan.py",
    "spatial-calibrate": "M4.9.4_pretraining/calibrate.py",
    "spatial-validation-plan": "M4.9.5_validation/prepare_plan.py",
    "spatial-validation": "M4.9.5_validation/stage_controller.py",
    "spatial-export": "M4.9.4_pretraining/export_hf.py",
    "spatial-train": "M4.9.4_pretraining/train_stage.py",
    "question-input": "M4.3_temporal_pruning/prepare_llava_mcqa.py",
    "question-types": "M4.3_temporal_pruning/run_muse.py",
    "llava-select": "M6.2_temporal_relevance_data/rolling_rest.py",
    "videomarathon-select": "M6.2_temporal_relevance_data/build_videomarathon_input.py",
    "distill": "M6.2_temporal_relevance_data/run_v2.py",
    "videomarathon-distill": "M6.2_temporal_relevance_data/rolling_videomarathon.py",
    "distillation-export": "M6.2_temporal_relevance_data/export_v2.py",
    "verified-roster": "M6.5.3_verified_masks/prepare_v2.py",
    "llava-roster": "M7.2.0_dpo_roster/build_roster.py",
    "temporal-roster": "M6.3.2_relevance_roster/build_roster.py",
    "videomarathon-roster": "M6.6/run_videomarathon.py",
    "relevance-labels": "M6.3.3_relevance_labels/build_labels.py",
    "temporal-plan": "M6.11/prepare.py",
    "temporal-train": "M6.11/run.py",
    "padding-plan": "M6.11/prepare_v2.py",
    "padding-verify": "M6.11/padding_labels.py",
    "preference-cache": "M6.11/cache_v2.py",
    "spatial-preference-plan": "M6.13/prepare_spatial_masks.py",
    "spatial-preference-verify": "M6.13/spatial_masks.py",
    "preference-labels": "M6.13/finalize_labels.py",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_checkout(path):
    if (path / ".stove-source-snapshot.json").is_file():
        sys.path.insert(0, str(path))
        try:
            from stove.slurm import verify_source_snapshot

            source = verify_source_snapshot(path, verify_contents=False)
        finally:
            sys.path.pop(0)
        if source.source_commit != EXPR_REVISION:
            raise ValueError(f"Use an experiment source snapshot at {EXPR_REVISION}")
        return
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if head != EXPR_REVISION or status:
        raise ValueError(f"Use a clean experiment checkout at {EXPR_REVISION}")


def download(kind, output, repo=None, revision=None):
    from huggingface_hub import snapshot_download

    if kind in HUB:
        if repo is not None or revision is not None:
            raise ValueError("The named dataset has a fixed repository and revision")
        repo, revision = HUB[kind]
    if not repo or not revision or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Roster replay requires a dataset repo and a full commit SHA")
    patterns = {
        "categories": ["manifest.json", "data/*.parquet"],
        "categories-full": ["manifest.json", "data/*.parquet"],
        "ranges": ["manifest.json", "data/*.parquet"],
        "llava-qa": ["**/*.json", "**/*.jsonl"],
        "videomarathon-qa": ["data/train-00000-of-00001.parquet"],
        "spatial-roster": ["manifest.json", "train.parquet", "val.parquet"],
        "temporal-roster": ["manifest.json", "**/*.json", "**/*.parquet"],
    }
    return snapshot_download(repo, repo_type="dataset", revision=revision,
                             allow_patterns=patterns[kind], local_dir=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("native", help="Run a pinned experiment entry point")
    native.add_argument("--expr", required=True, type=Path)
    native.add_argument("step", choices=STEPS)
    native.add_argument("arguments", nargs=argparse.REMAINDER)
    snapshot = commands.add_parser("snapshot", help="Publish the pinned source to local shared storage")
    snapshot.add_argument("--expr", type=Path, required=True)
    snapshot.add_argument("--output-root", type=Path, required=True)
    hub = commands.add_parser("download", help="Download a fixed dataset or archived roster")
    hub.add_argument("kind", choices=(*HUB, "spatial-roster", "temporal-roster"))
    hub.add_argument("output", type=Path)
    hub.add_argument("--repo")
    hub.add_argument("--revision")
    checksum = commands.add_parser("sha256", help="Print a plan or manifest file SHA-256")
    checksum.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "download":
        print(download(args.kind, args.output, args.repo, args.revision))
    elif args.command == "sha256":
        print(digest(args.file))
    elif args.command == "snapshot":
        expr = args.expr.resolve(strict=True)
        verify_checkout(expr)
        sys.path.insert(0, str(expr))
        from stove.slurm import prepare_source_snapshot

        source = prepare_source_snapshot(expr, snapshot_root=args.output_root.resolve())
        print(source.path, source.manifest_sha256)
    else:
        expr = args.expr.resolve(strict=True)
        verify_checkout(expr)
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        raise SystemExit(subprocess.call(
            [sys.executable, str(expr / "exprs" / STEPS[args.step]), *arguments],
            cwd=expr, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        ))


if __name__ == "__main__":
    main()
