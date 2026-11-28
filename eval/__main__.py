"""Run one Figure 4 Puget benchmark setting."""

import argparse
import json
import os
from pathlib import Path
import sys

from .figure4 import POPULATIONS, TASKS, keep_ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=POPULATIONS)
    parser.add_argument("--keep-ratio", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Local cleaned temporal-pft export")
    parser.add_argument("--limit", type=int, help="Maximum questions per task for a smoke test")
    parser.add_argument("--task", help="Run a single MVBench leaf task")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--vision-sdpa", action="store_true", help="Use SDPA for Qwen's vision encoder")
    parser.add_argument("--python-packing", action="store_true", help="Use the reference Python packer")
    args = parser.parse_args()
    if args.keep_ratio not in keep_ratios(args.benchmark):
        parser.error(f"Invalid Figure 4 keep ratio for {args.benchmark}")
    if not 0 <= args.shard < args.shards or (args.limit is not None and args.limit < 1):
        parser.error("Invalid shard or question limit")
    if args.limit is not None and args.shards != 1:
        parser.error("Use --limit with a single shard")

    vendor = Path(__file__).resolve().parents[1] / "third_party" / "dycoke"
    sys.path.insert(0, str(vendor))
    from lmms_eval import evaluator, utils
    from lmms_eval.tasks import TaskManager

    from .models.puget_qwen import PugetQwen

    task_manager = TaskManager()
    task = TASKS.get(args.benchmark, args.benchmark)
    if args.task is not None:
        if args.benchmark != "mvbench" or not args.task.startswith("mvbench_") or args.task not in task_manager.task_index:
            parser.error("--task must name a vendored MVBench leaf task")
        task = args.task

    out = args.output / f"shard-{args.shard}-of-{args.shards}"
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output shard already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    timing_dir = args.output / "timings"
    timing_dir.mkdir(parents=True, exist_ok=True)
    timings = timing_dir / f"{out.name}.jsonl"
    if timings.exists():
        parser.error(f"Timing log already exists: {timings}")

    if args.shards > 1:
        original_iterator = utils.create_iterator

        def shard_iterator(raw_iterator, rank, world_size, limit=None):
            if world_size != 1 or rank != 0:
                raise ValueError("Launch each eval process on one GPU")
            return original_iterator(raw_iterator, args.shard, args.shards, limit=limit)

        utils.create_iterator = evaluator.create_iterator = shard_iterator

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = PugetQwen(
        keep_ratio=args.keep_ratio, checkpoint=args.checkpoint, timings=timings,
        hlvid=args.benchmark == "hlvid", vision_sdpa=args.vision_sdpa,
        python_packing=args.python_packing,
    )
    model_args = (
        f"pruner=puget,gate_mode=topk,keep_ratio={args.keep_ratio:g},"
        "coarse_m=2,coarse_in_budget=false"
    )
    result = evaluator.simple_evaluate(
        model=model, model_args=model_args, tasks=[task], batch_size=1,
        limit=args.limit, log_samples=True, task_manager=task_manager,
    )
    for task_name, samples in result["samples"].items():
        payload = {
            "args": {**vars(args), "model_args": model_args},
            "model_configs": result["configs"][task_name],
            "logs": samples,
        }
        (out / f"{task_name}.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
