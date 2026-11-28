"""Reduce Puget multires eval logs to one Figure 4 point."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


POPULATIONS = {
    "mvbench": 4000,
    "videomme": 2700,
    "longvideobench": 1337,
    "hlvid": 268,
}
TASKS = {
    "videomme": "videomme",
    "longvideobench": "longvideobench_val_v",
    "hlvid": "hlvid",
}
KEEP_RATIOS = (0.05, *(i / 10 for i in range(1, 10)))


def keep_ratios(benchmark):
    return KEEP_RATIOS[:5] if benchmark == "hlvid" else KEEP_RATIOS


def correct(benchmark, sample):
    if not sample["resps"][0][0].strip():
        return False
    if benchmark == "mvbench":
        return bool(sample["mvbench_accuracy"]["score"])
    if benchmark == "videomme":
        score = sample["videomme_percetion_score"]
        return score["pred_answer"] == score["answer"]
    if benchmark == "longvideobench":
        score = sample["lvb_acc"]
        return score["parsed_pred"] == score["answer"]
    return bool(sample["hlvid_accuracy"]["correct"])


def ttft_seconds(timing):
    pack, stage, upload, probe = (
        timing[key] for key in (
            "pack_total_ms", "stage_ms", "m41_vision_h2d_ms", "generate_ttft_ms",
        )
    )
    if not all(isinstance(ms, (int, float)) and math.isfinite(ms) for ms in (pack, stage, upload, probe)):
        raise ValueError("Missing or non-finite TTFT stage")
    if min(pack, stage, upload) < 0 or probe <= 0 or stage + upload > pack:
        raise ValueError("Inconsistent TTFT stages")
    return (pack - stage - upload + probe) / 1000


def summarize(benchmark, keep_ratio, run_dir, *, partial=False):
    ratios = keep_ratios(benchmark)
    if keep_ratio not in ratios:
        raise ValueError(f"k={keep_ratio:g} is outside the Figure 4 sweep for {benchmark}")
    scores = {}
    for path in sorted(run_dir.rglob("*.json")):
        result = json.loads(path.read_text())
        if "logs" not in result:
            continue
        task = result["model_configs"]["task"]
        if not (task.startswith("mvbench_") if benchmark == "mvbench" else task == TASKS[benchmark]):
            raise ValueError(f"Unexpected task {task!r} for {benchmark}")
        args = dict(part.split("=", 1) for part in result["args"]["model_args"].split(","))
        actual = args.get("gate_mode"), float(args["keep_ratio"]), int(args["coarse_m"])
        floor = float(args.get("m63_temporal_floor", "0"))
        if actual != ("topk", keep_ratio, 2) or floor != 0 or args.get("coarse_in_budget") != "false":
            raise ValueError(f"Unexpected pruning settings in {path}")
        for sample in result["logs"]:
            key = task, sample["doc_id"]
            if key in scores:
                raise ValueError(f"Duplicate answer for {key}")
            scores[key] = correct(benchmark, sample)

    timings = {}
    for path in sorted((run_dir / "timings").glob("*.jsonl")):
        with path.open() as stream:
            for line in stream:
                timing = json.loads(line)
                key = timing["task"], timing["doc_id"]
                if key in timings:
                    raise ValueError(f"Duplicate timing for {key}")
                tokens = timing["mr_total_tokens_count"]
                if not isinstance(tokens, int) or tokens <= 0:
                    raise ValueError(f"Invalid visual token count for {key}")
                timings[key] = ttft_seconds(timing), tokens

    if scores.keys() != timings.keys():
        raise ValueError(f"{len(scores.keys() - timings.keys())} answers without timings and "
                         f"{len(timings.keys() - scores.keys())} timings without answers")
    population = POPULATIONS[benchmark]
    if not 0 < len(scores) <= population or (not partial and len(scores) != population):
        raise ValueError(f"{benchmark} has {len(scores)} questions, expected {population}")
    return {
        "benchmark": benchmark,
        "keep_ratio": keep_ratio,
        "questions": len(scores),
        "accuracy_pct": 100 * mean(scores.values()),
        "mean_ttft_seconds": mean(seconds for seconds, _ in timings.values()),
        "mean_visual_tokens": mean(tokens for _, tokens in timings.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=POPULATIONS)
    parser.add_argument("keep_ratio", type=float)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--partial", action="store_true", help="Allow a smoke-test subset")
    args = parser.parse_args()
    print(json.dumps(summarize(args.benchmark, args.keep_ratio, args.run_dir, partial=args.partial)))


if __name__ == "__main__":
    main()
