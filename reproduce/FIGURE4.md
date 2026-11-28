# Figure 4 eval

The Puget series uses the stage 3 temporal-pft checkpoint, with both spatial
and temporal scores, and Qwen3.5-9B at
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Each question has a global
top-`k` patch budget and a stride-2 thumbnail outside that budget.

| Benchmark | Task | Questions | Keep ratios |
| --- | --- | ---: | --- |
| MVBench | `mvbench` and its leaf tasks | 4,000 | 0.05, 0.1–0.9 in steps of 0.1 |
| VideoMME | `videomme` | 2,700 | 0.05, 0.1–0.9 in steps of 0.1 |
| LongVideoBench | `longvideobench_val_v` | 1,337 | 0.05, 0.1–0.9 in steps of 0.1 |
| HLVid | `hlvid` | 268 | 0.05, 0.1–0.4 in steps of 0.1 |

## Benchmark files

The evaluator and its task definitions are included under
[`third_party/dycoke`](../third_party/dycoke). Set `HF_HOME` to the Hugging
Face cache directory. The evaluator looks for extracted videos at these paths
relative to that directory:

| Benchmark | Path |
| --- | --- |
| MVBench | `mvbench/`, preserving the benchmark's subdirectories |
| VideoMME | `videomme/data/` |
| LongVideoBench | `longvideobench/videos/` |
| HLVid | `hlvid/videos/`, or set `PUGET_HLVID_VIDEO_DIR` to the extracted video directory |

Use your Hugging Face credentials for task loading where required.

## Summarize a run

Keep one output directory per benchmark and keep ratio. Include the
`--log_samples` results and write the timing JSONL files under `timings/`.
Keep original task names and document IDs across slices, so the reducer can
join every answer to its timing record.

```sh
python -m eval.figure4 mvbench 0.1 /path/to/mvbench-k01
```

The command emits one JSON record with question accuracy, mean visual tokens
per question, and mean post-upload TTFT. Post-upload TTFT adds LLM first-token
time to the packing span after subtracting frame staging and the pruner's
input upload. Blank answers count as incorrect. The reducer requires the
complete benchmark population and a valid timer for every question.
Use `--partial` for a smoke-test subset. Compare timings with the paper only
when accelerator and kernel settings match.
