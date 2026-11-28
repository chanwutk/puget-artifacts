# Reproduce Puget's Figure 4 benchmark runs

The sweep uses the stage 3 `temporal-pft` checkpoint with Qwen3.5-9B at
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Puget ranks patches across each
video, retains the top `k` fraction, and adds the `m=2` thumbnail outside
that budget.

| Benchmark | Task | Questions | Keep ratios |
| --- | --- | ---: | --- |
| MVBench | `mvbench` and its 20 leaf tasks | 4,000 | 0.05, 0.1–0.9 in steps of 0.1 |
| VideoMME | `videomme` | 2,700 | 0.05, 0.1–0.9 in steps of 0.1 |
| LongVideoBench | `longvideobench_val_v` | 1,337 | 0.05, 0.1–0.9 in steps of 0.1 |
| HLVid | `hlvid` | 268 | 0.05, 0.1–0.4 in steps of 0.1 |

## Environment

Run the commands from the artifact checkout with Python 3.12, a compatible
GPU PyTorch installation, a C compiler, and `ffmpeg` on your PATH. Install the
eval dependencies and build the packing extension.

```bash
pip install -e '.[eval]'
python eval/models/multires/c/setup.py build_ext --inplace
```

The timed path uses FlashAttention 2, flash-linear-attention, and
causal-conv1d. Use builds that match your GPU and PyTorch environment. The
runner checks for the fast kernels at startup. For an accuracy smoke test on
hardware with a different kernel stack, `STOVE_ALLOW_SLOW_IMPL=1` allows
slower implementations, `--vision-sdpa` selects SDPA for the Qwen vision
encoder, and `--python-packing` selects the reference packer. FlashAttention 2
must still be available for the Qwen language model. Use the paper's GPU and
kernel configuration for comparable TTFT.

## Download the benchmarks

Install the artifact from the checkout before running these commands. Set
`HF_HOME` to a volume with space for the archives and extracted videos, then
sign in with a Hugging Face account that has access to the gated datasets and
the Puget weights. Dataset downloads and extraction run on CPU.

```bash
export HF_HOME=/path/to/puget-cache
mkdir -p "$HF_HOME"
hf auth login

python datasets/mvbench/download.py
python datasets/videomme/download.py
python datasets/videomme/extract.py
python datasets/longvideobench/download.py
python datasets/longvideobench/extract.py
python datasets/hlvid/download.py
```

The scripts fetch the pinned video archives. MVBench includes the later
public NTU archive needed for fine-grained pose. VideoMME and LongVideoBench
use video-only tasks. LongVideoBench extraction uses `cat` to stream the
parts in order, so it requires no second copy of the assembled tar.

| Benchmark | Extracted videos under `HF_HOME` |
| --- | --- |
| MVBench | `mvbench/` with the original subdirectories |
| VideoMME | `videomme/data/` |
| LongVideoBench | `longvideobench/videos/` |
| HLVid | `hlvid/videos/` |

Keep the same `HF_HOME` when you run eval. You can skip the download and
extraction steps for any benchmark whose videos you already have in the
listed layout. For HLVid, you can also set `PUGET_HLVID_VIDEO_DIR` to an
existing video directory. The runner loads the pinned question annotations
on the first run.

If a download or extraction is interrupted, rerun the same command.
Hugging Face reuses the archives it has already downloaded. The extraction
scripts mark an archive or set of tar parts complete after extraction
succeeds.

## Run the sweep

Try one question before running the full sweep. The default loads the pinned
Hub weights. Pass `--checkpoint /path/to/cleaned-export` for a local
`temporal-pft` export.

```bash
python -m eval mvbench --task mvbench_action_sequence --limit 1 \
  --keep-ratio 0.1 --output runs/smoke-mvbench
python -m eval.figure4 mvbench 0.1 runs/smoke-mvbench --partial
```

This loop runs every Figure 4 point and emits one JSON record per point.

```bash
mkdir -p runs
for benchmark in mvbench videomme longvideobench hlvid; do
  ratios=$(python -c 'import sys; from eval.figure4 import keep_ratios; print(*keep_ratios(sys.argv[1]))' "$benchmark")
  for k in $ratios; do
    output="runs/${benchmark}-k${k}"
    python -m eval "$benchmark" --keep-ratio "$k" --output "$output"
    python -m eval.figure4 "$benchmark" "$k" "$output" >> runs/figure4.jsonl
  done
done
```

To split one point across GPUs, use the same `--output` and `--shards N` for
all workers. Pass a distinct zero-based `--shard` to each single-GPU
process, then run the reducer once all workers finish. Each worker writes its
own answer and timing files. Use a fresh output directory for a rerun.

The reducer joins answers and timers by task and document ID. It reports
question accuracy, mean visual tokens per question, and mean post-upload
TTFT. TTFT adds LLM first-token time to the packing span after subtracting
frame staging and the pruner input upload. Blank answers count as
incorrect. For a full point, the reducer requires a valid timer for every
question.
