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

Use a cache on a volume with space for the video archives and the extracted
videos. Run these commands in Bash. Sign in with a Hugging Face account that
has access to the gated datasets and the Puget weights. Model weights and
question annotations load automatically on the first run.

```bash
set -euo pipefail
export HF_HOME=/path/to/puget-cache
mkdir -p "$HF_HOME"
hf auth login
```

### MVBench

Download the original video archives, plus the later NTU archive for the
fine-grained pose questions.

```bash
hf download OpenGVLab/MVBench --repo-type dataset \
  --revision 230a2d4fac8900333c61754641c7a13e069ac9c6 \
  --include 'video/*.zip' --local-dir "$HF_HOME/mvbench-archives"
hf download OpenGVLab/MVBench video/nturgbd.zip --repo-type dataset \
  --revision f6b751d0a8af80ea42331abacde0a481813eb5f1 \
  --local-dir "$HF_HOME/mvbench-archives"

mkdir -p "$HF_HOME/mvbench"
for archive in "$HF_HOME"/mvbench-archives/video/*.zip; do
  unzip -o -q "$archive" -d "$HF_HOME/mvbench"
done
```

### VideoMME

The Figure 4 task uses the video-only prompt. Extract the 20 video archives
so the MP4 files are under `${HF_HOME}/videomme/data/`.

```bash
hf download lmms-lab/Video-MME --repo-type dataset \
  --revision ead1408f75b618502df9a1d8e0950166bf0a2a0b \
  --include 'videos_chunked_*.zip' --local-dir "$HF_HOME/videomme-archives"
mkdir -p "$HF_HOME/videomme"
for archive in "$HF_HOME"/videomme-archives/videos_chunked_*.zip; do
  unzip -o -q "$archive" -d "$HF_HOME/videomme"
done
```

### LongVideoBench

Concatenate the video archive parts in filename order and extract them under
`${HF_HOME}/longvideobench/videos/`.

```bash
hf download longvideobench/LongVideoBench --repo-type dataset \
  --revision 60d1c89c1919a198b73be39c2babb213b29d6a5c \
  --include 'videos.tar.part.*' --local-dir "$HF_HOME/longvideobench-archives"
mkdir -p "$HF_HOME/longvideobench"
export LC_ALL=C
cat "$HF_HOME"/longvideobench-archives/videos.tar.part.* |
  tar -xf - -C "$HF_HOME/longvideobench"
```

### HLVid

Extract the 16 video archives under `${HF_HOME}/hlvid/videos/`. If you
already have the videos, set `PUGET_HLVID_VIDEO_DIR` to the directory
containing them.

```bash
hf download bfshi/HLVid --repo-type dataset \
  --revision 4956b601aec0bb9d455bb8f57552f78cbd3f0338 \
  --include 'videos_part_*.tar' --local-dir "$HF_HOME/hlvid-archives"
mkdir -p "$HF_HOME/hlvid"
for archive in "$HF_HOME"/hlvid-archives/videos_part_*.tar; do
  tar -xf "$archive" -C "$HF_HOME/hlvid"
done
```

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
