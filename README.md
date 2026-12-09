# Puget: A Spatiotemporal-Relevance Patch Pruner for High-Throughput Video LLMs

This repository contains the research code for Puget, a patch pruner for video
LLMs that decides the spatial and temporal relevance of each video patch to the
question together. Puget is trained in three steps: spatial pretraining,
temporal pretraining, and preference fine-tuning. The code includes the pruner
architecture, the training code for all three steps, the data-preparation
scripts, and the evaluation scripts.

No model weights, checkpoints, or datasets are released. You download each
dataset yourself from its original source, under that dataset's license and
terms.

## Status

This is research code, provided as-is. It was cleaned for release (internal
paths, hostnames and service names were replaced with placeholders, and some
unused code was removed), and it has not been re-run since that cleanup. The
scripts were written for a SLURM GPU cluster with H200 GPUs, and many of them
check the exact inputs and outputs of earlier steps before they run. Some
loaders unpickle checkpoint files (`torch.load(..., weights_only=False)`), so
load only checkpoints you trust.

## Repository layout

| Path | Contents |
| --- | --- |
| `stove/` | Core library: the spatial pruner (`stove/pruner`), the temporal pruner (`stove/temporal_pruner`), shared model components, video decoding, path helpers, and SLURM job helpers. |
| `training/` | Shared training code (data loading, forward passes, losses). |
| `eval/` | Evaluation harness built on lmms-eval, including the Qwen3.5 multi-resolution host models that run the pruners (`eval/models`). |
| `datasets/` | Download and preparation scripts for the evaluation benchmarks and LLaVA-Video-178K metadata. |
| `exprs/` | Experiment pipelines. Each folder is one step; the steps used by the paper are listed below. |
| `third_party/dycoke/` | The lmms-eval copy shipped with DyCoke, which the evaluation harness imports. See `third_party/dycoke/README.md`. |

## Training and evaluation pipeline

| Step | Experiment folders |
| --- | --- |
| Spatial pretraining data | `exprs/M4.0_pruner_pretrain_data` (questions built from segmentation datasets with prompt templates), `exprs/M4.9.2_training_roster`, `exprs/M4.9.3_feature_cache` |
| Spatial pretraining | `exprs/M4.9.1_model_designs`, `exprs/M4.9.4_pretraining`, `exprs/M4.9.5_validation` (the model library is in `exprs/M4.1_pruner_pretrain/m41`) |
| Temporal labels | `exprs/M4.3_temporal_pruning` (question routing), `exprs/M6.2_temporal_relevance_data` (temporal labels distilled from a reasoning model), `exprs/M6.3.2_relevance_roster`, `exprs/M6.3.3_relevance_labels` |
| Temporal pretraining | `exprs/M6.11` (with shared code in `exprs/M6.3.4_relevance_training`) |
| Preference fine-tuning data | `exprs/M7.2.0_dpo_roster`, `exprs/M7.2.1_dpo_masks`, `exprs/M7.2.2_dpo_pairs` |
| Preference fine-tuning | `exprs/M6.13` |
| Benchmarks | `exprs/M4.9.6_benchmark` (spatial pruner designs and training stages on the hard development subset), `exprs/M6.3.6_benchmark` (full benchmarks for the spatial, temporal and joint pruners), and the harness in `eval/` |

Experiment folders import code from each other by adding sibling folders to
`sys.path`, so run scripts from a full checkout of this repository.

The evaluation harness registers the Qwen3.5 host models with lmms-eval. The
models used in the paper are `qwen35_multires_m49` (spatial pruner) and
`qwen35_multires_m63` (temporal and joint pruners); see
`eval/models/__init__.py`. Run `python -m eval --help` for the options.

## Setup

Each step runs in its own Conda environment, defined by a file in this
repository:

- The benchmark jobs (`exprs/M4.9.6_benchmark`, `exprs/M6.3.6_benchmark`)
  require an environment named `stove-m21`. Create it from
  `exprs/M2.4_rl_budget_accuracy/environment.yml`. That file does not include
  lmms-eval's own dependencies; also install the packages listed under
  "lmms_eval harness dependencies" in
  `exprs/M0.4_dycoke_repro/environment.qwen.yml`.
- Spatial pretraining and validation (`exprs/M4.9.4_pretraining`,
  `exprs/M4.9.5_validation`) use `stove-m41`, from
  `exprs/M4.1_pruner_pretrain/environment.yml` (see also `setup_env.py` in
  that folder).
- Other experiment folders have their own `environment*.yml`, and
  `environment.yml` in the repository root is a base environment.

The Qwen3.5 evaluation models need `transformers` 5.10.1 and the fast kernels
`flash-attn`, `flash-linear-attention` and `causal-conv1d`, all pinned in the
`stove-m21` file. By default a model fails at load time if one of these
kernels, or cuDNN, is missing (see `eval/perf_preflight.py`).

The multi-resolution geometry helpers have an optional Cython extension; build
it with `python setup.py build_ext --inplace` in `eval/models/multires/c/`, or
let `eval/models/multires/cython_cache.py` build it.

Set these environment variables before running anything:

| Variable | Meaning |
| --- | --- |
| `STOVE_ARTIFACTS` | Root for logs and results; each experiment writes under `$STOVE_ARTIFACTS/<experiment>/`. |
| `STOVE_DATASETS` | Root of your local dataset copies. |
| `STOVE_CHECKPOINTS` | Root for checkpoints and the Hugging Face cache. |
| `STOVE_SOURCE_SNAPSHOTS` | Root for the read-only source snapshots that the SLURM helpers create before submitting jobs. |

Some scripts also read these variables:

| Variable | Meaning |
| --- | --- |
| `STOVE_CONDA_PYTHON` | The Python interpreter of any environment in your Conda installation (`<conda>/envs/<env>/bin/python`). The `exprs/M6.3.6_benchmark` preparation scripts use it to find `<conda>/envs/stove-m21/bin/python`. |
| `STOVE_ALLOW_SLOW_IMPL` | Lets the evaluation models load without the fast kernels: `1` allows every slow fallback, and a comma-separated list (`cudnn`, `fa2`, `fla`, `causal_conv1d`) allows only those. |
| `STOVE_ENFORCE_FA` | `0` lets the pruners fall back to a slower attention implementation when FlashAttention is not available. Several training, validation and benchmark scripts require the default, `1`. |

Some scripts also contain placeholder paths such as `/path/to/datasets/...`,
`/path/to/coco` or `your-hpc-login-host`. Replace them with your own values
before running those scripts.

## Datasets

The code expects you to download the datasets yourself:

- Spatial pretraining: COCO 2017, LVIS v1, Cityscapes and BDD100K (see
  `exprs/M4.0_pruner_pretrain_data` and `stove/coco_lvis.py`).
- Temporal pretraining and preference fine-tuning: LLaVA-Video-178K and
  VideoMarathon. VideoMarathon's videos come from Panda-70M, Ego4D and
  ActivityNet, each under its own terms (Ego4D requires signing a license
  agreement).
- Evaluation: Video-MME, MVBench, LongVideoBench and HLVid. Download scripts
  for Video-MME, MVBench and LongVideoBench are in `datasets/`.
  - lmms-eval reads MVBench videos from `$HF_HOME/mvbench/`, not from
    `$STOVE_DATASETS`. MVBench's `fine_grained_pose` subset uses 200 videos
    from NTU RGB+D, which is access-gated: request access from its owners and
    put the videos in `$HF_HOME/mvbench/nturgbd/`.
  - Set the HLVid video directory in
    `third_party/dycoke/lmms_eval/tasks/hlvid/utils.py`.

## Temporal labels from a reasoning model

The temporal labels were distilled from Muse Spark 1.3. The labeling scripts
(`exprs/M4.3_temporal_pruning/run_muse.py` and
`exprs/M6.2_temporal_relevance_data/run_v3.py`) send videos and questions to a
model API. The model name and endpoint in those scripts are placeholders
(`your-model-name`, `https://your-model-api.example.com/v1`); set them to a
model and API you have access to. The client in
`exprs/M6.2_temporal_relevance_data/distill_utils/muse_api.py` expects an API
with file upload and a responses endpoint, and the scripts check that API keys
start with `LLM|`. Adapt the client and these checks for your provider.

## What is not included

- Model weights, checkpoints, datasets, labels and experiment results.
- Unit tests, notebooks and reports.
- Some input files that scripts read. Scripts that read them need you to
  provide them:
  - the hard development subset (`exprs/M5.3_hard_dev_v2/hard_dev_v2.json`
    and `splits/`). `exprs/M4.9.6_benchmark` checks the SHA-256 of
    `hard_dev_v2.json`, so it runs only with the original file;
  - result configurations that point to our experiment outputs
    (`exprs/M4.9.6_benchmark/results_config_threshold.yaml`,
    `exprs/M5.3_hard_dev_v2/results_config.yaml`) and the report source
    `exprs/M4.9.6_benchmark/REPORT_temp.md`.

  Two input files are included: the label-export configuration
  `exprs/M6.2_temporal_relevance_data/results_config.yaml`, and the list of
  benchmark video IDs used to keep benchmark videos out of the preference
  training data (`exprs/M3.4_leakage_audit/results/benchmark_video_ids.json`).
- The baseline methods we compared against (TRIM, AutoGaze, Vista-LLM and
  NVILA, and the temporal baselines FOCUS, QCA, EVS and BLIP-2 ITM), our
  reproductions of DyCoke and TRIM, and the standalone MVBench runner they
  used (`--tasks mvbench_standalone`). Some benchmark scripts still contain
  branches for these baselines; selecting them fails because their code is not
  included.
- A downloader for MVBench's NTU RGB+D videos.

Some code comments refer to tests, notes or experiments that are not part of
this release.

## License

The majority of Puget is licensed under CC-BY-NC, however portions of the project are available under separate license terms: DyCoke is licensed under the Apache 2.0 license.

The CC-BY-NC 4.0 license text is in `LICENSE`, and DyCoke's license is in
`third_party/dycoke/LICENSE`. The copy of lmms-eval that ships with DyCoke
(`third_party/dycoke/lmms_eval`) is licensed under the MIT license, except
`lmms_eval/tasks` and `lmms_eval/models`, which are licensed under the Apache
2.0 license; see `third_party/dycoke/LICENSE.lmms-eval`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and our
[Code of Conduct](CODE_OF_CONDUCT.md).
