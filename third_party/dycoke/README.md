# Vendored evaluation harness (lmms-eval, via DyCoke)

`lmms_eval/` is the copy of [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)
that ships with [DyCoke](https://github.com/KD-TAO/DyCoke). It was taken from
DyCoke commit `dd7463498203479d0ff6f2d29c4e72928c0af244`, with the changes
listed below. The evaluation code in this repository imports it as `lmms_eval`
(`eval/__main__.py` adds this directory to `sys.path`). Only `lmms_eval/` is
included from DyCoke; DyCoke's `llava` package is not.

## Licenses

- DyCoke is licensed under the Apache License 2.0. See `LICENSE`.
- lmms-eval is licensed under the MIT License, except the code in
  `lmms_eval/tasks` and `lmms_eval/models`, which is licensed under the Apache
  License 2.0. See `LICENSE.lmms-eval`. DyCoke's copy of lmms-eval has no
  license file, so `LICENSE.lmms-eval` was copied from the upstream lmms-eval
  repository.
- Some files carry their own copyright and license notices, which apply to
  those files.

## Changes from upstream

Meta made the following changes to DyCoke's `lmms_eval/`. Each added or changed
file starts with "Copyright (c) Meta Platforms, Inc. and affiliates.", and each
changed file also states that Meta modified it.

Added:

- `lmms_eval/models/qwen3_5.py`: a Qwen3.5 model wrapper.
- `lmms_eval/tasks/hlvid/hlvid.yaml` and `lmms_eval/tasks/hlvid/utils.py`: an
  HLVid task. Set `HLVID_DATA_DIR` in `utils.py` to your local HLVid video
  directory.

Changed:

- `lmms_eval/models/__init__.py`: registers the Qwen3.5 wrapper as `qwen3_5`.
- `lmms_eval/models/llava_onevision.py`: `load_video` also accepts a directory
  of frames.
- `lmms_eval/tasks/mvbench/utils.py`: videos stored as frame directories (for
  example TVQA in `episodic_reasoning`) are passed to the model as a video, not
  as separate images.
- `lmms_eval/tasks/videomme/utils.py`: the subtitle variant reads videos from
  the dataset's `data/` subdirectory.

Removed:

- `lmms_eval/models/qwen_vl.py` and its helper
  `lmms_eval/models/model_utils/qwen/qwen_generate_utils.py`, whose notice
  refers to a license file that is not part of this repository. Puget does not
  use them, so `--model qwen_vl` is not available.
- The font file `lmms_eval/tasks/mmmu/arial.ttf`. Tasks that draw text, such as
  `mmmu_group_img_*`, need a font that you provide.
