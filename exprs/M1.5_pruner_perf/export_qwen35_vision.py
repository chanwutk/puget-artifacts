# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract Qwen3.5-4B's vision tower (patch_embed + pos_embed + first 8
blocks) into a small ``.pt`` sidecar.

Why a sidecar instead of ``Qwen3_5VisionModel.from_pretrained``?
The standalone class can't load the full checkpoint -- its weight keys
are stored as ``model.visual.*`` (Qwen3.5 full-model layout) but the
standalone module expects keys without the prefix; ``from_pretrained``
reports every vision weight as UNEXPECTED. Workaround: read only the
vision keys directly from the safetensors shards (a few hundred MB
peak vs. the full 8 GB model), strip the ``model.visual.`` prefix, and
save as a flat ``state_dict``. Build-time loader rebuilds the vision
tower from config, ``load_state_dict(strict=False)`` (allows the
unused blocks 8..23 and ``merger`` to be missing), then truncates.

What it extracts (~210 MB at bf16):
    model.visual.patch_embed.proj.{weight,bias}     -> patch_embed.proj.*
    model.visual.pos_embed.weight                   -> pos_embed.weight
    model.visual.blocks.{0..7}.norm{1,2}.{weight,bias}
    model.visual.blocks.{0..7}.attn.{qkv,proj}.{weight,bias}
    model.visual.blocks.{0..7}.mlp.linear_fc{1,2}.{weight,bias}

What it excludes:
    model.visual.blocks.{8..23}.* -- pruner uses only first 8.
    model.visual.merger.* -- the 2x2 spatial merge feeds the LLM;
        we replace it with a learned Q-Former.
    model.language_model.* -- LLM has no relevance to the pruner.

Usage:
    # One-shot CLI:
    python exprs/M1.5_pruner_perf/export_qwen35_vision.py
    # writes -> /path/to/checkpoints/m15_qformer/qwen35_4b_vision.pt

    # Programmatic (called from qformer.py on first build if file missing):
    from export_qwen35_vision import (
        ensure_vision_weights, DEFAULT_WEIGHTS_PATH,
    )
    path = ensure_vision_weights()

Pinned to ``QWEN35_4B_REVISION`` so weights reproduce across hosts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


# Qwen3.5-4B HF revision. Bump if the upstream layout changes; the
# sidecar is shape-agnostic to revision (only weight values differ).
QWEN35_4B_MODEL_ID = "Qwen/Qwen3.5-4B"
QWEN35_4B_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

# Number of leading vision blocks the QFormerPruner uses.
NUM_VISION_BLOCKS = 8

DEFAULT_WEIGHTS_DIR = Path("/path/to/checkpoints/m15_qformer")
DEFAULT_WEIGHTS_PATH = DEFAULT_WEIGHTS_DIR / "qwen35_4b_vision.pt"

# Per-block submodule keys (relative paths under each blocks.{i}).
_BLOCK_SUBKEYS = [
    "norm1.weight",
    "norm1.bias",
    "norm2.weight",
    "norm2.bias",
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias",
]


def _build_key_map(num_blocks: int = NUM_VISION_BLOCKS) -> dict[str, str]:
    """Return {full_safetensors_key: stripped_key} for the vision pieces
    we want. Stripped keys load directly into a Qwen3_5VisionModel via
    load_state_dict(strict=False)."""
    keymap: dict[str, str] = {}
    for full, stripped in [
        ("model.visual.patch_embed.proj.weight", "patch_embed.proj.weight"),
        ("model.visual.patch_embed.proj.bias", "patch_embed.proj.bias"),
        ("model.visual.pos_embed.weight", "pos_embed.weight"),
    ]:
        keymap[full] = stripped
    for i in range(num_blocks):
        for sub in _BLOCK_SUBKEYS:
            full = f"model.visual.blocks.{i}.{sub}"
            stripped = f"blocks.{i}.{sub}"
            keymap[full] = stripped
    return keymap


def _load_keys_from_safetensors(snapshot_dir: Path, keymap: dict[str, str]) -> dict:
    """Walk the snapshot's safetensors shards and pull only the
    requested keys. Avoids loading the full ~8 GB model into memory."""
    from safetensors import safe_open

    out: dict = {}
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        shards_to_keys: dict[str, list[str]] = {}
        for full_key in keymap:
            shard = index["weight_map"].get(full_key)
            if shard is None:
                raise KeyError(
                    f"key {full_key!r} missing from {QWEN35_4B_MODEL_ID} "
                    f"index; the upstream model layout may have changed -- "
                    f"bump QWEN35_4B_REVISION + rerun this script"
                )
            shards_to_keys.setdefault(shard, []).append(full_key)
        for shard, keys in shards_to_keys.items():
            with safe_open(snapshot_dir / shard, framework="pt") as st:
                for k in keys:
                    out[keymap[k]] = st.get_tensor(k)
    else:
        sf = snapshot_dir / "model.safetensors"
        with safe_open(sf, framework="pt") as st:
            for k in keymap:
                out[keymap[k]] = st.get_tensor(k)
    return out


def ensure_vision_weights(
    out_path: Path = DEFAULT_WEIGHTS_PATH,
    model_id: str = QWEN35_4B_MODEL_ID,
    revision: str = QWEN35_4B_REVISION,
    num_blocks: int = NUM_VISION_BLOCKS,
) -> Path:
    """Return path to the vision-tower ``.pt``; extract from cache if
    missing.

    Idempotent: if the file already exists, returns it immediately.
    """
    out_path = Path(out_path)
    if out_path.exists():
        return out_path

    import torch
    from huggingface_hub import snapshot_download

    print(
        f"[qwen35_vision_export] {out_path} missing; extracting "
        f"{num_blocks} blocks + patch_embed + pos_embed from "
        f"{model_id}@{revision[:8]}",
        file=sys.stderr,
    )
    snapshot_dir = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=[
                "model.safetensors.index.json",
                "model.safetensors",
                "model.safetensors-*.safetensors",
                "model-*-of-*.safetensors",
            ],
        )
    )

    keymap = _build_key_map(num_blocks=num_blocks)
    state = _load_keys_from_safetensors(snapshot_dir, keymap)

    # Sanity: patch_embed shape.
    pe_w = state["patch_embed.proj.weight"]
    pe_b = state["patch_embed.proj.bias"]
    if tuple(pe_w.shape) != (1024, 3, 2, 16, 16):
        raise RuntimeError(
            f"unexpected patch_embed weight shape {tuple(pe_w.shape)}; "
            f"expected (1024, 3, 2, 16, 16)"
        )
    if tuple(pe_b.shape) != (1024,):
        raise RuntimeError(
            f"unexpected patch_embed bias shape {tuple(pe_b.shape)}; "
            f"expected (1024,)"
        )
    if tuple(state["pos_embed.weight"].shape) != (2304, 1024):
        raise RuntimeError(
            f"unexpected pos_embed weight shape "
            f"{tuple(state['pos_embed.weight'].shape)}; expected (2304, 1024)"
        )
    qkv_w = state["blocks.0.attn.qkv.weight"]
    if tuple(qkv_w.shape) != (3 * 1024, 1024):
        raise RuntimeError(
            f"unexpected blocks.0.attn.qkv.weight shape "
            f"{tuple(qkv_w.shape)}; expected (3072, 1024)"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_path)
    print(
        f"[qwen35_vision_export] wrote {out_path} "
        f"({len(state)} tensors, "
        f"{sum(t.numel() for t in state.values()) / 1e6:.1f}M params)",
        file=sys.stderr,
    )
    return out_path


def main() -> int:
    ensure_vision_weights()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
