# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the shared SigLIP2 hard-negative category-neighbor map."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from m40_data.inventory import discover_datasets  # noqa: E402
from m40_data.neighbors import (  # noqa: E402
    NEIGHBOR_SCHEMA_VERSION,
    PINNED_MODEL_REVISIONS,
    taxonomy_sha256,
    validate_neighbor_artifact,
)
from m40_data.sources import native_categories  # noqa: E402
from m40_data.taxonomy import build_taxonomy, NltkWordNetGraph, Taxonomy  # noqa: E402
from stove.paths import datasets_root, logs_dir, results_dir  # noqa: E402
from stove.progress import report  # noqa: E402

EXPERIMENT: str = "M4.0_pruner_pretrain_data"
# The v4 artifact binds the explicit road-vehicle semantic bridge policy.
DEFAULT_NEIGHBORS_FILENAME: str = "hard_neighbors_v4.json"


def _logger() -> logging.Logger:
    """Create a file-backed neighbor-build logger.

    Returns:
        logging.Logger: Configured logger.
    """
    directory: Path = logs_dir(EXPERIMENT)
    directory.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = logging.getLogger("m40.neighbors")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler: logging.FileHandler = logging.FileHandler(directory / "neighbors.log")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
        )
        logger.addHandler(handler)
    return logger


def _text_tower_hash(model: Any) -> str:
    """Hash text-tower state tensors in sorted key order.

    Hugging Face model classes vary across Transformers versions, so the model
    is an intentional dynamic boundary; tensor values are handled concretely.

    Args:
        model (Any): Loaded SigLIP2 model.

    Returns:
        str: SHA-256 hexadecimal state digest.
    """
    import torch

    digest = sha256()
    found: int = 0
    state: dict[str, torch.Tensor] = model.state_dict()
    for name in sorted(state):
        if "text_model" not in name and "text_projection" not in name:
            continue
        tensor: torch.Tensor = state[name].detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
        found += 1
    if found == 0:
        raise RuntimeError("loaded model exposes no text-tower state")
    return digest.hexdigest()


def _tokenizer_contract_hash(tokenizer: Any, texts: tuple[str, ...]) -> str:
    """Hash the exact token sequences and tokenizer behavior used by the map.

    The tokenizer is a deliberately dynamic Hugging Face boundary.  Hashing
    every canonical category's unpadded token sequence catches vocabulary,
    normalization, special-token, and truncation changes without depending on
    cache-internal filenames.

    Args:
        tokenizer (Any): Loaded Hugging Face tokenizer.
        texts (tuple[str, ...]): Ordered canonical category strings.

    Returns:
        str: SHA-256 digest of the effective tokenizer contract.

    Raises:
        RuntimeError: The tokenizer does not return integer token sequences.
    """
    encoded: Any = tokenizer(
        list(texts),
        padding=False,
        truncation=True,
        max_length=64,
        return_attention_mask=True,
    )
    raw_input_ids: object = encoded.get("input_ids")
    raw_attention_mask: object = encoded.get("attention_mask")
    if not isinstance(raw_input_ids, list) or not isinstance(raw_attention_mask, list):
        raise RuntimeError("tokenizer contract probe did not return Python lists")
    payload: dict[str, object] = {
        "tokenizer_class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "padding_side": str(getattr(tokenizer, "padding_side", "unknown")),
        "truncation_side": str(getattr(tokenizer, "truncation_side", "unknown")),
        "model_max_length": int(getattr(tokenizer, "model_max_length", -1)),
        "input_ids": raw_input_ids,
        "attention_mask": raw_attention_mask,
    }
    encoded_payload: bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256(encoded_payload).hexdigest()


def _encode_categories(
    model_id: str,
    revision: str,
    texts: tuple[str, ...],
    batch_size: int,
    *,
    skip_encoding_if: tuple[str, str] | None = None,
) -> tuple[NDArray[np.float32] | None, str, str]:
    """Encode all category strings with one SigLIP2 text tower.

    Args:
        model_id (str): Hugging Face model ID.
        revision (str): Exact immutable Hugging Face commit.
        texts (tuple[str, ...]): Canonical display strings.
        batch_size (int): GPU inference batch size.
        skip_encoding_if (tuple[str, str] | None): Text-state and tokenizer
            digests whose already-computed embeddings may be reused.

    Returns:
        tuple[NDArray[np.float32] | None, str, str]: Optional L2-normalized
        embeddings shaped ``(categories, hidden)``, text-state digest, and
        effective-tokenizer digest.  Embeddings are ``None`` only when both
        identities match ``skip_encoding_if``.

    Raises:
        RuntimeError: The locally loaded checkpoint resolves to another commit.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        # The dependency-isolated neighbor job owns any first download.  The
        # immutable revision keeps that online fetch reproducible; subsequent
        # loads reuse Hugging Face's shared cache.
        local_files_only=False,
    )
    tokenizer_hash: str = _tokenizer_contract_hash(tokenizer, texts)
    model: Any = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=False,
        torch_dtype=torch.float32,
    )
    resolved_revision: object = getattr(model.config, "_commit_hash", None)
    if resolved_revision not in (None, revision):
        raise RuntimeError(
            f"{model_id} resolved to {resolved_revision!r}, expected {revision}"
        )
    state_hash: str = _text_tower_hash(model)
    if skip_encoding_if == (state_hash, tokenizer_hash):
        del model
        return None, state_hash, tokenizer_hash
    model.eval().to("cuda")
    batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokenized: dict[str, torch.Tensor] = tokenizer(
                list(texts[start : start + batch_size]),
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            tokenized = {key: value.to("cuda") for key, value in tokenized.items()}
            features: torch.Tensor = model.get_text_features(
                **tokenized
            )  # (batch, hidden)
            normalized: torch.Tensor = torch.nn.functional.normalize(
                features.float(), dim=-1
            )  # (batch, hidden)
            batches.append(normalized.cpu())
    embeddings: NDArray[np.float32] = torch.cat(batches).numpy()  # (categories, hidden)
    del model
    torch.cuda.empty_cache()
    return embeddings, state_hash, tokenizer_hash


def build_neighbor_map(
    taxonomy: Taxonomy,
    batch_size: int = 256,
) -> dict[str, object]:
    """Encode with both backbones and rank one shared cosine map.

    Args:
        taxonomy (Taxonomy): Canonical categories.
        batch_size (int): Per-forward text batch size.

    Returns:
        dict[str, object]: JSON-compatible neighbor artifact.
    """
    category_ids: tuple[str, ...] = tuple(
        category.category_id for category in taxonomy.categories
    )
    texts: tuple[str, ...] = tuple(
        category.display_name for category in taxonomy.categories
    )
    matrices: list[NDArray[np.float32]] = []
    text_hashes: list[str] = []
    tokenizer_hashes: list[str] = []
    first_identity: tuple[str, str] | None = None
    for model_id, revision in PINNED_MODEL_REVISIONS:
        embeddings: NDArray[np.float32] | None
        state_hash: str
        tokenizer_hash: str
        embeddings, state_hash, tokenizer_hash = _encode_categories(
            model_id,
            revision,
            texts,
            batch_size,
            skip_encoding_if=first_identity,
        )
        text_hashes.append(state_hash)
        tokenizer_hashes.append(tokenizer_hash)
        if first_identity is None:
            if embeddings is None:
                raise AssertionError("the first tower must always be encoded")
            first_identity = (state_hash, tokenizer_hash)
        if embeddings is not None:
            matrices.append(embeddings @ embeddings.T)  # (categories, categories)
    if len(matrices) not in (1, 2):
        raise AssertionError(
            f"expected one or two similarity matrices, got {len(matrices)}"
        )
    combined: NDArray[np.float32] = (
        matrices[0] if len(matrices) == 1 else (matrices[0] + matrices[1]) / 2.0
    )  # (categories, categories)
    neighbors: dict[str, list[dict[str, str | float]]] = {}
    for row_index, category_id in enumerate(category_ids):
        candidates: list[tuple[float, str]] = [
            (float(combined[row_index, column_index]), candidate_id)
            for column_index, candidate_id in enumerate(category_ids)
            if column_index != row_index
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        # Preserve exact combined cosine magnitudes.  Per-anchor ordinal ranks
        # cannot be merged faithfully for images containing multiple classes.
        neighbors[category_id] = [
            {"category_id": candidate_id, "similarity": similarity}
            for similarity, candidate_id in candidates
        ]
    return {
        "schema_version": NEIGHBOR_SCHEMA_VERSION,
        "models": [
            {"model_id": model_id, "revision": revision}
            for model_id, revision in PINNED_MODEL_REVISIONS
        ],
        "text_tower_sha256": text_hashes,
        "tokenizer_contract_sha256": tokenizer_hashes,
        "combination": (
            "encode_once" if len(matrices) == 1 else "equal_cosine_average"
        ),
        "taxonomy_sha256": taxonomy_sha256(taxonomy),
        "category_strings": dict(zip(category_ids, texts)),
        "neighbors": neighbors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Build and atomically publish the hard-neighbor JSON.

    Args:
        argv (Sequence[str] | None): Optional test argument vector.

    Returns:
        int: Process exit status.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-root", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    arguments: argparse.Namespace = parser.parse_args(argv)
    logger: logging.Logger = _logger()
    output: Path = (
        arguments.output or results_dir(EXPERIMENT) / DEFAULT_NEIGHBORS_FILENAME
    )
    roots: tuple[Path, ...] = tuple(Path(value) for value in arguments.search_root)
    if not roots:
        roots = (datasets_root(), Path("/datasets"))
    layout = discover_datasets(roots)
    taxonomy: Taxonomy = build_taxonomy(native_categories(layout), NltkWordNetGraph())
    if output.exists():
        # The final file is atomically published below. Therefore any existing
        # final path must be authenticated in place: a malformed or stale file
        # is evidence of a contract collision and must never be overwritten.
        raw_existing: object = json.loads(output.read_text(encoding="utf-8"))
        validate_neighbor_artifact(raw_existing, taxonomy)
        logger.info(
            "verified existing hard-neighbor artifact at %s; skipping rebuild",
            output,
        )
        report(100.0, progress_total=(3, 3))
        return 0
    report(10.0, progress_total=(1, 3))
    artifact: dict[str, object] = build_neighbor_map(taxonomy, arguments.batch_size)
    report(90.0, progress_total=(2, 3))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(artifact, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    logger.info(
        "wrote %d-category neighbor map to %s", len(taxonomy.categories), output
    )
    report(100.0, progress_total=(3, 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
