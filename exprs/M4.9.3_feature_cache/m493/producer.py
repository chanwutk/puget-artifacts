# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Produce one authenticated M4.9 raw-tower cache part on a GPU worker."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import duckdb
import pyarrow as pa
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M41_ROOT: Path = REPO_ROOT / "exprs" / "M4.1_pruner_pretrain"
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
for import_root in (M41_ROOT, M491_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m41.config import BackboneRoute  # noqa: E402
from m41.data import (  # noqa: E402
    _sample_from_table,
    collate_tokenized,
    collate_vision,
    CorpusManifest,
    prepare_vision_image,
    RouteSample,
    tokenize_prompt,
)
from m491 import (  # noqa: E402
    BASE_REVISION,
    get_design,
    load_model,
    load_tokenizer,
    M49Pruner,
    ModelDesign,
)
from m491.design import BASE_MODEL_ID, SO400M_MODEL_ID  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.pruner import NaFlexVisionInputs, TextFeatures, VisionFeatures  # noqa: E402

from .artifact import (
    CacheIdentity,
    CachePlan,
    completed_part,
    FeatureRecord,
    PlanRow,
    publish_part,
)


def canonical_producer_design(kind: str, repository: str) -> str:
    """Return the sole design used to produce one of four reusable tower caches.

    Args:
        kind (str): Vision or text.
        repository (str): Exact base or SO400M NaFlex repository.

    Returns:
        str: Canonical M4.9 design name.

    Raises:
        ValueError: Kind or repository is outside the fixed cache grid.
    """
    try:
        return {
            ("vision", BASE_MODEL_ID): "base",
            ("text", BASE_MODEL_ID): "base",
            ("vision", SO400M_MODEL_ID): "both_so400m",
            ("text", SO400M_MODEL_ID): "text_so400m",
        }[(kind, repository)]
    except KeyError as error:
        raise ValueError("unsupported M4.9 tower cache") from error


def _batches(
    values: Sequence[RouteSample], size: int
) -> Iterator[Sequence[RouteSample]]:
    """Yield stable nonempty slices.

    Args:
        values (Sequence[RouteSample]): Ordered samples.
        size (int): Positive batch size.

    Yields:
        Sequence[RouteSample]: Consecutive slice.
    """
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _samples_for_part(
    plan: CachePlan, part_id: int, table: pa.Table
) -> list[RouteSample]:
    """Join planned sample IDs to roster rows without a million-row Python map.

    Args:
        plan (CachePlan): Authenticated plan.
        part_id (int): Requested part.
        table (pa.Table): Authenticated roster split.

    Returns:
        list[RouteSample]: Samples in exact plan order.

    Raises:
        RuntimeError: A planned sample is absent or duplicated.
    """
    rows: tuple[PlanRow, ...] = plan.rows_for_part(part_id)
    requested: pa.Table = pa.table(
        {"ordinal": range(len(rows)), "sample_id": [row.sample_id for row in rows]}
    )
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("requested", requested)
    connection.register("roster", table)
    selected: pa.Table = connection.execute("""SELECT roster.* FROM requested
           JOIN roster USING (sample_id)
           ORDER BY requested.ordinal""").to_arrow_table()
    connection.close()
    if selected.num_rows != len(rows):
        raise RuntimeError("cache plan sample coverage differs from roster")
    return [_sample_from_table(selected, index) for index in range(selected.num_rows)]


def _encode_vision(
    samples: Sequence[RouteSample],
    *,
    model: M49Pruner,
    corpus: CorpusManifest,
    device: torch.device,
) -> list[FeatureRecord]:
    """Encode one vision batch through the raw frozen prefix.

    Args:
        samples (Sequence[RouteSample]): Unique planned views.
        model (M49Pruner): Design-matched model.
        corpus (CorpusManifest): Verified source-image mapping.
        device (torch.device): CUDA execution device.

    Returns:
        list[FeatureRecord]: CPU BF16 raw vision states.
    """
    images: list[torch.Tensor] = [
        prepare_vision_image(sample, corpus, BackboneRoute.NAFLEX) for sample in samples
    ]
    host: NaFlexVisionInputs = cast(
        NaFlexVisionInputs, collate_vision(images, BackboneRoute.NAFLEX, samples)
    )
    device_inputs: NaFlexVisionInputs = NaFlexVisionInputs(
        pixel_values=host.pixel_values.to(device),
        pixel_attention_mask=host.pixel_attention_mask.to(device),
        spatial_shapes=host.spatial_shapes.to(device),
        global_tile_geometry=None,
    )
    features: VisionFeatures = model.encode_vision(device_inputs)
    records: list[FeatureRecord] = []
    for index, sample in enumerate(samples):
        length: int = int(features.attention_mask[index].sum().item())
        shape: tuple[int, int] = (
            int(features.spatial_shapes[index, 0].item()),
            int(features.spatial_shapes[index, 1].item()),
        )
        records.append(
            FeatureRecord(
                sample.vision_view_id,
                features.hidden[index, :length].detach().to("cpu", torch.bfloat16),
                features.attention_mask[index, :length].detach().to("cpu", torch.bool),
                shape,
            )
        )
    return records


def _encode_text(
    samples: Sequence[RouteSample],
    *,
    model: M49Pruner,
    tokenizer: object,
    device: torch.device,
) -> list[FeatureRecord]:
    """Encode one prompt batch through the complete raw frozen text tower.

    Args:
        samples (Sequence[RouteSample]): Unique planned prompts.
        model (M49Pruner): Design-matched model.
        tokenizer (object): Tokenizer from the same immutable tower source.
        device (torch.device): CUDA execution device.

    Returns:
        list[FeatureRecord]: CPU BF16 full-tower text states.
    """
    tokenized: list[tuple[torch.Tensor, torch.Tensor]] = [
        tokenize_prompt(tokenizer, sample.prompt_text) for sample in samples
    ]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    input_ids, attention_mask = collate_tokenized(tokenized)
    features: TextFeatures = model.encode_text(
        input_ids.to(device), attention_mask.to(device)
    )
    records: list[FeatureRecord] = []
    for index, sample in enumerate(samples):
        length: int = int(tokenized[index][0].shape[0]) * 64
        records.append(
            FeatureRecord(
                sample.base_example_id,
                features.hidden[index, :length].detach().to("cpu", torch.bfloat16),
                features.attention_mask[index, :length].detach().to("cpu", torch.bool),
                None,
            )
        )
    return records


def produce_part(
    plan: CachePlan,
    *,
    part_id: int,
    roster_table: pa.Table,
    corpus: CorpusManifest,
    design_name: str,
    so400m_revision: str,
    device: torch.device,
    logger: logging.Logger,
) -> Path:
    """Encode and atomically publish one planned feature-cache part.

    Args:
        plan (CachePlan): Authenticated immutable work plan.
        part_id (int): Zero-based worker part.
        roster_table (pa.Table): Authenticated selected split.
        corpus (CorpusManifest): Verified M4.0 source manifest.
        design_name (str): Canonical design supplying the requested tower.
        so400m_revision (str): Exact shared SO400M NaFlex commit.
        device (torch.device): CUDA device.
        logger (logging.Logger): File-backed worker logger.

    Returns:
        Path: Published part directory.

    Raises:
        ValueError: Design or tower identity differs from the plan.
    """
    identity: CacheIdentity = plan.identity
    existing: Path | None = completed_part(plan, part_id)
    if existing is not None:
        logger.info("authenticated completed cache part %s; skipping", part_id)
        return existing
    design: ModelDesign = get_design(design_name)
    expected_repository: str = (
        design.vision_model_id if identity.kind == "vision" else design.text_model_id
    )
    expected_width: int = (
        design.vision_width if identity.kind == "vision" else design.text_width
    )
    expected_revision: str = (
        BASE_REVISION if identity.repository == BASE_MODEL_ID else so400m_revision
    )
    if (
        design_name != canonical_producer_design(identity.kind, identity.repository)
        or identity.repository != expected_repository
        or identity.hidden_width != expected_width
        or identity.revision != expected_revision
    ):
        raise ValueError("cache identity differs from selected design tower")
    samples: list[RouteSample] = _samples_for_part(plan, part_id, roster_table)
    model: M49Pruner = load_model(design_name, so400m_revision=so400m_revision)
    model.eval().requires_grad_(False).to(device)
    tokenizer: object | None = (
        load_tokenizer(design_name, so400m_revision=so400m_revision)
        if identity.kind == "text"
        else None
    )
    records: list[FeatureRecord] = []
    processed: int = 0
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        for batch in _batches(samples, identity.inference_batch_size):
            produced: list[FeatureRecord] = (
                _encode_vision(batch, model=model, corpus=corpus, device=device)
                if identity.kind == "vision"
                else _encode_text(
                    batch,
                    model=model,
                    tokenizer=cast(object, tokenizer),
                    device=device,
                )
            )
            records.extend(produced)
            processed += len(batch)
            report(
                100.0 * processed / len(samples),
                progress_total=(processed, len(samples)),
            )
            logger.info(
                "encoded %d/%d %s records", processed, len(samples), identity.kind
            )
    return publish_part(plan, part_id=part_id, records=records)
