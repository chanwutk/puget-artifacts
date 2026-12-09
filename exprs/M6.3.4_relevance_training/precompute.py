#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build resumable full-vision, half-only vision-prefix, and text-prefix caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from _bootstrap import REPO_ROOT
from eval.models.multires.backends.m41.preprocess import (
    resize_uint8_bilinear,
    vision_inputs_from_uint8,
)
from m634.cache import (
    cache_dtype,
    cache_payload_identity,
    cache_payload_identity_json,
    CACHE_SCHEMA_VERSION,
    CACHE_SHARD_SCHEMA_VERSION,
    CACHE_SHARD_TARGET_BYTES,
    CacheKind,
    CachePayloadIdentity,
    cleanup_owned_cache_staging,
    M49_TEXT_CACHE_REPRESENTATION,
    parse_cache_payload_identity,
    prepare_cache_shard_staging,
    publish_final_cache_manifest,
    require_cache_producer_id,
    retire_completed_cache_owner,
    retire_same_build_cache_staging,
    TEXT_CACHE_REPRESENTATION,
    TEXT_CACHE_SCHEMA_VERSION,
    TEXT_CACHE_WIDTHS,
    TextCacheKey,
    vision_cache_representation,
    VisionCacheKey,
)
from m634.hash_utils import file_sha256
from m634.json_utils import canonical_json
from m634.publication import publish_create_only_bytes, publish_create_only_json
from m634.schema import SPATIAL_VIEWS, SpatialView
from PIL import Image
from safetensors.torch import save_file
from stove.logging import setup_logger
from stove.progress import report
from stove.pruner import (
    LoadedPrunerExport,
    NaFlexVisionEncoder,
    NaFlexVisionInputs,
    Siglip2TextEncoder,
    Siglip2TextPrefix,
    TextFeatures,
    tokenize_prompt,
    VisionFeatures,
)
from stove.pruner._model import encode_chunked_text
from stove.slurm import atomic_write_text
from stove.video_utils import decode_decord
from stove.video_utils.frame_indices import decode_frame_indices, DecodedFrameIndexVideo
from training.data.distill_dataset import _pruner_frames_uint8
from transformers import AutoTokenizer

# Archive-media staging survives a hard preemption, so every directory carries
# an exact owner marker before extraction starts. A later SLURM incarnation may
# remove only byte-authenticated stages from the same allocation.
_MEDIA_STAGING_SCHEMA_VERSION: str = "m634-media-staging-owner-v1"
_MEDIA_STAGING_PREFIX: str = "m634-"
_MEDIA_STAGING_OWNER_FILENAME: str = "owner.json"
_MEDIA_STAGING_NAME_PATTERN: re.Pattern[str] = re.compile(
    r"m634-(?P<producer>[A-Za-z0-9][A-Za-z0-9._:-]*)"
    r"-r(?P<restart>[0-9]+)-p(?P<process>[0-9]+)-(?P<group>[0-9a-f]{24})"
)

# Match the memory-surveyed M4.1 frame microbatch used by M7.2.1.  A cache
# record may contain 180 high-resolution frames, so one record must not imply
# one unbounded vision-tower forward.
_M41_FRAME_BATCH_SIZE: int = 8

# These are part of the cache key, not merely implementation details. A cache
# record produced by either resize path cannot be reused by the other path.
_VISION_RECIPE_VERSION: str = "m634-dual-spatial-view-v1"
_VISION_PATCH_SIZE: int = 16

# Indexed packet PTS supports native Decord and its duplicate-packet PyAV route.
_INDEXED_DECODER_IDENTITIES: tuple[str, ...] = (
    "decord-frame-index-pts-v1",
    "pyav-display-frame-index-decord-pts-v1",
    "pyav-display-frame-index-pts-v1",
)

# Parallel full-hash verification is followed by metadata-only aggregation.
_VERIFICATION_SCHEMA_VERSION: str = "m634-cache-verification-part-v1"
_CACHE_BUILD_PLAN_SCHEMA_VERSION: str = "m634-cache-build-plan-v1"

# Cache planning needs label geometry and clock provenance, never target bits.
# Keeping this inventory explicit prevents an innocent full-row read from
# expanding billions of packed spatial-label cells in every cache worker.
_PLANNING_LABEL_COLUMNS: tuple[str, ...] = (
    "cube_count",
    "grid_height",
    "grid_width",
    "spatial_provenance_json",
    "clock_provenance_json",
)

# M6.3.2/3 are experiment packages rather than installed distributions.
for import_root in (
    REPO_ROOT / "exprs" / "M6.3.2_relevance_roster",
    REPO_ROOT / "exprs" / "M6.3.3.1_spatial_label_cache",
    REPO_ROOT / "exprs" / "M6.3.3_relevance_labels",
    REPO_ROOT / "exprs" / "M2.4_rl_budget_accuracy",
    REPO_ROOT / "exprs" / "M7.2.1_dpo_masks",
    REPO_ROOT / "exprs" / "M6.3.1_weight_transfer",
):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m631.source import load_source_export, LoadedM49Source  # noqa: E402
from m632.artifact import load_roster  # noqa: E402
from m633 import LabelBundle, load_bundle  # noqa: E402
from m6331.geometry import (  # noqa: E402
    NAFLEX_NATIVE_PATCH_CAP,
    native_capped_geometry_payload,
    qwen_half_geometry_payload,
)
from m721.inference.context import stage_media  # noqa: E402
from m721.plan import MediaLocator  # noqa: E402

# Both sources expose the same model and local preprocessing assets.
LoadedCacheSource: TypeAlias = LoadedPrunerExport | LoadedM49Source


@dataclass(frozen=True)
class _Context:
    """Exact producer inputs for one selected spatial-view example.

    Attributes:
        example_id (str): Unique label/cache join identity.
        context_id (str): Base roster identity shared by both spatial views.
        question (str): Exact prompt text.
        media (MediaLocator): Authenticated media location.
        media_sha256 (str): Exact video-byte digest.
        frame_indices (tuple[int, ...]): Sampled source-frame indices.
        timestamps (tuple[float, ...]): Sampled physical seconds.
        grid_height (int): Patch16 grid rows.
        grid_width (int): Patch16 grid columns.
        frame_width (int): Native source width.
        frame_height (int): Native source height.
        source_frame_count (int): Full source-frame count.
        source_fps (float): Source frames per second.
        spatial_view (SpatialView): Qwen-half or native-capped resize path.
        fitted_frame_size (tuple[int, int]): Source-to-fit height and width.
        model_input_frame_size (tuple[int, int]): NaFlex input height and width.
        geometry_json (str): Canonical complete M6.3.3.1 geometry provenance.
        geometry_sha256 (str): Digest of ``geometry_json``.
        decoder_identity (str): Stored decoder convention; legacy PyAV by default.
    """

    example_id: str
    context_id: str
    question: str
    media: MediaLocator
    media_sha256: str
    frame_indices: tuple[int, ...]
    timestamps: tuple[float, ...]
    grid_height: int
    grid_width: int
    frame_width: int
    frame_height: int
    source_frame_count: int
    source_fps: float
    spatial_view: SpatialView
    fitted_frame_size: tuple[int, int]
    model_input_frame_size: tuple[int, int]
    geometry_json: str
    geometry_sha256: str
    decoder_identity: str = "pyav-sequential-frame-index-v1"


@dataclass(frozen=True)
class _Record:
    """One deduplicated frozen output ready for size-targeted sharding."""

    key: str
    hidden: torch.Tensor
    mask: torch.Tensor

    @property
    def bytes(self) -> int:
        """Return exact tensor payload bytes.

        Returns:
            int: Hidden plus mask bytes.
        """
        return self.hidden.numel() * self.hidden.element_size() + self.mask.numel()


@dataclass(frozen=True)
class _Work:
    """Metadata-only unique cache record planned before any GPU encoding."""

    key: str
    context: _Context
    estimated_bytes: int


@dataclass(frozen=True)
class _PlanningIdentity:
    """Lightweight authenticated export identity used for cache planning.

    Attributes:
        contract_sha256 (str): Exact M4.1 export contract digest.
        tokenizer_dir (Path): Local tokenizer assets whose bytes enter text keys.
    """

    contract_sha256: str
    tokenizer_dir: Path


@dataclass(frozen=True)
class _ShardMetadata:
    """Authenticated small-file identity for one completed cache shard.

    Attributes:
        manifest_sha256 (str): Digest of the canonical shard manifest.
        payload_sha256 (str): Full-payload digest declared by that manifest.
        payload_identity (CachePayloadIdentity): Producer-time file identity.
        payload_path (Path): Safe regular payload path below the shard.
    """

    manifest_sha256: str
    payload_sha256: str
    payload_identity: CachePayloadIdentity
    payload_path: Path


def _slurm_producer_id() -> str:
    """Return the stable producer identity for this SLURM array task.

    Array-job ID plus task ID is unchanged across requeue incarnations, unlike
    the PID and ``SLURM_RESTART_COUNT``. A non-array invocation falls back to
    ``SLURM_JOB_ID`` for focused tests and one-off recovery.

    Returns:
        str: Path-safe ``slurm-<job-id>`` producer identity.

    Raises:
        RuntimeError: The process is outside SLURM or the job ID is malformed.
    """
    array_job_id: str | None = os.environ.get("SLURM_ARRAY_JOB_ID")
    array_task_id: str | None = os.environ.get("SLURM_ARRAY_TASK_ID")
    if (array_job_id is None) != (array_task_id is None):
        raise RuntimeError("cache array identity is incomplete")
    if array_job_id is not None and array_task_id is not None:
        if (
            re.fullmatch(r"[0-9]+", array_job_id) is None
            or re.fullmatch(r"[0-9]+", array_task_id) is None
        ):
            raise RuntimeError("cache production requires numeric array IDs")
        producer_id: str = f"slurm-{array_job_id}-{array_task_id}"
    else:
        job_id: str | None = os.environ.get("SLURM_JOB_ID")
        if job_id is None or re.fullmatch(r"[0-9]+", job_id) is None:
            raise RuntimeError("cache production requires a numeric SLURM_JOB_ID")
        producer_id = f"slurm-{job_id}"
    require_cache_producer_id(producer_id)
    return producer_id


def _slurm_restart_count() -> int:
    """Return the current nonnegative SLURM requeue incarnation.

    Returns:
        int: Current restart count, defaulting to zero on the first launch.

    Raises:
        RuntimeError: The restart count is not a nonnegative integer.
    """
    restart_text: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    try:
        restart_count: int = int(restart_text)
    except ValueError as error:
        raise RuntimeError("SLURM_RESTART_COUNT must be an integer") from error
    if restart_count < 0:
        raise RuntimeError("SLURM_RESTART_COUNT must be non-negative")
    return restart_count


def _sha256_json(value: object) -> str:
    """Hash canonical JSON content.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _directory_sha256(path: Path) -> str:
    """Hash a tokenizer directory by relative names and exact bytes.

    Args:
        path (Path): Local-only tokenizer asset directory.

    Returns:
        str: Deterministic directory digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    files: list[Path] = sorted(item for item in path.rglob("*") if item.is_file())
    for file_path in files:
        relative: str = file_path.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8") + b"\0")
        with file_path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse authenticated cache-producer inputs.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        argparse.Namespace: Parsed arguments.

    Raises:
        SystemExit: CLI inputs are invalid or half-only caching lacks prefix six.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("worker", "verify", "finalize"), required=True
    )
    parser.add_argument("--kind", choices=("both", "vision"), default="both")
    parser.add_argument("--vision-prefix-depth", type=int, choices=(6, 8), default=8)
    parser.add_argument(
        "--vision-half-res-only",
        action="store_true",
        help="Cache only Qwen-half vision; native views execute frozen blocks 1–6 online.",
    )
    parser.add_argument("--worker-count", type=int)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--labels-manifest-sha256", required=True)
    parser.add_argument("--roster-dir", type=Path, required=True)
    parser.add_argument("--roster-manifest-sha256", required=True)
    parser.add_argument("--m41-export-dir", type=Path, required=True)
    parser.add_argument("--m41-contract-sha256", required=True)
    parser.add_argument("--source-snapshot-manifest-sha256", required=True)
    parser.add_argument("--data-environment-sha256", required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--dataset-snapshot-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    if args.vision_half_res_only and args.vision_prefix_depth != 6:
        parser.error("--vision-half-res-only requires --vision-prefix-depth 6")
    return args


def _label_contexts(labels: LabelBundle, view: str) -> tuple[int, ...]:
    """Select lightweight row positions without decoding packed masks.

    Args:
        labels (LabelBundle): Authenticated M6.3.3 bundle.
        view (str): Exact requested view.

    Returns:
        tuple[int, ...]: Selected source row positions.
    """
    result: tuple[int, ...] = tuple(
        index
        for index, memberships in enumerate(labels.rows.views)
        if view in memberships
    )
    if not result:
        raise RuntimeError("cache producer selected an empty label view")
    return result


def _model_input_size(
    geometry: object,
    *,
    spatial_view: SpatialView,
    source_size: tuple[int, int],
    fitted_size: tuple[int, int],
    grid_size: tuple[int, int],
) -> tuple[int, int]:
    """Authenticate scorer geometry and return the exact NaFlex input size.

    Args:
        geometry (object): Parsed canonical M6.3.3.1 geometry JSON.
        spatial_view (SpatialView): Selected resize recipe.
        source_size (tuple[int, int]): Native frame height and width.
        fitted_size (tuple[int, int]): Source-to-fit output height and width.
        grid_size (tuple[int, int]): Patch16 grid height and width.

    Returns:
        tuple[int, int]: Height and width passed to the NaFlex Patch16 tower.

    Raises:
        RuntimeError: Geometry does not describe either exact scoring recipe.
    """
    expected: dict[str, object]
    if spatial_view == "qwen_nearest32_half":
        expected = qwen_half_geometry_payload(
            source_size[0],
            source_size[1],
            fitted_size[0],
            fitted_size[1],
            grid_size[0],
            grid_size[1],
        )
        model_size: tuple[int, int] = (
            _VISION_PATCH_SIZE * grid_size[0],
            _VISION_PATCH_SIZE * grid_size[1],
        )
    else:
        recipe, expected = native_capped_geometry_payload(
            source_size[0], source_size[1]
        )
        model_size = (recipe.view.resize_height, recipe.view.resize_width)
    source_to_fit: object = expected.get("source_to_fit")
    if not isinstance(source_to_fit, dict):
        raise RuntimeError("canonical cache geometry lacks source-to-fit metadata")
    if (
        geometry != expected
        or fitted_size
        != (cast(int, source_to_fit["height"]), cast(int, source_to_fit["width"]))
        or model_size
        != (_VISION_PATCH_SIZE * grid_size[0], _VISION_PATCH_SIZE * grid_size[1])
        or (
            spatial_view == "qwen_nearest32_half"
            and fitted_size != (2 * model_size[0], 2 * model_size[1])
        )
    ):
        raise RuntimeError("label scorer geometry differs from the cache recipe")
    return model_size


def _contexts(
    labels: LabelBundle,
    roster_dir: Path,
    roster_manifest_sha256: str,
    view: str,
) -> tuple[_Context, ...]:
    """Join example geometry to authenticated base roster question/media rows.

    Args:
        labels (LabelBundle): Authenticated M6.3.3 labels.
        roster_dir (Path): Published M6.3.2 bundle.
        roster_manifest_sha256 (str): Exact roster manifest digest.
        view (str): Selected training view.

    Returns:
        tuple[_Context, ...]: Bundle-order exact contexts.

    Raises:
        RuntimeError: Cross-artifact identity or geometry differs.
    """
    _manifest, roster = load_roster(
        roster_dir, expected_manifest_sha256=roster_manifest_sha256
    )
    roster_rows: dict[str, dict[str, object]] = {
        cast(str, row["context_id"]): cast(dict[str, object], row)
        for row in roster.to_pylist()
    }
    selected: tuple[int, ...] = _label_contexts(labels, view)
    metadata: pa.Table = pq.read_table(
        labels.rows.path,
        columns=list(_PLANNING_LABEL_COLUMNS),
    )
    if metadata.num_rows != len(labels.rows.example_ids):
        raise RuntimeError("label planning metadata count differs")
    cube_counts: pa.ChunkedArray = metadata.column("cube_count")
    grid_heights: pa.ChunkedArray = metadata.column("grid_height")
    grid_widths: pa.ChunkedArray = metadata.column("grid_width")
    provenance_jsons: pa.ChunkedArray = metadata.column("spatial_provenance_json")
    clock_jsons: pa.ChunkedArray = metadata.column("clock_provenance_json")
    result: list[_Context] = []
    for source_index in selected:
        example_id: str = labels.rows.example_ids[source_index]
        context_id: str = labels.rows.context_ids[source_index]
        roster_row: dict[str, object] | None = roster_rows.get(context_id)
        if roster_row is None:
            raise RuntimeError("label context is absent from authenticated roster")
        clock_json_value: object = clock_jsons[source_index].as_py()
        provenance_json_value: object = provenance_jsons[source_index].as_py()
        cube_count: object = cube_counts[source_index].as_py()
        grid_height_value: object = grid_heights[source_index].as_py()
        grid_width_value: object = grid_widths[source_index].as_py()
        spatial_view_value: object = labels.rows.spatial_views[source_index]
        if (
            not isinstance(clock_json_value, str)
            or not isinstance(provenance_json_value, str)
            or not isinstance(cube_count, int)
            or isinstance(cube_count, bool)
            or cube_count <= 0
            or not isinstance(grid_height_value, int)
            or isinstance(grid_height_value, bool)
            or grid_height_value <= 0
            or not isinstance(grid_width_value, int)
            or isinstance(grid_width_value, bool)
            or grid_width_value <= 0
            or spatial_view_value not in SPATIAL_VIEWS
        ):
            raise RuntimeError("label planning geometry is malformed")
        try:
            clock_value: object = json.loads(clock_json_value)
            provenance_value: object = json.loads(provenance_json_value)
        except json.JSONDecodeError as error:
            raise RuntimeError("label planning provenance JSON is malformed") from error
        if not isinstance(clock_value, dict) or not isinstance(provenance_value, dict):
            raise RuntimeError("label planning provenance is malformed")
        clock: dict[str, object] = cast(dict[str, object], clock_value)
        provenance: dict[str, object] = cast(dict[str, object], provenance_value)
        indices: object = clock.get("sampled_source_frame_indices")
        timestamps: object = clock.get("timestamps_seconds")
        source_frame_count: object = clock.get("source_frame_count")
        source_fps: object = clock.get("source_fps")
        fitted_size: object = clock.get("fitted_frame_size")
        geometry_json: object = provenance.get("geometry_json")
        geometry_sha256: object = provenance.get("geometry_sha256")
        if (
            not isinstance(indices, list)
            or not isinstance(timestamps, list)
            or not isinstance(source_frame_count, int)
            or not isinstance(source_fps, (int, float))
            or not isinstance(fitted_size, list)
            or len(fitted_size) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in fitted_size
            )
            or not isinstance(geometry_json, str)
            or not isinstance(geometry_sha256, str)
            or provenance.get("spatial_view") != spatial_view_value
        ):
            raise RuntimeError("label geometry/clock is malformed")
        try:
            geometry_value: object = json.loads(geometry_json)
        except json.JSONDecodeError as error:
            raise RuntimeError("label geometry JSON is malformed") from error
        if (
            canonical_json(geometry_value) != geometry_json
            or hashlib.sha256(geometry_json.encode("utf-8")).hexdigest()
            != geometry_sha256
        ):
            raise RuntimeError("label geometry identity differs")
        media_sha256: object = roster_row.get("media_sha256")
        media_locator_json: object = roster_row.get("media_locator_json")
        question: object = roster_row.get("question")
        frame_width: object = roster_row.get("frame_width")
        frame_height: object = roster_row.get("frame_height")
        if (
            not isinstance(media_sha256, str)
            or not isinstance(media_locator_json, str)
            or not isinstance(question, str)
            or not isinstance(frame_width, int)
            or not isinstance(frame_height, int)
        ):
            raise RuntimeError("roster question/media identity is malformed")
        locator_value: object = json.loads(media_locator_json)
        if not isinstance(locator_value, dict):
            raise RuntimeError("roster media locator is malformed")
        locator: MediaLocator = MediaLocator(**locator_value)
        locator_sha256: str | None = (
            locator.file_sha256 if locator.kind == "file" else locator.member_sha256
        )
        if locator_sha256 != media_sha256:
            raise RuntimeError("roster media locator digest differs")
        spatial_view: SpatialView = cast(SpatialView, spatial_view_value)
        grid_height: int = grid_height_value
        grid_width: int = grid_width_value
        fitted_frame_size: tuple[int, int] = (
            cast(int, fitted_size[0]),
            cast(int, fitted_size[1]),
        )
        model_input_frame_size: tuple[int, int] = _model_input_size(
            geometry_value,
            spatial_view=spatial_view,
            source_size=(frame_height, frame_width),
            fitted_size=fitted_frame_size,
            grid_size=(grid_height, grid_width),
        )
        result.append(
            _Context(
                example_id=example_id,
                context_id=context_id,
                question=question,
                media=locator,
                media_sha256=media_sha256,
                frame_indices=tuple(int(value) for value in indices),
                timestamps=tuple(float(value) for value in timestamps),
                grid_height=grid_height,
                grid_width=grid_width,
                frame_width=frame_width,
                frame_height=frame_height,
                source_frame_count=source_frame_count,
                source_fps=float(source_fps),
                spatial_view=spatial_view,
                fitted_frame_size=fitted_frame_size,
                model_input_frame_size=model_input_frame_size,
                geometry_json=geometry_json,
                geometry_sha256=geometry_sha256,
                decoder_identity=str(
                    clock.get("decoder_identity", "pyav-sequential-frame-index-v1")
                ),
            )
        )
    return tuple(result)


def _decode_frames_from_path(
    context: _Context, media_path: Path
) -> tuple[Image.Image, ...]:
    """Decode exact source-frame indices from one authenticated media path.

    Args:
        context (_Context): Media identity and sampled indices.
        media_path (Path): Authenticated loose or staged media file.

    Returns:
        tuple[Image.Image, ...]: Same-size RGB frames.

    Raises:
        RuntimeError: Decoder metadata, dimensions, or indices differ.
    """
    try:
        frames: torch.Tensor  # (F,3,H_src,W_src), CPU uint8
        probe: DecodedFrameIndexVideo
        decoder: Callable[..., tuple[torch.Tensor, DecodedFrameIndexVideo]] = (
            decode_decord.decode_frame_indices
            if context.decoder_identity in _INDEXED_DECODER_IDENTITIES
            else decode_frame_indices
        )
        frames, probe = decoder(
            media_path,
            context.frame_indices,
            expected_source_frame_count=context.source_frame_count,
        )
    except ValueError as error:
        raise RuntimeError("cache frame indices violate the source video") from error
    _validate_decoded_clock(context, probe)
    decoded: tuple[Image.Image, ...] = tuple(
        Image.fromarray(frame.permute(1, 2, 0).contiguous().numpy()).convert("RGB")
        for frame in frames
    )
    if len(decoded) != len(context.frame_indices):
        raise RuntimeError("cache producer could not decode every sampled frame")
    return decoded


def _validate_decoded_clock(context: _Context, probe: DecodedFrameIndexVideo) -> None:
    """Authenticate one sampled clock before cached tower inference.

    Args:
        context (_Context): Stored source geometry and sampled timestamps.
        probe (DecodedFrameIndexVideo): Decoder metadata for these exact indices.

    Returns:
        None.

    Raises:
        RuntimeError: Clock, dimensions or sampled timestamps differ.
    """
    if (
        context.decoder_identity in _INDEXED_DECODER_IDENTITIES
        and probe.decoder_identity != context.decoder_identity
    ):
        raise RuntimeError("cache decoder identity differs from label provenance")
    if probe.source_frame_count != context.source_frame_count or not math.isclose(
        probe.source_fps, context.source_fps
    ):
        raise RuntimeError("cache decoder clock differs from label provenance")
    timestamps: tuple[float, ...] = probe.timestamps_seconds or tuple(
        index / probe.source_fps for index in context.frame_indices
    )
    if timestamps != context.timestamps:
        raise RuntimeError("cache sampled timestamps differ from label provenance")
    if (probe.frame_height, probe.frame_width) != (
        context.frame_height,
        context.frame_width,
    ):
        raise RuntimeError("cache decoded native dimensions differ from roster")


def _media_group_key(context: _Context) -> str:
    """Return the physical source group streamed together by ``stage_media``.

    Args:
        context (_Context): One cache context.

    Returns:
        str: Variant-qualified absolute file or archive path.

    Raises:
        RuntimeError: The authenticated locator lacks its active path.
    """
    path: str | None = (
        context.media.file_path
        if context.media.kind == "file"
        else context.media.archive_path
    )
    if path is None:
        raise RuntimeError("cache media locator lacks its active path")
    return f"{context.media.kind}:{path}"


def _media_staging_name(
    producer_id: str,
    restart_count: int,
    process_id: int,
    group_sha256: str,
) -> str:
    """Return the canonical owned media-staging directory name.

    Args:
        producer_id (str): Stable producer identity across requeues.
        restart_count (int): Nonnegative SLURM restart count.
        process_id (int): Positive producer process ID.
        group_sha256 (str): Full physical-source-group digest.

    Returns:
        str: Canonical path-safe staging basename.

    Raises:
        ValueError: An owner component is malformed.
    """
    require_cache_producer_id(producer_id)
    if restart_count < 0 or process_id <= 0:
        raise ValueError("media staging restart count or process ID is invalid")
    if len(group_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in group_sha256
    ):
        raise ValueError("media staging group digest must be lowercase SHA-256")
    return (
        f"{_MEDIA_STAGING_PREFIX}{producer_id}-r{restart_count}-p{process_id}-"
        f"{group_sha256[:24]}"
    )


def _load_media_staging_owner(path: Path) -> tuple[str, int, int, str]:
    """Authenticate one candidate media-staging directory and owner marker.

    Args:
        path (Path): Candidate staging directory beneath the dedicated root.

    Returns:
        tuple[str, int, int, str]: Producer, restart, process, and group digest.

    Raises:
        RuntimeError: The directory, marker, schema, or canonical name is unsafe.
    """
    _parse_media_staging_name(path)
    marker: Path = path / _MEDIA_STAGING_OWNER_FILENAME
    if marker.is_symlink() or not marker.is_file():
        raise RuntimeError("media staging ownership marker is missing or unsafe")
    try:
        raw: str = marker.read_text(encoding="utf-8")
        value: object = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("media staging ownership marker is unreadable") from error
    if not isinstance(value, dict) or raw != canonical_json(value) + "\n":
        raise RuntimeError("media staging ownership marker is not canonical")
    owner: dict[str, object] = cast(dict[str, object], value)
    if (
        set(owner)
        != {
            "schema_version",
            "producer_id",
            "restart_count",
            "process_id",
            "group_sha256",
        }
        or owner.get("schema_version") != _MEDIA_STAGING_SCHEMA_VERSION
    ):
        raise RuntimeError("media staging ownership marker is malformed")
    producer_value: object = owner.get("producer_id")
    restart_value: object = owner.get("restart_count")
    process_value: object = owner.get("process_id")
    group_value: object = owner.get("group_sha256")
    if (
        not isinstance(producer_value, str)
        or not isinstance(restart_value, int)
        or isinstance(restart_value, bool)
        or not isinstance(process_value, int)
        or isinstance(process_value, bool)
        or not isinstance(group_value, str)
    ):
        raise RuntimeError("media staging ownership marker is malformed")
    try:
        expected_name: str = _media_staging_name(
            producer_value,
            restart_value,
            process_value,
            group_value,
        )
    except ValueError as error:
        raise RuntimeError("media staging ownership marker is malformed") from error
    if path.name != expected_name:
        raise RuntimeError("media staging directory name differs from its owner")
    return producer_value, restart_value, process_value, group_value


def _parse_media_staging_name(path: Path) -> tuple[str, int, int, str]:
    """Authenticate the recovery identity encoded in one staging basename.

    The name is written before the in-directory marker. It is therefore the
    recovery contract for the tiny hard-preemption window between ``mkdir``
    and marker publication. Only an exact same-producer older restart may use
    this fallback; a present marker is always validated separately.

    Args:
        path (Path): Candidate staging directory beneath the dedicated root.

    Returns:
        tuple[str, int, int, str]: Producer, restart, process, and group prefix.

    Raises:
        RuntimeError: The path type or canonical basename is malformed.
    """
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError("media staging candidate is not a safe directory")
    match: re.Match[str] | None = _MEDIA_STAGING_NAME_PATTERN.fullmatch(path.name)
    if match is None:
        raise RuntimeError("media staging directory name is malformed")
    producer_id: str = match.group("producer")
    restart_text: str = match.group("restart")
    process_text: str = match.group("process")
    group_prefix: str = match.group("group")
    try:
        require_cache_producer_id(producer_id)
    except ValueError as error:
        raise RuntimeError("media staging directory name is malformed") from error
    restart_count: int = int(restart_text)
    process_id: int = int(process_text)
    if (
        process_id <= 0
        or restart_text != str(restart_count)
        or process_text != str(process_id)
    ):
        raise RuntimeError("media staging directory name is noncanonical")
    return producer_id, restart_count, process_id, group_prefix


def _cleanup_owned_media_staging(
    staging_root: Path,
    *,
    producer_id: str,
    restart_count: int,
) -> None:
    """Remove only this array task's media stages from older requeues.

    The complete candidate inventory is authenticated before any removal. A
    markerless directory is accepted only through its canonical recovery name,
    covering a kill between directory creation and marker publication. This
    prevents a stale owned directory from being deleted when another owned
    candidate is malformed or belongs to a current/future incarnation. Foreign
    array tasks are identified from their canonical basenames and left
    untouched without opening their live directories.

    Args:
        staging_root (Path): Existing dedicated media-staging root.
        producer_id (str): Stable producer identity across requeues.
        restart_count (int): Current nonnegative SLURM restart count.

    Returns:
        None.

    Raises:
        ValueError: The caller identity or restart count is malformed.
        RuntimeError: A candidate is malformed or belongs to this task's live
            incarnation.
    """
    require_cache_producer_id(producer_id)
    if restart_count < 0:
        raise ValueError("media staging restart count must be non-negative")
    removable: list[Path] = []
    for child in staging_root.iterdir():
        if not child.name.startswith(_MEDIA_STAGING_PREFIX):
            continue
        match: re.Match[str] | None = _MEDIA_STAGING_NAME_PATTERN.fullmatch(child.name)
        if match is None:
            raise RuntimeError("media staging directory name is malformed")
        # A foreign worker may close/remove its active archive stage at any
        # point. This task never mutates that stage, so filter by the canonical
        # basename before any filesystem access and authenticate only our own.
        if match.group("producer") != producer_id:
            continue
        parsed_owner: tuple[str, int, int, str] = _parse_media_staging_name(child)
        marker: Path = child / _MEDIA_STAGING_OWNER_FILENAME
        owner: tuple[str, int, int, str] = (
            _load_media_staging_owner(child)
            if marker.exists() or marker.is_symlink()
            else parsed_owner
        )
        owner_producer: str = owner[0]
        owner_restart: int = owner[1]
        if owner_producer != producer_id:
            continue
        if owner_restart >= restart_count:
            raise RuntimeError("media staging belongs to a live producer incarnation")
        removable.append(child)
    for child in removable:
        shutil.rmtree(child)


def _prepare_media_staging(
    staging_root: Path,
    *,
    producer_id: str,
    restart_count: int,
    group_key: str,
) -> Path:
    """Create one owned directory before archive extraction starts.

    Args:
        staging_root (Path): Existing dedicated media-staging root.
        producer_id (str): Stable producer identity across requeues.
        restart_count (int): Current nonnegative SLURM restart count.
        group_key (str): Exact physical source-group identity.

    Returns:
        Path: New staging directory containing a durable owner marker.

    Raises:
        ValueError: An owner component is malformed.
        RuntimeError: The deterministic staging path is already occupied.
        OSError: Directory or marker publication fails.
    """
    process_id: int = os.getpid()
    group_sha256: str = hashlib.sha256(group_key.encode("utf-8")).hexdigest()
    name: str = _media_staging_name(
        producer_id,
        restart_count,
        process_id,
        group_sha256,
    )
    staging: Path = staging_root / name
    if staging.exists() or staging.is_symlink():
        raise RuntimeError("vision media staging path already exists")
    owner: dict[str, object] = {
        "schema_version": _MEDIA_STAGING_SCHEMA_VERSION,
        "producer_id": producer_id,
        "restart_count": restart_count,
        "process_id": process_id,
        "group_sha256": group_sha256,
    }
    staging.mkdir()
    marker: Path = staging / _MEDIA_STAGING_OWNER_FILENAME
    try:
        # The final marker is either absent or complete. A kill while the
        # helper writes its same-directory temporary leaves the canonical
        # basename recovery claim intact for the next restart.
        atomic_write_text(marker, canonical_json(owner) + "\n")
    except BaseException:
        shutil.rmtree(staging)
        raise
    return staging


def _remove_owned_media_staging(
    path: Path,
    *,
    producer_id: str,
    restart_count: int,
) -> None:
    """Authenticate and remove the current producer's active media stage.

    Args:
        path (Path): Active staging directory.
        producer_id (str): Expected stable producer identity.
        restart_count (int): Expected current restart count.

    Returns:
        None.

    Raises:
        RuntimeError: Ownership changed or the directory is malformed.
    """
    owner_producer: str
    owner_restart: int
    owner_process: int
    owner_group: str
    owner_producer, owner_restart, owner_process, owner_group = (
        _load_media_staging_owner(path)
    )
    del owner_process, owner_group
    if owner_producer != producer_id or owner_restart != restart_count:
        raise RuntimeError("active media staging ownership differs")
    shutil.rmtree(path)


def _vision_work(
    contexts: tuple[_Context, ...],
    model: LoadedCacheSource | _PlanningIdentity,
    *,
    dataset_snapshot_sha256: str,
    roster_manifest_sha256: str,
    labels_manifest_sha256: str,
    vision_prefix_depth: int = 8,
    vision_half_res_only: bool = False,
) -> tuple[tuple[_Work, ...], dict[str, str]]:
    """Plan exact deduplicated vision work without decoding or encoding.

    Args:
        contexts (tuple[_Context, ...]): Ordered selected contexts.
        model (LoadedPrunerExport | _PlanningIdentity): Authenticated M4.1
            planning identity, optionally with the loaded model.
        dataset_snapshot_sha256 (str): Exact selected example sequence.
        roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        labels_manifest_sha256 (str): Exact M6.3.3 label manifest.
        vision_prefix_depth (int): Frozen boundary; defaults to all eight blocks.
        vision_half_res_only (bool): Keep only Qwen-half records and index entries;
            the dataset snapshot still identifies all selected mixed-view examples.

    Returns:
        tuple[tuple[_Work, ...], dict[str, str]]: Unique work and example map.

    Raises:
        ValueError: Half-only caching requests a cut other than six frozen blocks.
    """
    work: dict[str, _Work] = {}
    example_map: dict[str, str] = {}
    representation: str = vision_cache_representation(vision_prefix_depth)
    element_bytes: int = 4 if vision_prefix_depth == 6 else 2
    if vision_half_res_only and vision_prefix_depth != 6:
        raise ValueError("half-only vision caching requires a six-block prefix")
    for context in contexts:
        if vision_half_res_only and context.spatial_view != "qwen_nearest32_half":
            continue
        sampled_frames: dict[str, object] = {
            "indices": context.frame_indices,
            "timestamps": context.timestamps,
        }
        if context.decoder_identity in _INDEXED_DECODER_IDENTITIES:
            # New pixels must not alias legacy caches merely because PTS match.
            sampled_frames["decoder_identity"] = context.decoder_identity
        frames_digest: str = _sha256_json(sampled_frames)
        geometry_digest: str = _sha256_json(
            {
                "recipe_version": _VISION_RECIPE_VERSION,
                "spatial_view": context.spatial_view,
                "frames": len(context.frame_indices),
                "grid_height": context.grid_height,
                "grid_width": context.grid_width,
                "fitted_frame_size": context.fitted_frame_size,
                "model_input_frame_size": context.model_input_frame_size,
                "source_to_fit_interpolation": (
                    "pil_bicubic"
                    if context.spatial_view == "qwen_nearest32_half"
                    else "pil_bilinear"
                ),
                "fit_to_model_interpolation": (
                    "gpu_bilinear_fp32_uint8"
                    if context.spatial_view == "qwen_nearest32_half"
                    else None
                ),
                "patch_size": _VISION_PATCH_SIZE,
                "patch_cap": NAFLEX_NATIVE_PATCH_CAP,
                "geometry_json": context.geometry_json,
                "geometry_sha256": context.geometry_sha256,
            }
        )
        key: VisionCacheKey = VisionCacheKey(
            dataset_snapshot_sha256=dataset_snapshot_sha256,
            roster_manifest_sha256=roster_manifest_sha256,
            labels_manifest_sha256=labels_manifest_sha256,
            media_sha256=context.media_sha256,
            sampled_frames_sha256=frames_digest,
            sampled_geometry_sha256=geometry_digest,
            processor_sha256=model.contract_sha256,
            model_sha256=model.contract_sha256,
            representation=representation,
        )
        example_map[context.example_id] = key.sha256
        patches: int = context.grid_height * context.grid_width
        estimated: int = (
            len(context.frame_indices) * patches * (768 * element_bytes + 1)
        )
        work.setdefault(key.sha256, _Work(key.sha256, context, estimated))
    ordered: tuple[_Work, ...] = tuple(
        sorted(
            work.values(),
            key=lambda item: (
                _media_group_key(item.context),
                (
                    item.context.media_sha256
                    if item.context.decoder_identity in _INDEXED_DECODER_IDENTITIES
                    else ""
                ),
            ),
        )
    )
    return ordered, example_map


def _text_work(
    contexts: tuple[_Context, ...],
    model: LoadedCacheSource | _PlanningIdentity,
    tokenizer: object,
    *,
    dataset_snapshot_sha256: str,
    roster_manifest_sha256: str,
    labels_manifest_sha256: str,
    representation: str = TEXT_CACHE_REPRESENTATION,
) -> tuple[tuple[_Work, ...], dict[str, str]]:
    """Plan text work and cheap token lengths without tower encoding.

    Args:
        contexts (tuple[_Context, ...]): Ordered selected contexts.
        model (LoadedPrunerExport | _PlanningIdentity): Authenticated M4.1
            planning identity, optionally with the loaded model.
        tokenizer (object): Authenticated local tokenizer.
        dataset_snapshot_sha256 (str): Exact selected example sequence.
        roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        labels_manifest_sha256 (str): Exact M6.3.3 label manifest.
        representation (str): Frozen text cut; defaults to the v1 cut.

    Returns:
        tuple[tuple[_Work, ...], dict[str, str]]: Unique work and example map.
    """
    tokenizer_digest: str = _directory_sha256(model.tokenizer_dir)
    work: dict[str, _Work] = {}
    example_map: dict[str, str] = {}
    for context in contexts:
        key: TextCacheKey = TextCacheKey(
            dataset_snapshot_sha256=dataset_snapshot_sha256,
            roster_manifest_sha256=roster_manifest_sha256,
            labels_manifest_sha256=labels_manifest_sha256,
            prompt_sha256=hashlib.sha256(context.question.encode("utf-8")).hexdigest(),
            tokenizer_sha256=tokenizer_digest,
            model_sha256=model.contract_sha256,
            representation=representation,
        )
        example_map[context.example_id] = key.sha256
        if key.sha256 not in work:
            ids, _mask = tokenize_prompt(tokenizer, context.question)
            estimated: int = ids.numel() * (TEXT_CACHE_WIDTHS[representation] * 4 + 1)
            work[key.sha256] = _Work(key.sha256, context, estimated)
    return tuple(work.values()), example_map


def _work_batches(work: tuple[_Work, ...]) -> Iterator[tuple[_Work, ...]]:
    """Yield metadata-only deterministic size-targeted shard plans.

    Args:
        work (tuple[_Work, ...]): Stable metadata-only unique sequence.

    Yields:
        tuple[_Work, ...]: Work estimated at approximately 512 MiB.
    """
    pending: list[_Work] = []
    size: int = 0
    for item in work:
        pending.append(item)
        size += item.estimated_bytes
        if size >= CACHE_SHARD_TARGET_BYTES:
            yield tuple(pending)
            pending = []
            size = 0
    if pending:
        yield tuple(pending)


def _shard_record_inventory(batch: tuple[_Work, ...]) -> dict[str, object]:
    """Return the exact tensor-key inventory for one planned shard.

    Args:
        batch (tuple[_Work, ...]): Deterministic records in one shard.

    Returns:
        dict[str, object]: Manifest-compatible record inventory.
    """
    return {
        item.key: {
            "hidden": f"{item.key}.hidden",
            "mask": f"{item.key}.mask",
        }
        for item in batch
    }


def _half_vision_cache_metadata(
    *,
    vision_half_res_only: bool,
    vision_prefix_depth: int,
    online_vision_roster_dir: Path | None,
) -> dict[str, object]:
    """Bind the opt-in native-online policy without changing legacy identities.

    Args:
        vision_half_res_only (bool): Whether native vision features are not cached.
        vision_prefix_depth (int): Required frozen vision boundary.
        online_vision_roster_dir (Path | None): Authenticated roster supplying native
            media, frame indices, and geometry for the training loader.

    Returns:
        dict[str, object]: Empty for legacy caches, otherwise the two policy fields.

    Raises:
        ValueError: Half-only caching lacks its six-block cut or absolute roster path.
    """
    if not vision_half_res_only:
        return {}
    if (
        vision_prefix_depth != 6
        or online_vision_roster_dir is None
        or not online_vision_roster_dir.is_absolute()
    ):
        raise ValueError(
            "half-only vision caching requires prefix 6 and an absolute roster"
        )
    return {
        "vision_half_res_only": True,
        "online_vision_roster_dir": str(online_vision_roster_dir),
    }


def _cache_build_sha256(
    *,
    kind: CacheKind,
    dataset_snapshot_sha256: str,
    roster_manifest_sha256: str,
    labels_manifest_sha256: str,
    m41_contract_sha256: str,
    source_snapshot_manifest_sha256: str,
    data_environment_sha256: str,
    work: tuple[_Work, ...],
    example_map: dict[str, str],
    text_representation: str = TEXT_CACHE_REPRESENTATION,
    vision_prefix_depth: int = 8,
    vision_half_res_only: bool = False,
    online_vision_roster_dir: Path | None = None,
) -> str:
    """Return the topology-independent identity of one planned cache.

    Args:
        kind (CacheKind): Vision or text cache role.
        dataset_snapshot_sha256 (str): Exact selected-row digest.
        roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        labels_manifest_sha256 (str): Exact M6.3.3 labels manifest.
        m41_contract_sha256 (str): Exact frozen M4.1 export contract.
        source_snapshot_manifest_sha256 (str): Executed source snapshot.
        data_environment_sha256 (str): Validated decoder environment contract.
        work (tuple[_Work, ...]): Complete deterministic worklist.
        example_map (dict[str, str]): Example-to-record map.
        text_representation (str): Frozen text cut; defaults to the v1 cut.
        vision_prefix_depth (int): Frozen vision boundary; defaults to eight.
        vision_half_res_only (bool): Bind the opt-in native-online policy for vision.
        online_vision_roster_dir (Path | None): Absolute authenticated native roster.

    Returns:
        str: Canonical cache-build SHA-256.

    Raises:
        ValueError: The half-only vision boundary or roster path is invalid.
    """
    identity: dict[str, object] = {
        "kind": kind,
        "dataset_snapshot_sha256": dataset_snapshot_sha256,
        "roster_manifest_sha256": roster_manifest_sha256,
        "labels_manifest_sha256": labels_manifest_sha256,
        "m41_contract_sha256": m41_contract_sha256,
        "source_snapshot_manifest_sha256": source_snapshot_manifest_sha256,
        "data_environment_sha256": data_environment_sha256,
        "record_keys": [item.key for item in work],
        "example_map": example_map,
    }
    if kind == "text":
        identity["representation"] = text_representation
    else:
        representation: str = vision_cache_representation(vision_prefix_depth)
        if vision_prefix_depth != 8:
            identity["representation"] = representation
        identity.update(
            _half_vision_cache_metadata(
                vision_half_res_only=vision_half_res_only,
                vision_prefix_depth=vision_prefix_depth,
                online_vision_roster_dir=online_vision_roster_dir,
            )
        )
    return _sha256_json(identity)


def _shard_progress_callback(
    batches: tuple[tuple[_Work, ...], ...],
    indices: frozenset[int],
    *,
    completed_before: int,
    assigned_total: int,
) -> Callable[[int], None]:
    """Translate record-count callbacks into per-array-task shard progress.

    Args:
        batches (tuple[tuple[_Work, ...], ...]): Complete kind shard plan.
        indices (frozenset[int]): Shards assigned to this worker.
        completed_before (int): Assigned shards completed in earlier kinds.
        assigned_total (int): Total shards assigned to this worker.

    Returns:
        Callable[[int], None]: Callback accepted by ``_publish_cache``.
    """
    thresholds: tuple[int, ...] = tuple(
        sum(len(batches[index]) for index in sorted(indices)[:position])
        for position in range(1, len(indices) + 1)
    )

    def update(completed_records: int) -> None:
        """Report every newly completed shard boundary.

        Args:
            completed_records (int): Current-kind completed record count.

        Returns:
            None.
        """
        completed_here: int = sum(
            completed_records >= threshold for threshold in thresholds
        )
        completed: int = completed_before + completed_here
        report(
            100.0 * completed / assigned_total,
            progress_total=(completed, assigned_total),
        )

    return update


def _encode_vision(
    work: _Work,
    model: LoadedCacheSource,
    device: torch.device,
    media_path: Path,
    vision_prefix_depth: int = 8,
    *,
    decoded_frames: tuple[Image.Image, ...] | None = None,
) -> _Record:
    """Encode one planned vision record.

    Args:
        work (_Work): Exact context/key metadata.
        model (LoadedPrunerExport): Frozen M4.1 model.
        device (torch.device): CUDA device.
        media_path (Path): Authenticated loose or staged media file.
        vision_prefix_depth (int): Already-initialized frozen boundary.
        decoded_frames (tuple[Image.Image, ...] | None): Keyword-only, already
            authenticated native frames shared by a video's cache geometries.

    Returns:
        _Record: CPU BF16 full output or FP32 six-block residual.
    """
    dtype: torch.dtype = (
        torch.float32
        if cache_dtype("vision", vision_cache_representation(vision_prefix_depth))
        == "float32"
        else torch.bfloat16
    )
    if vision_prefix_depth == 6:
        tower: torch.nn.Module = model.model.vision_encoder
        if (
            not isinstance(tower, NaFlexVisionEncoder)
            or tower.depth != 6
            or len(tower.layers) != 6
            or tower.post_layernorm is not None
        ):
            raise RuntimeError(
                "vision prefix producer must be truncated before encoding"
            )
    context: _Context = work.context
    frames: tuple[Image.Image, ...] = (
        _decode_frames_from_path(context, media_path)
        if decoded_frames is None
        else decoded_frames
    )
    resampling: Image.Resampling = (
        Image.Resampling.BICUBIC
        if context.spatial_view == "qwen_nearest32_half"
        else Image.Resampling.BILINEAR
    )
    fitted_frames: list[Image.Image] = [
        frame.resize(
            (context.fitted_frame_size[1], context.fitted_frame_size[0]),
            resample=resampling,
        )
        for frame in frames
    ]
    hidden_chunks: list[torch.Tensor] = []
    mask_chunks: list[torch.Tensor] = []
    frame_count: int = len(fitted_frames)
    start: int
    for start in range(0, frame_count, _M41_FRAME_BATCH_SIZE):
        stop: int = min(start + _M41_FRAME_BATCH_SIZE, frame_count)
        frame_chunk: list[Image.Image] = fitted_frames[start:stop]
        uint8_hwc: torch.Tensor = _pruner_frames_uint8(frame_chunk, None)  # (Fc,H,W,3)
        uint8_nchw: torch.Tensor = (  # (Fc,3,H,W)
            uint8_hwc.permute(0, 3, 1, 2).contiguous().to(device)
        )
        model_uint8: torch.Tensor = (  # (Fc,3,H_model,W_model)
            resize_uint8_bilinear(uint8_nchw, context.model_input_frame_size)
            if context.spatial_view == "qwen_nearest32_half"
            else uint8_nchw
        )
        inputs: NaFlexVisionInputs = cast(
            NaFlexVisionInputs, vision_inputs_from_uint8(model_uint8, "naflex")
        )
        mask_chunks.append(inputs.pixel_attention_mask.detach().cpu().bool())
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            encoded: VisionFeatures = model.model.encode_vision(inputs)
        if not isinstance(encoded, VisionFeatures):
            raise RuntimeError("M4.1 vision tower returned an unexpected type")
        hidden_chunks.append(encoded.hidden.detach().cpu().to(dtype))
    if not hidden_chunks:
        raise RuntimeError("vision cache record has no sampled frames")
    hidden: torch.Tensor = torch.cat(hidden_chunks, dim=0)  # (F,P,H)
    mask: torch.Tensor = torch.cat(mask_chunks, dim=0)  # (F,P)
    return _Record(work.key, hidden, mask)


def _prepare_vision_prefix(model: LoadedCacheSource, vision_prefix_depth: int) -> None:
    """Truncate the loaded producer before any vision block executes.

    Args:
        model (LoadedCacheSource): Authenticated source with its eight-block tower.
        vision_prefix_depth (int): Legacy eight or the opt-in six-block boundary.

    Returns:
        None.

    Raises:
        ValueError: The requested boundary is unsupported.
        RuntimeError: A six-block producer does not start from the expected tower.
    """
    vision_cache_representation(vision_prefix_depth)
    if vision_prefix_depth == 8:
        return
    tower: torch.nn.Module = model.model.vision_encoder
    if (
        not isinstance(tower, NaFlexVisionEncoder)
        or tower.depth != 8
        or len(tower.layers) != 8
        or tower.post_layernorm is not None
    ):
        raise RuntimeError(
            "six-block cache requires the original eight-block NaFlex tower"
        )
    tower.layers = tower.layers[:vision_prefix_depth]
    tower.depth = vision_prefix_depth
    tower.requires_grad_(False)
    tower.eval()


class _VisionMediaEncoder:
    """Stage one physical archive at a time and encode its contiguous work.

    Attributes:
        model (LoadedPrunerExport): Frozen M4.1 export.
        device (torch.device): CUDA device for tower inference.
        staging_root (Path): Caller-owned node-local root.
        producer_id (str): Stable SLURM producer identity.
        restart_count (int): Fixed SLURM incarnation for this encoder.
        vision_prefix_depth (int): Already-initialized frozen vision boundary.
        persistent_media_root (Path | None): Hybrid-only shared raw videos for
            native online encoding without repeated archive scans.
    """

    def __init__(
        self,
        work: tuple[_Work, ...],
        model: LoadedCacheSource,
        device: torch.device,
        staging_root: Path,
        producer_id: str,
        vision_prefix_depth: int = 8,
        persistent_media_root: Path | None = None,
    ) -> None:
        """Index contiguous physical groups without staging media yet.

        Args:
            work (tuple[_Work, ...]): Physical-source-grouped vision work.
            model (LoadedPrunerExport): Frozen M4.1 export.
            device (torch.device): CUDA device.
            staging_root (Path): Absolute non-symlink staging parent.
            producer_id (str): Stable SLURM producer identity.
            vision_prefix_depth (int): Frozen boundary; defaults to all eight blocks.
            persistent_media_root (Path | None): Hybrid-only raw video destination;
                defaults to no persistent copy.

        Raises:
            ValueError: Producer identity is malformed.
            RuntimeError: Staging root is unsafe or work groups are noncontiguous.
        """
        if not staging_root.is_absolute() or staging_root.is_symlink():
            raise RuntimeError("cache staging root must be absolute and not a symlink")
        require_cache_producer_id(producer_id)
        staging_root.mkdir(parents=True, exist_ok=True)
        if staging_root.is_symlink() or not staging_root.is_dir():
            raise RuntimeError("cache staging root must be a safe directory")
        groups: dict[str, list[_Work]] = {}
        observed_order: list[str] = []
        for item in work:
            key: str = _media_group_key(item.context)
            if key not in groups:
                groups[key] = []
                observed_order.append(key)
            elif observed_order[-1] != key:
                raise RuntimeError("vision work is not contiguous by physical source")
            groups[key].append(item)
        restart_count: int = _slurm_restart_count()
        _cleanup_owned_media_staging(
            staging_root,
            producer_id=producer_id,
            restart_count=restart_count,
        )
        self.model: LoadedCacheSource = model
        self.device: torch.device = device
        self.staging_root: Path = staging_root
        self.producer_id: str = producer_id
        self.restart_count: int = restart_count
        self.vision_prefix_depth: int = vision_prefix_depth
        self.persistent_media_root: Path | None = persistent_media_root
        self._groups: dict[str, tuple[_Work, ...]] = {
            key: tuple(items) for key, items in groups.items()
        }
        self._active_key: str | None = None
        self._active_paths: dict[str, Path] = {}
        self._active_staging: Path | None = None
        self._closed_keys: set[str] = set()
        self._decoded_media_sha: str | None = None
        self._decoded_frames: dict[int, Image.Image] = {}
        self._decoded_times: dict[int, float] = {}
        self._decoded_clock: DecodedFrameIndexVideo | None = None

    def _activate(self, key: str) -> None:
        """Stage every requested member from one archive in a single stream.

        Args:
            key (str): Physical source group.

        Returns:
            None.

        Raises:
            RuntimeError: A closed group would need to be streamed twice.
        """
        self.close()
        if key in self._closed_keys:
            raise RuntimeError("vision media group would be staged more than once")
        group: tuple[_Work, ...] = self._groups[key]
        # ``stage_media`` requires one ID per physical archive member.  A video
        # can legitimately produce several cache records (for example, two
        # sampled geometries), so context IDs are not valid staging IDs: they
        # would request the same tar member more than once.  Deduplicate only
        # exact locators here.  Content-level sharing across different valid
        # locators remains the responsibility of ``_vision_work`` and its
        # media-SHA cache key.
        locators: dict[str, MediaLocator] = {}
        locator_keys: dict[str, str] = {}
        for item in group:
            locator_key: str = _sha256_json(asdict(item.context.media))
            existing: MediaLocator | None = locators.setdefault(
                locator_key, item.context.media
            )
            if existing != item.context.media:
                raise RuntimeError("media locator digest collision")
            locator_keys[item.key] = locator_key
        staging: Path = _prepare_media_staging(
            self.staging_root,
            producer_id=self.producer_id,
            restart_count=self.restart_count,
            group_key=key,
        )
        self._active_key = key
        self._active_staging = staging
        staged_paths: dict[str, Path] = stage_media(locators, staging)
        self._active_paths = {
            item.key: staged_paths[locator_keys[item.key]] for item in group
        }
        if self.persistent_media_root is not None:
            # stage_media already authenticates the exact uncompressed bytes.
            # Keep those bytes once while the archive is open; shuffled native
            # training then reads loose videos rather than rescanning tar.gz.
            retained: set[str] = set()
            for item in group:
                digest: str = item.context.media_sha256
                if digest not in retained:
                    publish_create_only_bytes(
                        self.persistent_media_root / f"{digest}.video",
                        self._active_paths[item.key].read_bytes(),
                        label="native online training video",
                    )
                    retained.add(digest)

    def __call__(self, work: _Work) -> _Record:
        """Encode one work item, activating its archive group when needed.

        Args:
            work (_Work): Exact planned vision record.

        Returns:
            _Record: CPU BF16 full output or FP32 six-block residual.
        """
        key: str = _media_group_key(work.context)
        if self._active_key != key:
            self._activate(key)
        media_path: Path | None = self._active_paths.get(work.key)
        if media_path is None:
            raise RuntimeError("staged media group lacks a requested context")
        if work.context.decoder_identity in _INDEXED_DECODER_IDENTITIES:
            frames: tuple[Image.Image, ...] = self._frames_for_video(work, media_path)
            return _encode_vision(
                work,
                self.model,
                self.device,
                media_path,
                self.vision_prefix_depth,
                decoded_frames=frames,
            )
        if self.vision_prefix_depth == 8:
            return _encode_vision(work, self.model, self.device, media_path)
        return _encode_vision(
            work, self.model, self.device, media_path, self.vision_prefix_depth
        )

    def _frames_for_video(
        self, work: _Work, media_path: Path
    ) -> tuple[Image.Image, ...]:
        """Decode the union once, retaining only this video's native RGB frames.

        Args:
            work (_Work): One video's source and requested geometry.
            media_path (Path): Authenticated loose or staged video.

        Returns:
            tuple[Image.Image, ...]: Exact source-index frames for this work item.

        Raises:
            RuntimeError: Decoded geometry or physical timestamps differ.
        """
        context: _Context = work.context
        if self._decoded_media_sha != context.media_sha256:
            self._decoded_frames.clear()
            self._decoded_times.clear()
            assert self._active_key is not None
            indices: tuple[int, ...] = tuple(
                sorted(
                    {
                        index
                        for item in self._groups[self._active_key]
                        if item.context.media_sha256 == context.media_sha256
                        and item.context.decoder_identity in _INDEXED_DECODER_IDENTITIES
                        for index in item.context.frame_indices
                    }
                )
            )
            pixels: torch.Tensor  # (F_union,3,H_src,W_src), native CPU uint8.
            clock: DecodedFrameIndexVideo
            pixels, clock = decode_decord.decode_frame_indices(
                media_path,
                indices,
                expected_source_frame_count=context.source_frame_count,
            )
            self._decoded_frames = {
                index: Image.fromarray(
                    frame.permute(1, 2, 0).contiguous().numpy()
                ).convert("RGB")
                for index, frame in zip(indices, pixels, strict=True)
            }
            self._decoded_times = dict(
                zip(indices, clock.timestamps_seconds or (), strict=True)
            )
            self._decoded_clock = clock
            self._decoded_media_sha = context.media_sha256
        assert self._decoded_clock is not None
        _validate_decoded_clock(
            context,
            replace(
                self._decoded_clock,
                timestamps_seconds=tuple(
                    self._decoded_times[index] for index in context.frame_indices
                ),
            ),
        )
        return tuple(self._decoded_frames[index] for index in context.frame_indices)

    def close(self) -> None:
        """Remove the active archive's staged members.

        Returns:
            None.
        """
        if self._active_staging is not None and self._active_staging.exists():
            _remove_owned_media_staging(
                self._active_staging,
                producer_id=self.producer_id,
                restart_count=self.restart_count,
            )
        if self._active_key is not None:
            self._closed_keys.add(self._active_key)
        self._active_key = None
        self._active_paths = {}
        self._active_staging = None
        self._decoded_media_sha = None
        self._decoded_frames = {}
        self._decoded_times = {}
        self._decoded_clock = None


def _encode_text(
    work: _Work,
    model: LoadedCacheSource,
    tokenizer: object,
    device: torch.device,
) -> _Record:
    """Encode one planned text record through frozen SigLIP2 block seven.

    Args:
        work (_Work): Exact context/key metadata.
        model (LoadedPrunerExport): Frozen M4.1 model.
        tokenizer (object): Authenticated tokenizer.
        device (torch.device): CUDA device.

    Returns:
        _Record: CPU FP32 block-seven residual state.
    """
    ids, mask = tokenize_prompt(tokenizer, work.context.question)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        encoded: TextFeatures = encode_chunked_text(
            model.model.text_encoder,
            ids.unsqueeze(0).to(device),
            mask.unsqueeze(0).to(device),
        )
    if not isinstance(encoded, TextFeatures):
        raise RuntimeError("M4.1 text prefix returned an unexpected type")
    return _Record(
        work.key,
        encoded.hidden[0].detach().cpu().to(torch.float32),
        encoded.attention_mask[0].detach().cpu().bool(),
    )


def _completed_shard_metadata(
    destination: Path,
    *,
    index: int,
    cache_build_sha256: str,
    dtype: str,
    expected_records: dict[str, object] | None,
) -> _ShardMetadata:
    """Authenticate one shard's manifest, path, and payload stat identity.

    Args:
        destination (Path): Published shard directory.
        index (int): Deterministic shard index.
        cache_build_sha256 (str): Exact cache-build identity.
        dtype (str): Role-specific hidden-state dtype.
        expected_records (dict[str, object] | None): Exact tensor-key inventory,
            or ``None`` when the final aggregate will validate it.

    Returns:
        _ShardMetadata: Validated small-file and current payload identity.

    Raises:
        RuntimeError: The manifest, path, or stat identity differs.
    """
    if destination.is_symlink() or not destination.is_dir():
        raise RuntimeError("completed cache shard destination is unsafe")
    try:
        destination_resolved: Path = destination.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(
            "completed cache shard destination cannot be resolved"
        ) from error
    manifest_path: Path = destination / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("completed cache shard manifest path is unsafe")
    raw_manifest: str = manifest_path.read_text(encoding="utf-8")
    value: object = json.loads(raw_manifest)
    if not isinstance(value, dict) or raw_manifest != canonical_json(value) + "\n":
        raise RuntimeError("completed cache shard manifest is malformed")
    manifest: dict[str, object] = cast(dict[str, object], value)
    if (
        set(manifest)
        != {
            "schema_version",
            "cache_build_sha256",
            "index",
            "dtype",
            "payload",
            "payload_identity",
            "sha256",
            "records",
        }
        or manifest.get("schema_version") != CACHE_SHARD_SCHEMA_VERSION
        or manifest.get("cache_build_sha256") != cache_build_sha256
        or manifest.get("index") != index
        or manifest.get("dtype") != dtype
        or (
            expected_records is not None and manifest.get("records") != expected_records
        )
        or manifest.get("payload") != "features.safetensors"
    ):
        raise RuntimeError("completed cache shard work identity differs")
    try:
        declared_identity: CachePayloadIdentity = parse_cache_payload_identity(
            manifest.get("payload_identity")
        )
    except ValueError as error:
        raise RuntimeError("completed cache shard payload identity differs") from error
    payload_path: Path = destination / "features.safetensors"
    observed_identity: CachePayloadIdentity = cache_payload_identity(payload_path)
    try:
        if payload_path.resolve(strict=True).parent != destination_resolved:
            raise RuntimeError("completed cache shard payload escapes its shard")
    except OSError as error:
        raise RuntimeError(
            "completed cache shard payload cannot be resolved"
        ) from error
    payload_sha256: object = manifest.get("sha256")
    if (
        observed_identity != declared_identity
        or not isinstance(payload_sha256, str)
        or len(payload_sha256) != 64
        or any(character not in "0123456789abcdef" for character in payload_sha256)
    ):
        raise RuntimeError("completed cache shard payload differs")
    return _ShardMetadata(
        manifest_sha256=hashlib.sha256(raw_manifest.encode("utf-8")).hexdigest(),
        payload_sha256=payload_sha256,
        payload_identity=declared_identity,
        payload_path=payload_path,
    )


def _authenticate_completed_shard(
    destination: Path,
    *,
    index: int,
    cache_build_sha256: str,
    dtype: str,
    expected_records: dict[str, object] | None,
    expected_payload_sha256: str | None = None,
) -> str:
    """Authenticate one published shard and its complete payload bytes.

    Workers use this for restart/concurrent-winner recovery. Verification-array
    tasks use it once before publishing completion markers for the aggregator.

    Args:
        destination (Path): Published shard directory.
        index (int): Deterministic shard index.
        cache_build_sha256 (str): Exact cache-build identity.
        dtype (str): Role-specific hidden-state dtype.
        expected_records (dict[str, object] | None): Exact tensor-key inventory,
            or ``None`` for a self-describing verifier pass.
        expected_payload_sha256 (str | None): Optional concurrent producer's
            expected payload bytes.

    Returns:
        str: SHA-256 of the canonical shard manifest.

    Raises:
        RuntimeError: The manifest, path, stat identity, or payload bytes differ.
    """
    metadata: _ShardMetadata = _completed_shard_metadata(
        destination,
        index=index,
        cache_build_sha256=cache_build_sha256,
        dtype=dtype,
        expected_records=expected_records,
    )
    if (
        expected_payload_sha256 is not None
        and metadata.payload_sha256 != expected_payload_sha256
    ):
        raise RuntimeError("completed cache shard payload differs")
    if (
        file_sha256(metadata.payload_path) != metadata.payload_sha256
        or cache_payload_identity(metadata.payload_path) != metadata.payload_identity
    ):
        raise RuntimeError("completed cache shard payload differs")
    return metadata.manifest_sha256


def _assigned_tasks(
    tasks: tuple[tuple[CacheKind, int], ...], worker_count: int, worker_index: int
) -> tuple[tuple[CacheKind, int], ...]:
    """Return one contiguous partition of archive-ordered cache shards.

    Contiguous slices keep each GPU producer near one archive, rather than
    repeatedly streaming many archives for scattered individual shards. CPU
    verifiers use the same slice, so SLURM ``aftercorr`` is the exact dependency.

    Args:
        tasks (tuple[tuple[CacheKind, int], ...]): Canonical complete shard plan.
        worker_count (int): Array width.
        worker_index (int): Array-task index.

    Returns:
        tuple[tuple[CacheKind, int], ...]: Shards owned by this array task.
    """
    start: int = len(tasks) * worker_index // worker_count
    stop: int = len(tasks) * (worker_index + 1) // worker_count
    return tasks[start:stop]


def _verification_root(
    output_root: Path,
    *,
    worker_count: int,
    cache_builds: Mapping[CacheKind, str],
    task_plan_sha256: str,
) -> Path:
    """Return the build- and topology-qualified marker directory.

    Args:
        output_root (Path): Common cache root.
        worker_count (int): Verification-array width.
        cache_builds (Mapping[CacheKind, str]): Vision/text build identities.
        task_plan_sha256 (str): Digest of the ordered shard plan.

    Returns:
        Path: Immutable marker directory.
    """
    marker_id: str = _sha256_json(
        [
            _VERIFICATION_SCHEMA_VERSION,
            worker_count,
            dict(cache_builds),
            task_plan_sha256,
        ]
    )
    return output_root / "_verification" / marker_id


def _publish_cache_build_plan(
    root: Path,
    *,
    kind: CacheKind,
    build_sha256: str,
    shard_count: int,
    vision_prefix_depth: int = 8,
    vision_half_res_only: bool = False,
    online_vision_roster_dir: Path | None = None,
) -> None:
    """Publish the small verifier inventory before any producer can finish.

    Args:
        root (Path): Selected kind's cache root.
        kind (CacheKind): Vision or text tower.
        build_sha256 (str): Exact production identity.
        shard_count (int): Planned number of shards.
        vision_prefix_depth (int): Frozen vision boundary; defaults to eight.
        vision_half_res_only (bool): Bind the native-online vision policy.
        online_vision_roster_dir (Path | None): Absolute authenticated native roster.

    Returns:
        None.

    Raises:
        ValueError: The half-only vision boundary or roster path is invalid.
        RuntimeError: An existing immutable plan has different bytes.
    """
    representation: str | None = (
        vision_cache_representation(vision_prefix_depth) if kind == "vision" else None
    )
    payload: dict[str, object] = {
        "schema_version": _CACHE_BUILD_PLAN_SCHEMA_VERSION,
        "kind": kind,
        "cache_build_sha256": build_sha256,
        "dtype": cache_dtype(kind, representation),
        "shard_count": shard_count,
    }
    if kind == "vision" and vision_prefix_depth != 8:
        payload["representation"] = representation
    if kind == "vision":
        payload.update(
            _half_vision_cache_metadata(
                vision_half_res_only=vision_half_res_only,
                vision_prefix_depth=vision_prefix_depth,
                online_vision_roster_dir=online_vision_roster_dir,
            )
        )
    publish_create_only_json(
        root / "build_plan.json",
        payload,
        label=f"{kind} cache build plan",
    )


def _load_cache_build_plans(
    output_root: Path,
    *,
    kinds: tuple[CacheKind, ...] = ("vision", "text"),
    vision_prefix_depth: int = 8,
    vision_half_res_only: bool = False,
    online_vision_roster_dir: Path | None = None,
) -> tuple[dict[CacheKind, str], tuple[tuple[CacheKind, int], ...]]:
    """Load the selected producer plans without reopening labels or towers.

    Args:
        output_root (Path): Common cache root.
        kinds (tuple[CacheKind, ...]): Selected tower caches.
        vision_prefix_depth (int): Required frozen vision boundary; defaults to eight.
        vision_half_res_only (bool): Expected opt-in native-online policy.
        online_vision_roster_dir (Path | None): Absolute expected native roster.

    Returns:
        tuple[dict[CacheKind, str], tuple[tuple[CacheKind, int], ...]]:
            Build identities and canonical shard tasks.

    Raises:
        RuntimeError: A producer plan is unsafe, malformed, or noncanonical.
        ValueError: The expected half-only boundary or roster path is invalid.
    """
    builds: dict[CacheKind, str] = {}
    tasks: list[tuple[CacheKind, int]] = []
    for kind in kinds:
        representation: str | None = (
            vision_cache_representation(vision_prefix_depth)
            if kind == "vision"
            else None
        )
        fields: set[str] = {
            "schema_version",
            "kind",
            "cache_build_sha256",
            "dtype",
            "shard_count",
        }
        if kind == "vision" and vision_prefix_depth != 8:
            fields.add("representation")
        policy: dict[str, object] = (
            _half_vision_cache_metadata(
                vision_half_res_only=vision_half_res_only,
                vision_prefix_depth=vision_prefix_depth,
                online_vision_roster_dir=online_vision_roster_dir,
            )
            if kind == "vision"
            else {}
        )
        fields.update(policy)
        path: Path = output_root / kind / "build_plan.json"
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("cache build plan is missing or unsafe")
        raw: str = path.read_text(encoding="utf-8")
        value: object = json.loads(raw)
        if (
            not isinstance(value, dict)
            or raw != canonical_json(value) + "\n"
            or set(value) != fields
            or value.get("schema_version") != _CACHE_BUILD_PLAN_SCHEMA_VERSION
            or value.get("kind") != kind
            or value.get("dtype") != cache_dtype(kind, representation)
            or any(value.get(field) != expected for field, expected in policy.items())
            or (
                "representation" in fields
                and value.get("representation") != representation
            )
        ):
            raise RuntimeError("cache build plan differs")
        build: object = value.get("cache_build_sha256")
        count: object = value.get("shard_count")
        if (
            not isinstance(build, str)
            or len(build) != 64
            or any(character not in "0123456789abcdef" for character in build)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
        ):
            raise RuntimeError("cache build plan identity is invalid")
        builds[kind] = build
        tasks.extend((kind, index) for index in range(count))
    return builds, tuple(tasks)


def _verification_marker(
    *,
    worker_count: int,
    cache_builds: Mapping[CacheKind, str],
    worker_index: int,
    task_plan_sha256: str,
) -> dict[str, object]:
    """Return the exact completion marker for one verifier task.

    Args:
        worker_count (int): Verification-array width.
        cache_builds (Mapping[CacheKind, str]): Exact vision/text build identities.
        worker_index (int): Array-task index.
        task_plan_sha256 (str): Digest of the ordered shard plan.

    Returns:
        dict[str, object]: Canonical marker payload.
    """
    return {
        "schema_version": _VERIFICATION_SCHEMA_VERSION,
        "worker_count": worker_count,
        "worker_index": worker_index,
        "cache_builds": dict(cache_builds),
        "task_plan_sha256": task_plan_sha256,
    }


def _require_verification_markers(
    output_root: Path,
    *,
    worker_count: int,
    cache_builds: Mapping[CacheKind, str],
    task_plan_sha256: str,
) -> None:
    """Require one exact marker from every full-hash verifier task.

    Args:
        output_root (Path): Common vision/text cache root.
        worker_count (int): Verification-array width.
        cache_builds (Mapping[CacheKind, str]): Exact vision/text build identities.
        task_plan_sha256 (str): Digest of the independently reconstructed plan.

    Returns:
        None.

    Raises:
        RuntimeError: Any verification marker is missing, unsafe, or different.
    """
    root: Path = _verification_root(
        output_root,
        worker_count=worker_count,
        cache_builds=cache_builds,
        task_plan_sha256=task_plan_sha256,
    )
    for worker_index in range(worker_count):
        path: Path = root / f"part_{worker_index:05d}.json"
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("cache verification marker is missing or unsafe")
        expected: str = (
            canonical_json(
                _verification_marker(
                    worker_count=worker_count,
                    cache_builds=cache_builds,
                    worker_index=worker_index,
                    task_plan_sha256=task_plan_sha256,
                )
            )
            + "\n"
        )
        if path.read_text(encoding="utf-8") != expected:
            raise RuntimeError("cache verification marker identity differs")


def _publish_cache(
    root: Path,
    *,
    kind: CacheKind,
    dataset_snapshot_sha256: str,
    roster_manifest_sha256: str,
    labels_manifest_sha256: str,
    m41_contract_sha256: str,
    source_snapshot_manifest_sha256: str,
    data_environment_sha256: str,
    producer_id: str,
    work: tuple[_Work, ...],
    example_map: dict[str, str],
    encoder: Callable[[_Work], _Record],
    progress_callback: Callable[[int], None] | None = None,
    shard_indices: frozenset[int] | None = None,
    finalize: bool = True,
    encode_missing: bool = True,
    rehash_payloads: bool = True,
    publish_artifacts: bool = True,
    text_representation: str = TEXT_CACHE_REPRESENTATION,
    vision_prefix_depth: int = 8,
    vision_half_res_only: bool = False,
    online_vision_roster_dir: Path | None = None,
) -> str:
    """Produce selected shards or verify and finalize the complete cache.

    Args:
        root (Path): Kind-specific cache root.
        kind (CacheKind): Vision or text.
        dataset_snapshot_sha256 (str): Exact selected-row digest.
        roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        labels_manifest_sha256 (str): Exact M6.3.3 labels manifest.
        m41_contract_sha256 (str): Exact frozen M4.1 export contract.
        source_snapshot_manifest_sha256 (str): Executed source snapshot.
        data_environment_sha256 (str): Validated decoder environment contract.
        producer_id (str): Stable SLURM producer identity across requeues.
        work (tuple[_Work, ...]): Complete metadata-only deterministic worklist.
        example_map (dict[str, str]): Example-to-deduplicated-record mapping.
        encoder (Callable[[_Work], _Record]): One-record frozen tower encoder.
        progress_callback (Callable[[int], None] | None): Optional callback with
            the cumulative completed record count for this cache.
        shard_indices (frozenset[int] | None): Deterministic worker-owned shard
            indices, or every shard for the compatibility/default path.
        finalize (bool): Whether to require complete coverage and publish the
            final example index and cache manifest.
        encode_missing (bool): Whether this caller may synthesize missing
            shards. The afterok CPU finalizer always sets this false.
        rehash_payloads (bool): Whether completed payload bytes are hashed here.
            The aggregate disables this only after every verifier marker exists.
        publish_artifacts (bool): Whether verified metadata is published.
        text_representation (str): Frozen text cut; defaults to the v1 cut.
        vision_prefix_depth (int): Frozen vision boundary; defaults to eight.
        vision_half_res_only (bool): Bind the opt-in native-online vision policy.
        online_vision_roster_dir (Path | None): Absolute authenticated native roster.

    Returns:
        str: Final manifest digest, or the cache-build digest for worker mode.

    Raises:
        RuntimeError: Existing completed shard identity differs.
        ValueError: The requested half-only vision policy is invalid.
    """
    root.mkdir(parents=True, exist_ok=True)
    restart_count: int = _slurm_restart_count()
    representation: str | None = (
        vision_cache_representation(vision_prefix_depth) if kind == "vision" else None
    )
    dtype: str = cache_dtype(kind, representation)
    require_cache_producer_id(producer_id)
    cache_build_sha256: str = _cache_build_sha256(
        kind=kind,
        dataset_snapshot_sha256=dataset_snapshot_sha256,
        roster_manifest_sha256=roster_manifest_sha256,
        labels_manifest_sha256=labels_manifest_sha256,
        m41_contract_sha256=m41_contract_sha256,
        source_snapshot_manifest_sha256=source_snapshot_manifest_sha256,
        data_environment_sha256=data_environment_sha256,
        work=work,
        example_map=example_map,
        text_representation=text_representation,
        vision_prefix_depth=vision_prefix_depth,
        vision_half_res_only=vision_half_res_only,
        online_vision_roster_dir=online_vision_roster_dir,
    )
    cleanup_owned_cache_staging(
        root,
        cache_build_sha256=cache_build_sha256,
        producer_id=producer_id,
        restart_count=restart_count,
    )
    batches: tuple[tuple[_Work, ...], ...] = tuple(_work_batches(work))
    _publish_cache_build_plan(
        root,
        kind=kind,
        build_sha256=cache_build_sha256,
        shard_count=len(batches),
        vision_prefix_depth=vision_prefix_depth,
        vision_half_res_only=vision_half_res_only,
        online_vision_roster_dir=online_vision_roster_dir,
    )
    selected: frozenset[int] = (
        frozenset(range(len(batches))) if shard_indices is None else shard_indices
    )
    if any(index < 0 or index >= len(batches) for index in selected):
        raise ValueError("cache worker selected an out-of-range shard")
    shard_identities: list[dict[str, object]] = []
    completed: int = 0
    for index, batch in enumerate(batches):
        if not finalize and index not in selected:
            continue
        destination: Path = root / f"shard_{index:05d}"
        expected_records: dict[str, object] = _shard_record_inventory(batch)
        if destination.is_symlink():
            raise RuntimeError("completed cache shard destination is unsafe")
        if destination.is_dir():
            shard_manifest_sha256: str
            if rehash_payloads:
                shard_manifest_sha256 = _authenticate_completed_shard(
                    destination,
                    index=index,
                    cache_build_sha256=cache_build_sha256,
                    dtype=dtype,
                    expected_records=expected_records,
                )
            else:
                metadata: _ShardMetadata = _completed_shard_metadata(
                    destination,
                    index=index,
                    cache_build_sha256=cache_build_sha256,
                    dtype=dtype,
                    expected_records=expected_records,
                )
                shard_manifest_sha256 = metadata.manifest_sha256
            retire_completed_cache_owner(
                destination,
                index=index,
                cache_build_sha256=cache_build_sha256,
                producer_id=None,
            )
            shard_identities.append(
                {
                    "directory": destination.name,
                    "manifest_sha256": shard_manifest_sha256,
                }
            )
            completed += len(batch)
            if progress_callback is not None:
                progress_callback(completed)
            continue
        if finalize and not encode_missing:
            raise RuntimeError(f"cache finalizer is missing shard {kind}/{index}")
        staging: Path = prepare_cache_shard_staging(
            root,
            index=index,
            restart_count=restart_count,
            cache_build_sha256=cache_build_sha256,
            producer_id=producer_id,
        )
        records: tuple[_Record, ...] = tuple(encoder(item) for item in batch)
        tensors: dict[str, torch.Tensor] = {}
        record_payload: dict[str, object] = {}
        for record in records:
            if (
                kind == "vision"
                and vision_prefix_depth == 6
                and record.hidden.dtype != torch.float32
            ):
                raise RuntimeError("six-block vision cache requires FP32 residuals")
            hidden_key: str = f"{record.key}.hidden"
            mask_key: str = f"{record.key}.mask"
            tensors[hidden_key] = record.hidden.contiguous()
            tensors[mask_key] = record.mask.contiguous()
            record_payload[record.key] = {"hidden": hidden_key, "mask": mask_key}
        payload: Path = staging / "features.safetensors"
        save_file(tensors, payload)
        payload_identity_before: CachePayloadIdentity = cache_payload_identity(payload)
        payload_sha256: str = file_sha256(payload)
        payload_identity: CachePayloadIdentity = cache_payload_identity(payload)
        if payload_identity != payload_identity_before:
            raise RuntimeError("cache shard payload changed while hashing")
        manifest: dict[str, object] = {
            "schema_version": CACHE_SHARD_SCHEMA_VERSION,
            "cache_build_sha256": cache_build_sha256,
            "index": index,
            "dtype": dtype,
            "payload": payload.name,
            "payload_identity": cache_payload_identity_json(payload_identity),
            "sha256": payload_sha256,
            "records": record_payload,
        }
        atomic_write_text(staging / "manifest.json", canonical_json(manifest) + "\n")
        try:
            os.rename(staging, destination)
        except OSError:
            if not destination.is_dir():
                raise
            shard_manifest_sha256 = _authenticate_completed_shard(
                destination,
                index=index,
                cache_build_sha256=cache_build_sha256,
                dtype=dtype,
                expected_records=expected_records,
                expected_payload_sha256=payload_sha256,
            )
            shutil.rmtree(staging)
        else:
            published_payload: Path = destination / "features.safetensors"
            if cache_payload_identity(published_payload) != payload_identity:
                raise RuntimeError(
                    "cache shard payload identity changed on publication"
                )
            shard_manifest_sha256 = hashlib.sha256(
                (destination / "manifest.json").read_bytes()
            ).hexdigest()
            if finalize:
                shard_manifest_sha256 = _authenticate_completed_shard(
                    destination,
                    index=index,
                    cache_build_sha256=cache_build_sha256,
                    dtype=dtype,
                    expected_records=expected_records,
                )
        retire_completed_cache_owner(
            destination,
            index=index,
            cache_build_sha256=cache_build_sha256,
            producer_id=None,
        )
        shard_identities.append(
            {
                "directory": destination.name,
                "manifest_sha256": shard_manifest_sha256,
            }
        )
        completed += len(batch)
        if progress_callback is not None:
            progress_callback(completed)
    if not finalize:
        return cache_build_sha256
    expected_shards: set[str] = {f"shard_{index:05d}" for index in range(len(batches))}
    observed_shards: set[str] = {
        child.name for child in root.iterdir() if child.name.startswith("shard_")
    }
    if observed_shards != expected_shards:
        raise RuntimeError("completed cache shard coverage differs")
    retire_same_build_cache_staging(
        root,
        cache_build_sha256=cache_build_sha256,
    )
    if any(".incomplete." in child.name for child in root.iterdir()):
        raise RuntimeError("cache finalizer found an incomplete shard")
    if not publish_artifacts:
        return cache_build_sha256
    index_payload: dict[str, object] = {"examples": example_map}
    index_path: Path = root / "example_index.json"
    publish_create_only_json(
        index_path, index_payload, label=f"{kind} cache example index"
    )
    manifest: dict[str, object] = {
        "schema_version": (
            TEXT_CACHE_SCHEMA_VERSION if kind == "text" else CACHE_SCHEMA_VERSION
        ),
        "kind": kind,
        "cache_build_sha256": cache_build_sha256,
        "dataset_snapshot_sha256": dataset_snapshot_sha256,
        "roster_manifest_sha256": roster_manifest_sha256,
        "labels_manifest_sha256": labels_manifest_sha256,
        "m41_contract_sha256": m41_contract_sha256,
        "source_snapshot_manifest_sha256": source_snapshot_manifest_sha256,
        "data_environment_sha256": data_environment_sha256,
        "dtype": dtype,
        "contains_trainable_states": False,
        "record_keys": [item.key for item in work],
        "example_index": {
            "filename": index_path.name,
            "sha256": file_sha256(index_path),
        },
        "shards": shard_identities,
    }
    if kind == "text":
        manifest["representation"] = text_representation
    elif vision_prefix_depth != 8:
        manifest["representation"] = representation
    if kind == "vision":
        manifest.update(
            _half_vision_cache_metadata(
                vision_half_res_only=vision_half_res_only,
                vision_prefix_depth=vision_prefix_depth,
                online_vision_roster_dir=online_vision_roster_dir,
            )
        )
    final: Path = root / "manifest.json"
    if final.exists():
        observed: str = file_sha256(final)
        if final.read_text(encoding="utf-8") != canonical_json(manifest) + "\n":
            raise RuntimeError("existing final cache manifest differs")
        return observed
    publish_final_cache_manifest(final, manifest)
    return file_sha256(final)


def main(argv: Sequence[str] | None = None) -> int:
    """Produce one array shard partition or finalize complete caches.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        int: Zero after the selected restart-safe mode succeeds.
    """
    args: argparse.Namespace = _parse_args(argv)
    online_vision_roster_dir: Path | None = (
        args.roster_dir.resolve() if args.vision_half_res_only else None
    )
    vision_representation: str = vision_cache_representation(args.vision_prefix_depth)
    if args.view not in {"all_as_is", "all_s", "all_l"}:
        raise RuntimeError("frozen tower cache must use the all-category superset")
    if args.mode in {"worker", "verify"}:
        if (
            args.worker_count is None
            or args.worker_index is None
            or args.worker_count <= 0
            or args.worker_index < 0
            or args.worker_index >= args.worker_count
        ):
            raise RuntimeError("cache array count/index is invalid")
    elif (
        args.worker_count is None
        or args.worker_count <= 0
        or args.worker_index is not None
    ):
        raise RuntimeError("cache finalizer requires only the verification count")
    suffix: str = (
        f"{args.mode}_{args.worker_index}"
        if args.mode in {"worker", "verify"}
        else "finalize"
    )
    logger: logging.Logger = setup_logger(
        f"m634.precompute.{suffix}",
        args.output_root / f"precompute_{suffix}.log",
        mode="a",
    )
    worker_count: int = cast(int, args.worker_count)
    kinds: tuple[CacheKind, ...] = (
        ("vision",) if args.kind == "vision" else ("vision", "text")
    )
    if args.mode == "verify":
        worker_index: int = cast(int, args.worker_index)
        cache_builds, all_tasks = _load_cache_build_plans(
            args.output_root,
            kinds=kinds,
            vision_prefix_depth=args.vision_prefix_depth,
            vision_half_res_only=args.vision_half_res_only,
            online_vision_roster_dir=online_vision_roster_dir,
        )
        observed_task_plan_sha256: str = _sha256_json(all_tasks)
        assigned: tuple[tuple[CacheKind, int], ...] = _assigned_tasks(
            all_tasks, worker_count, worker_index
        )
        marker_payload: dict[str, object] = _verification_marker(
            worker_count=worker_count,
            cache_builds=cache_builds,
            worker_index=worker_index,
            task_plan_sha256=observed_task_plan_sha256,
        )
        marker: Path = (
            _verification_root(
                args.output_root,
                worker_count=worker_count,
                cache_builds=cache_builds,
                task_plan_sha256=observed_task_plan_sha256,
            )
            / f"part_{worker_index:05d}.json"
        )
        if marker.is_symlink() or (marker.exists() and not marker.is_file()):
            raise RuntimeError("cache verification marker is unsafe")
        if marker.is_file():
            if (
                marker.read_text(encoding="utf-8")
                != canonical_json(marker_payload) + "\n"
            ):
                raise RuntimeError("cache verification marker identity differs")
            report(100.0, progress_total=(len(assigned), len(assigned)))
            logger.info("cache verification already complete marker=%s", marker)
            return 0
        report(0.0, progress_total=(0, len(assigned)))
        for completed, (kind, index) in enumerate(assigned, start=1):
            _authenticate_completed_shard(
                args.output_root / kind / f"shard_{index:05d}",
                index=index,
                cache_build_sha256=cache_builds[kind],
                dtype=cache_dtype(
                    kind, vision_representation if kind == "vision" else None
                ),
                expected_records=None,
            )
            report(
                100.0 * completed / len(assigned),
                progress_total=(completed, len(assigned)),
            )
        publish_create_only_json(
            marker,
            marker_payload,
            label="cache verification marker",
        )
        report(100.0, progress_total=(len(assigned), len(assigned)))
        logger.info(
            "cache verification complete marker=%s shards=%d",
            marker,
            len(assigned),
        )
        return 0

    labels: LabelBundle = load_bundle(
        args.labels_dir, expected_manifest_sha256=args.labels_manifest_sha256
    )
    contexts: tuple[_Context, ...] = _contexts(
        labels, args.roster_dir, args.roster_manifest_sha256, args.view
    )
    observed_snapshot: str = _sha256_json([item.example_id for item in contexts])
    if observed_snapshot != args.dataset_snapshot_sha256:
        raise RuntimeError("cache selected-row digest differs from caller pin")
    if args.mode == "worker" and not torch.cuda.is_available():
        raise RuntimeError("cache production requires a SLURM GPU allocation")
    contract_path: Path = args.m41_export_dir / "contract.json"
    tokenizer_dir: Path = args.m41_export_dir / "tokenizer"
    if (
        contract_path.is_symlink()
        or not contract_path.is_file()
        or file_sha256(contract_path) != args.m41_contract_sha256
        or tokenizer_dir.is_symlink()
        or not tokenizer_dir.is_dir()
    ):
        raise RuntimeError("M4.1 planning identity is missing, unsafe, or stale")
    planning_identity: _PlanningIdentity = _PlanningIdentity(
        args.m41_contract_sha256, tokenizer_dir
    )
    contract: dict[str, object] = json.loads(contract_path.read_text())
    text_representation: str = (
        M49_TEXT_CACHE_REPRESENTATION
        if contract.get("source_kind") == "m49_text_so400m"
        else TEXT_CACHE_REPRESENTATION
    )
    tokenizer: object = None
    if "text" in kinds:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    vision_work: tuple[_Work, ...]
    vision_map: dict[str, str]
    vision_work, vision_map = _vision_work(
        contexts,
        planning_identity,
        dataset_snapshot_sha256=args.dataset_snapshot_sha256,
        roster_manifest_sha256=args.roster_manifest_sha256,
        labels_manifest_sha256=args.labels_manifest_sha256,
        vision_prefix_depth=args.vision_prefix_depth,
        vision_half_res_only=args.vision_half_res_only,
    )
    text_work: tuple[_Work, ...] = ()
    text_map: dict[str, str] = {}
    if "text" in kinds:
        text_work, text_map = _text_work(
            contexts,
            planning_identity,
            tokenizer,
            dataset_snapshot_sha256=args.dataset_snapshot_sha256,
            roster_manifest_sha256=args.roster_manifest_sha256,
            labels_manifest_sha256=args.labels_manifest_sha256,
            representation=text_representation,
        )
    vision_batches: tuple[tuple[_Work, ...], ...] = tuple(_work_batches(vision_work))
    text_batches: tuple[tuple[_Work, ...], ...] = tuple(_work_batches(text_work))
    work_by_kind: dict[CacheKind, tuple[tuple[_Work, ...], dict[str, str]]] = {
        "vision": (vision_work, vision_map),
        "text": (text_work, text_map),
    }
    cache_builds: dict[CacheKind, str] = {
        kind: _cache_build_sha256(
            kind=kind,
            dataset_snapshot_sha256=args.dataset_snapshot_sha256,
            roster_manifest_sha256=args.roster_manifest_sha256,
            labels_manifest_sha256=args.labels_manifest_sha256,
            m41_contract_sha256=args.m41_contract_sha256,
            source_snapshot_manifest_sha256=args.source_snapshot_manifest_sha256,
            data_environment_sha256=args.data_environment_sha256,
            work=work_by_kind[kind][0],
            example_map=work_by_kind[kind][1],
            text_representation=text_representation,
            vision_prefix_depth=args.vision_prefix_depth,
            vision_half_res_only=args.vision_half_res_only,
            online_vision_roster_dir=online_vision_roster_dir,
        )
        for kind in kinds
    }
    if args.mode == "worker":
        for kind in kinds:
            # Empty producer partitions must also make their aftercorr verifier
            # cheap and valid, even before other GPU tasks have started.
            _publish_cache_build_plan(
                args.output_root / kind,
                kind=kind,
                build_sha256=cache_builds[kind],
                shard_count=len(vision_batches if kind == "vision" else text_batches),
                vision_prefix_depth=args.vision_prefix_depth,
                vision_half_res_only=args.vision_half_res_only,
                online_vision_roster_dir=online_vision_roster_dir,
            )
    all_tasks: tuple[tuple[CacheKind, int], ...] = cast(
        tuple[tuple[CacheKind, int], ...],
        tuple(
            [("vision", index) for index in range(len(vision_batches))]
            + [("text", index) for index in range(len(text_batches))]
        ),
    )
    task_plan_sha256: str = _sha256_json(all_tasks)

    def publish_kind(
        *,
        kind: CacheKind,
        work: tuple[_Work, ...],
        example_map: dict[str, str],
        encoder: Callable[[_Work], _Record],
        shard_indices: frozenset[int] | None,
        finalize: bool,
        progress_callback: Callable[[int], None] | None = None,
        rehash_payloads: bool = True,
        publish_artifacts: bool = True,
    ) -> str:
        """Call the shared producer with the authenticated CLI provenance.

        Args:
            kind (CacheKind): Vision or text role.
            work (tuple[_Work, ...]): Deduplicated worklist.
            example_map (dict[str, str]): Example-to-record map.
            encoder (Callable[[_Work], _Record]): Frozen tower encoder.
            shard_indices (frozenset[int] | None): Worker-owned shard indices.
            finalize (bool): Whether to publish the complete manifest.
            progress_callback (Callable[[int], None] | None): Optional current-
                kind completed-record callback.
            rehash_payloads (bool): Whether to full-hash completed payloads.
            publish_artifacts (bool): Whether to create final cache artifacts.

        Returns:
            str: Build or final-manifest digest.
        """
        return _publish_cache(
            args.output_root / kind,
            kind=kind,
            dataset_snapshot_sha256=args.dataset_snapshot_sha256,
            roster_manifest_sha256=args.roster_manifest_sha256,
            labels_manifest_sha256=args.labels_manifest_sha256,
            m41_contract_sha256=args.m41_contract_sha256,
            source_snapshot_manifest_sha256=args.source_snapshot_manifest_sha256,
            data_environment_sha256=args.data_environment_sha256,
            producer_id=(
                _slurm_producer_id() if args.mode == "worker" else "finalizer"
            ),
            work=work,
            example_map=example_map,
            encoder=encoder,
            progress_callback=progress_callback,
            shard_indices=shard_indices,
            finalize=finalize,
            encode_missing=not finalize,
            rehash_payloads=rehash_payloads,
            publish_artifacts=publish_artifacts,
            text_representation=text_representation,
            vision_prefix_depth=args.vision_prefix_depth,
            vision_half_res_only=args.vision_half_res_only,
            online_vision_roster_dir=online_vision_roster_dir,
        )

    if args.mode == "finalize":
        _require_verification_markers(
            args.output_root,
            worker_count=worker_count,
            cache_builds=cache_builds,
            task_plan_sha256=task_plan_sha256,
        )
        report(0.0, progress_total=(0, len(kinds)))

        def missing_encoder(_item: _Work) -> _Record:
            """Reject any finalizer attempt to synthesize missing GPU work.

            Args:
                _item (_Work): Unexpected missing record.

            Returns:
                _Record: Never returned.

            Raises:
                RuntimeError: Always; finalization is verification-only.
            """
            raise RuntimeError("cache finalizer cannot encode missing records")

        if "text" in kinds:
            # Preserve the legacy paired-publication preflight.
            publish_kind(
                kind="text",
                work=text_work,
                example_map=text_map,
                encoder=missing_encoder,
                shard_indices=None,
                finalize=True,
                rehash_payloads=False,
                publish_artifacts=False,
            )
        digests: dict[CacheKind, str] = {}
        for completed, kind in enumerate(kinds, start=1):
            work, example_map = work_by_kind[kind]
            digests[kind] = publish_kind(
                kind=kind,
                work=work,
                example_map=example_map,
                encoder=missing_encoder,
                shard_indices=None,
                finalize=True,
                rehash_payloads=False,
            )
            report(
                100.0 * completed / len(kinds), progress_total=(completed, len(kinds))
            )
        logger.info("cache finalized manifests=%s", digests)
        return 0

    worker_index: int = cast(int, args.worker_index)
    assigned_tasks: tuple[tuple[CacheKind, int], ...] = _assigned_tasks(
        all_tasks, worker_count, worker_index
    )
    vision_indices: frozenset[int] = frozenset(
        index for kind, index in assigned_tasks if kind == "vision"
    )
    text_indices: frozenset[int] = frozenset(
        index for kind, index in assigned_tasks if kind == "text"
    )
    assigned_vision: tuple[_Work, ...] = tuple(
        item for index in sorted(vision_indices) for item in vision_batches[index]
    )
    report(0.0, progress_total=(0, len(assigned_tasks)))
    if not assigned_tasks:
        report(100.0, progress_total=(0, 0))
        logger.info("cache worker complete index=%d assigned=0", worker_index)
        return 0
    producer_id: str = _slurm_producer_id()
    device: torch.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    loaded: LoadedCacheSource = load_source_export(
        args.m41_export_dir,
        expected_contract_sha256=args.m41_contract_sha256,
    )
    loaded.model.eval()
    # Only the requested frozen cut runs on CUDA. The heads, final text norm,
    # and four live text blocks never execute during cache production.
    if vision_indices:
        _prepare_vision_prefix(loaded, args.vision_prefix_depth)
        loaded.model.vision_encoder.to(device)
    if text_indices:
        loaded.model.text_encoder = Siglip2TextPrefix(
            cast(Siglip2TextEncoder, loaded.model.text_encoder)
        ).to(device)
    completed_shards: int = 0

    vision_encoder: _VisionMediaEncoder = _VisionMediaEncoder(
        assigned_vision,
        loaded,
        device,
        args.staging_root,
        producer_id,
        args.vision_prefix_depth,
        persistent_media_root=(
            args.output_root / "vision" / "media" if args.vision_half_res_only else None
        ),
    )
    try:
        if vision_indices:
            publish_kind(
                kind="vision",
                work=vision_work,
                example_map=vision_map,
                encoder=vision_encoder,
                shard_indices=vision_indices,
                finalize=False,
                progress_callback=_shard_progress_callback(
                    vision_batches,
                    vision_indices,
                    completed_before=0,
                    assigned_total=len(assigned_tasks),
                ),
            )
            completed_shards += len(vision_indices)
    finally:
        vision_encoder.close()
    if text_indices:
        publish_kind(
            kind="text",
            work=text_work,
            example_map=text_map,
            encoder=lambda item: _encode_text(item, loaded, tokenizer, device),
            shard_indices=text_indices,
            finalize=False,
            progress_callback=_shard_progress_callback(
                text_batches,
                text_indices,
                completed_before=len(vision_indices),
                assigned_total=len(assigned_tasks),
            ),
        )
        completed_shards += len(text_indices)
    logger.info(
        "cache worker complete index=%d completed=%d assigned=%d",
        worker_index,
        completed_shards,
        len(assigned_tasks),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
