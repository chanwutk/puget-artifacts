# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Immutable run configuration and content identities for M4.1.

The model architecture remains in :mod:`stove.pruner`.  This module contains
only experiment concerns: routes, stages, optimizer policy, cache constraints,
and the pinned first comparison.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import IntEnum, StrEnum
from hashlib import sha256
from typing import Literal, TypeAlias

# Artifact names intentionally change whenever a compatibility boundary does.
EXPERIMENT_NAME: str = "M4.1_pruner_pretrain"
RUN_SCHEMA_VERSION: str = "m4.1-run-v2"
CACHE_SCHEMA_VERSION: str = "m4.1-feature-cache-v1"
CACHE_LOCATION_SCHEMA_VERSION: str = "m4.1-cache-location-v2"
M40_SCHEMA_VERSION: str = "m4.0-corpus-v2"
M40_LEXICAL_SCHEMA_VERSION: str = "m4.0-corpus-v3"
M40_TILED_SCHEMA_VERSION: str = "m4.0-corpus-v4"
M40_NATIVE_MULTISCALE_SCHEMA_VERSION: str = "m4.0-corpus-v5"
M40_LEGACY_SCHEMA_VERSION: str = "m4.0-corpus-v1"
M40_PRODUCTION_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        M40_SCHEMA_VERSION,
        M40_LEXICAL_SCHEMA_VERSION,
        M40_TILED_SCHEMA_VERSION,
        M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    }
)
M40_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {M40_LEGACY_SCHEMA_VERSION, *M40_PRODUCTION_SCHEMA_VERSIONS}
)
# Stable prefix used to isolate W&B projects by generated submission tag.
WANDB_PROJECT_PREFIX: str = "stove-m41-pruner-pretrain"
# Already-submitted current-recipe scripts predate ``--wandb-project``. Keep
# their destination immutable while newly generated scripts snapshot a
# tag-derived destination on the command line.
DEFAULT_WANDB_PROJECT: str = f"{WANDB_PROJECT_PREFIX}-v3_lr256"

# These immutable commits were resolved from the Hugging Face main branches at
# implementation time.  Pinning commits makes a run reproducible after upstream
# processor/config files change.
PATCH32_REPOSITORY: str = "google/siglip2-base-patch32-256"
PATCH32_REVISION: str = "94dffa8cb1179de3e03f091dbc3917e5d5a9ae84"
NAFLEX_REPOSITORY: str = "google/siglip2-base-patch16-naflex"
NAFLEX_REVISION: str = "b53b807d3a2d5e2b3911292f2d69e5341cdc064c"

# The cache and batch policies are constants, not sweep parameters.
CACHE_ALLOCATION_CEILING_BYTES: int = 4 * 1024**4
CACHE_SHARD_TARGET_BYTES: int = 512 * 1024**2
CACHE_CONTINGENCY: float = 0.20
# Cache producer batch shapes are part of numerical replay provenance.
DEFAULT_CACHE_BATCH_SIZE: int = 32
NAFLEX_VISION_CACHE_BATCH_SIZE: int = 1
GLOBAL_EFFECTIVE_BATCH: int = 256
NAFLEX_BUCKETS: tuple[int, ...] = (256, 512, 1024, 1600, 2400, 3600)
KEEP_RATIOS: tuple[float, ...] = (0.10, 0.20, 0.25, 0.50)
# The bounded all-stage gate uses one shared semantic-example roster per split.
PAIRED_PILOT_TRAIN_BASE_EXAMPLES: int = 256
PAIRED_PILOT_VAL_BASE_EXAMPLES: int = 64
PAIRED_PILOT_SCOPE_VERSION: str = "m4.1-paired-pilot-base-v1"
# Full training is released only when every route/stage pilot hides at least
# 90% of host-side input construction behind eager BF16 model execution.
INPUT_WAIT_FRACTION_LIMIT: float = 0.10
# Bump whenever pilot/certification/training execution semantics change.
POSITIONAL_EXECUTION_CONTRACT: str = "m4.1-positional-execution-v2"

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def wandb_project_for_submission_tag(submission_tag: str) -> str:
    """Return the lossless tag-scoped W&B project name.

    Path-safety validation remains the launch generator's responsibility; this
    helper deliberately preserves underscores and hyphens so distinct accepted
    submission tags cannot collapse onto one project.

    Args:
        submission_tag (str): Validated launch identifier.

    Returns:
        str: Exact project destination for the launch.

    Raises:
        ValueError: The submission tag is empty.
    """
    if not submission_tag:
        raise ValueError("submission tag must be non-empty")
    return f"{WANDB_PROJECT_PREFIX}-{submission_tag}"


def paired_pilot_data_scope(
    *,
    train_base_examples: int,
    val_base_examples: int,
) -> str:
    """Return the versioned data identity for one paired pilot.

    Args:
        train_base_examples (int): Exact shared training-example count.
        val_base_examples (int): Exact shared validation-example count.

    Returns:
        str: Stable calibration/checkpoint namespace.

    Raises:
        ValueError: Either count is not positive.
    """
    if (
        isinstance(train_base_examples, bool)
        or isinstance(val_base_examples, bool)
        or train_base_examples <= 0
        or val_base_examples <= 0
    ):
        raise ValueError("paired-pilot base-example counts must be positive")
    return (
        f"{PAIRED_PILOT_SCOPE_VERSION}-"
        f"train{train_base_examples}-val{val_base_examples}"
    )


class BackboneRoute(StrEnum):
    """Supported model/data routes."""

    PATCH32 = "patch32"
    NAFLEX = "naflex"
    NAFLEX_128 = "naflex_128"

    @property
    def backbone_kind(self) -> Literal["patch32", "naflex"]:
        """Return the model implementation selected by this route.

        Returns:
            str: Patch32 or NaFlex as accepted by PrunerConfig.
        """
        return "patch32" if self is BackboneRoute.PATCH32 else "naflex"

    @property
    def corpus_route(self) -> str:
        """Return the M4.0 view-table route consumed by this route.

        Returns:
            str: Patch32 for fixed views or NaFlex for the native route.
        """
        if self is BackboneRoute.NAFLEX:
            return "naflex"
        return "patch32"

    @property
    def fixed_patch_count(self) -> int | None:
        """Return the fixed model-token count, if the route has one.

        Returns:
            int | None: Sixty-four for fixed 8-by-8 routes, otherwise None.
        """
        if self in {BackboneRoute.PATCH32, BackboneRoute.NAFLEX_128}:
            return 64
        return None

    @property
    def post_view_size(self) -> tuple[int, int] | None:
        """Return the post-reconstruction PIL resize, as width and height.

        Returns:
            tuple[int, int] | None: (128, 128) only for naflex_128.
        """
        if self is BackboneRoute.NAFLEX_128:
            return (128, 128)
        return None

    @property
    def uses_native_naflex_buckets(self) -> bool:
        """Return whether variable native-resolution buckets are required.

        Returns:
            bool: True only for the original native-resolution NaFlex route.
        """
        return self is BackboneRoute.NAFLEX

    @property
    def vision_cache_batch_size(self) -> int:
        """Return the encoder batch size used to produce vision caches.

        Returns:
            int: One for native NaFlex and 32 for either fixed-size route.
        """
        return (
            NAFLEX_VISION_CACHE_BATCH_SIZE
            if self.uses_native_naflex_buckets
            else DEFAULT_CACHE_BATCH_SIZE
        )

    @property
    def repository(self) -> str:
        """Return the route's pinned Hugging Face repository.

        Returns:
            str: Hugging Face repository identifier.
        """
        if self.backbone_kind == "patch32":
            return PATCH32_REPOSITORY
        return NAFLEX_REPOSITORY

    @property
    def revision(self) -> str:
        """Return the route's pinned Hugging Face commit.

        Returns:
            str: Forty-character Git commit.
        """
        if self.backbone_kind == "patch32":
            return PATCH32_REVISION
        return NAFLEX_REVISION


class VisionPositionMode(StrEnum):
    """How the pretrained vision tower supplies absolute position vectors."""

    PRETRAINED = "pretrained"
    NONE = "none"
    GLOBAL = "global"


class NativeDataMode(StrEnum):
    """Image-view subset used by one native-resolution NaFlex cell."""

    DOWNSCALE = "downscale"
    NO_DOWNSCALE = "no_downscale"
    BOTH = "both"

    @property
    def view_kinds(self) -> tuple[str, ...]:
        """Return the exact corpus-v5 view kinds selected by this mode.

        Returns:
            tuple[str, ...]: One or both upstream NaFlex view-kind strings.
        """
        if self is NativeDataMode.DOWNSCALE:
            return ("naflex_downscale",)
        if self is NativeDataMode.NO_DOWNSCALE:
            return ("naflex_no_downscale",)
        return ("naflex_downscale", "naflex_no_downscale")


@dataclass(frozen=True, slots=True)
class PositionAblationCell:
    """One legal fixed-grid vision-position experiment cell.

    Attributes:
        route (BackboneRoute): Fixed 8-by-8 vision route.
        vision_position_mode (VisionPositionMode): Learned-position policy.
    """

    route: BackboneRoute
    vision_position_mode: VisionPositionMode

    def __post_init__(self) -> None:
        """Reject native-resolution or otherwise unsupported cells.

        Raises:
            ValueError: The cell is not part of the fixed positional ablation.
        """
        validate_vision_position_mode(self.route, self.vision_position_mode)
        if self.route not in {BackboneRoute.PATCH32, BackboneRoute.NAFLEX_128}:
            raise ValueError(
                "the positional ablation supports only patch32 and naflex_128"
            )

    @property
    def slug(self) -> str:
        """Return the stable artifact/job token for this cell.

        Returns:
            str: Legacy route slug for pretrained positions, otherwise the
                explicit position-mode suffix.
        """
        return experiment_cell_slug(self.route, self.vision_position_mode)


@dataclass(frozen=True, slots=True)
class NativeAblationCell:
    """One native-resolution NaFlex position/data experiment cell.

    Regular NaFlex interpolation is the global whole-image position treatment,
    but it remains encoded as :attr:`VisionPositionMode.PRETRAINED` internally.
    This preserves the published model architecture and export wire contract;
    ``GLOBAL`` continues to mean the distinct tiled-canvas slicing mechanism.

    Attributes:
        data_mode (NativeDataMode): Selected corpus-v5 view subset.
        vision_position_mode (VisionPositionMode): Published interpolation or
            no positional signal.
    """

    data_mode: NativeDataMode
    vision_position_mode: VisionPositionMode

    def __post_init__(self) -> None:
        """Reject non-enum values and tiled-canvas global positions.

        Raises:
            ValueError: The data or position mode is unsupported.
        """
        if not isinstance(self.data_mode, NativeDataMode):
            raise ValueError("native NaFlex data mode must be explicit")
        validate_vision_position_mode(BackboneRoute.NAFLEX, self.vision_position_mode)

    @property
    def route(self) -> BackboneRoute:
        """Return the sole route represented by this cell.

        Returns:
            BackboneRoute: Native-resolution NaFlex.
        """
        return BackboneRoute.NAFLEX

    @property
    def display_position_mode(self) -> Literal["global", "none"]:
        """Return the reader-facing position label for reports.

        Returns:
            Literal["global", "none"]: ``"global"`` for regular whole-image
            NaFlex interpolation or ``"none"`` for the positionless ablation.
        """
        if self.vision_position_mode is VisionPositionMode.PRETRAINED:
            return "global"
        return "none"

    @property
    def slug(self) -> str:
        """Return the collision-free artifact/job token for this cell.

        Returns:
            str: Native route, data mode, and optional positionless suffix.
        """
        return experiment_cell_slug(
            self.route,
            self.vision_position_mode,
            native_data_mode=self.data_mode,
        )


def validate_vision_position_mode(
    route: BackboneRoute,
    mode: VisionPositionMode,
) -> None:
    """Reject unsupported route/position-mode combinations.

    Native-resolution NaFlex may use its published whole-image interpolation or
    omit positions. ``GLOBAL`` remains reserved for fixed 8-by-8 tiles whose
    positional vectors are sliced from a larger canvas.

    Args:
        route (BackboneRoute): Image/model route under test.
        mode (VisionPositionMode): Requested vision-position policy.

    Returns:
        None.

    Raises:
        ValueError: Native-resolution NaFlex requests tiled-canvas positions.
    """
    if route is BackboneRoute.NAFLEX and mode is VisionPositionMode.GLOBAL:
        raise ValueError(
            "native-resolution NaFlex global positions use only pretrained "
            "whole-image interpolation; tiled-canvas global mode is unsupported"
        )


def validate_native_data_contract(
    route: BackboneRoute,
    data_mode: NativeDataMode | None,
    schema_version: str,
) -> None:
    """Bind explicit native view selections to the corpus-v5 schema.

    Args:
        route (BackboneRoute): Image/model route under test.
        data_mode (NativeDataMode | None): Native view selection, absent
            for every historical route/configuration.
        schema_version (str): Exact authenticated M4.0 corpus schema.

    Returns:
        None.

    Raises:
        ValueError: A v5 native run omits its selection, or a selection is used
            with another route/schema.
    """
    if schema_version == M40_NATIVE_MULTISCALE_SCHEMA_VERSION:
        if route is not BackboneRoute.NAFLEX:
            if data_mode is not None:
                raise ValueError("native NaFlex data mode requires the naflex route")
            return
        if data_mode is None:
            raise ValueError("corpus-v5 native NaFlex requires an explicit data mode")
        return
    if data_mode is not None:
        raise ValueError("native NaFlex data modes require m4.0-corpus-v5")


def validate_native_experiment_contract(
    route: BackboneRoute,
    position_mode: VisionPositionMode,
    data_mode: NativeDataMode | None,
    schema_version: str,
) -> None:
    """Validate the route, position, data, and corpus axes together.

    The architecture supports variable-grid position removal, but M4.1 permits
    that new treatment only inside the explicitly identified corpus-v5 sweep.
    Keeping this check composite prevents an older v2/v3/v4 invocation from
    silently changing the meaning of the historical native NaFlex route.

    Args:
        route (BackboneRoute): Image/model route under test.
        position_mode (VisionPositionMode): Requested position policy.
        data_mode (NativeDataMode | None): Native view subset, when applicable.
        schema_version (str): Exact authenticated corpus schema.

    Returns:
        None.

    Raises:
        ValueError: The axes do not name a supported historical or v5 cell.
    """
    validate_vision_position_mode(route, position_mode)
    validate_position_corpus_schema(position_mode, schema_version)
    validate_native_data_contract(route, data_mode, schema_version)
    if (
        route is BackboneRoute.NAFLEX
        and position_mode is VisionPositionMode.NONE
        and data_mode is None
    ):
        raise ValueError(
            "positionless native NaFlex requires corpus-v5 and an explicit data mode"
        )


def validate_position_corpus_schema(
    mode: VisionPositionMode,
    schema_version: str,
) -> None:
    """Require an authenticated tiled-canvas corpus for global positions.

    Args:
        mode (VisionPositionMode): Requested vision-position policy.
        schema_version (str): Exact authenticated M4.0 corpus schema.

    Returns:
        None.

    Raises:
        ValueError: Global tile positions are requested for a corpus without
            the exact v4 tile contract.
    """
    tiled_schemas: frozenset[str] = frozenset(
        {M40_TILED_SCHEMA_VERSION, M40_NATIVE_MULTISCALE_SCHEMA_VERSION}
    )
    if mode is VisionPositionMode.GLOBAL and schema_version not in tiled_schemas:
        raise ValueError(
            "global tile positions require m4.0-corpus-v4 geometry directly "
            "or inherited by corpus-v5"
        )


def experiment_cell_slug(
    route: BackboneRoute,
    mode: VisionPositionMode = VisionPositionMode.PRETRAINED,
    *,
    native_data_mode: NativeDataMode | None = None,
) -> str:
    """Return the collision-free artifact name for one architecture cell.

    The historical pretrained cell keeps the bare route name byte-for-byte so
    already-running jobs, checkpoints, and reports remain addressable.

    Args:
        route (BackboneRoute): Image/model route.
        mode (VisionPositionMode): Vision-position policy.
        native_data_mode (NativeDataMode | None): Explicit native
            corpus-v5 view subset, or None for historical cells.

    Returns:
        str: Existing route slug for pretrained positions, otherwise a suffixed
            ablation slug.

    Raises:
        ValueError: The route/mode combination is unsupported.
    """
    validate_vision_position_mode(route, mode)
    if (
        route is BackboneRoute.NAFLEX
        and mode is VisionPositionMode.NONE
        and native_data_mode is None
    ):
        raise ValueError(
            "positionless native NaFlex cell slugs require an explicit data mode"
        )
    if native_data_mode is not None:
        if route is not BackboneRoute.NAFLEX:
            raise ValueError("native NaFlex data mode requires the naflex route")
        base: str = f"naflex_native_{native_data_mode.value}"
        if mode is VisionPositionMode.PRETRAINED:
            return base
        return f"{base}_pos_{mode.value}"
    if mode is VisionPositionMode.PRETRAINED:
        return route.value
    return f"{route.value}_pos_{mode.value}"


def vision_position_identity_fields(
    mode: VisionPositionMode,
) -> dict[str, JsonValue]:
    """Return additive identity fields without changing pretrained digests.

    Args:
        mode (VisionPositionMode): Vision-position policy.

    Returns:
        dict[str, JsonValue]: Empty for the historical pretrained baseline and
            explicit for every ablation.
    """
    if mode is VisionPositionMode.PRETRAINED:
        return {}
    return {"vision_position_mode": mode.value}


def native_data_identity_fields(
    data_mode: NativeDataMode | None,
    *,
    field_name: str = "native_data_mode",
) -> dict[str, JsonValue]:
    """Return additive native-data identity without perturbing old digests.

    Args:
        data_mode (NativeDataMode | None): Explicit corpus-v5 selection.
        field_name (str): Canonical identity key used by the owning contract.

    Returns:
        dict[str, JsonValue]: Empty for historical identities, otherwise the
            selected enum value under ``field_name``.

    Raises:
        ValueError: ``field_name`` is empty.
    """
    if not field_name:
        raise ValueError("native NaFlex identity field name must be non-empty")
    if data_mode is None:
        return {}
    return {field_name: data_mode.value}


# Canonical order for the corpus-v4 fixed 2x3 tiled-position experiment.
TILED_POSITION_CELLS: tuple[PositionAblationCell, ...] = (
    PositionAblationCell(BackboneRoute.PATCH32, VisionPositionMode.PRETRAINED),
    PositionAblationCell(BackboneRoute.PATCH32, VisionPositionMode.NONE),
    PositionAblationCell(BackboneRoute.PATCH32, VisionPositionMode.GLOBAL),
    PositionAblationCell(BackboneRoute.NAFLEX_128, VisionPositionMode.PRETRAINED),
    PositionAblationCell(BackboneRoute.NAFLEX_128, VisionPositionMode.NONE),
    PositionAblationCell(BackboneRoute.NAFLEX_128, VisionPositionMode.GLOBAL),
)

# Row-major report order: whole-image positions across the three data columns,
# followed by the matching positionless row. These are deliberately separate
# from both completed fixed-grid presets above.
NATIVE_DATA_CELLS: tuple[NativeAblationCell, ...] = tuple(
    NativeAblationCell(data_mode, position_mode)
    for position_mode in (
        VisionPositionMode.PRETRAINED,
        VisionPositionMode.NONE,
    )
    for data_mode in NativeDataMode
)


def canonical_native_data_cells(
    cells: Sequence[NativeAblationCell],
) -> tuple[NativeAblationCell, ...]:
    """Validate and canonically order a native NaFlex cell subset.

    Args:
        cells (Sequence[NativeAblationCell]): Requested native experiment cells.

    Returns:
        tuple[NativeAblationCell, ...]: Unique cells in report row-major order.

    Raises:
        ValueError: The selection is empty, duplicated, or outside the preset.
    """
    requested: tuple[NativeAblationCell, ...] = tuple(cells)
    if not requested:
        raise ValueError("at least one native NaFlex cell is required")
    if any(not isinstance(cell, NativeAblationCell) for cell in requested):
        raise ValueError("native cells must be NativeAblationCell values")
    if len(set(requested)) != len(requested):
        raise ValueError("native NaFlex cells must be unique")
    requested_set: frozenset[NativeAblationCell] = frozenset(requested)
    if not requested_set.issubset(frozenset(NATIVE_DATA_CELLS)):
        raise ValueError("native NaFlex selection contains an unsupported cell")
    return tuple(cell for cell in NATIVE_DATA_CELLS if cell in requested_set)


def parse_native_data_cell(value: str) -> NativeAblationCell:
    """Parse one native NaFlex cell slug.

    Args:
        value (str): Stable native cell slug.

    Returns:
        NativeAblationCell: Matching native preset cell.

    Raises:
        ValueError: The slug does not name a native preset cell.
    """
    for cell in NATIVE_DATA_CELLS:
        if value == cell.slug:
            return cell
    choices: str = ", ".join(cell.slug for cell in NATIVE_DATA_CELLS)
    raise ValueError(f"unknown native NaFlex cell {value!r}; choose from {choices}")


def canonical_tiled_position_cells(
    cells: Sequence[PositionAblationCell],
) -> tuple[PositionAblationCell, ...]:
    """Validate and canonically order a corpus-v4 tiled-position subset.

    Args:
        cells (Sequence[PositionAblationCell]): Requested retry/full-run cells.

    Returns:
        tuple[PositionAblationCell, ...]: Unique cells in fixed 2x3 order.

    Raises:
        ValueError: The selection is empty, duplicated, or outside the preset.
    """
    requested: tuple[PositionAblationCell, ...] = tuple(cells)
    if not requested:
        raise ValueError("at least one tiled-position cell is required")
    if any(not isinstance(cell, PositionAblationCell) for cell in requested):
        raise ValueError("tiled-position cells must be PositionAblationCell values")
    if len(set(requested)) != len(requested):
        raise ValueError("tiled-position cells must be unique")
    requested_set: frozenset[PositionAblationCell] = frozenset(requested)
    if not requested_set.issubset(frozenset(TILED_POSITION_CELLS)):
        raise ValueError("tiled-position selection contains an unsupported cell")
    requested_by_value: dict[PositionAblationCell, PositionAblationCell] = {
        cell: cell for cell in requested
    }
    return tuple(
        requested_by_value[cell]
        for cell in TILED_POSITION_CELLS
        if cell in requested_set
    )


def canonical_fixed_position_cells(
    cells: Sequence[PositionAblationCell],
) -> tuple[PositionAblationCell, ...]:
    """Canonicalize any fixed-grid cell, including the global v4 mode.

    Args:
        cells (Sequence[PositionAblationCell]): Requested fixed-grid cells.

    Returns:
        tuple[PositionAblationCell, ...]: Unique cells in fixed 2x3 order.
    """
    return canonical_tiled_position_cells(cells)


def parse_tiled_position_cell(value: str) -> PositionAblationCell:
    """Parse one corpus-v4 fixed-grid position-cell slug.

    Args:
        value (str): Stable cell slug.

    Returns:
        PositionAblationCell: Matching cell from the tiled 2x3 preset.

    Raises:
        ValueError: The slug does not name a legal tiled-position cell.
    """
    for cell in TILED_POSITION_CELLS:
        if value == cell.slug:
            return cell
    choices: str = ", ".join(cell.slug for cell in TILED_POSITION_CELLS)
    raise ValueError(f"unknown tiled-position cell {value!r}; choose from {choices}")


# The original comparison remains exactly two routes. Callers that opt into
# later controlled ablations must name them explicitly rather than changing
# the baseline graph by iterating the expanding enum.
BASELINE_ROUTES: tuple[BackboneRoute, BackboneRoute] = (
    BackboneRoute.PATCH32,
    BackboneRoute.NAFLEX,
)


def canonical_routes(
    routes: Sequence[BackboneRoute],
) -> tuple[BackboneRoute, ...]:
    """Validate and canonicalize one selected route set.

    Args:
        routes (Sequence[BackboneRoute]): Requested model/data routes.

    Returns:
        tuple[BackboneRoute, ...]: Unique routes in enum declaration order.

    Raises:
        ValueError: The selection is empty, duplicated, or contains a value
            outside :class:`BackboneRoute`.
    """
    requested: tuple[BackboneRoute, ...] = tuple(routes)
    if not requested:
        raise ValueError("at least one backbone route is required")
    if any(not isinstance(route, BackboneRoute) for route in requested):
        raise ValueError("routes must contain only BackboneRoute values")
    if len(set(requested)) != len(requested):
        raise ValueError("backbone routes must be unique")
    requested_set: frozenset[BackboneRoute] = frozenset(requested)
    return tuple(route for route in BackboneRoute if route in requested_set)


class Stage(IntEnum):
    """The three explicit training compositions."""

    HEAD = 1
    VISION_HEAD = 2
    FULL = 3

    @property
    def slug(self) -> str:
        """Return a stable artifact-directory name.

        Returns:
            str: Stage slug such as ``stage1``.
        """
        return f"stage{int(self)}"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Fixed optimization contract for the initial paired comparison.

    Attributes:
        seed (int): Sole paired experiment seed.
        effective_batch (int): Global view samples per optimizer update.
        max_epochs (int): Maximum complete logical epochs per stage.
        patience (int): Consecutive non-improving trained epochs before stop.
        warmup_fraction (float): Fraction of planned updates used for warmup.
        weight_decay (float): AdamW decay for non-bias/non-normalization weights.
        gradient_clip_norm (float): Global gradient norm ceiling.
        head_lr (tuple[float, float, float]): Head LR by one-based stage.
        vision_lr (tuple[float, float]): Vision LR for stages two and three.
        text_lr (float): Text-tower LR in stage three.
    """

    seed: int = 42
    effective_batch: int = GLOBAL_EFFECTIVE_BATCH
    max_epochs: int = 20
    patience: int = 3
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    # M1.8's rates were selected for a global batch of 1,024.  M4.1 uses a
    # global effective batch of 256, so preserve the intended optimization
    # scale by applying the linear batch-size factor 256 / 1,024 = 1 / 4.
    head_lr: tuple[float, float, float] = (7.5e-5, 2.5e-5, 2.5e-5)
    vision_lr: tuple[float, float] = (2.5e-6, 2.5e-6)
    text_lr: float = 2.5e-7

    def __post_init__(self) -> None:
        """Reject values that would change or invalidate the fixed recipe.

        Raises:
            ValueError: A count, fraction, or learning rate is invalid.
        """
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.effective_batch <= 0 or self.max_epochs <= 0 or self.patience <= 0:
            raise ValueError("batch, epoch, and patience counts must be positive")
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError("warmup_fraction must be in [0, 1)")
        rates: tuple[float, ...] = self.head_lr + self.vision_lr + (self.text_lr,)
        if any(rate <= 0.0 for rate in rates):
            raise ValueError("all learning rates must be positive")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """One route/stage run identity independent of host paths.

    Attributes:
        route (BackboneRoute): Patch32 or NaFlex route.
        stage (Stage): Trainable composition.
        m40_manifest_digest (str): Verified upstream corpus digest.
        microbatch_contract_digest (str): Canonical measured batch policy.
        head_initialization_digest (str): Canonical seed-42 head tensor digest.
        selected_patch_cap (int): Immutable NaFlex cap selected by smoke testing.
        vision_depth (int): Number of pretrained vision blocks.
        qformer_depth (int): Number of prompt/patch blocks.
        num_queries (int): Learned query capacity.
        use_psa (bool): Whether global patch self-attention is enabled.
        vision_position_mode (VisionPositionMode): Vision position policy.
        native_data_mode (NativeDataMode | None): Explicit
            corpus-v5 native view subset; absent for historical runs.
        training (TrainingConfig): Fixed optimizer/epoch contract.
        schema_version (str): M4.1 run-contract version.
    """

    route: BackboneRoute
    stage: Stage
    m40_manifest_digest: str
    microbatch_contract_digest: str
    head_initialization_digest: str
    selected_patch_cap: int = 3600
    vision_depth: int = 8
    qformer_depth: int = 8
    num_queries: int = 16
    use_psa: bool = True
    vision_position_mode: VisionPositionMode = VisionPositionMode.PRETRAINED
    native_data_mode: NativeDataMode | None = None
    training: TrainingConfig = TrainingConfig()
    schema_version: str = RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate the approved immediate-run axes.

        Raises:
            ValueError: A field is outside the supported contract.
        """
        if self.schema_version != RUN_SCHEMA_VERSION:
            raise ValueError(f"unsupported run schema: {self.schema_version}")
        if not all(
            (
                self.m40_manifest_digest,
                self.microbatch_contract_digest,
                self.head_initialization_digest,
            )
        ):
            raise ValueError("run identity digests must be non-empty")
        if self.selected_patch_cap <= 0:
            raise ValueError("selected_patch_cap must be positive")
        if self.vision_depth not in {2, 4, 8, 12}:
            raise ValueError("vision_depth must be one of 2, 4, 8, 12")
        if self.qformer_depth not in {2, 4, 8, 12}:
            raise ValueError("qformer_depth must be one of 2, 4, 8, 12")
        if self.num_queries not in {16, 32, 64}:
            raise ValueError("num_queries must be one of 16, 32, 64")
        validate_vision_position_mode(self.route, self.vision_position_mode)
        if self.native_data_mode is not None and (
            self.route is not BackboneRoute.NAFLEX
        ):
            raise ValueError("native NaFlex data mode requires the naflex route")
        if (
            self.route is BackboneRoute.NAFLEX
            and self.vision_position_mode is VisionPositionMode.NONE
            and self.native_data_mode is None
        ):
            raise ValueError(
                "positionless native NaFlex requires an explicit data mode"
            )
        if self.route is BackboneRoute.PATCH32 and self.selected_patch_cap != 3600:
            raise ValueError("selected_patch_cap is a NaFlex-only fallback")
        if self.route is BackboneRoute.NAFLEX_128 and not (
            self.selected_patch_cap == 64
        ):
            raise ValueError("naflex_128 has a fixed 64-patch input contract")

    @property
    def repository(self) -> str:
        """Return the route's pretrained repository.

        Returns:
            str: Hugging Face repository identifier.
        """
        return self.route.repository

    @property
    def revision(self) -> str:
        """Return the route's pinned pretrained revision.

        Returns:
            str: Hugging Face commit.
        """
        return self.route.revision

    def canonical_payload(self) -> dict[str, JsonValue]:
        """Return a JSON-safe canonical representation.

        Returns:
            dict[str, JsonValue]: Sorted-serialization-ready payload.
        """
        payload: dict[str, object] = asdict(self)
        payload["route"] = self.route.value
        payload["stage"] = int(self.stage)
        payload.pop("vision_position_mode")
        payload.update(vision_position_identity_fields(self.vision_position_mode))
        payload.pop("native_data_mode")
        payload.update(native_data_identity_fields(self.native_data_mode))
        # ``asdict`` recursively expands TrainingConfig into plain values.
        return dict(payload)  # type: ignore[arg-type]

    def digest(self) -> str:
        """Return the stable SHA-256 run identity.

        Returns:
            str: Lower-case hexadecimal digest.
        """
        encoded: bytes = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    def with_stage(self, stage: Stage) -> RunConfig:
        """Return an otherwise-identical contract for another stage.

        Args:
            stage (Stage): New stage.

        Returns:
            RunConfig: Updated immutable configuration.
        """
        return RunConfig(
            route=self.route,
            stage=stage,
            m40_manifest_digest=self.m40_manifest_digest,
            microbatch_contract_digest=self.microbatch_contract_digest,
            head_initialization_digest=self.head_initialization_digest,
            selected_patch_cap=self.selected_patch_cap,
            vision_depth=self.vision_depth,
            qformer_depth=self.qformer_depth,
            num_queries=self.num_queries,
            use_psa=self.use_psa,
            vision_position_mode=self.vision_position_mode,
            native_data_mode=self.native_data_mode,
            training=self.training,
        )


def descending_patch_caps(requested_cap: int) -> tuple[int, ...]:
    """Return the deterministic NaFlex cap fallback sequence.

    The approved rule decreases to 64-patch multiples using
    ``64 * floor(0.9 * cap / 64)`` and then continues through powers of two.

    Args:
        requested_cap (int): First cap to test.

    Returns:
        tuple[int, ...]: Strictly descending candidates ending at one.

    Raises:
        ValueError: ``requested_cap`` is not positive.
    """
    if requested_cap <= 0:
        raise ValueError("requested_cap must be positive")
    caps: list[int] = [requested_cap]
    current: int = requested_cap
    while current > 64:
        candidate: int = max(64, 64 * int((0.9 * current) // 64))
        if candidate >= current:
            candidate = max(64, current - 64)
        if candidate != caps[-1]:
            caps.append(candidate)
        current = candidate
    current = 32
    while current >= 1:
        if current < caps[-1]:
            caps.append(current)
        current //= 2
    return tuple(caps)


def bucket_boundaries(selected_patch_cap: int) -> tuple[int, ...]:
    """Clip the fixed NaFlex buckets to an experimentally selected cap.

    Args:
        selected_patch_cap (int): Positive global cap.

    Returns:
        tuple[int, ...]: Increasing boundaries ending exactly at the cap.

    Raises:
        ValueError: The cap is not positive.
    """
    if selected_patch_cap <= 0:
        raise ValueError("selected_patch_cap must be positive")
    boundaries: list[int] = [
        boundary for boundary in NAFLEX_BUCKETS if boundary < selected_patch_cap
    ]
    boundaries.append(selected_patch_cap)
    return tuple(boundaries)
