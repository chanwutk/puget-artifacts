# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract authenticated M4.8 best-AP hard-dev-v2 tradeoff points."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any, cast, NamedTuple, Protocol

import duckdb
from stove.paths import results_dir

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
M48_ARTIFACT_PATH: Path = (
    EXPERIMENT_DIR.parent / "M4.8_best_ap_hard_dev" / "harddev_artifact.py"
)


class CompletionValidator(Protocol):
    """Type the owning M4.8 completion-marker validator."""

    def __call__(
        self,
        output_dir: Path,
        *,
        contract: dict[str, object],
        task: str,
        slice_id: int,
        num_slices: int,
    ) -> dict[str, str]:
        """Validate one digest-bound M4.8 slice marker.

        Args:
            output_dir (Path): Flat slice-result directory.
            contract (dict[str, object]): Expected marker contract.
            task (str): Root hard-dev task or task group.
            slice_id (int): Zero-based slice index.
            num_slices (int): Frozen campaign slice count.

        Returns:
            dict[str, str]: Validated result filename-to-digest mapping.
        """
        ...


def _load_m48_validator() -> CompletionValidator:
    """Load M4.8's validator without colliding with M4.7's same-named module.

    Returns:
        CompletionValidator: Owning M4.8 completion validator.

    Raises:
        RuntimeError: The module specification or validator is unavailable.
    """
    module_name: str = "_m48_owned_harddev_artifact"
    specification: ModuleSpec | None = importlib.util.spec_from_file_location(
        module_name, M48_ARTIFACT_PATH
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("cannot load owning M4.8 hard-dev validator")
    module: ModuleType = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    validator: object = getattr(module, "validate_completion", None)
    if not callable(validator):
        raise RuntimeError("M4.8 completion validator is unavailable")
    return cast(CompletionValidator, validator)


validate_completion: CompletionValidator = _load_m48_validator()
CAMPAIGN: str = "stage2_best_ap_harddev_v2_s16_topk_1gpu_topkfix_v7"
LAUNCH_PLAN: Path = (
    EXPERIMENT_DIR.parent
    / "M4.8_best_ap_hard_dev"
    / "_scratch"
    / CAMPAIGN
    / "launch_plan.json"
)
LAUNCH_PLAN_SHA256: str = (
    "839534e14ca488da4c109803805a616b2c944b42eec7ac810be0f113c6075921"
)
PIN_MANIFEST_SHA256: str = (
    "6ce8e81846edcb9ef03f8bedbc8b2476f0620580c333a5765842134056a81221"
)
EXPORT_NAMESPACE: str = "exports_v4_tiled_position_seed42_stage2_best_ap_20261004"
NUM_SLICES: int = 16
TIMING_CORPUS: tuple[int, int, str] = (
    1280,
    23092520,
    "edd00914a1e01085feda7365adeb6ab14013f6cc74a6c08dbb0f08991d2a4bc8",
)
COARSE_CAMPAIGN: str = "stage2_best_ap_harddev_v2_s16_topk_1gpu_coarse_m2_v1"
COARSE_LAUNCH_PLAN: Path = (
    EXPERIMENT_DIR.parent
    / "M4.8_best_ap_hard_dev"
    / "_scratch"
    / COARSE_CAMPAIGN
    / "launch_plan.json"
)
COARSE_LAUNCH_PLAN_SHA256: str = (
    "b27a3361110e706f0772f9a92e2889374a0665e555819b47c971a021fdd8faed"
)
COARSE_TIMING_CORPUS: tuple[int, int, str] = (
    1280,
    25947789,
    "4bfd0d3ab78996296dffe455468cc43aecb92f527726835d3f4f41ec0be116eb",
)
DATASET_TASKS: dict[str, str] = {
    "videomme": "videomme",
    "longvideobench": "longvideobench_val_v",
    "hlvid": "hlvid",
    "mvbench": "mvbench",
}


class CellPin(NamedTuple):
    """Frozen AP checkpoint and reader-facing identity.

    Attributes:
        label (str): Reader-facing route/position label.
        epoch (int): AP-selected Stage-2 epoch.
        route (str): Export route identity.
        position_mode (str): Export position-mode identity.
        policy_sha256 (str): AP-selected policy digest.
        run_contract_sha256 (str): Producing run-contract digest.
        validation_ap (float): Selected validation macro AP.
        export_schema (str): Expected export wire schema.
        export_contract_sha256 (str): Audited export contract digest.
    """

    label: str
    epoch: int
    route: str
    position_mode: str
    policy_sha256: str
    run_contract_sha256: str
    validation_ap: float
    export_schema: str
    export_contract_sha256: str


CELL_PINS: dict[str, CellPin] = {
    "patch32": CellPin(
        "Patch32 pretrained position",
        5,
        "patch32",
        "pretrained",
        "f0072260d52db8c29ce5ea9c948782f02c0eeca04d11ad73b8b8a85ab7cf5b2b",
        "e65fc66525c2b53ace5d4964c192a296a5c309610281a12cf289863ddcef07b8",
        0.8946874062470993,
        "m4.1-pruner-export-v1",
        "7785564f178e3355854d68eee7313e38ac0e23e66d227cf5b26ca3a3b334ecba",
    ),
    "patch32_pos_global": CellPin(
        "Patch32 global position",
        6,
        "patch32",
        "global",
        "8f6ca08309d3b386e67720c0183d00f0e554b443458b7a9c962486e36bfd6f38",
        "18ee1abc06d37062852decce6873770037a1ee1b1ed6e071af3d5d741ac8656c",
        0.8818243310481841,
        "m4.1-pruner-export-v3",
        "514388267e2df8cf9cbce4d3689e233a3d9cead7d3f2774cb6d8952b03c62726",
    ),
    "naflex_128": CellPin(
        "NaFlex-128 pretrained position",
        4,
        "naflex_128",
        "pretrained",
        "f47b9ed766915e9d0c392b22f1743c747685005d13c13b4bbf5b5430045a324e",
        "607aa89ce66dd730d7ffbd140830eedda9ad44d6f5c49900158ee693b6aeaac4",
        0.8917651198235632,
        "m4.1-pruner-export-v1",
        "0145a297a517aade985a79571a78a5f4d3c006059bea5abb4c98c3249fd8aa59",
    ),
    "patch32_pos_none": CellPin(
        "Patch32 no position",
        8,
        "patch32",
        "none",
        "1cab0dbf2306216cba36c15dda7c2c896c590f197fa44f7216a6e5c27903ce8d",
        "5de6a7ebd41fa287e3cfe036c015c32ac262ba6d8ee00544e0c57a8ed216a23c",
        0.810010008808282,
        "m4.1-pruner-export-v2",
        "325a982de8cc1bbba6804e9714664d0de66bfa02826e30120a752367d19f18f3",
    ),
    "naflex_128_pos_none": CellPin(
        "NaFlex-128 no position",
        8,
        "naflex_128",
        "none",
        "60e8fa2b36c87b7078c7bc7df65c6b084531213e82b3506f2bcfb7fde13683b7",
        "02088a9ca4173d75bf963b250df055c5790ef7db3a3ff38a80cfa0310139ef2c",
        0.8054083524451615,
        "m4.1-pruner-export-v2",
        "b42ee09527a98727d636e503ca2589557e520bb508ea2e56c6bc023a74be50b5",
    ),
}

# Completed one-cell add-on: the whole-frame NaFlex Stage-2 AP winner.
NATIVE_CAMPAIGN: str = "stage2_best_ap_native_harddev_v2_s16_1gpu_v2"
NATIVE_LAUNCH_PLAN: Path = (
    EXPERIMENT_DIR.parent
    / "M4.8_best_ap_hard_dev"
    / "_scratch"
    / NATIVE_CAMPAIGN
    / "launch_plan.json"
)
NATIVE_LAUNCH_PLAN_SHA256: str = (
    "2b2eb256b7d1874402606d0ad35733a0705893aa59b807cee16781459cba9fdf"
)
NATIVE_PIN_MANIFEST_SHA256: str = (
    "18ef2dc051103358ebbaeb1a13ff9b860344ee299d7cb5f7f27c676e604d35ce"
)
NATIVE_EXPORT_NAMESPACE: str = "exports_v3_lr256_stage2_best_ap_20261005"
NATIVE_EXPORT_CONTRACT_SHA256: str = (
    "8f7c7b1c22f042f84268e0966795aabb7c5f2dbad62ea0201c0863002c40d5c1"
)
NATIVE_TIMING_CORPUS: tuple[int, int, str] = (
    256,
    4_613_984,
    "bbb68aa2a555537f4cafaabc55fa47a2f6595c733b0399d83e748c1faa9b760a",
)
NATIVE_COARSE_CAMPAIGN: str = "stage2_best_ap_native_harddev_v2_s16_1gpu_coarse_m2_v1"
NATIVE_COARSE_LAUNCH_PLAN: Path = (
    EXPERIMENT_DIR.parent
    / "M4.8_best_ap_hard_dev"
    / "_scratch"
    / NATIVE_COARSE_CAMPAIGN
    / "launch_plan.json"
)
NATIVE_COARSE_LAUNCH_PLAN_SHA256: str = (
    "0b4edb6b0634111fcbafb6acb18ed5a77a5e808d2160c27fb67c8d29a7fdfe9d"
)
NATIVE_COARSE_TIMING_CORPUS: tuple[int, int, str] = (
    256,
    5_184_560,
    "09462343f4a4adfd93909ad1c156fa75e0f1151e7f635478fcca09c4bb061593",
)
NATIVE_PIN: CellPin = CellPin(
    "NaFlex whole-frame pretrained position",
    6,
    "naflex",
    "pretrained",
    "21f2a165cde67c5edfcfdb2d8beeff99c1fcb53f5de7eed44b752d1c12b31046",
    "19a84a954b47085a44cc1c4b954f207d42d8e27dbcc251fc8b2975de994e6617",
    0.8255792154558167,
    "m4.1-pruner-export-v1",
    NATIVE_EXPORT_CONTRACT_SHA256,
)


class HardDevAggregate(NamedTuple):
    """One report-ready M4.8 accuracy/token point.

    Attributes:
        source (str): Stable experiment source key.
        family (str): Pruner architecture label.
        trajectory (str): Route/position trajectory label.
        cell (str): Unique cell, epoch, and keep-ratio identifier.
        benchmark (str): Canonical benchmark task.
        accuracy_pct (float): Accuracy over scored rows.
        sensitivity_accuracy_pct (float): Blank-as-wrong accuracy.
        mean_visual_tokens (float): Mean ``mr_total_tokens_count``.
        selected_rows (int): Exact hard-dev membership rows.
        scored_rows (int): Rows with valid scores.
        token_rows (int): Rows with token measurements.
        epoch (int | None): AP-selected policy epoch.
        keep_ratio (float | None): Fixed top-k keep ratio.
    """

    source: str
    family: str
    trajectory: str
    cell: str
    benchmark: str
    accuracy_pct: float
    sensitivity_accuracy_pct: float
    mean_visual_tokens: float
    selected_rows: int
    scored_rows: int
    token_rows: int
    epoch: int | None
    keep_ratio: float | None


def _sha256(path: Path) -> str:
    """Hash one direct regular file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        RuntimeError: The path is missing or indirect.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"expected direct regular file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _mapping(value: object, context: str) -> Mapping[str, object]:
    """Require a string-keyed mapping.

    Args:
        value (object): Candidate value.
        context (str): Diagnostic identity.

    Returns:
        Mapping[str, object]: Narrowed mapping.

    Raises:
        RuntimeError: The value is not a string-keyed mapping.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise RuntimeError(f"{context} must be a JSON object")
    return cast(Mapping[str, object], value)


def _corpus_identity(root: Path, paths: Sequence[Path]) -> tuple[int, int, str]:
    """Hash timing files using stable names, lengths, and content digests.

    Args:
        root (Path): Root for relative identities.
        paths (Sequence[Path]): Ordered timing files.

    Returns:
        tuple[int, int, str]: File count, byte count, and corpus digest.

    Raises:
        RuntimeError: A file is missing, indirect, or outside ``root``.
    """
    digest: Any = hashlib.sha256()
    total_bytes: int = 0
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"expected direct timing file: {path}")
        payload: bytes = path.read_bytes()
        relative: bytes = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(hashlib.sha256(payload).digest())
        total_bytes += len(payload)
    return len(paths), total_bytes, str(digest.hexdigest())


def _cell_tag(cell: str, keep_ratio: float, coarse_m: int = 0) -> str:
    """Construct the exact campaign result-directory tag.

    Args:
        cell (str): Frozen route/position slug.
        keep_ratio (float): Fixed top-k fraction.
        coarse_m (int): Coarse spatial tier, either zero or two.

    Returns:
        str: Unique cell/epoch/keep identifier.

    Raises:
        RuntimeError: Cell or keep ratio is outside the frozen roster.
    """
    if (
        cell not in CELL_PINS
        or keep_ratio not in {0.1, 0.2, 0.3, 0.4}
        or coarse_m not in {0, 2}
    ):
        raise RuntimeError(
            f"invalid M4.8 operating point: {cell}/{keep_ratio}/m={coarse_m}"
        )
    keep_tag: str = str(keep_ratio).replace(".", "p")
    coarse_tag: str = "" if coarse_m == 0 else "_m2"
    return f"{cell}_ap_e{CELL_PINS[cell].epoch:03d}{coarse_tag}_k{keep_tag}"


def _load_launch(
    launch_plan: Path = LAUNCH_PLAN,
    launch_plan_sha256: str = LAUNCH_PLAN_SHA256,
    campaign: str = CAMPAIGN,
    coarse_m: int = 0,
) -> tuple[Mapping[str, object], set[tuple[str, str]]]:
    """Authenticate the launch plan, pin manifest, and exact 80-point roster.

    Args:
        launch_plan (Path): Frozen launch-plan path.
        launch_plan_sha256 (str): Expected launch-plan digest.
        campaign (str): Exact result campaign namespace.
        coarse_m (int): Coarse spatial tier, either zero or two.

    Returns:
        tuple[Mapping[str, object], set[tuple[str, str]]]: Plan and tag/dataset pairs.

    Raises:
        RuntimeError: Any frozen controller identity differs.
    """
    if _sha256(launch_plan) != launch_plan_sha256:
        raise RuntimeError("M4.8 hard-dev launch plan changed")
    plan: Mapping[str, object] = _mapping(
        json.loads(launch_plan.read_text()), "launch plan"
    )
    scripts_value: object = plan.get("scripts")
    expected_schema: str = (
        "m4.8-harddev-launch-v1" if coarse_m == 0 else "m4.8-harddev-launch-v2"
    )
    if (
        plan.get("schema_version") != expected_schema
        or plan.get("campaign") != campaign
        or plan.get("num_slices") != NUM_SLICES
        or plan.get("cells") != 5
        or plan.get("keep_ratios") != [0.1, 0.2, 0.3, 0.4]
        or plan.get("datasets") != list(DATASET_TASKS)
        or (coarse_m == 2 and plan.get("coarse_m") != 2)
        or (coarse_m == 2 and plan.get("coarse_in_budget") is not False)
        or not isinstance(scripts_value, list)
    ):
        raise RuntimeError("M4.8 hard-dev launch contract changed")
    pin_path: Path = Path(str(plan.get("pin_manifest")))
    if (
        plan.get("pin_manifest_sha256") != PIN_MANIFEST_SHA256
        or _sha256(pin_path) != PIN_MANIFEST_SHA256
    ):
        raise RuntimeError("M4.8 AP pin manifest changed")
    pin: Mapping[str, object] = _mapping(
        json.loads(pin_path.read_text()), "pin manifest"
    )
    cells_value: object = pin.get("cells")
    if pin.get("schema_version") != "m4.8-best-ap-stage2-pins-v1" or not isinstance(
        cells_value, list
    ):
        raise RuntimeError("M4.8 AP pin contract changed")
    observed_pins: dict[str, tuple[object, ...]] = {}
    for value in cast(list[object], cells_value):
        row: Mapping[str, object] = _mapping(value, "pin cell")
        observed_pins[str(row.get("cell"))] = (
            row.get("epoch"),
            row.get("route"),
            row.get("position_mode"),
            row.get("policy_sha256"),
            row.get("run_contract_digest"),
            row.get("macro_ap"),
        )
    expected_pins: dict[str, tuple[object, ...]] = {
        cell: (
            pin_value.epoch,
            pin_value.route,
            pin_value.position_mode,
            pin_value.policy_sha256,
            pin_value.run_contract_sha256,
            pin_value.validation_ap,
        )
        for cell, pin_value in CELL_PINS.items()
    }
    if observed_pins != expected_pins:
        raise RuntimeError("M4.8 AP pin roster changed")
    pairs: set[tuple[str, str]] = set()
    for value in cast(list[object], scripts_value):
        row = _mapping(value, "launch script")
        tag: str = _cell_tag(
            str(row.get("cell")),
            float(cast(float, row.get("keep_ratio"))),
            coarse_m,
        )
        pairs.add((tag, str(row.get("dataset"))))
    if len(pairs) != 80:
        raise RuntimeError("M4.8 hard-dev launch roster changed")
    return plan, pairs


def _authenticate_exports() -> dict[str, str]:
    """Authenticate five AP-selected exports and their provenance.

    Returns:
        dict[str, str]: Cell-to-contract digest.

    Raises:
        RuntimeError: Contract, completion, or AP provenance differs.
    """
    root: Path = results_dir("M4.1_pruner_pretrain") / EXPORT_NAMESPACE
    output: dict[str, str] = {}
    for cell, pin in CELL_PINS.items():
        export_dir: Path = root / cell
        contract_path: Path = export_dir / "contract.json"
        digest: str = _sha256(contract_path)
        contract: Mapping[str, object] = _mapping(
            json.loads(contract_path.read_text()), str(contract_path)
        )
        complete: Mapping[str, object] = _mapping(
            json.loads((export_dir / "complete.json").read_text()), str(export_dir)
        )
        provenance: Mapping[str, object] = _mapping(
            contract.get("provenance"), "export provenance"
        )
        expected: dict[str, object] = {
            "route": pin.route,
            "source_stage": 2,
            "stage2_checkpoint": f"epoch_{pin.epoch:03d}",
            "stage2_epoch": pin.epoch,
            "stage2_policy_sha256": pin.policy_sha256,
            "stage2_run_contract_digest": pin.run_contract_sha256,
            "selection_metric": "val/macro_ap",
            "stage2_validation_macro_ap": pin.validation_ap,
        }
        if (
            digest != pin.export_contract_sha256
            or contract.get("schema_version") != pin.export_schema
            or dict(complete)
            != {"schema_version": pin.export_schema, "contract_sha256": digest}
            or provenance.get("vision_position_mode", "pretrained") != pin.position_mode
            or any(provenance.get(key) != value for key, value in expected.items())
        ):
            raise RuntimeError(f"M4.8 export contract changed: {cell}")
        output[cell] = digest
    return output


def _authenticate_results(
    root: Path,
    pairs: set[tuple[str, str]],
    exports: Mapping[str, str],
    source_snapshot: object,
    timing_corpus: tuple[int, int, str],
    coarse_m: int = 0,
) -> None:
    """Authenticate all slice markers, raw scores, and pinned timings.

    Args:
        root (Path): Campaign result root.
        pairs (set[tuple[str, str]]): Exact operating-point roster.
        exports (Mapping[str, str]): Authenticated export digests.
        source_snapshot (object): Frozen launch snapshot provenance.
        timing_corpus (tuple[int, int, str]): Audited timing-corpus identity.
        coarse_m (int): Coarse spatial tier, either zero or two.

    Returns:
        None.

    Raises:
        RuntimeError: Coverage, marker contracts, or timing corpus differs.
    """
    markers: list[Path] = sorted(root.glob("*/*/_success/slice_*_of_16.json"))
    if len(markers) != 80 * NUM_SLICES:
        raise RuntimeError("M4.8 hard-dev marker coverage changed")
    for marker_path in markers:
        marker: Mapping[str, object] = _mapping(
            json.loads(marker_path.read_text()), str(marker_path)
        )
        parts: tuple[str, ...] = marker_path.relative_to(root).parts
        tag: str = parts[0]
        dataset: str = parts[1]
        if (tag, dataset) not in pairs:
            raise RuntimeError(f"marker outside M4.8 launch roster: {marker_path}")
        matches: list[tuple[str, float]] = [
            (candidate, keep)
            for candidate in CELL_PINS
            for keep in (0.1, 0.2, 0.3, 0.4)
            if _cell_tag(candidate, keep, coarse_m) == tag
        ]
        if len(matches) != 1:
            raise RuntimeError(f"invalid M4.8 marker cell tag: {marker_path}")
        expected_cell: str
        expected_keep: float
        expected_cell, expected_keep = matches[0]
        pin: CellPin = CELL_PINS[expected_cell]
        expected_marker: dict[str, object] = {
            "schema_version": "m4.8-harddev-slice-success-v1",
            "cell": expected_cell,
            "cell_label": pin.label,
            "dataset": dataset,
            "task": DATASET_TASKS[dataset],
            "epoch": pin.epoch,
            "validation_ap": pin.validation_ap,
            "policy_sha256": pin.policy_sha256,
            "pin_manifest_sha256": PIN_MANIFEST_SHA256,
            "keep_ratio": expected_keep,
            "hard_dev": "v2-900",
            "hard_dev_manifest_sha256": "133065249648b17400065d942c64576c928322550751a70277e76a66c3d1eedb",
            "num_slices": NUM_SLICES,
            "source_snapshot": source_snapshot,
            "export_contract_sha256": exports.get(expected_cell),
        }
        if coarse_m == 2:
            expected_marker.update({"coarse_m": 2, "coarse_in_budget": False})
        if any(marker.get(key) != value for key, value in expected_marker.items()):
            raise RuntimeError(f"M4.8 marker contract changed: {marker_path}")
        slice_value: object = marker.get("slice_id")
        if isinstance(slice_value, bool) or not isinstance(slice_value, int):
            raise RuntimeError(f"invalid marker slice: {marker_path}")
        contract: dict[str, object] = {
            key: value
            for key, value in marker.items()
            if key not in {"slice_id", "hard_dev_plan_sha256", "files", "marker_sha256"}
        }
        validate_completion(
            root / tag / dataset,
            contract=contract,
            task=DATASET_TASKS[dataset],
            slice_id=slice_value,
            num_slices=NUM_SLICES,
        )
    timing_paths: list[Path] = sorted(root.glob("*/*/timings/slice_*_of_16.jsonl"))
    if _corpus_identity(root, timing_paths) != timing_corpus:
        raise RuntimeError("M4.8 hard-dev timing corpus changed")


def _native_tag(keep_ratio: float, coarse_m: int = 0) -> str:
    """Return the exact whole-frame native result-directory tag.

    Args:
        keep_ratio (float): Fixed top-k fraction.
        coarse_m (int): Always-kept coarse tier, either zero or two.

    Returns:
        str: Native best-AP cell tag.

    Raises:
        RuntimeError: The keep ratio is outside the four-point sweep.
    """
    if keep_ratio not in {0.1, 0.2, 0.3, 0.4} or coarse_m not in {0, 2}:
        raise RuntimeError(
            f"invalid native M4.8 operating point: {keep_ratio}/m={coarse_m}"
        )
    keep_tag: str = str(keep_ratio).replace(".", "p")
    coarse_tag: str = "" if coarse_m == 0 else "_m2"
    return f"naflex_ap_e006{coarse_tag}_k{keep_tag}"


def _load_native_launch(
    launch_plan: Path = NATIVE_LAUNCH_PLAN,
    launch_plan_sha256: str = NATIVE_LAUNCH_PLAN_SHA256,
    campaign: str = NATIVE_CAMPAIGN,
    coarse_m: int = 0,
) -> tuple[Mapping[str, object], set[tuple[str, str]]]:
    """Authenticate the completed one-cell native launch and AP pin.

    Args:
        launch_plan (Path): Frozen launch-plan path.
        launch_plan_sha256 (str): Expected launch-plan digest.
        campaign (str): Exact result campaign name.
        coarse_m (int): Always-kept coarse tier, either zero or two.

    Returns:
        tuple[Mapping[str, object], set[tuple[str, str]]]: Launch plan and exact
            tag/dataset roster.

    Raises:
        RuntimeError: Controller bytes, launch shape, or AP provenance differ.
    """
    if _sha256(launch_plan) != launch_plan_sha256:
        raise RuntimeError("native M4.8 launch plan changed")
    plan: Mapping[str, object] = _mapping(
        json.loads(launch_plan.read_text()), "native launch plan"
    )
    scripts_value: object = plan.get("scripts")
    if (
        plan.get("schema_version")
        != (
            "m4.8-native-harddev-launch-v1"
            if coarse_m == 0
            else "m4.8-native-harddev-launch-v2"
        )
        or plan.get("campaign") != campaign
        or plan.get("arrays") != 16
        or plan.get("qos") != "h200_shared"
        or plan.get("walltime") != "01:00:00"
        or not isinstance(scripts_value, list)
        or len(scripts_value) != 16
        or (coarse_m == 2 and plan.get("coarse_m") != 2)
        or (coarse_m == 2 and plan.get("coarse_in_budget") is not False)
    ):
        raise RuntimeError("native M4.8 launch contract changed")
    pin_path: Path = Path(str(plan.get("pin_manifest")))
    if (
        plan.get("pin_manifest_sha256") != NATIVE_PIN_MANIFEST_SHA256
        or _sha256(pin_path) != NATIVE_PIN_MANIFEST_SHA256
    ):
        raise RuntimeError("native M4.8 AP pin manifest changed")
    pin_manifest: Mapping[str, object] = _mapping(
        json.loads(pin_path.read_text()), "native pin manifest"
    )
    pin_values: object = pin_manifest.get("cells")
    if (
        pin_manifest.get("schema_version") != "m4.8-native-best-ap-stage2-pin-v1"
        or not isinstance(pin_values, list)
        or len(pin_values) != 1
    ):
        raise RuntimeError("native M4.8 AP pin contract changed")
    pin: Mapping[str, object] = _mapping(pin_values[0], "native pin")
    expected_pin: dict[str, object] = {
        "cell": "naflex",
        "epoch": NATIVE_PIN.epoch,
        "route": NATIVE_PIN.route,
        "position_mode": NATIVE_PIN.position_mode,
        "policy_sha256": NATIVE_PIN.policy_sha256,
        "run_contract_digest": NATIVE_PIN.run_contract_sha256,
        "macro_ap": NATIVE_PIN.validation_ap,
    }
    if any(pin.get(key) != value for key, value in expected_pin.items()):
        raise RuntimeError("native M4.8 AP pin provenance changed")
    pairs: set[tuple[str, str]] = set()
    for value in cast(list[object], scripts_value):
        row: Mapping[str, object] = _mapping(value, "native launch script")
        ratio_value: object = row.get("keep_ratio")
        if isinstance(ratio_value, bool) or not isinstance(ratio_value, (int, float)):
            raise RuntimeError("native M4.8 launch ratio changed")
        pairs.add((_native_tag(float(ratio_value), coarse_m), str(row.get("dataset"))))
    expected_pairs: set[tuple[str, str]] = {
        (_native_tag(ratio, coarse_m), dataset)
        for ratio in (0.1, 0.2, 0.3, 0.4)
        for dataset in DATASET_TASKS
    }
    if pairs != expected_pairs:
        raise RuntimeError("native M4.8 launch roster changed")
    return plan, pairs


def _authenticate_native_export() -> str:
    """Authenticate the whole-frame native Stage-2 best-AP export.

    Returns:
        str: Exact export-contract digest.

    Raises:
        RuntimeError: Export bytes, schema, or checkpoint provenance differ.
    """
    export_dir: Path = (
        results_dir("M4.1_pruner_pretrain") / NATIVE_EXPORT_NAMESPACE / "naflex"
    )
    contract_path: Path = export_dir / "contract.json"
    digest: str = _sha256(contract_path)
    contract: Mapping[str, object] = _mapping(
        json.loads(contract_path.read_text()), "native export contract"
    )
    complete: Mapping[str, object] = _mapping(
        json.loads((export_dir / "complete.json").read_text()),
        "native export completion",
    )
    provenance: Mapping[str, object] = _mapping(
        contract.get("provenance"), "native export provenance"
    )
    expected: dict[str, object] = {
        "route": NATIVE_PIN.route,
        "source_stage": 2,
        "stage2_checkpoint": "epoch_006",
        "stage2_epoch": NATIVE_PIN.epoch,
        "stage2_policy_sha256": NATIVE_PIN.policy_sha256,
        "stage2_run_contract_digest": NATIVE_PIN.run_contract_sha256,
        "selection_metric": "val/macro_ap",
        "stage2_validation_macro_ap": NATIVE_PIN.validation_ap,
    }
    if (
        digest != NATIVE_EXPORT_CONTRACT_SHA256
        or contract.get("schema_version") != NATIVE_PIN.export_schema
        or dict(complete)
        != {
            "schema_version": NATIVE_PIN.export_schema,
            "contract_sha256": digest,
        }
        or any(provenance.get(key) != value for key, value in expected.items())
    ):
        raise RuntimeError("native M4.8 export contract changed")
    return digest


def _authenticate_native_results(
    root: Path,
    pairs: set[tuple[str, str]],
    export_digest: str,
    source_snapshot: object,
    timing_corpus: tuple[int, int, str] = NATIVE_TIMING_CORPUS,
    coarse_m: int = 0,
) -> None:
    """Authenticate every native result, marker, and timing row.

    Args:
        root (Path): Completed native campaign root.
        pairs (set[tuple[str, str]]): Exact tag/dataset roster.
        export_digest (str): Authenticated export-contract digest.
        source_snapshot (object): Launch snapshot identity.
        timing_corpus (tuple[int, int, str]): Frozen timing-corpus identity.
        coarse_m (int): Always-kept coarse tier, either zero or two.

    Returns:
        None.

    Raises:
        RuntimeError: Coverage or any marker/timing contract differs.
    """
    markers: list[Path] = sorted(root.glob("*/*/_success/slice_*_of_16.json"))
    if len(markers) != 16 * NUM_SLICES:
        raise RuntimeError("native M4.8 marker coverage changed")
    ratio_by_tag: dict[str, float] = {
        _native_tag(ratio, coarse_m): ratio for ratio in (0.1, 0.2, 0.3, 0.4)
    }
    for marker_path in markers:
        marker: Mapping[str, object] = _mapping(
            json.loads(marker_path.read_text()), str(marker_path)
        )
        parts: tuple[str, ...] = marker_path.relative_to(root).parts
        tag: str = parts[0]
        dataset: str = parts[1]
        if (tag, dataset) not in pairs or tag not in ratio_by_tag:
            raise RuntimeError(f"marker outside native M4.8 roster: {marker_path}")
        expected: dict[str, object] = {
            "schema_version": "m4.8-harddev-slice-success-v1",
            "cell": "naflex",
            "cell_label": "NaFlex native (half-resolution whole frame)",
            "dataset": dataset,
            "task": DATASET_TASKS[dataset],
            "epoch": NATIVE_PIN.epoch,
            "validation_ap": NATIVE_PIN.validation_ap,
            "policy_sha256": NATIVE_PIN.policy_sha256,
            "checkpoint_sha256": NATIVE_PIN.policy_sha256,
            "pin_manifest_sha256": NATIVE_PIN_MANIFEST_SHA256,
            "keep_ratio": ratio_by_tag[tag],
            "hard_dev": "v2-900",
            "hard_dev_manifest_sha256": "133065249648b17400065d942c64576c928322550751a70277e76a66c3d1eedb",
            "num_slices": NUM_SLICES,
            "source_snapshot": source_snapshot,
            "export_contract_sha256": export_digest,
        }
        if coarse_m == 2:
            expected.update({"coarse_m": 2, "coarse_in_budget": False})
        if any(marker.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"native M4.8 marker contract changed: {marker_path}")
        slice_value: object = marker.get("slice_id")
        if isinstance(slice_value, bool) or not isinstance(slice_value, int):
            raise RuntimeError(f"invalid native M4.8 marker slice: {marker_path}")
        contract: dict[str, object] = {
            key: value
            for key, value in marker.items()
            if key not in {"slice_id", "hard_dev_plan_sha256", "files", "marker_sha256"}
        }
        validate_completion(
            root / tag / dataset,
            contract=contract,
            task=DATASET_TASKS[dataset],
            slice_id=slice_value,
            num_slices=NUM_SLICES,
        )
    timing_paths: list[Path] = sorted(root.glob("*/*/timings/slice_*_of_16.jsonl"))
    if _corpus_identity(root, timing_paths) != timing_corpus:
        raise RuntimeError("native M4.8 timing corpus changed")


def _query_aggregate_rows(
    root: Path, *, expected_points: int
) -> list[tuple[object, ...]]:
    """Query policy-by-dataset scores and token counts once with DuckDB.

    Args:
        root (Path): Campaign result root.
        expected_points (int): Exact policy-by-dataset row count.

    Returns:
        list[tuple[object, ...]]: Raw aggregate rows.

    Raises:
        RuntimeError: Aggregate cardinality differs.
    """
    result_patterns: list[str] = [
        str(root / "*" / "videomme" / "videomme_slice_*_of_16.json"),
        str(root / "*" / "longvideobench" / "longvideobench_val_v_slice_*_of_16.json"),
        str(root / "*" / "hlvid" / "hlvid_slice_*_of_16.json"),
        str(root / "*" / "mvbench" / "mvbench_*_slice_*_of_16.json"),
    ]
    timing_patterns: list[str] = [
        str(root / "*" / dataset / "timings" / "*.jsonl") for dataset in DATASET_TASKS
    ]
    quote: Any = lambda value: "'" + value.replace("'", "''") + "'"
    result_sql: str = ", ".join(quote(value) for value in result_patterns)
    timing_sql: str = ", ".join(quote(value) for value in timing_patterns)
    root_sql: str = str(root).replace("'", "''")
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    rows: list[tuple[object, ...]] = connection.execute(f"""
        WITH result_rows AS (
          SELECT regexp_extract(filename, '{root_sql}/([^/]+)/', 1) cell,
                 regexp_extract(filename, '{root_sql}/[^/]+/([^/]+)/', 1) dataset, log
          FROM read_json([{result_sql}], columns={{'logs':'JSON[]'}}, filename=true), unnest(logs) item(log)
        ), scores AS (
          SELECT cell, dataset, CASE
            WHEN dataset='videomme' THEN upper(trim(json_extract_string(log,'$.videomme_percetion_score.pred_answer')))=upper(trim(json_extract_string(log,'$.videomme_percetion_score.answer')))
            WHEN dataset='longvideobench' THEN upper(trim(json_extract_string(log,'$.lvb_acc.parsed_pred')))=upper(trim(json_extract_string(log,'$.lvb_acc.answer')))
            WHEN dataset='hlvid' THEN try_cast(json_extract_string(log,'$.hlvid_accuracy.correct') AS INTEGER)=1
            ELSE try_cast(json_extract_string(log,'$.mvbench_accuracy.score') AS INTEGER)=1 END correct
          FROM result_rows
        ), score_cells AS (
          SELECT cell,dataset,count(*)::BIGINT selected_rows,count(correct)::BIGINT scored_rows,sum(correct::INTEGER)::BIGINT correct_rows FROM scores GROUP BY ALL
        ), timing_rows AS (
          SELECT regexp_extract(filename, '{root_sql}/([^/]+)/', 1) cell,
                 regexp_extract(filename, '{root_sql}/[^/]+/([^/]+)/', 1) dataset,
                 try_cast(json_extract_string(json,'$.mr_total_tokens_count') AS DOUBLE) visual_tokens
          FROM read_json_objects([{timing_sql}], format='newline_delimited', filename=true)
        ), token_cells AS (
          SELECT cell,dataset,count(visual_tokens)::BIGINT token_rows,avg(visual_tokens)::DOUBLE mean_visual_tokens FROM timing_rows GROUP BY ALL
        )
        SELECT s.cell,s.dataset,s.selected_rows,s.scored_rows,s.correct_rows,t.token_rows,t.mean_visual_tokens
        FROM score_cells s JOIN token_cells t USING(cell,dataset) ORDER BY s.cell,s.dataset
    """).fetchall()
    if len(rows) != expected_points:
        raise RuntimeError(f"M4.8 hard-dev aggregate count changed: {len(rows)}")
    return rows


def _aggregate(root: Path, coarse_m: int = 0) -> list[HardDevAggregate]:
    """Aggregate the five-cell AP sweep into report-ready points.

    Args:
        root (Path): Campaign result root.
        coarse_m (int): Coarse spatial tier, either zero or two.

    Returns:
        list[HardDevAggregate]: Eighty report-ready points.

    Raises:
        RuntimeError: Aggregate or per-benchmark coverage differs.
    """
    rows: list[tuple[object, ...]] = _query_aggregate_rows(root, expected_points=80)
    expected_rows: dict[str, int] = {
        "videomme": 256,
        "longvideobench": 256,
        "hlvid": 132,
        "mvbench": 256,
    }
    output: list[HardDevAggregate] = []
    for row in rows:
        tag: str = str(row[0])
        dataset: str = str(row[1])
        selected: int = int(cast(int, row[2]))
        scored: int = int(cast(int, row[3]))
        correct: int = int(cast(int, row[4]))
        token_rows: int = int(cast(int, row[5]))
        tokens: float = float(cast(float, row[6]))
        if (
            selected != expected_rows[dataset]
            or scored != selected
            or token_rows != selected
        ):
            raise RuntimeError(f"M4.8 hard-dev row coverage changed: {tag}/{dataset}")
        matches: list[tuple[str, float]] = [
            (cell, keep)
            for cell in CELL_PINS
            for keep in (0.1, 0.2, 0.3, 0.4)
            if _cell_tag(cell, keep, coarse_m) == tag
        ]
        if len(matches) != 1:
            raise RuntimeError(f"unknown M4.8 aggregate cell: {tag}")
        cell, keep_ratio = matches[0]
        pin: CellPin = CELL_PINS[cell]
        output.append(
            HardDevAggregate(
                "m48_best_ap",
                "M4.1 Pruner",
                f"M4.8 best AP · {pin.label} · m={coarse_m}",
                tag,
                DATASET_TASKS[dataset],
                100.0 * correct / scored,
                100.0 * correct / selected,
                tokens,
                selected,
                scored,
                token_rows,
                pin.epoch,
                keep_ratio,
            )
        )
    return output


def _aggregate_native(root: Path, coarse_m: int = 0) -> list[HardDevAggregate]:
    """Aggregate the whole-frame native AP winner into report points.

    Args:
        root (Path): Completed native campaign root.
        coarse_m (int): Always-kept coarse tier, either zero or two.

    Returns:
        list[HardDevAggregate]: Sixteen points: four keeps by four tasks.

    Raises:
        RuntimeError: Aggregate identity or row coverage differs.
    """
    rows: list[tuple[object, ...]] = _query_aggregate_rows(root, expected_points=16)
    expected_rows: dict[str, int] = {
        "videomme": 256,
        "longvideobench": 256,
        "hlvid": 132,
        "mvbench": 256,
    }
    output: list[HardDevAggregate] = []
    for row in rows:
        tag: str = str(row[0])
        dataset: str = str(row[1])
        selected: int = int(cast(int, row[2]))
        scored: int = int(cast(int, row[3]))
        correct: int = int(cast(int, row[4]))
        token_rows: int = int(cast(int, row[5]))
        tokens: float = float(cast(float, row[6]))
        matches: list[float] = [
            ratio
            for ratio in (0.1, 0.2, 0.3, 0.4)
            if _native_tag(ratio, coarse_m) == tag
        ]
        if (
            len(matches) != 1
            or selected != expected_rows[dataset]
            or scored != selected
            or token_rows != selected
        ):
            raise RuntimeError(f"native M4.8 aggregate changed: {tag}/{dataset}")
        keep_ratio: float = matches[0]
        output.append(
            HardDevAggregate(
                "m48_best_ap_native",
                "M4.1 Pruner",
                f"M4.8 best AP · NaFlex whole-frame · m={coarse_m}",
                tag,
                DATASET_TASKS[dataset],
                100.0 * correct / scored,
                100.0 * correct / selected,
                tokens,
                selected,
                scored,
                token_rows,
                NATIVE_PIN.epoch,
                keep_ratio,
            )
        )
    return output


def load_harddev_source() -> list[HardDevAggregate]:
    """Load authenticated tiled M4.8 best-AP points with and without coarse tier.

    Returns:
        list[HardDevAggregate]: 160 points: two coarse settings, five cells,
            four keeps, and four tasks.

    Raises:
        RuntimeError: Any launch, pin, export, result, timing, or coverage contract changed.
    """
    exports: dict[str, str] = _authenticate_exports()
    output: list[HardDevAggregate] = []
    campaigns: tuple[tuple[str, Path, str, tuple[int, int, str], int], ...] = (
        (CAMPAIGN, LAUNCH_PLAN, LAUNCH_PLAN_SHA256, TIMING_CORPUS, 0),
        (
            COARSE_CAMPAIGN,
            COARSE_LAUNCH_PLAN,
            COARSE_LAUNCH_PLAN_SHA256,
            COARSE_TIMING_CORPUS,
            2,
        ),
    )
    for campaign, launch_plan, launch_digest, timing_corpus, coarse_m in campaigns:
        plan: Mapping[str, object]
        pairs: set[tuple[str, str]]
        plan, pairs = _load_launch(launch_plan, launch_digest, campaign, coarse_m)
        root: Path = results_dir("M4.8_best_ap_hard_dev") / campaign
        _authenticate_results(
            root,
            pairs,
            exports,
            plan.get("source_snapshot"),
            timing_corpus,
            coarse_m,
        )
        output.extend(_aggregate(root, coarse_m))
    return output


def load_native_harddev_source() -> list[HardDevAggregate]:
    """Load the authenticated whole-frame NaFlex best-AP sweep.

    Returns:
        list[HardDevAggregate]: Thirty-two points: two coarse settings, four
            keeps, and four tasks.

    Raises:
        RuntimeError: Launch, pin, export, result, timing, or coverage changed.
    """
    export_digest: str = _authenticate_native_export()
    output: list[HardDevAggregate] = []
    campaigns: tuple[tuple[str, Path, str, tuple[int, int, str], int], ...] = (
        (
            NATIVE_CAMPAIGN,
            NATIVE_LAUNCH_PLAN,
            NATIVE_LAUNCH_PLAN_SHA256,
            NATIVE_TIMING_CORPUS,
            0,
        ),
        (
            NATIVE_COARSE_CAMPAIGN,
            NATIVE_COARSE_LAUNCH_PLAN,
            NATIVE_COARSE_LAUNCH_PLAN_SHA256,
            NATIVE_COARSE_TIMING_CORPUS,
            2,
        ),
    )
    for campaign, launch_plan, launch_digest, timing_corpus, coarse_m in campaigns:
        plan: Mapping[str, object]
        pairs: set[tuple[str, str]]
        plan, pairs = _load_native_launch(
            launch_plan, launch_digest, campaign, coarse_m
        )
        root: Path = results_dir("M4.8_best_ap_hard_dev") / campaign
        _authenticate_native_results(
            root,
            pairs,
            export_digest,
            plan.get("source_snapshot"),
            timing_corpus,
            coarse_m,
        )
        output.extend(_aggregate_native(root, coarse_m))
    return output
