# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Command-line entrypoint for M4.0 data discovery and artifact utilities."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import cast, Sequence

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from m40_data.config import (  # noqa: E402
    BuildConfig,
    CORPUS_SCHEMA_VERSION,
    M40_NATIVE_MULTISCALE_CORPUS_DIRNAME,
    NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    SUPPORTED_CORPUS_SCHEMA_VERSIONS,
)
from m40_data.download import install_bdd100k  # noqa: E402
from m40_data.inventory import DatasetLayout, discover_datasets, inventory  # noqa: E402
from m40_data.neighbors import HardNeighborMap, validate_neighbor_artifact  # noqa: E402
from m40_data.pipeline import build_corpus  # noqa: E402
from m40_data.posthoc_audit import (  # noqa: E402
    publish_posthoc_audit,
    validate_reconstructed_sources,
    verify_posthoc_audit,
    write_signoff,
)
from m40_data.publish import verify_manifest  # noqa: E402
from m40_data.sources import load_canonical_sources  # noqa: E402
from m40_data.taxonomy import NltkWordNetGraph  # noqa: E402
from stove.paths import datasets_root, logs_dir, results_dir  # noqa: E402
from stove.progress import report  # noqa: E402

EXPERIMENT: str = "M4.0_pruner_pretrain_data"

# Complete aligned tile canvases publish a new immutable revision.
DEFAULT_CORPUS_DIRNAME: str = "corpus_v4"
# Audit output is digest-bound to v4 and cannot overwrite an earlier audit.
DEFAULT_AUDIT_DIRNAME: str = "corpus_v4_audit_v3"
# Native-multiscale publication is opt-in and cannot overwrite corpus v4.
NATIVE_MULTISCALE_AUDIT_DIRNAME: str = "corpus_v5_native_multiscale_audit_v3"
# Pixel identities authenticate inputs, so all corpus revisions may reuse them.
SOURCE_IDENTITY_CACHE_DIRNAME: str = "source_identities_v1"


def _default_corpus_dir(schema_version: str = CORPUS_SCHEMA_VERSION) -> Path:
    """Resolve the corrected corpus output lazily through ``STOVE_ARTIFACTS``.

    Args:
        schema_version (str): Requested corpus schema.

    Returns:
        Path: Default immutable corrected-corpus directory.
    """
    dirname: str = (
        M40_NATIVE_MULTISCALE_CORPUS_DIRNAME
        if schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION
        else DEFAULT_CORPUS_DIRNAME
    )
    return results_dir(EXPERIMENT) / dirname


def _default_audit_dir(schema_version: str = CORPUS_SCHEMA_VERSION) -> Path:
    """Resolve the corrected corpus audit output lazily.

    Args:
        schema_version (str): Requested corpus schema.

    Returns:
        Path: Default digest-bound audit directory.
    """
    dirname: str = (
        NATIVE_MULTISCALE_AUDIT_DIRNAME
        if schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION
        else DEFAULT_AUDIT_DIRNAME
    )
    return results_dir(EXPERIMENT) / dirname


def _default_identity_cache(output: Path) -> Path:
    """Place reusable authenticated source identities beside an output.

    The cache records source stat metadata and decoded-pixel work digests, so
    reusing ``source_identities_v1`` does not couple the corrected corpus to
    the old corpus schema or taxonomy. A stale or changed source is decoded
    again by the cache implementation.

    Args:
        output (Path): Corpus or audit output directory.

    Returns:
        Path: Shared restart-safe source-identity cache directory.
    """
    return output.parent / SOURCE_IDENTITY_CACHE_DIRNAME


def _atomic_json(path: Path, value: object) -> None:
    """Write compact JSON through an atomic sibling rename.

    Args:
        path (Path): Final output path.
        value (object): JSON-compatible object.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_neighbor_input(
    path: Path,
) -> tuple[dict[str, object], dict[str, object], str]:
    """Read one neighbor artifact and derive its exact corpus-bound identity.

    The complete ranking can be large, so the corpus manifest stores its file
    digest plus the compact non-ranking metadata. Both are checked before an
    existing corpus is reused, preventing a new neighbor policy from silently
    inheriting an older corpus that happens to share the same BuildConfig.

    Args:
        path (Path): Neighbor JSON supplied to the build command.

    Returns:
        tuple[dict[str, object], dict[str, object], str]: Parsed artifact,
            compact metadata excluding rankings, and exact file SHA-256.

    Raises:
        RuntimeError: The artifact is absent, malformed, or not a JSON object.
    """
    try:
        payload: bytes = path.read_bytes()
        value: object = json.loads(payload)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read hard-neighbor artifact: {path}") from error
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise RuntimeError("hard-neighbor artifact must be a string-keyed object")
    artifact: dict[str, object] = cast(dict[str, object], value)
    metadata: dict[str, object] = {
        key: field for key, field in artifact.items() if key != "neighbors"
    }
    return artifact, metadata, sha256(payload).hexdigest()


def _logger() -> logging.Logger:
    """Create the required file-backed experiment logger.

    Returns:
        logging.Logger: Configured logger.
    """
    directory: Path = logs_dir(EXPERIMENT)
    directory.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = logging.getLogger("m40")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler: logging.FileHandler = logging.FileHandler(directory / "main.log")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    return logger


def _search_roots(raw_roots: Sequence[str]) -> tuple[Path, ...]:
    """Resolve explicit roots or the generic configured/default roots.

    Args:
        raw_roots (Sequence[str]): CLI root strings.

    Returns:
        tuple[Path, ...]: Ordered unique paths.
    """
    roots: list[Path] = [Path(value) for value in raw_roots]
    if not roots:
        roots.extend((datasets_root(), Path("/datasets")))
    return tuple(dict.fromkeys(path.resolve() for path in roots))


def _positive_int(raw: str) -> int:
    """Parse one strictly positive command-line integer.

    Args:
        raw (str): Argument text.

    Returns:
        int: Parsed positive integer.

    Raises:
        argparse.ArgumentTypeError: The value is not a positive integer.
    """
    try:
        value: int = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from error
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory_parser: argparse.ArgumentParser = subparsers.add_parser(
        "inventory", help="Locate and count all four source datasets."
    )
    inventory_parser.add_argument("--search-root", action="append", default=[])
    inventory_parser.add_argument("--output", type=Path)
    download_parser: argparse.ArgumentParser = subparsers.add_parser(
        "download-bdd100k", help="Resume and install official BDD100K 10K data."
    )
    download_parser.add_argument("--target", type=Path)
    download_parser.add_argument("--download-dir", type=Path)
    verify_parser: argparse.ArgumentParser = subparsers.add_parser(
        "verify", help="Verify a published M4.0 manifest and every shard digest."
    )
    verify_parser.add_argument("corpus_dir", type=Path)
    verify_parser.add_argument(
        "--required-schema",
        choices=sorted(SUPPORTED_CORPUS_SCHEMA_VERSIONS),
        help="fail unless the manifest has this exact supported schema",
    )
    build_parser: argparse.ArgumentParser = subparsers.add_parser(
        "build", help="Build the complete four-source corpus."
    )
    build_parser.add_argument("--search-root", action="append", default=[])
    build_parser.add_argument("--output", type=Path)
    build_parser.add_argument("--neighbors", type=Path, required=True)
    build_parser.add_argument(
        "--required-schema",
        choices=sorted(SUPPORTED_CORPUS_SCHEMA_VERSIONS),
        default=CORPUS_SCHEMA_VERSION,
        help="exact supported schema required for build/reuse",
    )
    build_parser.add_argument("--train-prompts", type=int, default=500_000)
    build_parser.add_argument("--val-prompts", type=int, default=50_000)
    build_parser.add_argument("--naflex-patch-cap", type=int, default=3_600)
    build_parser.add_argument(
        "--source-workers",
        type=_positive_int,
        default=1,
        help="processes for decoded-pixel SHA/thumbnail/pHash inspection",
    )
    build_parser.add_argument(
        "--identity-cache",
        type=Path,
        help="restart-safe cache root (default: beside the corpus output)",
    )
    audit_parser: argparse.ArgumentParser = subparsers.add_parser(
        "audit", help="Publish a digest-bound audit beside an immutable corpus."
    )
    audit_parser.add_argument("--corpus", type=Path)
    audit_parser.add_argument("--output", type=Path)
    audit_parser.add_argument(
        "--required-schema",
        choices=sorted(SUPPORTED_CORPUS_SCHEMA_VERSIONS),
        help="fail unless the audited corpus has this exact schema",
    )
    audit_parser.add_argument("--search-root", action="append", default=[])
    audit_parser.add_argument("--source-workers", type=_positive_int, default=1)
    audit_parser.add_argument(
        "--identity-cache",
        type=Path,
        help="restart-safe audit-only source identity cache",
    )
    signoff_parser: argparse.ArgumentParser = subparsers.add_parser(
        "signoff", help="Record human review of one exact posthoc audit."
    )
    signoff_parser.add_argument("--corpus", type=Path)
    signoff_parser.add_argument("--audit-dir", type=Path)
    signoff_parser.add_argument("--output", type=Path)
    signoff_parser.add_argument(
        "--decision", required=True, choices=("approved", "rejected")
    )
    signoff_parser.add_argument("--reviewer", required=True)
    signoff_parser.add_argument("--notes", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one M4.0 utility command.

    Args:
        argv (Sequence[str] | None): Optional argument vector for tests.

    Returns:
        int: Process exit status.
    """
    arguments: argparse.Namespace = _build_parser().parse_args(argv)
    logger: logging.Logger = _logger()
    report(0.0)
    if arguments.command == "inventory":
        roots: tuple[Path, ...] = _search_roots(arguments.search_root)
        result: dict[str, object] = inventory(discover_datasets(roots))
        output: Path = arguments.output or results_dir(EXPERIMENT) / "inventory.json"
        _atomic_json(output, result)
        logger.info("inventory written to %s; complete=%s", output, result["complete"])
        report(100.0, progress_total=(4, 4))
        return 0 if bool(result["complete"]) else 2
    if arguments.command == "download-bdd100k":
        target: Path = arguments.target or datasets_root() / "bdd100k"
        download_dir: Path = (
            arguments.download_dir or target.parent / "_downloads" / "bdd100k"
        )
        installed: Path = install_bdd100k(target, download_dir)
        logger.info("BDD100K installed at %s", installed)
        report(100.0, progress_total=(3, 3))
        return 0
    if arguments.command == "verify":
        manifest: dict[str, object] = verify_manifest(
            arguments.corpus_dir,
            required_schema=arguments.required_schema,
        )
        files: object = manifest.get("files", [])
        file_count: int = len(files) if isinstance(files, list) else 0
        logger.info(
            "verified %s with %d files",
            arguments.corpus_dir,
            file_count,
        )
        report(100.0)
        return 0
    if arguments.command == "audit":
        requested_schema: str = arguments.required_schema or CORPUS_SCHEMA_VERSION
        corpus: Path = arguments.corpus or _default_corpus_dir(requested_schema)
        output: Path = arguments.output or _default_audit_dir(requested_schema)
        manifest: dict[str, object] = verify_manifest(
            corpus,
            required_schema=arguments.required_schema,
        )
        if (output / "audit_manifest.json").is_file():
            verify_posthoc_audit(corpus, output)
            logger.info("verified existing posthoc audit at %s; skipping", output)
            report(100.0, progress_total=(4, 4))
            return 0
        report(5.0, progress_total=(1, 4))
        roots: tuple[Path, ...] = _search_roots(arguments.search_root)
        layout: DatasetLayout = discover_datasets(roots)
        current_inventory: dict[str, object] = inventory(layout)
        if not bool(current_inventory["complete"]):
            logger.error("cannot audit overlays: dataset inventory is incomplete")
            return 2
        audit_identity_cache: Path = arguments.identity_cache or (
            _default_identity_cache(output)
        )
        images, _taxonomy, source_audit = load_canonical_sources(
            layout,
            NltkWordNetGraph(),
            source_workers=arguments.source_workers,
            identity_cache_dir=audit_identity_cache,
        )
        validate_reconstructed_sources(manifest, current_inventory, source_audit)
        report(65.0, progress_total=(2, 4))
        audit_manifest_path: Path = publish_posthoc_audit(corpus, output, images)
        logger.info("published digest-bound posthoc audit at %s", audit_manifest_path)
        report(100.0, progress_total=(4, 4))
        return 0
    if arguments.command == "signoff":
        corpus = arguments.corpus or _default_corpus_dir()
        audit_dir: Path = arguments.audit_dir or _default_audit_dir()
        signoff_output: Path = arguments.output or audit_dir.with_name(
            f"{audit_dir.name}.signoff.json"
        )
        written: Path = write_signoff(
            corpus,
            audit_dir,
            signoff_output,
            decision=arguments.decision,
            reviewer=arguments.reviewer,
            notes=arguments.notes,
        )
        logger.info("recorded M4.0 audit signoff at %s", written)
        report(100.0, progress_total=(1, 1))
        return 0
    if arguments.command == "build":
        output: Path = arguments.output or _default_corpus_dir(
            arguments.required_schema
        )
        config: BuildConfig = BuildConfig(
            train_prompts=arguments.train_prompts,
            val_prompts=arguments.val_prompts,
            naflex_patch_cap=arguments.naflex_patch_cap,
            schema_version=arguments.required_schema,
        )
        if (output / "manifest.json").is_file():
            existing_manifest: dict[str, object] = verify_manifest(
                output,
                required_schema=arguments.required_schema,
            )
            if existing_manifest.get("config") != asdict(config):
                raise RuntimeError(
                    "existing corpus build config does not match the requested "
                    f"configuration: {output}"
                )
            raw_neighbors: dict[str, object]
            neighbor_metadata: dict[str, object]
            neighbor_digest: str
            raw_neighbors, neighbor_metadata, neighbor_digest = _load_neighbor_input(
                arguments.neighbors
            )
            del raw_neighbors
            existing_sources: object = existing_manifest.get("sources")
            if not isinstance(existing_sources, dict):
                raise RuntimeError("existing corpus lacks source identity metadata")
            sources: dict[str, object] = cast(dict[str, object], existing_sources)
            if (
                sources.get("hard_neighbor_metadata") != neighbor_metadata
                or sources.get("hard_neighbor_sha256") != neighbor_digest
            ):
                raise RuntimeError(
                    "existing corpus hard-neighbor identity does not match the "
                    f"requested artifact: {output}"
                )
            logger.info(
                "verified existing completed corpus at %s; skipping rebuild", output
            )
            report(100.0, progress_total=(5, 5))
            return 0
        roots = _search_roots(arguments.search_root)
        layout = discover_datasets(roots)
        source_inventory: dict[str, object] = inventory(layout)
        if not bool(source_inventory["complete"]):
            logger.error("cannot build: dataset inventory is incomplete")
            return 2
        report(5.0, progress_total=(1, 5))
        identity_cache: Path = arguments.identity_cache or _default_identity_cache(
            output
        )
        images, taxonomy, source_audit = load_canonical_sources(
            layout,
            NltkWordNetGraph(),
            source_workers=arguments.source_workers,
            identity_cache_dir=identity_cache,
        )
        report(45.0, progress_total=(2, 5))
        raw_neighbors: dict[str, object]
        neighbor_metadata: dict[str, object]
        neighbor_digest: str
        raw_neighbors, neighbor_metadata, neighbor_digest = _load_neighbor_input(
            arguments.neighbors
        )
        hard_neighbors: HardNeighborMap = validate_neighbor_artifact(
            raw_neighbors,
            taxonomy,
        )
        manifest_path: Path = build_corpus(
            output,
            images,
            taxonomy,
            hard_neighbors,
            config,
            {
                "inventory": source_inventory,
                "source_audit": source_audit,
                "hard_neighbor_metadata": neighbor_metadata,
                "hard_neighbor_sha256": neighbor_digest,
            },
        )
        verify_manifest(output, required_schema=arguments.required_schema)
        logger.info("published corpus manifest at %s", manifest_path)
        report(100.0, progress_total=(5, 5))
        return 0
    raise AssertionError(f"unknown command: {arguments.command}")


if __name__ == "__main__":
    raise SystemExit(main())
