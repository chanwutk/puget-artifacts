# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Restart-safe acquisition of the public BDD100K 10K segmentation release."""

from __future__ import annotations

import json
import os
import subprocess
import zipfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath

from .inventory import BDD_EXPECTED_SPLIT_COUNTS, BddSplitInventory, inspect_bdd_split


@dataclass(frozen=True, slots=True)
class DownloadSpec:
    """Pinned public source archive metadata.

    Attributes:
        filename (str): Local archive basename.
        url (str): Official public mirror URL.
        expected_bytes (int): HTTP content length pinned during planning.
        etag (str): HTTP entity tag pinned during planning.
    """

    filename: str
    url: str
    expected_bytes: int
    etag: str


BDD_ARCHIVES: tuple[DownloadSpec, ...] = (
    DownloadSpec(
        "bdd100k_images_10k.zip",
        "http://dl.yf.io/bdd100k/bdd100k_images_10k.zip",
        1_103_797_977,
        '"67a4eb06-41ca9ed9"',
    ),
    DownloadSpec(
        "bdd100k_seg_maps.zip",
        "http://dl.yf.io/bdd100k/bdd100k_seg_maps.zip",
        167_867_229,
        '"67a4eb18-a01735d"',
    ),
    DownloadSpec(
        "LICENSE.txt",
        "http://dl.yf.io/bdd100k/LICENSE.txt",
        1_594,
        '"620fdeee-63a"',
    ),
)


def _validate_existing_install(target: Path) -> None:
    """Validate the completion marker for an already published install.

    Args:
        target (Path): Existing final BDD100K directory.

    Returns:
        None.

    Raises:
        FileExistsError: The directory is not a completed install produced by
            this downloader.
    """
    marker: Path = target / "SOURCE.json"
    try:
        value: object = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not isinstance(value.get("files"), list):
            raise TypeError("malformed source marker")
        rows: list[object] = value["files"]
        by_name: dict[str, dict[str, object]] = {
            str(row.get("filename")): row for row in rows if isinstance(row, dict)
        }
    except (OSError, TypeError, ValueError) as error:
        raise FileExistsError(
            f"refusing to reuse incomplete/unrecognized BDD100K data: {target}"
        ) from error
    expected: set[str] = {spec.filename for spec in BDD_ARCHIVES}
    if set(by_name) != expected:
        raise FileExistsError(
            f"existing BDD100K source marker has wrong archive set: {target}"
        )
    for spec in BDD_ARCHIVES:
        row: dict[str, object] = by_name[spec.filename]
        digest: object = row.get("sha256")
        if (
            row.get("url") != spec.url
            or row.get("expected_bytes") != spec.expected_bytes
            or row.get("etag") != spec.etag
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise FileExistsError(
                f"existing BDD100K source marker is stale for {spec.filename}"
            )
    for split in ("train", "val"):
        inspected: BddSplitInventory = inspect_bdd_split(target, split)
        expected_count: int = BDD_EXPECTED_SPLIT_COUNTS[split]
        if (
            len(inspected.images) != expected_count
            or len(inspected.masks) != expected_count
            or len(inspected.pairs) != expected_count
            or inspected.images_without_masks
            or inspected.masks_without_images
        ):
            raise FileExistsError(
                f"existing BDD100K install has an incomplete {split} semantic "
                f"split: images={len(inspected.images)}, masks={len(inspected.masks)}, "
                f"pairs={len(inspected.pairs)}, expected={expected_count}, "
                f"images_without_masks={len(inspected.images_without_masks)}, "
                f"masks_without_images={len(inspected.masks_without_images)}"
            )


def _digest(path: Path) -> str:
    """Compute a source archive digest.

    Args:
        path (Path): Archive path.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            block: bytes = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download_archive(spec: DownloadSpec, download_dir: Path) -> tuple[Path, str]:
    """Resume one archive into a partial file, validate size, then rename.

    Args:
        spec (DownloadSpec): Pinned URL and response metadata.
        download_dir (Path): Persistent archive directory.

    Returns:
        tuple[Path, str]: Final archive path and computed SHA-256.

    Raises:
        RuntimeError: Curl fails or the final byte size differs.
    """
    download_dir.mkdir(parents=True, exist_ok=True)
    final: Path = download_dir / spec.filename
    partial: Path = download_dir / f"{spec.filename}.partial"
    if not final.exists():
        command: list[str] = [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "8",
            "--retry-all-errors",
            "--continue-at",
            "-",
            "--output",
            str(partial),
            spec.url,
        ]
        subprocess.run(command, check=True)
        if partial.stat().st_size != spec.expected_bytes:
            raise RuntimeError(
                f"{spec.filename}: expected {spec.expected_bytes} bytes, "
                f"received {partial.stat().st_size}"
            )
        # The final path is never overwritten; a concurrent publisher wins.
        if final.exists():
            raise FileExistsError(f"archive appeared concurrently: {final}")
        partial.rename(final)
    if final.stat().st_size != spec.expected_bytes:
        raise RuntimeError(f"pre-existing archive has wrong size: {final}")
    return final, _digest(final)


def _safe_extract(archive: Path, destination: Path) -> None:
    """Extract a zip while rejecting absolute and parent-traversal members.

    Args:
        archive (Path): Validated source archive.
        destination (Path): Fresh staging directory.

    Returns:
        None.

    Raises:
        ValueError: An archive member could escape the destination.
    """
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            relative: PurePosixPath = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe archive member: {member.filename}")
        bundle.extractall(destination)


def install_bdd100k(target: Path, download_dir: Path) -> Path:
    """Download and atomically publish the official BDD100K 10K subset.

    Args:
        target (Path): Final dataset directory, which must not exist.
        download_dir (Path): Persistent resumable archive directory.

    Returns:
        Path: Published dataset root.

    Raises:
        FileExistsError: Target or staging directory already exists.
        RuntimeError: A download fails validation.
    """
    if target.exists():
        _validate_existing_install(target)
        return target
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    stage: Path = target.with_name(
        f".{target.name}.incomplete.r{restart_count}.{os.getpid()}"
    )
    if stage.exists():
        raise FileExistsError(f"staging path already exists: {stage}")
    stage.mkdir(parents=True)
    source_rows: list[dict[str, object]] = []
    for spec in BDD_ARCHIVES:
        archive: Path
        digest: str
        archive, digest = download_archive(spec, download_dir)
        source_rows.append(
            {
                "filename": spec.filename,
                "url": spec.url,
                "expected_bytes": spec.expected_bytes,
                "etag": spec.etag,
                "sha256": digest,
            }
        )
        if archive.suffix == ".zip":
            _safe_extract(archive, stage)
        else:
            destination: Path = stage / archive.name
            destination.write_bytes(archive.read_bytes())
    metadata: dict[str, object] = {
        "release": "BDD100K 10K segmentation",
        "files": source_rows,
    }
    (stage / "SOURCE.json").write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    # Validate the extracted release before its atomic publication. This is
    # deliberately stricter than merely seeing image files: training admits
    # BDD100K only when all 8,000 RGBs have basename-matched train-ID masks.
    _validate_existing_install(stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(target)
    return target
