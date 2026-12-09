# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run M6.2 v3 over the rest of LLaVA-Video-178K in rolling video batches.

The M4.3 routing run (``llava_mcqa_first_turn_max_v1``) classified about 211k
first-turn questions. Their videos (about 1.2 TB of tar archives) do not fit on
this disk, so this script works through them one batch ("chunk") at a time:

1. Wait for the M4.3 controller to exit, then check it tried every question.
   Questions whose routing failed for good (no category) are skipped and
   listed in ``unrouted.jsonl``.
2. Freeze a plan once (``plan.json``): every needed archive from the Hugging
   Face dataset, grouped into chunks of ``--tars-per-chunk`` archives. The whole
   list is used twice: first for the temporal tier (every category except
   those in LATER_CATEGORIES), then for the ``no_temporal`` tier, which also
   holds ``other_temporal``. Within a tier, subsets are interleaved (see
   ``interleave_subsets``), so every chunk mixes video lengths and sources;
   the source largely sets the resolution. (rest_v1 first ran from the
   shortest videos to the longest; ``replan_rest.py`` re-planned it after
   temporal_02.)
3. For each chunk (the next chunk is prepared while the current one runs):
   a. Prepare: download each archive, check its sha256, extract only the videos
      this tier needs, delete the archive. Write the chunk manifest (M4.3 input
      rows whose video was extracted, with absolute video paths) and the
      matching M4.3 route lines. A question already listed in an earlier
      chunk's manifest is left out, so no question runs twice.
   b. Run ``controller_v3.py`` on the chunk. While it runs, delete the masked
      videos of every sample that has already succeeded.
   c. Finish: check every sample succeeded or was rejected by Muse's content
      policy (such a video can never pass; see POLICY_REJECTION), delete the
      chunk's source videos, canonical videos and masked videos, and write
      ``DONE.json``. About one sample in ``REVIEW_ONE_IN`` keeps its canonical
      and masked videos so the review page still works.
4. Write ``missing.jsonl``: questions whose video was in none of the archives.

Resume is by marker files only: a chunk with ``DONE.json`` is skipped; a chunk
without ``PREPARED.json`` is prepared again from scratch; the controller itself
resumes at sample level. If a chunk is still incomplete after the controller's
attempts, this script stops and leaves that chunk's files in place.

Changing ``--workers-per-key`` or ``MAX_CANDIDATES`` mid-chunk: run_v3 fixes
each output directory's key split, and controller_v3 keeps the code a part
first ran with (so its candidate limit). A chunk whose latest part ran with a
different split or candidate limit therefore continues in a new part
(``<chunk>.part2``, ``.part3``, ...) that holds only the samples no earlier
part finished. The chunk is done when its parts together hold every sample
exactly once (succeeded, or policy-rejected in the last part).

Layout under ``--run-dir``::

    plan.json   rolling.log   rolling.lock   missing.jsonl   unrouted.jsonl
    staging/<chunk>/   downloaded archive (temporary) and extracted videos
    inputs/<chunk>/    manifest.jsonl, routes.jsonl, PREPARED.json
    runs/<chunk>/      controller_v3 output directory, then DONE.json
    inputs/<chunk>.partN/, runs/<chunk>.partN/   later parts, if any

Run inside tmux from a frozen copy of this directory, e.g.::

    python rolling_rest.py --run-dir RUN --input INPUT --routes ROUTES \\
        --api-key-file KEYS --wait-for-pid PID
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, IO

from distill_utils.common import MAX_CANDIDATES

type JsonObject = dict[str, Any]

# This script's directory; controller_v3.py is run from here.
HERE: Path = Path(__file__).resolve().parent
# Hugging Face dataset holding the videos as tar.gz archives per subset.
DATASET: str = "lmms-lab/LLaVA-Video-178K"
TREE_URL: str = "https://huggingface.co/api/datasets/" + DATASET + "/tree/main/{subset}"
FILE_URL: str = "https://huggingface.co/datasets/" + DATASET + "/resolve/main/{path}"
# Tier order: temporal questions first.
TIERS: tuple[str, ...] = ("temporal", "no_temporal")
# Route categories that go to the later no_temporal tier. other_temporal is
# deferred too; temporal_00-02 were prepared before that change and keep
# theirs.
LATER_CATEGORIES: tuple[str, ...] = ("no_temporal", "other_temporal")
# Length bands, shortest first. A subset name starts with its length band.
LENGTH_ORDER: tuple[str, ...] = ("0_30_s", "30_60_s", "1_2_m", "2_3_m")
# About one sample in this many keeps its media after its chunk finishes.
REVIEW_ONE_IN: int = 1000
# Wait before downloading an archive until the disk has this much free space.
MIN_FREE_BYTES: int = 60 * 10**9
# How often to delete finished samples' masked videos while a chunk runs.
SWEEP_SECONDS: float = 600.0
# Muse refuses some videos under its content policy (HTTP 400). Retrying can
# never succeed, so such a failed sample counts as settled and is listed in
# the chunk's DONE.json instead of stalling the run.
POLICY_REJECTION: str = '"code":"content_policy_violation"'
# How often to check whether the M4.3 controller has exited.
WAIT_SECONDS: float = 60.0
# The M4.3 input stores videos as "media/<path inside the archive>".
MEDIA_PREFIX: str = "media/"

# Held by rolling_rest.py for its whole run: one run per directory, and
# replan_rest.py refuses to change the plan while it is held.
RUN_LOCK: str = "rolling.lock"

log: logging.Logger = logging.getLogger("m62_rolling")


def sha256_text(text: str) -> str:
    """Hash a string.

    Args:
        text (str): Text to hash as UTF-8.

    Returns:
        str: Hex SHA-256 digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash a file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Hex SHA-256 digest.
    """
    digest: Any = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Write JSON through a temporary sibling and rename it into place.

    Args:
        path (Path): Destination.
        value (object): JSON-serializable value.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_lines(path: Path, lines: list[str]) -> None:
    """Write JSONL lines through a temporary sibling and rename it into place.

    Args:
        path (Path): Destination.
        lines (list[str]): Lines without trailing newlines.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def subset_of(sample_id: str) -> str:
    """Return the dataset subset encoded in an M4.3 sample ID.

    Args:
        sample_id (str): ``<subset>-<record id>-<index>-00``; subset names
            contain no hyphen.

    Returns:
        str: Subset directory name, e.g. ``1_2_m_youtube_v0_1``.
    """
    return sample_id.split("-", 1)[0]


def tier_of(category: str) -> str:
    """Map an M4.3 route category to a tier.

    Args:
        category (str): Route category.

    Returns:
        str: ``no_temporal`` (for LATER_CATEGORIES) or ``temporal``.
    """
    return "no_temporal" if category in LATER_CATEGORIES else "temporal"


def is_review_sample(sample_id: str) -> bool:
    """Return whether a sample keeps its media for the review page.

    Args:
        sample_id (str): Sample ID.

    Returns:
        bool: True for a fixed pseudo-random one in ``REVIEW_ONE_IN``.
    """
    return int(sha256_text(sample_id)[:8], 16) % REVIEW_ONE_IN == 0


def masked_directory_name(sample_id: str) -> str:
    """Return the per-sample masked-video directory name used by run_v3.py.

    Args:
        sample_id (str): Sample ID.

    Returns:
        str: First 16 hex digits of the sample ID's SHA-256.
    """
    return sha256_text(sample_id)[:16]


def archive_member(video_path: str) -> str:
    """Convert an M4.3 ``video_path`` to its path inside the archive.

    Args:
        video_path (str): ``media/<archive path>``.

    Returns:
        str: Archive member path.

    Raises:
        ValueError: If the path does not start with ``media/``.
    """
    if not video_path.startswith(MEDIA_PREFIX):
        raise ValueError(f"unexpected video_path: {video_path}")
    return video_path[len(MEDIA_PREFIX) :]


def load_input(path: Path) -> dict[str, JsonObject]:
    """Load the M4.3 input rows keyed by sample ID.

    Args:
        path (Path): M4.3 ``input.jsonl``.

    Returns:
        dict[str, JsonObject]: Rows in file order.
    """
    rows: dict[str, JsonObject] = {}
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row: JsonObject = json.loads(line)
                rows[row["sample_id"]] = row
    return rows


def load_categories(routes_path: Path) -> dict[str, str]:
    """Load each successfully routed sample's category.

    Failed routes (for example a question the API always rejects) have no
    category, so they are left out here and skipped by the run.

    Args:
        routes_path (Path): M4.3 ``routes.jsonl``.

    Returns:
        dict[str, str]: Category keyed by sample ID.
    """
    categories: dict[str, str] = {}
    with routes_path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                route: JsonObject = json.loads(line)
                if route["status"] == "succeeded":
                    categories[route["sample_id"]] = route["category"]
    return categories


def wait_for_routing(pid: int | None, routes_path: Path, count: int) -> int:
    """Wait for the M4.3 controller to exit, then check it tried every question.

    Args:
        pid (int | None): M4.3 controller process ID, or None to skip waiting.
        routes_path (Path): M4.3 ``routes.jsonl``; ``summary.json`` is beside it.
        count (int): Number of questions in the M4.3 input.

    Returns:
        int: Number of questions whose routing failed for good.

    Raises:
        RuntimeError: If some question has neither succeeded nor failed.
    """
    if pid is not None:
        log.info("waiting for M4.3 controller pid=%d to exit", pid)
        while Path(f"/proc/{pid}").exists():
            time.sleep(WAIT_SECONDS)
    summary_path: Path = routes_path.parent / "summary.json"
    if not summary_path.exists() or not routes_path.exists():
        raise RuntimeError("M4.3 routing has no summary.json or routes.jsonl")
    summary: dict[str, int] = json.loads(summary_path.read_text(encoding="utf-8"))
    failed: int = summary.get("failed", 0)
    if summary.get("succeeded", 0) + failed != count:
        raise RuntimeError(f"M4.3 routing is incomplete: {summary}")
    log.info("M4.3 routing complete: %d questions, %d failed", count, failed)
    return failed


def archive_number(path: str) -> int:
    """Return the archive's number for natural ordering (``videos_12`` -> 12).

    Args:
        path (str): Archive path ending in ``_<n>.tar.gz``.

    Returns:
        int: Archive number.

    Raises:
        ValueError: If the name has no number.
    """
    match: re.Match[str] | None = re.search(r"_(\d+)\.tar\.gz$", path)
    if match is None:
        raise ValueError(f"archive name has no number: {path}")
    return int(match.group(1))


def list_archives(subset: str) -> list[JsonObject]:
    """List one subset's video archives on Hugging Face.

    Args:
        subset (str): Subset directory name.

    Returns:
        list[JsonObject]: ``{"subset", "path", "size", "sha256"}`` in number
        order. ``sha256`` is the Git LFS object ID, which is the file's SHA-256.

    Raises:
        RuntimeError: If the subset has no archives.
    """
    with urllib.request.urlopen(TREE_URL.format(subset=subset), timeout=60) as reply:
        entries: list[JsonObject] = json.loads(reply.read())
    archives: list[JsonObject] = [
        {
            "subset": subset,
            "path": entry["path"],
            "size": entry["size"],
            "sha256": entry["lfs"]["oid"],
        }
        for entry in entries
        if entry["path"].endswith(".tar.gz")
    ]
    if not archives:
        raise RuntimeError(f"subset {subset} has no archives")
    return sorted(archives, key=lambda item: archive_number(item["path"]))


def subset_sort_key(subset: str) -> tuple[int, str]:
    """Order subsets by video length band, then by name.

    Args:
        subset (str): Subset directory name.

    Returns:
        tuple[int, str]: Sort key.

    Raises:
        ValueError: If the subset has an unknown length band.
    """
    for position, band in enumerate(LENGTH_ORDER):
        if subset.startswith(band + "_"):
            return (position, subset)
    raise ValueError(f"unknown length band: {subset}")


def interleave_subsets(archives: list[JsonObject]) -> list[JsonObject]:
    """Spread every subset's archives evenly over the archive list.

    The i-th of a subset's n archives goes to position (i + 0.5) / n of the
    list. So any run of consecutive archives, and therefore every chunk, holds
    each subset (length band and source) roughly in proportion to its archive
    count. Ties go to the shorter length band, then the subset name.

    Args:
        archives (list[JsonObject]): Archives with a ``subset``; each subset's
            archives in their processing order.

    Returns:
        list[JsonObject]: The same archives, interleaved. Each subset keeps its
        own order.
    """
    counts: dict[str, int] = {}
    for archive in archives:
        counts[archive["subset"]] = counts.get(archive["subset"], 0) + 1
    seen: dict[str, int] = {}
    keyed: list[tuple[float, tuple[int, str], int]] = []
    for position, archive in enumerate(archives):
        subset: str = archive["subset"]
        index: int = seen.get(subset, 0)
        seen[subset] = index + 1
        keyed.append(
            ((index + 0.5) / counts[subset], subset_sort_key(subset), position)
        )
    return [archives[position] for _, _, position in sorted(keyed)]


def tier_chunks(
    tier: str, archives: list[JsonObject], tars_per_chunk: int, label: str = ""
) -> list[JsonObject]:
    """Interleave one tier's archives by subset and group them into chunks.

    Args:
        tier (str): ``temporal`` or ``no_temporal``.
        archives (list[JsonObject]): The tier's archives in processing order.
        tars_per_chunk (int): Archives per chunk.
        label (str): Inserted after the tier in chunk names, e.g. ``_mix``
            gives ``temporal_mix_00``.

    Returns:
        list[JsonObject]: ``{"name", "tier", "tars"}`` chunks.
    """
    ordered: list[JsonObject] = interleave_subsets(archives)
    return [
        {
            "name": f"{tier}{label}_{index:02d}",
            "tier": tier,
            "tars": ordered[start : start + tars_per_chunk],
        }
        for index, start in enumerate(range(0, len(ordered), tars_per_chunk))
    ]


def build_plan(archives: list[JsonObject], tars_per_chunk: int) -> JsonObject:
    """Group archives into chunks, once per tier.

    Args:
        archives (list[JsonObject]): Archives in processing order.
        tars_per_chunk (int): Archives per chunk.

    Returns:
        JsonObject: ``{"tars_per_chunk", "chunks": [{"name", "tier", "tars"}]}``.
    """
    chunks: list[JsonObject] = []
    for tier in TIERS:
        chunks.extend(tier_chunks(tier, archives, tars_per_chunk))
    return {"tars_per_chunk": tars_per_chunk, "chunks": chunks}


def load_or_create_plan(
    run_dir: Path, rows: dict[str, JsonObject], tars_per_chunk: int
) -> JsonObject:
    """Load ``plan.json``, or create it from the Hugging Face archive lists.

    Args:
        run_dir (Path): Run directory.
        rows (dict[str, JsonObject]): M4.3 input rows.
        tars_per_chunk (int): Archives per chunk, used only when creating.

    Returns:
        JsonObject: The frozen plan.
    """
    plan_path: Path = run_dir / "plan.json"
    if plan_path.exists():
        return json.loads(plan_path.read_text(encoding="utf-8"))
    subsets: list[str] = sorted({subset_of(sid) for sid in rows}, key=subset_sort_key)
    archives: list[JsonObject] = []
    for subset in subsets:
        archives.extend(list_archives(subset))
    plan: JsonObject = build_plan(archives, tars_per_chunk)
    write_json(plan_path, plan)
    log.info("wrote plan: %d archives, %d chunks", len(archives), len(plan["chunks"]))
    return plan


def wait_for_disk(path: Path) -> None:
    """Block until the file system holding ``path`` has enough free space.

    Args:
        path (Path): Any path on the target file system.

    Returns:
        None.
    """
    while shutil.disk_usage(path).free < MIN_FREE_BYTES:
        log.info("waiting for free disk space before downloading")
        time.sleep(300)


def download_archive(archive: JsonObject, destination: Path) -> None:
    """Download one archive with curl and check its SHA-256.

    Args:
        archive (JsonObject): Plan entry with ``path`` and ``sha256``, and an
            optional ``url`` (default: the LLaVA-Video-178K file URL).
        destination (Path): File to write.

    Returns:
        None.

    Raises:
        RuntimeError: If the downloaded file's hash does not match.
        subprocess.CalledProcessError: If curl fails.
    """
    wait_for_disk(destination.parent)
    # By default curl's --retry skips some failures, such as a server closing
    # the connection mid-transfer (exit 18, seen 2026-10-02), which then stops
    # the run. --retry-all-errors retries those too; each retry starts the
    # file over, and the sha256 check below still guards the result.
    subprocess.run(
        [
            "curl",
            "--location",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "5",
            "--retry-all-errors",
            "--output",
            str(destination),
            archive.get("url") or FILE_URL.format(path=archive["path"]),
        ],
        check=True,
    )
    if sha256_file(destination) != archive["sha256"]:
        raise RuntimeError(f"sha256 mismatch for {archive['path']}")


def extract_needed(archive: Path, needed: set[str], media_dir: Path) -> list[str]:
    """Extract only the needed regular files from a tar.gz archive.

    Files are copied by content only (no owners, modes or links from the
    archive), and only names already in ``needed`` are written, so the archive
    cannot place files anywhere else.

    Args:
        archive (Path): Downloaded archive.
        needed (set[str]): Archive member paths to extract.
        media_dir (Path): Extraction root.

    Returns:
        list[str]: Member paths that were extracted.
    """
    extracted: list[str] = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name: str = member.name.removeprefix("./")
            if not member.isfile() or name not in needed:
                continue
            target: Path = media_dir / name
            source: Any = tar.extractfile(member)
            if source is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary: Path = target.parent / f".{target.name}.tmp"
            with temporary.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            os.replace(temporary, target)
            extracted.append(name)
    return extracted


def select_route_lines(routes_path: Path, sample_ids: set[str]) -> list[str]:
    """Copy the M4.3 route lines of the given samples verbatim.

    Args:
        routes_path (Path): M4.3 ``routes.jsonl``.
        sample_ids (set[str]): Samples to keep.

    Returns:
        list[str]: Route lines without trailing newlines.
    """
    lines: list[str] = []
    with routes_path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip() and json.loads(line)["sample_id"] in sample_ids:
                lines.append(line.rstrip("\n"))
    return lines


def manifest_sample_ids(run_dir: Path, name: str) -> set[str]:
    """Read the sample ids listed in one chunk's manifest.

    Args:
        run_dir (Path): Run directory.
        name (str): Chunk name.

    Returns:
        set[str]: Sample ids in ``inputs/<name>/manifest.jsonl``.
    """
    manifest: Path = run_dir / "inputs" / name / "manifest.jsonl"
    with manifest.open("r", encoding="utf-8") as source:
        return {json.loads(line)["sample_id"] for line in source}


def prepare_chunk(
    run_dir: Path,
    chunk: JsonObject,
    rows: dict[str, JsonObject],
    categories: dict[str, str],
    routes_path: Path,
    earlier: list[str],
) -> JsonObject:
    """Download, extract and write the manifest for one chunk.

    Args:
        run_dir (Path): Run directory.
        chunk (JsonObject): Plan chunk.
        rows (dict[str, JsonObject]): M4.3 input rows.
        categories (dict[str, str]): Route category per sample.
        routes_path (Path): M4.3 ``routes.jsonl``.
        earlier (list[str]): Names of the chunks before this one in the plan.
            Chunks are prepared in plan order, so their manifests exist.

    Returns:
        JsonObject: Contents of the chunk's ``PREPARED.json``.
    """
    inputs: Path = run_dir / "inputs" / chunk["name"]
    marker: Path = inputs / "PREPARED.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    staging: Path = run_dir / "staging" / chunk["name"]
    # A half-prepared chunk is redone from scratch.
    shutil.rmtree(staging, ignore_errors=True)
    media_dir: Path = staging / "media"
    media_dir.mkdir(parents=True)
    subsets: set[str] = {tar["subset"] for tar in chunk["tars"]}
    # Questions an earlier chunk already holds, e.g. the other_temporal
    # questions of temporal_00-02 (see LATER_CATEGORIES).
    listed: set[str] = set()
    for name in earlier:
        listed.update(manifest_sample_ids(run_dir, name))
    # Questions of this tier whose video may be in one of this chunk's archives.
    candidates: list[JsonObject] = [
        row
        for sid, row in rows.items()
        if subset_of(sid) in subsets
        and tier_of(categories[sid]) == chunk["tier"]
        and sid not in listed
    ]
    needed: set[str] = {archive_member(row["video_path"]) for row in candidates}
    extracted: set[str] = set()
    if needed:
        for archive in chunk["tars"]:
            download: Path = staging / "download.tar.gz"
            log.info("%s: downloading %s", chunk["name"], archive["path"])
            download_archive(archive, download)
            extracted.update(extract_needed(download, needed, media_dir))
            download.unlink()
    manifest_lines: list[str] = []
    for row in candidates:
        member: str = archive_member(row["video_path"])
        if member in extracted:
            # run_v3.py accepts absolute video paths as they are.
            local: JsonObject = {**row, "video_path": str(media_dir / member)}
            manifest_lines.append(json.dumps(local, ensure_ascii=False, sort_keys=True))
    sample_ids: set[str] = {
        row["sample_id"]
        for row in candidates
        if archive_member(row["video_path"]) in extracted
    }
    write_lines(inputs / "manifest.jsonl", manifest_lines)
    write_lines(inputs / "routes.jsonl", select_route_lines(routes_path, sample_ids))
    prepared: JsonObject = {"samples": len(sample_ids), "videos": len(extracted)}
    write_json(marker, prepared)
    log.info("%s: prepared %s", chunk["name"], prepared)
    return prepared


def query_workers(
    out_dir: Path, sql: str, params: tuple[str, ...], strict: bool
) -> list[tuple[str, str | None]]:
    """Run one read-only query on every worker database, without locking them.

    Args:
        out_dir (Path): Chunk controller output directory.
        sql (str): Query returning (sample ID, value) rows.
        params (tuple[str, ...]): Query parameters.
        strict (bool): Raise on an unreadable database instead of skipping it.

    Returns:
        list[tuple[str, str | None]]: Rows from all databases.

    Raises:
        sqlite3.OperationalError: If ``strict`` and a database is unreadable.
    """
    rows: list[tuple[str, str | None]] = []
    for database in sorted(out_dir.glob("workers/worker_*.sqlite3")):
        try:
            connection: sqlite3.Connection = sqlite3.connect(
                f"file:{database}?mode=ro", uri=True
            )
            try:
                rows.extend(connection.execute(sql, params))
            finally:
                connection.close()
        except sqlite3.OperationalError:
            if strict:
                raise
            # A busy database is simply read on the next sweep.
            log.info("skipped busy database %s", database.name)
    return rows


def succeeded_samples(out_dir: Path, strict: bool = False) -> dict[str, str | None]:
    """Read succeeded samples from the worker databases.

    Args:
        out_dir (Path): Chunk controller output directory.
        strict (bool): Raise on an unreadable database instead of skipping it.

    Returns:
        dict[str, str | None]: Canonical video filename keyed by sample ID.
    """
    return dict(
        query_workers(
            out_dir,
            "SELECT sample_id,"
            " json_extract(result_json,'$.canonical_video_filename')"
            " FROM samples WHERE status='succeeded'",
            (),
            strict,
        )
    )


def policy_rejected_samples(out_dir: Path) -> set[str]:
    """Read failed samples whose error is a content-policy rejection.

    With run_v2's shared queue a sample can fail in one worker file and later
    succeed in another, so a sample that succeeded anywhere is not rejected.

    Args:
        out_dir (Path): Chunk controller output directory (not running).

    Returns:
        set[str]: Rejected sample IDs with no success.
    """
    rejected: set[str] = {
        sample_id
        for sample_id, _ in query_workers(
            out_dir,
            "SELECT sample_id, NULL FROM samples"
            " WHERE status='failed' AND instr(error, ?) > 0",
            (POLICY_REJECTION,),
            True,
        )
    }
    return rejected - set(succeeded_samples(out_dir, strict=True))


def sweep_masks(out_dir: Path) -> int:
    """Delete masked videos of samples that already succeeded.

    Args:
        out_dir (Path): Chunk controller output directory.

    Returns:
        int: Number of sample directories deleted.
    """
    removed: int = 0
    masked_root: Path = out_dir / "media" / "masked"
    for sample_id in succeeded_samples(out_dir):
        if is_review_sample(sample_id):
            continue
        directory: Path = masked_root / masked_directory_name(sample_id)
        if directory.exists():
            shutil.rmtree(directory)
            removed += 1
    return removed


def part_names(run_dir: Path, name: str) -> list[str]:
    """List a chunk's parts in order: ``name``, then ``name.part2``, ...

    Args:
        run_dir (Path): Run directory.
        name (str): Chunk name.

    Returns:
        list[str]: Part names; a chunk normally has just one part.
    """
    names: list[str] = [name]
    while (run_dir / "runs" / f"{name}.part{len(names) + 1}").exists():
        names.append(f"{name}.part{len(names) + 1}")
    return names


def part_sample_count(run_dir: Path, part: str) -> int:
    """Count the samples in a part's manifest.

    Args:
        run_dir (Path): Run directory.
        part (str): Part name.

    Returns:
        int: Manifest line count.
    """
    manifest: Path = run_dir / "inputs" / part / "manifest.jsonl"
    with manifest.open("r", encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def part_settings(out_dir: Path) -> tuple[str, int] | None:
    """Return the workers-per-key split and candidate limit a part ran with.

    Args:
        out_dir (Path): Part output directory.

    Returns:
        tuple[str, int] | None: The split (e.g. ``"32,64,32"``) and
        ``max_candidates``, or None if run_v3 never started there.
    """
    contract_path: Path = out_dir / "run_v3.json"
    if not contract_path.exists():
        return None
    contract: JsonObject = json.loads(contract_path.read_text(encoding="utf-8"))
    indices: list[int] = contract["worker_key_indices"]
    split: str = ",".join(
        str(indices.count(key)) for key in range(len(contract["key_fingerprints"]))
    )
    return split, contract["pipeline_config"]["max_candidates"]


def take_lock(lease: IO[str], holder: str) -> None:
    """Take an exclusive lock on an open file without waiting.

    The lock lasts until the file is closed.

    Args:
        lease (IO[str]): Open lock file.
        holder (str): What holds this lock while running, for the error.

    Returns:
        None.

    Raises:
        RuntimeError: If someone else holds the lock.
    """
    try:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"{holder} is still running") from error


def start_new_part(run_dir: Path, name: str) -> tuple[str, int]:
    """Start a chunk's next part with the samples no earlier part finished.

    Args:
        run_dir (Path): Run directory.
        name (str): Chunk name.

    Returns:
        tuple[str, int]: New part name and its sample count.

    Raises:
        RuntimeError: If the latest part is still running.
    """
    parts: list[str] = part_names(run_dir, name)
    latest: Path = run_dir / "runs" / parts[-1]
    with (latest / "run_v3.lock").open("a+", encoding="utf-8") as lease:
        # run_v3 holds this lease while it runs; never split a live part.
        take_lock(lease, parts[-1])
        done: set[str] = set()
        for part in parts:
            done.update(succeeded_samples(run_dir / "runs" / part, strict=True))
        manifest: list[str] = []
        with (run_dir / "inputs" / name / "manifest.jsonl").open(
            "r", encoding="utf-8"
        ) as source:
            for line in source:
                if line.strip() and json.loads(line)["sample_id"] not in done:
                    manifest.append(line.rstrip("\n"))
        remaining: set[str] = {json.loads(line)["sample_id"] for line in manifest}
        new_part: str = f"{name}.part{len(parts) + 1}"
        inputs: Path = run_dir / "inputs" / new_part
        write_lines(inputs / "manifest.jsonl", manifest)
        write_lines(
            inputs / "routes.jsonl",
            select_route_lines(run_dir / "inputs" / name / "routes.jsonl", remaining),
        )
        # Creating the output directory is what makes the part exist.
        (run_dir / "runs" / new_part).mkdir(parents=True)
    log.info("%s: started %s with %d samples", name, new_part, len(manifest))
    return new_part, len(manifest)


def run_chunk(
    run_dir: Path, part: str, count: int, runner: str, runner_args: list[str]
) -> None:
    """Run controller_v3.py on one chunk part, sweeping masks while it runs.

    Args:
        run_dir (Path): Run directory.
        part (str): Part name (the chunk name for its first part).
        count (int): Samples in the part manifest.
        runner (str): Runner the controller starts (``run_v3.py`` or
            ``run_v2.py``).
        runner_args (list[str]): Extra runner arguments (keys, processes).

    Returns:
        None.

    Raises:
        RuntimeError: If the controller exits non-zero (part incomplete).
    """
    inputs: Path = run_dir / "inputs" / part
    out_dir: Path = run_dir / "runs" / part
    command: list[str] = [
        sys.executable,
        str(HERE / "controller_v3.py"),
        "--output-dir",
        str(out_dir),
        "--count",
        str(count),
        "--runner",
        runner,
        "--",
        "--manifest",
        str(inputs / "manifest.jsonl"),
        "--routes",
        str(inputs / "routes.jsonl"),
        *runner_args,
    ]
    log.info("%s: running %d samples", part, count)
    process: subprocess.Popen[bytes] = subprocess.Popen(command, cwd=HERE)
    while True:
        try:
            process.wait(timeout=SWEEP_SECONDS)
            break
        except subprocess.TimeoutExpired:
            log.info("%s: swept %d masked dirs", part, sweep_masks(out_dir))
    if process.returncode != 0:
        # The controller also exits non-zero when the only failures left are
        # policy rejections, which no retry can fix; those finish normally.
        settled: int = len(succeeded_samples(out_dir, strict=True)) + len(
            policy_rejected_samples(out_dir)
        )
        if settled != count:
            raise RuntimeError(f"{part} is incomplete; see its controller.log")
        log.info("%s: done apart from policy-rejected samples", part)


def finish_chunk(run_dir: Path, chunk: JsonObject, count: int) -> None:
    """Check a chunk completed, delete its media except review samples, mark done.

    Args:
        run_dir (Path): Run directory.
        chunk (JsonObject): Plan chunk.
        count (int): Samples in the chunk manifest.

    Returns:
        None.

    Raises:
        RuntimeError: If the last part's summary does not show all its samples
            succeeded or policy-rejected, or the parts do not hold every sample
            exactly once.
    """
    parts: list[str] = part_names(run_dir, chunk["name"])
    # Only the last part's failures are final; earlier ones were retried.
    rejected: set[str] = policy_rejected_samples(run_dir / "runs" / parts[-1])
    if count:
        last: str = parts[-1]
        expected: int = count if len(parts) == 1 else part_sample_count(run_dir, last)
        # A part can be empty when earlier parts finished every sample.
        summary_path: Path = run_dir / "runs" / last / "summary_v3.json"
        summary: dict[str, int] = (
            json.loads(summary_path.read_text(encoding="utf-8")) if expected else {}
        )
        if expected and summary.get("succeeded", 0) + len(rejected) != expected:
            raise RuntimeError(f"{last} summary is incomplete: {summary}")
    if len(parts) > 1:
        succeeded: list[str] = [
            sid
            for part in parts
            for sid in succeeded_samples(run_dir / "runs" / part, strict=True)
        ]
        distinct: set[str] = set(succeeded)
        if (
            len(succeeded) != len(distinct)
            or distinct & rejected
            or len(distinct) + len(rejected) != count
        ):
            raise RuntimeError(
                f"{chunk['name']} parts hold {len(succeeded)} succeeded samples"
                f" ({len(distinct)} distinct) and {len(rejected)} rejected;"
                f" expected {count}"
            )
    shutil.rmtree(run_dir / "staging" / chunk["name"], ignore_errors=True)
    review: list[str] = []
    for part in parts:
        out_dir: Path = run_dir / "runs" / part
        samples: dict[str, str | None] = succeeded_samples(out_dir)
        part_review: list[str] = [sid for sid in samples if is_review_sample(sid)]
        review.extend(part_review)
        keep_masked: set[str] = {masked_directory_name(sid) for sid in part_review}
        keep_canonical: set[str | None] = {samples[sid] for sid in part_review}
        masked_root: Path = out_dir / "media" / "masked"
        if masked_root.exists():
            for directory in masked_root.iterdir():
                if directory.name not in keep_masked:
                    shutil.rmtree(directory)
        canonical_root: Path = out_dir / "media" / "canonical"
        if canonical_root.exists():
            for video in canonical_root.iterdir():
                if video.name not in keep_canonical:
                    video.unlink()
    review.sort()
    out_dir = run_dir / "runs" / chunk["name"]
    write_json(
        out_dir / "DONE.json",
        {
            "samples": count,
            "review_samples": review,
            "policy_rejected": sorted(rejected),
            "finished_at": time.time(),
        },
    )
    log.info("%s: done, kept media for %d review samples", chunk["name"], len(review))


def write_missing(
    run_dir: Path,
    chunks: list[JsonObject],
    rows: dict[str, JsonObject],
    tiers: list[str],
    categories: dict[str, str],
) -> int:
    """List questions of the run's tiers whose video was not in any archive.

    Args:
        run_dir (Path): Run directory.
        chunks (list[JsonObject]): The run's plan chunks; every one is done.
        rows (dict[str, JsonObject]): M4.3 input rows.
        tiers (list[str]): Tiers this run covers.
        categories (dict[str, str]): Route category per sample.

    Returns:
        int: Number of missing questions.
    """
    covered: set[str] = set()
    for chunk in chunks:
        covered.update(manifest_sample_ids(run_dir, chunk["name"]))
    missing: list[str] = [
        json.dumps({"sample_id": sid, "video_path": row["video_path"]})
        for sid, row in rows.items()
        if sid not in covered and tier_of(categories[sid]) in tiers
    ]
    write_lines(run_dir / "missing.jsonl", missing)
    return len(missing)


def run(args: argparse.Namespace) -> None:
    """Wait for routing, then prepare, run and finish every chunk in order.

    Args:
        args (argparse.Namespace): Parsed options.

    Returns:
        None.
    """
    run_dir: Path = args.run_dir.resolve()
    rows: dict[str, JsonObject] = load_input(args.input)
    failed: int = wait_for_routing(args.wait_for_pid, args.routes, len(rows))
    categories: dict[str, str] = load_categories(args.routes)
    # Questions whose routing failed are skipped and listed in unrouted.jsonl.
    unrouted: list[str] = [sid for sid in rows if sid not in categories]
    if len(unrouted) != failed:
        raise RuntimeError(
            f"{len(unrouted)} input questions have no route, expected {failed}"
        )
    write_lines(
        run_dir / "unrouted.jsonl", [json.dumps({"sample_id": sid}) for sid in unrouted]
    )
    for sid in unrouted:
        del rows[sid]
    plan: JsonObject = load_or_create_plan(run_dir, rows, args.tars_per_chunk)
    # Only the requested tiers run (V2 runs just the temporal tier).
    chunks: list[JsonObject] = [
        chunk for chunk in plan["chunks"] if chunk["tier"] in args.tiers
    ]
    runner_args: list[str] = [
        "--api-key-file",
        str(args.api_key_file),
        "--key-count",
        str(args.key_count),
        "--processes",
        str(args.processes),
        "--workers-per-key",
        args.workers_per_key,
    ]
    if args.prior_results is not None:
        runner_args += ["--prior-results", str(args.prior_results.resolve())]
    # Normalized so "32, 64,32" and "32,64,32" compare equal.
    key_split: str = ",".join(
        str(int(count)) for count in args.workers_per_key.split(",")
    )
    names: list[str] = [chunk["name"] for chunk in chunks]
    pending: list[JsonObject] = [
        chunk
        for chunk in chunks
        if not (run_dir / "runs" / chunk["name"] / "DONE.json").exists()
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        # One background thread prepares the next chunk while the current runs.
        future: Future[JsonObject] | None = None
        if pending:
            future = pool.submit(
                prepare_chunk,
                run_dir,
                pending[0],
                rows,
                categories,
                args.routes,
                names[: names.index(pending[0]["name"])],
            )
        for index, chunk in enumerate(pending):
            assert future is not None
            prepared: JsonObject = future.result()
            future = None
            if index + 1 < len(pending):
                future = pool.submit(
                    prepare_chunk,
                    run_dir,
                    pending[index + 1],
                    rows,
                    categories,
                    args.routes,
                    names[: names.index(pending[index + 1]["name"])],
                )
            if prepared["samples"]:
                part: str = part_names(run_dir, chunk["name"])[-1]
                count: int = (
                    prepared["samples"]
                    if part == chunk["name"]
                    else part_sample_count(run_dir, part)
                )
                used: tuple[str, int] | None = part_settings(run_dir / "runs" / part)
                wanted: tuple[str, int] = (key_split, MAX_CANDIDATES)
                if used is not None and used != wanted:
                    # run_v3 refuses a changed split in an existing directory,
                    # and an existing part keeps its frozen candidate limit.
                    log.info("%s: split, max candidates %s -> %s", part, used, wanted)
                    part, count = start_new_part(run_dir, chunk["name"])
                if count:
                    run_chunk(run_dir, part, count, args.runner, runner_args)
            finish_chunk(run_dir, chunk, prepared["samples"])
    log.info(
        "all chunks done; missing questions: %d",
        write_missing(run_dir, chunks, rows, args.tiers, categories),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv (list[str] | None): Optional explicit argument vector.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--wait-for-pid", type=int, default=None)
    parser.add_argument("--tars-per-chunk", type=int, default=16)
    parser.add_argument("--key-count", type=int, default=3)
    parser.add_argument("--processes", type=int, default=128)
    parser.add_argument("--workers-per-key", default="32,64,32")
    parser.add_argument(
        "--runner", choices=("run_v3.py", "run_v2.py"), default="run_v3.py"
    )
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=list(TIERS))
    # run_v2 only: V1 gate votes to reuse (see v1_gate_votes.py).
    parser.add_argument("--prior-results", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Configure logging and run.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        None.
    """
    args: argparse.Namespace = parse_args(argv)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=args.run_dir / "rolling.log",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
    )
    with (args.run_dir / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        try:
            take_lock(lock, f"another rolling_rest.py in {args.run_dir}")
            run(args)
        except Exception:
            log.exception("rolling run stopped")
            raise


if __name__ == "__main__":
    main()
