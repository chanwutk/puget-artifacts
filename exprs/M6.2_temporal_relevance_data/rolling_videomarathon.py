# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run V2 distillation over VideoMarathon questions in rolling video batches.

The videos come from the ``GarrickAI/VideoMarathon`` Hugging Face mirror or,
for input rows with ``hpc_path`` (VideoMarathon's Ego4D and ActivityNet
videos), from your HPC cluster over an SSH control master (HPC_SOCKET) that
you open. They are too large
to fit on disk at once, so this works like ``rolling_rest.py`` but fetches
whole MP4 files instead of tar archives:

1. Plan once (``plan.json``): the input's videos, largest first, grouped into
   chunks of about ``--chunk-gb`` of downloads. Each video keeps its size and
   either its mirror SHA-256 (the Hugging Face LFS object ID) or its HPC path.
2. Prepare a chunk, ``FETCH_WORKERS`` videos at a time: fetch each video
   (SHA-256 or size checked); with ``--max-height`` re-encode it to a silent H.264
   copy at most that tall and at ``REENCODE_FPS`` (same duration, much
   smaller upload; very large uploads can be rejected).
   Write the chunk manifest and its M4.3 route lines.
3. Run it with ``controller_v3.py --runner run_v2.py`` and finish it, reusing
   ``rolling_rest.run_chunk`` and ``rolling_rest.finish_chunk`` (which delete
   the chunk's videos except review samples). The next chunk is prepared while
   the current one runs.

With ``--wait-for-pid`` it first waits for the M4.3 routing controller to exit.
Questions whose routing failed for good are skipped and listed in
``unrouted.jsonl``, as in rolling_rest.

Resume is by marker files, as in rolling_rest: a chunk with ``DONE.json`` is
skipped, one without ``PREPARED.json`` is prepared again, and the controller
resumes at sample level.

Example (inside tmux, from a frozen copy of this directory)::

    python rolling_videomarathon.py --run-dir RUN --input INPUT --routes ROUTES \\
        --api-key-file KEYS --max-height 480
"""

from __future__ import annotations

import argparse
import bisect
import io
import itertools
import json
import logging
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import rolling_rest
from distill_utils.common import JsonObject, write_json
from rolling_rest import (
    download_archive,
    finish_chunk,
    load_categories,
    run_chunk,
    RUN_LOCK,
    select_route_lines,
    take_lock,
    wait_for_routing,
    write_lines,
)

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

log: logging.Logger = logging.getLogger("rolling_videomarathon")

# The Hugging Face mirror that hosts the VideoMarathon Panda-70M videos.
MIRROR: str = "GarrickAI/VideoMarathon"
TREE_URL: str = f"https://huggingface.co/api/datasets/{MIRROR}/tree/main/{{folder}}"
FILE_URL: str = f"https://huggingface.co/datasets/{MIRROR}/resolve/main/{{path}}"
# Manifest video paths are "media/<mirror path>", as in the input file.
MEDIA_PREFIX: str = "media/"
# The HPC login host, reached through an SSH control master listening on
# HPC_SOCKET. Set both for your own cluster.
HPC_HOST: str = "your-hpc-login-host"
HPC_SOCKET: Path = Path.home() / ".ssh" / "control" / "hpc-target.sock"
# Parallel copies over that one SSH connection: sshd allows 10 sessions per
# connection by default, and 4 copies already reach ~38 MB/s.
HPC_COPIES: threading.BoundedSemaphore = threading.BoundedSemaphore(6)
# Tries per HPC copy, HPC_RETRY_SECONDS apart. An SSH master can drop and may
# not reconnect by itself, so after ~10 minutes the chunk fails and the run
# stops.
HPC_COPY_ATTEMPTS: int = 10
HPC_RETRY_SECONDS: float = 60.0
# VideoMarathon's Panda videos beyond GarrickAI's 1,249: jylins/panda-10m
# (public, from VideoMarathon's first author) holds full-length 640x360 copies
# inside zips by duration bucket (videos/panda_10m_<a>-<b>min_part<k>.zip, some
# split byte-wise into .zip.00/.zip.01). Members are read with HTTP Range
# requests, so only the needed videos are downloaded.
PANDA10M: str = "jylins/panda-10m"
PANDA10M_URL: str = f"https://huggingface.co/datasets/{PANDA10M}/resolve/main/{{path}}"
# Bytes fetched per Range request when reading a zip member.
ZIP_READ_BYTES: int = 16 << 20
# Tries per Range request and per member, a few seconds apart.
HTTP_ATTEMPTS: int = 5
# Videos fetched (downloaded, then re-encoded) at once. The mirror serves
# each connection at only ~10-15 MB/s and one re-encode runs at ~30x real
# time, so both need to run in parallel; this also caps the full-size
# originals on disk at once.
FETCH_WORKERS: int = 16
# Frame rate of the re-encoded copy. A low rate keeps uploads small and is
# enough for the labeling model.
REENCODE_FPS: int = 2
# x264 quality of the copy (higher is smaller). With the 2 fps copy, 28 is about
# 3.7x smaller than full frame rate at 23 (a 36-minute video: 364 -> 98 MB).
REENCODE_CRF: int = 28


def list_mirror(folder: str) -> dict[str, JsonObject]:
    """List a mirror folder's files with their size and SHA-256.

    Args:
        folder (str): Folder in the mirror repo, e.g. ``panda``.

    Returns:
        dict[str, JsonObject]: ``{"size", "sha256"}`` by repo path.
    """
    files: dict[str, JsonObject] = {}
    url: str | None = TREE_URL.format(folder=folder) + "?limit=1000"
    while url:
        with urllib.request.urlopen(url, timeout=120) as response:
            items: list[JsonObject] = json.load(response)
            link: str = response.headers.get("Link", "")
        for item in items:
            # Real videos are LFS objects with a SHA-256; the mirror also holds
            # a few empty upload leftovers (*.temp.mp4) and a .gitattributes.
            if item["type"] == "file" and "lfs" in item:
                files[item["path"]] = {
                    "size": item["size"],
                    "sha256": item["lfs"]["oid"],
                }
        url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
    return files


def video_sources(rows: list[JsonObject]) -> dict[str, JsonObject]:
    """Say where each input video comes from and how big it is.

    Args:
        rows (list[JsonObject]): Input rows.

    Returns:
        dict[str, JsonObject]: By video path, ``{"size", "hpc_path"}`` for rows
        with ``hpc_path``, ``{"size", "zip_parts", "zip_member"}`` for rows with
        ``zip_member`` (panda-10m), else the mirror's ``{"size", "sha256"}``.
    """
    sources: dict[str, JsonObject] = {}
    folders: set[str] = set()
    for row in rows:
        path: str = row["video_path"][len(MEDIA_PREFIX) :]
        if "hpc_path" in row:
            sources[path] = {"size": row["hpc_size"], "hpc_path": row["hpc_path"]}
        elif "zip_member" in row:
            sources[path] = {
                "size": row["zip_size"],
                "zip_parts": row["zip_parts"],
                "zip_member": row["zip_member"],
            }
        else:
            folders.add(path.split("/")[0])
    for folder in sorted(folders):
        sources.update(list_mirror(folder))
    return sources


def build_plan(
    rows: list[JsonObject], sources: dict[str, JsonObject], chunk_gb: float
) -> JsonObject:
    """Group the input's videos, largest first, into chunks by download size.

    Args:
        rows (list[JsonObject]): Input rows (``video_path`` = media/<path>).
        sources (dict[str, JsonObject]): ``video_sources`` output.
        chunk_gb (float): Download budget per chunk, in GB.

    Returns:
        JsonObject: ``{"chunk_gb", "chunks": [{"name", "videos"}]}``.

    Raises:
        KeyError: If an input video has no source.
    """
    paths: set[str] = {row["video_path"][len(MEDIA_PREFIX) :] for row in rows}
    videos: list[JsonObject] = sorted(
        ({"path": path, **sources[path]} for path in paths),
        key=lambda item: (-item["size"], item["path"]),
    )
    chunks: list[list[JsonObject]] = [[]]
    used: int = 0
    for video in videos:
        if chunks[-1] and used + video["size"] > chunk_gb * 1e9:
            chunks.append([])
            used = 0
        chunks[-1].append(video)
        used += video["size"]
    return {
        "chunk_gb": chunk_gb,
        "chunks": [
            {"name": f"vm_{index:02d}", "videos": chunk}
            for index, chunk in enumerate(chunks)
        ],
    }


def reencode(source: Path, height: int) -> None:
    """Replace a video with a silent 2 fps H.264 copy at most ``height`` tall.

    Keeps the duration, so ranges on the copy hold for the original.

    Args:
        source (Path): Video to replace in place.
        height (int): Maximum output height in pixels.

    Returns:
        None.

    Raises:
        subprocess.CalledProcessError: If ffmpeg fails.
    """
    temporary: Path = source.with_name(source.stem + ".small.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-an",
            "-vf",
            f"fps={REENCODE_FPS},scale=-2:'min({height},ih)'",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(REENCODE_CRF),
            "-pix_fmt",
            "yuv420p",
            str(temporary),
        ],
        check=True,
    )
    temporary.replace(source)


def copy_from_hpc(video: JsonObject, destination: Path) -> None:
    """Copy one video from the HPC with rsync and check its size.

    Args:
        video (JsonObject): Plan entry with ``path``, ``size`` and ``hpc_path``.
        destination (Path): Local file to write.

    Returns:
        None.

    Raises:
        RuntimeError: If every attempt fails or the copy has the wrong size.
    """
    command: list[str] = [
        "rsync",
        "-e",
        f"ssh -o ControlPath={HPC_SOCKET} -o BatchMode=yes",
        f"{HPC_HOST}:{video['hpc_path']}",
        str(destination),
    ]
    # A copy runs at ~18 MB/s; one far slower than 1 MB/s is hung.
    timeout: float = 600.0 + video["size"] / 1e6
    for attempt in range(1, HPC_COPY_ATTEMPTS + 1):
        if not HPC_SOCKET.exists():
            # Without the master, ssh falls back to a direct login, which can
            # hang and hold every copy slot.
            log.warning(
                "%s: rsync try %d skipped: no HPC SSH master", video["path"], attempt
            )
        else:
            with HPC_COPIES:
                try:
                    # ssh prints a harmless ssh-agent warning on every call.
                    code: int = subprocess.run(
                        command,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=timeout,
                    ).returncode
                except subprocess.TimeoutExpired:
                    code = -1
            if code == 0:
                break
            log.warning(
                "%s: rsync try %d failed with exit %d", video["path"], attempt, code
            )
        if attempt < HPC_COPY_ATTEMPTS:
            time.sleep(HPC_RETRY_SECONDS)
    else:
        raise RuntimeError(
            f"{video['path']}: rsync failed {HPC_COPY_ATTEMPTS} times"
            " (is the HPC SSH control master at HPC_SOCKET up?)"
        )
    size: int = destination.stat().st_size
    if size != video["size"]:
        raise RuntimeError(f"{video['path']}: copied {size} bytes, not {video['size']}")


def http_range(url: str, first: int, last: int) -> bytes:
    """Read bytes ``first..last`` (inclusive) of a URL, retrying failures.

    Args:
        url (str): File URL (Hugging Face resolve URLs redirect to a CDN, which
            keeps the Range header).
        first (int): First byte offset.
        last (int): Last byte offset.

    Returns:
        bytes: Exactly ``last - first + 1`` bytes.

    Raises:
        OSError: If every attempt fails or returns the wrong length.
    """
    request: urllib.request.Request = urllib.request.Request(
        url, headers={"Range": f"bytes={first}-{last}"}
    )
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                # A 200 would be the whole (40 GB) file: never read it.
                if response.status != 206:
                    raise OSError(f"status {response.status}, not 206")
                data: bytes = response.read(last - first + 1)
            if len(data) == last - first + 1:
                return data
            log.warning("range read got %d of %d bytes", len(data), last - first + 1)
        except OSError as error:
            log.warning("range read try %d failed: %s", attempt, type(error).__name__)
        time.sleep(5 * attempt)
    raise OSError(f"range read of {url} bytes {first}-{last} failed")


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of concatenated remote files, read by Range.

    Lets ``zipfile`` open a remote zip, including one split byte-wise into
    several part files: positions run across the parts in order.

    Attributes:
        parts (list[tuple[str, int]]): ``(url, size)`` of each part, in order.
    """

    def __init__(self, parts: list[tuple[str, int]]) -> None:
        """Remember the parts and start at position 0.

        Args:
            parts (list[tuple[str, int]]): ``(url, size)`` of each part.
        """
        super().__init__()
        self.parts: list[tuple[str, int]] = parts
        # Offset of each part's first byte in the joined file.
        self._starts: list[int] = list(itertools.accumulate(size for _, size in parts))
        self._starts = [0] + self._starts[:-1]
        self._size: int = sum(size for _, size in parts)
        self._position: int = 0

    def readable(self) -> bool:
        """Say the file can be read.

        Returns:
            bool: True.
        """
        return True

    def seekable(self) -> bool:
        """Say the file can seek.

        Returns:
            bool: True.
        """
        return True

    def tell(self) -> int:
        """Return the current position.

        Returns:
            int: Byte offset in the joined file.
        """
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the read position.

        Args:
            offset (int): Byte offset relative to ``whence``.
            whence (int): ``io.SEEK_SET``, ``io.SEEK_CUR`` or ``io.SEEK_END``.

        Returns:
            int: The new position.
        """
        base: int = {
            io.SEEK_SET: 0,
            io.SEEK_CUR: self._position,
            io.SEEK_END: self._size,
        }[whence]
        self._position = max(0, base + offset)
        return self._position

    def readinto(self, buffer: WriteableBuffer) -> int:
        """Fill ``buffer`` from the current position, within one part.

        Args:
            buffer (WriteableBuffer): Destination.

        Returns:
            int: Bytes read; 0 at the end of the file.
        """
        view: memoryview = memoryview(buffer).cast("B")
        wanted: int = min(len(view), self._size - self._position)
        if wanted <= 0:
            return 0
        index: int = bisect.bisect_right(self._starts, self._position) - 1
        url, size = self.parts[index]
        start: int = self._position - self._starts[index]
        wanted = min(wanted, size - start)
        data: bytes = http_range(url, start, start + wanted - 1)
        view[:wanted] = data
        self._position += wanted
        return wanted


def open_remote_zip(parts: list[JsonObject]) -> zipfile.ZipFile:
    """Open a panda-10m zip (one or more part files) for reading.

    Args:
        parts (list[JsonObject]): ``{"path", "size"}`` of each part, in order.

    Returns:
        zipfile.ZipFile: The archive, read through buffered Range requests.
    """
    raw: HttpRangeFile = HttpRangeFile(
        [(PANDA10M_URL.format(path=part["path"]), part["size"]) for part in parts]
    )
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=ZIP_READ_BYTES))


def fetch_zip_member(video: JsonObject, destination: Path) -> None:
    """Extract one video from a panda-10m zip, retrying on failure.

    zipfile checks the member's CRC-32 when it reaches the end of the data.

    Args:
        video (JsonObject): Plan entry with ``path``, ``size``, ``zip_parts``
            and ``zip_member``.
        destination (Path): Local file to write.

    Returns:
        None.

    Raises:
        RuntimeError: If every attempt fails or the video has the wrong size.
    """
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        try:
            with open_remote_zip(video["zip_parts"]) as archive:
                with archive.open(video["zip_member"]) as source:
                    with destination.open("wb") as sink:
                        shutil.copyfileobj(source, sink, 1 << 20)
            break
        except (OSError, zipfile.BadZipFile) as error:
            log.warning(
                "%s: zip read try %d failed: %s",
                video["path"],
                attempt,
                type(error).__name__,
            )
            time.sleep(30)
    else:
        raise RuntimeError(f"{video['path']}: zip read failed {HTTP_ATTEMPTS} times")
    size: int = destination.stat().st_size
    if size != video["size"]:
        raise RuntimeError(
            f"{video['path']}: extracted {size} bytes, not {video['size']}"
        )


def fetch_video(
    chunk_name: str, video: JsonObject, destination: Path, max_height: int | None
) -> None:
    """Fetch one video (mirror, HPC or panda-10m) and optionally shrink it.

    Args:
        chunk_name (str): Chunk name, for the log.
        video (JsonObject): Plan entry (``path``, ``size``, and ``sha256``,
            ``hpc_path`` or ``zip_member``).
        destination (Path): Local file to write.
        max_height (int | None): Re-encode height, or None to keep the source.

    Returns:
        None.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    log.info("%s: downloading %s", chunk_name, video["path"])
    if "hpc_path" in video:
        copy_from_hpc(video, destination)
    elif "zip_member" in video:
        fetch_zip_member(video, destination)
    else:
        download_archive(
            {**video, "url": FILE_URL.format(path=video["path"])}, destination
        )
    if max_height is not None:
        reencode(destination, max_height)


def prepare_chunk(
    run_dir: Path,
    chunk: JsonObject,
    rows: list[JsonObject],
    routes_path: Path,
    max_height: int | None,
) -> JsonObject:
    """Download (and optionally shrink) a chunk's videos and write its manifest.

    Args:
        run_dir (Path): Run directory.
        chunk (JsonObject): Plan chunk.
        rows (list[JsonObject]): All input rows.
        routes_path (Path): M4.3 ``routes.jsonl``.
        max_height (int | None): Re-encode height, or None to keep the source.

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
    # Each pool worker shrinks its video before taking the next one, so at most
    # FETCH_WORKERS full-size originals are on disk at once.
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        jobs: list[Future[None]] = [
            pool.submit(
                fetch_video,
                chunk["name"],
                video,
                media_dir / video["path"],
                max_height,
            )
            for video in chunk["videos"]
        ]
        try:
            for job in jobs:
                job.result()
        except BaseException:
            # The chunk is prepared again from scratch, so stop its queued
            # fetches instead of copying the rest first.
            pool.shutdown(cancel_futures=True)
            raise
    paths: set[str] = {video["path"] for video in chunk["videos"]}
    manifest: list[str] = []
    for row in rows:
        path: str = row["video_path"][len(MEDIA_PREFIX) :]
        if path in paths:
            local: JsonObject = {**row, "video_path": str(media_dir / path)}
            manifest.append(json.dumps(local, ensure_ascii=False, sort_keys=True))
    sample_ids: set[str] = {json.loads(line)["sample_id"] for line in manifest}
    write_lines(inputs / "manifest.jsonl", manifest)
    write_lines(inputs / "routes.jsonl", select_route_lines(routes_path, sample_ids))
    prepared: JsonObject = {"samples": len(manifest), "videos": len(paths)}
    write_json(marker, prepared)
    log.info("%s: prepared %s", chunk["name"], prepared)
    return prepared


def run(args: argparse.Namespace) -> None:
    """Plan once, then prepare, run and finish every chunk in order.

    Args:
        args (argparse.Namespace): Parsed options.

    Returns:
        None.
    """
    run_dir: Path = args.run_dir.resolve()
    with args.input.open("r", encoding="utf-8") as source:
        rows: list[JsonObject] = [json.loads(line) for line in source if line.strip()]
    # As in rolling_rest: wait for M4.3 routing, then skip (and list) the
    # questions whose routing failed for good.
    failed: int = wait_for_routing(args.wait_for_pid, args.routes, len(rows))
    routed: set[str] = set(load_categories(args.routes))
    unrouted: list[str] = [
        row["sample_id"] for row in rows if row["sample_id"] not in routed
    ]
    if len(unrouted) != failed:
        raise RuntimeError(
            f"{len(unrouted)} input questions have no route, expected {failed}"
        )
    write_lines(
        run_dir / "unrouted.jsonl", [json.dumps({"sample_id": sid}) for sid in unrouted]
    )
    rows = [row for row in rows if row["sample_id"] in routed]
    plan_path: Path = run_dir / "plan.json"
    if plan_path.exists():
        plan: JsonObject = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        plan = build_plan(rows, video_sources(rows), args.chunk_gb)
        write_json(plan_path, plan)
        log.info("wrote plan: %d chunks", len(plan["chunks"]))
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
    pending: list[JsonObject] = [
        chunk
        for chunk in plan["chunks"]
        if not (run_dir / "runs" / chunk["name"] / "DONE.json").exists()
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        # One background thread prepares the next chunk while the current runs.
        future: Future[JsonObject] | None = None
        if pending:
            future = pool.submit(
                prepare_chunk, run_dir, pending[0], rows, args.routes, args.max_height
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
                    args.routes,
                    args.max_height,
                )
            if prepared["samples"]:
                run_chunk(
                    run_dir,
                    chunk["name"],
                    prepared["samples"],
                    "run_v2.py",
                    runner_args,
                )
            finish_chunk(run_dir, chunk, prepared["samples"])
    log.info("all chunks done")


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
    parser.add_argument("--chunk-gb", type=float, default=60.0)
    parser.add_argument("--max-height", type=int, default=None)
    parser.add_argument("--key-count", type=int, default=3)
    parser.add_argument("--processes", type=int, default=128)
    parser.add_argument("--workers-per-key", default="32,64,32")
    # M4.3 controller to wait for before starting (routing still running).
    parser.add_argument("--wait-for-pid", type=int, default=None)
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
    # rolling_rest's helpers log through their own module logger.
    rolling_rest.log.setLevel(logging.INFO)
    with (args.run_dir / RUN_LOCK).open("a+", encoding="utf-8") as lock:
        try:
            take_lock(lock, f"another rolling driver in {args.run_dir}")
            run(args)
        except Exception:
            log.exception("rolling run stopped")
            raise


if __name__ == "__main__":
    main()
