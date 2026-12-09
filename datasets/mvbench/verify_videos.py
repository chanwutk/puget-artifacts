# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify that MVBench videos on disk are actually usable, not merely present.

Written because "the download finished" has twice not meant "the benchmark can
read it", and both failures were silent:

* **14 files were corrupt** (12 ``star/Charades``, 2 ``clevrer``). The sweep ran,
  exited ``COMPLETED 0:0``, and scored 214 blanks where it should have scored
  200. The re-fetch moved the dense macro mean 68.49 -> 68.55.
* **``.webm`` decoded wrong** under decord's default auto-threading. Not a file
  problem at all -- the bytes were fine and the decoder was at fault. It cost
  ~10% of the benchmark and moved the headline by **1.03 pt**, on a 1.0 pt
  reproduction gate.

lmms-eval catches per-sample exceptions and writes an EMPTY response, so neither
raised. A dead subset just lowers the average. That is the whole reason this
script exists and why it is worth running before a sweep rather than after.

What it checks, and why each one
--------------------------------
1. **Present and non-empty.** Cheap, catches a failed transfer immediately.
2. **Opens, and reports > 0 frames.**
3. **Decodes the FIRST, MIDDLE and LAST frame.** The last one is the point: a
   truncated file usually opens fine and decodes its opening frames happily --
   the damage is at the end. ``probe_mvbench_decode.py`` reads only frame ``[0]``
   and samples 3 files per source, which makes it a fast smoke test but means it
   would not have caught the 14 corrupt files. This checks every file.
4. **Frames are not degenerate.** Reported as a WARNING, not a failure: an
   all-constant decode is the signature of a decoder producing garbage rather
   than erroring (the ``.webm`` class of bug), but a genuinely dark opening
   frame is also normal, so this needs a human look rather than an exit code.

Decoding goes through ``eval.models._video_decode.open_video_reader`` -- the
same constructor the eval path uses, container workarounds included. Verifying
with a different reader than the benchmark uses would prove the wrong thing.

Usage
-----
Any directory::

    python datasets/mvbench/verify_videos.py --dir /path/to/videos

Against a manifest, which additionally reports what is MISSING (a file absent
from disk cannot be caught by scanning the disk)::

    python datasets/mvbench/verify_videos.py \\
        --manifest $STOVE_DATASETS/mvbench/video/MVBench_videos_ntu.txt \\
        --dir $STOVE_DATASETS/mvbench/video/nturgbd

Whole benchmark, recursively::

    python datasets/mvbench/verify_videos.py --dir $STOVE_DATASETS/mvbench/video -r

Exit code is 0 only when nothing is missing and nothing failed, so it can gate a
sweep submission. Warnings do not fail the run but are printed and recorded.

No GPU needed. Decoding is CPU work spread over a process pool.
"""

from __future__ import annotations

import argparse
import bisect
import json
import multiprocessing
import sys
from collections.abc import Iterator
from concurrent.futures import as_completed, Future, ProcessPoolExecutor
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Containers MVBench ships across its 20 subsets. NTU adds .avi, which no other
# subset uses.
VIDEO_SUFFIXES: tuple[str, ...] = (".mp4", ".webm", ".mkv", ".avi", ".mov")
# Below this per-frame standard deviation a frame is treated as flat. uint8
# pixels, so 1.0 is far below anything with real content; the aim is to catch
# an all-black or all-grey decode, not to judge low-contrast footage.
_FLAT_STD: float = 1.0
# Keep skipped-entry diagnostics bounded even for frame-directory datasets.
_SKIPPED_EXAMPLE_LIMIT: int = 10


class TargetCollection(NamedTuple):
    """Files selected for verification and directory-discovery diagnostics.

    Attributes:
        targets (list[Path]): Supported video files to decode.
        missing (list[str]): Manifest entries absent from disk.
        skipped_count (int): Non-video entries not checked in directory mode.
        skipped_examples (tuple[str, ...]): Bounded relative-path examples.
    """

    targets: list[Path]
    missing: list[str]
    skipped_count: int
    skipped_examples: tuple[str, ...]


def _open_video_reader(path: str) -> Any:
    """Open a video through the exact reader used by evaluation.

    Kept as a small seam so CPU-only tests can supply a deterministic reader
    and prove that the verifier touches the first, middle, and last frame.

    Args:
        path (str): Absolute video path.

    Returns:
        Any: The lmms-eval-compatible video reader.
    """
    from eval.models._video_decode import open_video_reader

    return open_video_reader(path)


def check_one(path_str: str) -> dict[str, Any]:
    """Decode-check a single video.

    Runs in a worker process, so it takes and returns plain data and imports
    decord itself rather than inheriting it across a fork.

    Args:
        path_str (str): Absolute path to the video.

    Returns:
        dict[str, Any]: ``{"path", "ok", "frames", "error", "flat"}``.
        ``ok`` False means the benchmark could not read this file. ``flat``
        True means every sampled frame was near-constant -- suspicious, not
        fatal.
    """
    path: Path = Path(path_str)
    out: dict[str, Any] = {
        "path": path_str,
        "ok": False,
        "frames": 0,
        "error": None,
        "flat": False,
    }
    try:
        if not path.is_file():
            out["error"] = "missing"
            return out
        if path.stat().st_size == 0:
            out["error"] = "zero-byte file"
            return out

        reader: Any = _open_video_reader(str(path))
        n: int = len(reader)
        out["frames"] = n
        if n <= 0:
            out["error"] = "zero frames"
            return out

        # First, middle, LAST. The last index is the one that matters: a
        # truncated file decodes its head fine and only fails at the tail.
        stds: list[float] = []
        for idx in sorted({0, n // 2, n - 1}):
            arr: Any = reader[idx].asnumpy()
            if arr.size == 0:
                out["error"] = f"frame {idx} decoded empty"
                return out
            # PER-CHANNEL, not whole-array. A uniform non-grey frame (say all
            # blue) has a large whole-array std purely because the channels
            # differ from each other, so a single std() would call it varied
            # and miss exactly the flat-garbage decode this looks for. Max over
            # channels: flat only if EVERY channel is flat.
            if arr.ndim >= 3:
                # RGB/RGBA-like frames: variation between constant channel
                # values is not spatial detail, so measure each channel alone.
                flat_arr: Any = arr.reshape(-1, arr.shape[-1])
                frame_std: float = float(flat_arr.std(axis=0).max())
            else:
                # A 2-D grayscale image has no channel axis. Treating its final
                # spatial dimension as channels makes horizontal-only gradients
                # look flat because every column is constant down the rows.
                frame_std = float(arr.std())
            stds.append(frame_std)
        out["flat"] = all(s < _FLAT_STD for s in stds)
        out["ok"] = True
        return out
    except Exception as exc:  # noqa: BLE001 - cataloguing failures IS the job
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out


def collect_targets(
    directory: Path, manifest: Optional[Path], recursive: bool
) -> TargetCollection:
    """Decide which files to check, and which expected ones are absent.

    Args:
        directory (Path): Directory holding the videos.
        manifest (Optional[Path]): Newline-separated expected basenames. When
            given it drives the list, so a file that was never downloaded is
            reported -- scanning the directory alone can never notice that.
        recursive (bool): Recurse into subdirectories (directory mode only).

    Returns:
        TargetCollection: Selected videos, missing manifest names, and a bounded
        summary of non-video entries skipped during directory discovery.

    Raises:
        FileNotFoundError: If the directory or manifest does not exist.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"not a directory: {directory}")
    if manifest is not None:
        if not manifest.is_file():
            raise FileNotFoundError(f"manifest not found: {manifest}")
        names: list[str] = [
            ln.strip() for ln in manifest.read_text().splitlines() if ln.strip()
        ]
        present: list[Path] = []
        missing: list[str] = []
        for name in names:
            candidate: Path = directory / name
            if candidate.is_file():
                present.append(candidate)
            else:
                missing.append(name)
        return TargetCollection(present, missing, 0, ())
    walker: Iterator[Path] = directory.rglob("*") if recursive else directory.iterdir()
    found: list[Path] = []
    skipped_count: int = 0
    skipped_examples: list[str] = []
    for candidate in walker:
        if candidate.is_file() and candidate.suffix.lower() in VIDEO_SUFFIXES:
            found.append(candidate)
            continue
        # In recursive mode, directory entries are only traversal structure;
        # their unsupported children are counted individually. In shallow mode
        # a directory itself represents content the command did not inspect.
        if candidate.is_file() or (not recursive and candidate.is_dir()):
            skipped_count += 1
            relative_candidate: str = candidate.relative_to(directory).as_posix()
            bisect.insort(skipped_examples, relative_candidate)
            if len(skipped_examples) > _SKIPPED_EXAMPLE_LIMIT:
                skipped_examples.pop()
    return TargetCollection(sorted(found), [], skipped_count, tuple(skipped_examples))


def _positive_worker_count(value: str) -> int:
    """Parse a positive process-pool size for argparse.

    Args:
        value (str): Command-line value.

    Returns:
        int: Positive worker count.

    Raises:
        argparse.ArgumentTypeError: If the value is not a positive integer.
    """
    try:
        workers: int = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("workers must be an integer") from exc
    if workers <= 0:
        raise argparse.ArgumentTypeError("workers must be positive")
    return workers


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse verifier command-line options.

    Args:
        argv (Optional[list[str]]): Explicit arguments for tests, or ``None``
            for ``sys.argv``.

    Returns:
        argparse.Namespace: Parsed verifier options.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Directory of videos.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Expected basenames; also reports missing files.",
    )
    parser.add_argument("-r", "--recursive", action="store_true")
    parser.add_argument("-j", "--workers", type=_positive_worker_count, default=8)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the full per-file result here.",
    )
    return parser.parse_args(argv)


def _print_empty_target_error(directory: Path) -> None:
    """Explain why a zero-file verification cannot pass.

    Args:
        directory (Path): Directory that yielded no targets.

    Returns:
        None.
    """
    print(
        f"\nNOTHING TO CHECK under {directory}.\n"
        "  * If videos live in per-source subdirectories, pass -r.\n"
        "  * If you expect specific files, pass --manifest so absent ones "
        "are reported.\n"
        "Refusing to exit 0: a gate that checked nothing has not passed.",
        file=sys.stderr,
    )


def _print_missing(missing: list[str]) -> None:
    """Print a bounded summary of files absent from disk.

    Args:
        missing (list[str]): Missing manifest basenames.

    Returns:
        None.
    """
    if not missing:
        return
    print(f"MISSING from disk: {len(missing)}")
    for name in missing[:10]:
        print(f"  - {name}")
    if len(missing) > 10:
        print(f"  ... and {len(missing) - 10} more")


def _print_skipped(skipped_count: int, skipped_examples: tuple[str, ...]) -> None:
    """Report directory entries that the video decoder did not inspect.

    This is especially important for MVBench's frame-directory sources: a
    recursive scan can verify every container file while silently checking none
    of the JPEG frames used by those subsets.

    Args:
        skipped_count (int): Number of non-video entries skipped.
        skipped_examples (tuple[str, ...]): Bounded relative-path examples.

    Returns:
        None.
    """
    if skipped_count == 0:
        return
    print(
        f"SKIPPED non-video entries: {skipped_count} "
        "(these were not decode-verified)"
    )
    for name in skipped_examples:
        print(f"  - {name}")
    if skipped_count > len(skipped_examples):
        print(f"  ... and {skipped_count - len(skipped_examples)} more")


def _worker_error(path: Path, exc: Exception) -> dict[str, Any]:
    """Represent a process-pool failure as an ordinary failed result.

    Args:
        path (Path): Video assigned to the failed future.
        exc (Exception): Failure raised by the worker future.

    Returns:
        dict[str, Any]: Normalized failed result.
    """
    return {
        "path": str(path),
        "ok": False,
        "frames": 0,
        "flat": False,
        "error": f"worker died: {type(exc).__name__}: {exc}",
    }


def _check_targets(targets: list[Path], workers: int) -> list[dict[str, Any]]:
    """Decode targets in spawn-based workers and retain every outcome.

    Args:
        targets (list[Path]): Video paths to verify.
        workers (int): Process-pool size.

    Returns:
        list[dict[str, Any]]: Per-file results sorted by path.
    """
    results: list[dict[str, Any]] = []
    # spawn, not fork: decord holds native/threading state that does not survive
    # a fork cleanly, and a hung pool here would look like a slow disk.
    context: BaseContext = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures: dict[Future[dict[str, Any]], Path] = {
            pool.submit(check_one, str(path)): path for path in targets
        }
        for index, future in enumerate(as_completed(futures), 1):
            try:
                result: dict[str, Any] = future.result()
            except Exception as exc:  # noqa: BLE001 - catalogue worker death
                result = _worker_error(futures[future], exc)
            results.append(result)
            if not result["ok"]:
                print(f"  FAIL {Path(result['path']).name}: {result['error']}")
            if index % 50 == 0:
                print(f"  ... {index}/{len(targets)}", flush=True)
    return sorted(results, key=lambda result: str(result["path"]))


def _write_json_report(
    output: Path,
    directory: Path,
    missing: list[str],
    skipped_count: int,
    skipped_examples: tuple[str, ...],
    results: list[dict[str, Any]],
) -> None:
    """Write the machine-readable verification report.

    Args:
        output (Path): Destination JSON path.
        directory (Path): Verified directory.
        missing (list[str]): Missing manifest basenames.
        skipped_count (int): Number of non-video directory entries skipped.
        skipped_examples (tuple[str, ...]): Bounded relative-path examples.
        results (list[dict[str, Any]]): Per-file verification results.

    Returns:
        None.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "dir": str(directory),
        "missing": missing,
        "skipped_count": skipped_count,
        "skipped_examples": list(skipped_examples),
        "results": results,
    }
    output.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {output}")


def _report_results(results: list[dict[str, Any]], missing: list[str]) -> int:
    """Print a human summary and compute the verification exit status.

    Args:
        results (list[dict[str, Any]]): Per-file verification results.
        missing (list[str]): Missing manifest basenames.

    Returns:
        int: Zero only when every expected file decoded.
    """
    failed: list[dict[str, Any]] = [result for result in results if not result["ok"]]
    flat: list[dict[str, Any]] = [
        result for result in results if result["ok"] and result["flat"]
    ]
    print(
        f"\nchecked={len(results)}  ok={len(results) - len(failed)}  "
        f"failed={len(failed)}  missing={len(missing)}  flat-warning={len(flat)}"
    )
    if flat:
        print(
            "\nWARNING: every sampled frame was near-constant in these files. "
            "That is the signature of a decoder emitting garbage rather than "
            "raising -- the .webm class of bug. Look at one before trusting them:"
        )
        for result in flat[:10]:
            print(f"  - {Path(result['path']).name}")
    if not failed and not missing:
        return 0
    print(
        "\nDo NOT run a sweep on this. lmms-eval writes an empty response "
        "for an unreadable video and still exits 0:0, so these would "
        "silently lower the mean instead of failing.",
        file=sys.stderr,
    )
    return 1


def main() -> int:
    """Verify a set of videos and report.

    Returns:
        int: 0 if nothing is missing and every file decoded, else 1.
    """
    args: argparse.Namespace = _parse_args()

    collection: TargetCollection = collect_targets(
        args.dir, args.manifest, args.recursive
    )
    targets: list[Path] = collection.targets
    missing: list[str] = collection.missing
    print(f"checking {len(targets)} file(s) under {args.dir}")
    _print_skipped(collection.skipped_count, collection.skipped_examples)
    if not targets and not missing:
        # Zero files checked is NOT a pass. Reachable two ways that both look
        # like success: pointing at a directory the download has not populated
        # yet, and forgetting -r on a parent whose videos live in per-source
        # subdirectories (which is MVBench's actual layout). Either way the
        # operator gets a green light on an unverified corpus, which is the
        # failure mode this whole script exists to prevent.
        _print_empty_target_error(args.dir)
        return 1
    _print_missing(missing)
    results: list[dict[str, Any]] = _check_targets(targets, args.workers)
    if args.json_out is not None:
        _write_json_report(
            args.json_out,
            args.dir,
            missing,
            collection.skipped_count,
            collection.skipped_examples,
            results,
        )
    return _report_results(results, missing)


if __name__ == "__main__":
    sys.exit(main())
