# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build VideoMarathon temporal-perception inputs for V2 distillation.

Takes the multiple-choice temporal-perception questions of VideoMarathon
(``jylins/videomarathon`` ``train.parquet``, question type
``temporality/temporal-perception/mc``) and sorts each by its question stem:

- ``timestamp``: mentions a clock time such as ``12:30``.
- ``relative``: names a part of the video (first, last, beginning, end...).
- ``anchored``: places it against another event (after, before, while...).
- anything else is left out.

The kinds are a loose substring heuristic (``end`` also matches ``spend``) used
only to pick questions; the distillation routes each question by its M4.3
route. Rows use the M4.3/M6.2 input format, sorted by ``sample_id``;
``video_path`` is ``media/<VideoMarathon video path>``.

Two inputs, by where the videos come from:

- ``--source mirror``: every question whose video is on the
  ``GarrickAI/VideoMarathon`` Hugging Face mirror (Panda-70M videos).
- ``--source hpc``: questions on VideoMarathon's Ego4D and ActivityNet videos
  that the HPC already holds, longest videos first, until each kind reaches
  ``--per-kind`` questions together with the ``--exclude-input`` files
  (earlier inputs; repeatable). Questions in those files are never taken
  again. Rows add ``hpc_path`` and ``hpc_size``. ``--hpc-sources`` holds
  copies of the HPC's metadata and listings::

      ego4d.json                  /path/to/ego4d/ego4d.json
      activity_net.v1-3.min.json  /path/to/activitynet/
      ego4d_540ss.txt             find HPC_DIRS[<source>] -maxdepth 1
      activitynet.txt               -name '*.mp4' -printf '%f %s\\n' (each dir)
      ego4d_full.txt              (optional) same for HPC_DIRS["ego4d_full"]

  With ``ego4d_full.txt``, Ego4D videos missing from the 540p folder are taken
  from ``full_scale`` (same timeline, larger files).
- ``--source panda10m``: questions on VideoMarathon's Panda videos in the
  public ``jylins/panda-10m`` zips (640x360 copies, zipped by duration bucket),
  selected like ``hpc`` (longest bucket first, ``--per-kind``, earlier inputs
  excluded). Rows add ``zip_parts``, ``zip_member`` and ``zip_size``. The zips'
  member lists are read once over HTTP and cached in ``--panda-members``, so a
  rebuild from that file needs no network.

Example::

    python build_videomarathon_input.py --parquet train.parquet --output input.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import duckdb
from rolling_videomarathon import list_mirror, open_remote_zip, PANDA10M

QUESTION_TYPE: str = "temporality/temporal-perception/mc"
# One answer option per line after "Options:", e.g. "A. Opens player packs"
# (a few Panda questions write one letter in lower case: "b. ...").
OPTION: re.Pattern[str] = re.compile(r"^([A-Fa-f])\.\s*(.+)$")
# HPC copies of VideoMarathon's Ego4D and ActivityNet videos. Ego4D uses the
# 540p copies (same duration and 30 fps as full_scale, ~3x smaller).
HPC_DIRS: dict[str, str] = {
    "ego4d": "/path/to/ego4d/v2/video_540ss",
    "activitynet": "/path/to/activitynet/videos",
    "ego4d_full": "/path/to/ego4d/v2/full_scale",
}


def kind_of(stem: str) -> str:
    """Sort a question stem into timestamp, relative, anchored or other.

    Args:
        stem (str): Question text before ``Options:``.

    Returns:
        str: The kind; ``other`` questions are left out.
    """
    if re.search(r"\d{1,2}:\d{2}", stem):
        return "timestamp"
    lower: str = stem.lower()
    if re.search(
        r"(first|last|final|beginning|start|end|opening|middle|halfway)", lower
    ):
        return "relative"
    if re.search(r"(after|before|while|during|when)", lower):
        return "anchored"
    return "other"


def parse_row(
    sample_id: str,
    video: str,
    text: str,
    answer: str,
    url: str,
    data_source: str,
    source_repo: str,
) -> dict[str, Any] | None:
    """Turn one parquet question into an input row.

    Args:
        sample_id (str): VideoMarathon question ID.
        video (str): VideoMarathon video path, e.g. ``panda/<id>.mp4``.
        text (str): Question with its ``Options:`` block.
        answer (str): Answer, starting with the option letter.
        url (str): Source URL of the video.
        data_source (str): Value of the row's ``data_source``.
        source_repo (str): Where the video is fetched from.

    Returns:
        dict[str, Any] | None: The row, or None for an ``other`` question.

    Raises:
        ValueError: If the options or the answer letter cannot be parsed.
    """
    stem, _, options = text.partition("Options:")
    stem = stem.strip()
    kind: str = kind_of(stem)
    if kind == "other":
        return None
    choices: dict[str, str] = {}
    for line in options.strip().splitlines():
        match: re.Match[str] | None = OPTION.match(line.strip())
        if match:
            choices[match.group(1).upper()] = match.group(2).strip()
    letter: str = answer.strip()[:1].upper()
    if len(choices) < 2 or letter not in choices:
        raise ValueError(f"cannot parse the options of {sample_id}")
    question: str = (
        stem
        + "\n"
        + "\n".join(f"{key}. {value}" for key, value in sorted(choices.items()))
    )
    return {
        "sample_id": sample_id,
        "question": question,
        "answer": letter,
        "choices": choices,
        "data_source": data_source,
        "kind": kind,
        "video_path": "media/" + video,
        "source_url": url,
        "source_repo": source_repo,
    }


def parse_or_skip(
    sample_id: str,
    video: str,
    text: str,
    answer: str,
    url: str,
    data_source: str,
    source_repo: str,
) -> dict[str, Any] | None:
    """Like ``parse_row``, but report and skip a question it cannot parse.

    Args:
        sample_id (str): VideoMarathon question ID.
        video (str): VideoMarathon video path.
        text (str): Question with its ``Options:`` block.
        answer (str): Answer, starting with the option letter.
        url (str): Source URL of the video.
        data_source (str): Value of the row's ``data_source``.
        source_repo (str): Where the video is fetched from.

    Returns:
        dict[str, Any] | None: The row, or None if left out.
    """
    try:
        return parse_row(sample_id, video, text, answer, url, data_source, source_repo)
    except ValueError as error:
        print(f"skipped: {error}", file=sys.stderr)
        return None


def questions_on(parquet: Path, videos: set[str]) -> list[tuple[str, ...]]:
    """Read the temporal-perception MCQs whose video is in ``videos``.

    Args:
        parquet (Path): VideoMarathon ``train.parquet``.
        videos (set[str]): VideoMarathon video paths.

    Returns:
        list[tuple[str, ...]]: ``(id, video, question, answer, URL)`` rows.
    """
    return duckdb.sql(
        f"SELECT id, video, question, answer, URL FROM '{parquet}'"
        " WHERE question_type = ? AND video IN (SELECT unnest(?))",
        params=[QUESTION_TYPE, sorted(videos)],
    ).fetchall()


def build(parquet: Path, mirror_videos: set[str]) -> list[dict[str, Any]]:
    """Select and parse every question on a mirror video.

    Args:
        parquet (Path): VideoMarathon ``train.parquet``.
        mirror_videos (set[str]): Video paths on the mirror (``panda/<id>.mp4``).

    Returns:
        list[dict[str, Any]]: Input rows sorted by ``sample_id``.
    """
    rows: list[dict[str, Any]] = []
    for sample_id, video, text, answer, url in questions_on(parquet, mirror_videos):
        row: dict[str, Any] | None = parse_or_skip(
            sample_id,
            video,
            text,
            answer,
            url,
            "videomarathon_panda",
            "GarrickAI/VideoMarathon",
        )
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda item: item["sample_id"])
    return rows


def hpc_videos(sources: Path) -> dict[str, dict[str, Any]]:
    """Map VideoMarathon video paths to their HPC file, size and duration.

    Args:
        sources (Path): Directory with the HPC metadata and listings.

    Returns:
        dict[str, dict[str, Any]]: ``hpc_path``, ``hpc_size`` and
        ``duration`` (seconds, None if unknown) by VideoMarathon video path.
    """
    ego4d: dict[str, Any] = json.loads((sources / "ego4d.json").read_text("utf-8"))
    activitynet: dict[str, Any] = json.loads(
        (sources / "activity_net.v1-3.min.json").read_text("utf-8")
    )
    durations: dict[str, dict[str, float]] = {
        "ego4d": {item["video_uid"]: item["duration_sec"] for item in ego4d["videos"]},
        "activitynet": {
            key: item["duration"] for key, item in activitynet["database"].items()
        },
    }
    videos: dict[str, dict[str, Any]] = {}
    # full_scale comes last and only fills Ego4D videos the 540p folder lacks.
    listings: list[tuple[str, str]] = [
        ("ego4d", "ego4d_540ss.txt"),
        ("activitynet", "activitynet.txt"),
    ]
    if (sources / "ego4d_full.txt").exists():
        listings.append(("ego4d_full", "ego4d_full.txt"))
    for folder, listing in listings:
        source: str = "activitynet" if folder == "activitynet" else "ego4d"
        for line in (sources / listing).read_text("utf-8").splitlines():
            name, _, size = line.rpartition(" ")
            if not name.endswith(".mp4"):
                continue
            stem: str = name[: -len(".mp4")]
            # VideoMarathon names ActivityNet videos v_<YouTube ID>; the HPC
            # files are just <YouTube ID>.mp4.
            video: str = (
                f"ego4d/{name}" if source == "ego4d" else f"activitynet/v_{name}"
            )
            if video in videos:
                continue
            videos[video] = {
                "hpc_path": f"{HPC_DIRS[folder]}/{name}",
                "hpc_size": int(size),
                "duration": durations[source].get(stem),
            }
    return videos


def panda10m_videos(cache: Path) -> dict[str, dict[str, Any]]:
    """Map VideoMarathon Panda video paths to their panda-10m zip member.

    Reads every zip's member list over HTTP the first time and writes it to
    ``cache``; later calls read ``cache``. A video found in several zips keeps
    the first zip in name order.

    Args:
        cache (Path): JSON file with the member lists.

    Returns:
        dict[str, dict[str, Any]]: ``zip_parts``, ``zip_member``, ``zip_size``
        and ``duration`` (the zip's duration bucket start, in seconds) by
        VideoMarathon video path.
    """
    if not cache.exists():
        files: dict[str, int] = {}
        url: str | None = (
            f"https://huggingface.co/api/datasets/{PANDA10M}/tree/main/videos?limit=1000"
        )
        while url:
            with urllib.request.urlopen(url, timeout=120) as response:
                files.update(
                    (item["path"], item["size"])
                    for item in json.load(response)
                    if item["type"] == "file"
                )
                link: str = response.headers.get("Link", "")
            url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
        # x.zip.00, x.zip.01 are byte slices of one archive. A plain x.zip next
        # to them is a different archive (the 22-23 and 28-29 min buckets have
        # both), so split archives get their own key.
        archives: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for path in sorted(files):
            key: str = (
                path if path.endswith(".zip") else re.sub(r"\.\d+$", ".split", path)
            )
            archives[key].append({"path": path, "size": files[path]})
        listing: dict[str, Any] = {}
        for name in sorted(archives):
            with open_remote_zip(archives[name]) as archive:
                members: list[list[Any]] = [
                    [info.filename, info.file_size] for info in archive.infolist()
                ]
            listing[name] = {"parts": archives[name], "members": members}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(listing), encoding="utf-8")
    listing = json.loads(cache.read_text(encoding="utf-8"))
    videos: dict[str, dict[str, Any]] = {}
    for name in sorted(listing):
        # videos/panda_10m_<a>-<b>min_part<k>.zip: a-b minutes long.
        minutes: re.Match[str] | None = re.search(r"_(\d+)-\d+min_", name)
        for member, size in listing[name]["members"]:
            video: str = "panda/" + member.rsplit("/", 1)[-1]
            if video.endswith(".mp4") and video not in videos:
                videos[video] = {
                    "zip_parts": listing[name]["parts"],
                    "zip_member": member,
                    "zip_size": size,
                    "duration": 60.0 * int(minutes.group(1)) if minutes else None,
                }
    return videos


def build_ranked(
    parquet: Path,
    videos: dict[str, dict[str, Any]],
    need: dict[str, int],
    exclude: set[str],
    source_repo: str,
) -> list[dict[str, Any]]:
    """Take questions on known videos, longest first, up to each kind's need.

    Args:
        parquet (Path): VideoMarathon ``train.parquet``.
        videos (dict[str, dict[str, Any]]): By video path, a ``duration``
            (seconds, None if unknown) plus fields to add to each row
            (``hpc_videos`` or ``panda10m_videos`` output).
        need (dict[str, int]): Questions still wanted per kind.
        exclude (set[str]): Sample IDs already taken by earlier inputs.
        source_repo (str): The rows' ``source_repo``.

    Returns:
        list[dict[str, Any]]: Input rows sorted by ``sample_id``.
    """
    candidates: list[tuple[float, str, str, dict[str, Any]]] = []
    for sample_id, video, text, answer, url in questions_on(parquet, set(videos)):
        if sample_id in exclude:
            continue
        source: str = video.split("/")[0]
        row: dict[str, Any] | None = parse_or_skip(
            sample_id, video, text, answer, url, f"videomarathon_{source}", source_repo
        )
        if row is not None:
            info: dict[str, Any] = videos[video]
            row.update((key, value) for key, value in info.items() if key != "duration")
            # Unknown durations go last.
            candidates.append((-(info["duration"] or 0.0), video, sample_id, row))
    candidates.sort(key=lambda item: item[:3])
    taken: collections.Counter[str] = collections.Counter()
    rows: list[dict[str, Any]] = []
    for unused_duration, unused_video, unused_id, row in candidates:
        if taken[row["kind"]] < need.get(row["kind"], 0):
            taken[row["kind"]] += 1
            rows.append(row)
    rows.sort(key=lambda item: item["sample_id"])
    return rows


def main(argv: list[str] | None = None) -> None:
    """Build the chosen input and write it as JSONL.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        None.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=("mirror", "hpc", "panda10m"), default="mirror"
    )
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hpc-sources", type=Path)
    parser.add_argument("--exclude-input", type=Path, action="append", default=[])
    parser.add_argument("--per-kind", type=int, default=5000)
    parser.add_argument("--panda-members", type=Path)
    args: argparse.Namespace = parser.parse_args(argv)
    if args.source == "mirror":
        rows: list[dict[str, Any]] = build(args.parquet, set(list_mirror("panda")))
    else:
        if not args.exclude_input:
            parser.error(f"--source {args.source} needs --exclude-input")
        if args.source == "hpc" and args.hpc_sources is None:
            parser.error("--source hpc needs --hpc-sources")
        if args.source == "panda10m" and args.panda_members is None:
            parser.error("--source panda10m needs --panda-members")
        earlier: list[dict[str, Any]] = [
            json.loads(line)
            for path in args.exclude_input
            for line in path.read_text("utf-8").splitlines()
        ]
        have: collections.Counter[str] = collections.Counter(
            row["kind"] for row in earlier
        )
        need: dict[str, int] = {
            kind: max(0, args.per_kind - have[kind])
            for kind in ("timestamp", "relative", "anchored")
        }
        rows = build_ranked(
            args.parquet,
            (
                hpc_videos(args.hpc_sources)
                if args.source == "hpc"
                else panda10m_videos(args.panda_members)
            ),
            need,
            {row["sample_id"] for row in earlier},
            "hpc" if args.source == "hpc" else PANDA10M,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = args.output.with_name(f".{args.output.name}.tmp")
    with temporary.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    kinds: collections.Counter[str] = collections.Counter(row["kind"] for row in rows)
    videos: int = len({row["video_path"] for row in rows})
    print(json.dumps({"rows": len(rows), "videos": videos, "kinds": kinds}))


if __name__ == "__main__":
    main()
