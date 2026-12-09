# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export finished M6.2 v3 samples as one training JSONL for the HPC.

Every worker shard of ``full_v3_max`` and of each ``rest_v1/runs/<part>`` is
opened read-only, and only ``status='succeeded'`` rows are used, so a live
run can be exported at any time. The output directory gets three files:

- ``samples.jsonl``: one row per finished sample, every outcome, with every
  proposal's masked ranges and validation votes.
- ``README.md``: field meanings, the training rule, and timeline conventions.
- ``manifest.json``: counts, input digests, and both files' SHA-256. It is
  written last, so a directory without it is an unfinished export.

Training rule: an accepted sample trains on its confirmed ranges. Rejected
samples whose ranges passed the sufficiency test are also used: a *sufficient* proposal is one whose selected footage
passed every validation round run on it. Those ranges answer the question
but were never confirmed as necessary; usually the complement video still
answered it too. When several proposals are sufficient, the first is used,
because later candidates were widened to defeat the complement. Every
proposal is exported with its ``sufficient`` flag, so a trainer can pick
another. ``training_label`` says which rule applied, so a trainer can still
keep only accepted samples.

Each proposal's masked ranges are recomputed with the pipeline's own
``parse_ranges`` and the part's recorded caps, then checked against the
digest in the stored mask filename. The export stops on any mismatch rather
than write ranges that differ from what Muse was shown.

Usage:
    venv/bin/python export_v3.py --data-root /path/to/data-root \\
        --output-dir <artifacts>/export_v3_YYYYMMDD
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import json
import logging
import sqlite3
import subprocess
from pathlib import Path
from typing import NamedTuple

import yaml
from distill_utils.common import (
    compact_json,
    JsonObject,
    mask_digest,
    MASK_VERSION,
    sha256_file,
    TimeRange,
)
from distill_utils.output_parsing import parse_ranges
from report_data import open_shard, read_contract, shard_paths

# This file's directory; results_config.yaml lives here.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
# The rolling run over the rest of LLaVA-Video-178K, next to full_v3_max.
REST_RUN_NAME: str = "rest_v1"
# Every exported record must come from this pipeline contract.
SOURCE_SCHEMA: str = "m62-distillation-v3"
# Names this file's row layout.
EXPORT_SCHEMA: str = "m62-training-export-v1"
# calls.validation_votes adds this failure when fewer than 2 of the 3
# selected-footage votes are correct.
INSUFFICIENT: str = "selected_footage_insufficient"

# Only the needed JSON is pulled out in SQLite, so the large ``calls`` list
# (with raw provider responses) is never loaded into Python. calls[3] is the
# first full_video vote (after three question_only votes); its media_sha256
# is the canonical video digest that every mask filename is derived from.
SUCCEEDED_QUERY: str = """
SELECT json_remove(result_json, '$.calls'),
       json_extract(result_json, '$.calls[3].stage'),
       json_extract(result_json, '$.calls[3].media_sha256')
FROM samples WHERE status = 'succeeded' ORDER BY sample_id
"""

README_TEXT: str = """\
# M6.2 v3 distillation export

Muse Spark 1.3 temporal-relevance labels for LLaVA-Video-178K
multiple-choice questions, written by `exprs/M6.2_temporal_relevance_data/export_v3.py`.

- `samples.jsonl`: one JSON object per finished sample, every outcome.
- `manifest.json`: counts, input digests, and the SHA-256 of the other files.

## Which samples to train on

`training_label` is set for:

- `accepted`: the candidate passed development and confirmation. If
  `validation_mode` is `selected_and_complement`, the complement (everything
  outside the ranges) also failed to answer, so the ranges are necessary too.
  If it is `question_only_answerable`, Muse answered the question without
  the video in all 3 `question_only_votes`, so only sufficiency was tested.
- `sufficient`: not accepted, but this candidate's selected footage passed
  every validation round run on it (at least 2 of 3 votes correct each time).
  The ranges answer the question, but necessity was not confirmed: usually
  the complement still answered it too.

`training_ranges` are that candidate's ranges and `training_candidate` its
number. When several candidates were sufficient, it is the first (the
tightest; later ones were widened to defeat the complement). Rows with
`training_label: null` (every dropped row, and any row with no sufficient
candidate) have no training ranges.

`proposals` keeps every candidate: its parsed Muse output, `masked_ranges`
(what Muse was shown), the `development` and `confirmation` vote records,
`failures` (the codes that failed it; empty only if it was confirmed or
never validated) and `sufficient`.

`max_candidates` is 5 for `full_v3_max` and rest_v1 parts up to
`temporal_02.part3`, and 3 afterwards; do not assume a fixed limit.

## Finding the video

`subset` and `member` name a member of
`<datasets>/llava_video_178k/<subset>/<subset>_videos_N.tar.gz`; that
directory's `_tar_index.json` gives N. `source_sha256` is the SHA-256 of the
member's bytes; check it after extraction. The same video bytes can sit
under several subset/member paths (e.g. NextQA under both `*_academic_v0_1`
and `*_nextqa`), so group by `source_sha256` when splitting by video.

## Timeline

- Ranges are half-open `[start_seconds, end_seconds)` in seconds since the
  video's first decoded frame. Muse saw a stream copy of the source (Flash
  `vp6f` sources were re-encoded to H.264), and masks were cut on that
  copy's timeline, which FFmpeg starts at 0. Masks made before 2026-10-01
  also applied `setpts=PTS-STARTPTS`, which gives the same times.
- Index-based decoders (torchvision, the Qwen processor's frame sampling,
  decord on MP4) need no shift: a frame's time is index / fps.
- Absolute-PTS consumers (ffmpeg `-ss`, PyAV seek,
  `read_video(start_pts=..., pts_unit="sec")`) must add the source video
  stream's `start_time` (`ffprobe -select_streams v:0`). It is 0 for about 91%
  of sources and at most 0.067 s otherwise.
- `duration_seconds` is the video stream's duration, not the container's.
  Check that a decode's frame count divided by its fps is within two
  frames of it.
- Prefer torchvision: decord drifts on VP9-in-MKV sources.
"""


class Part(NamedTuple):
    """One v3 run directory to export.

    Attributes:
        run (str): ``full_v3_max`` or ``rest_v1``.
        part (str): The run directory's name (equal to ``run`` for full_v3_max).
        path (Path): Directory with ``run_v3.json`` and ``workers/``.
        manifest (Path): Input JSONL this part was launched with.
        subset (str | None): Subset of every row, or None when each input
            row names its own ``data_source``.
    """

    run: str
    part: str
    path: Path
    manifest: Path
    subset: str | None


class Video(NamedTuple):
    """Where one sample's video lives, plus the input fields used to check the join.

    Attributes:
        subset (str): LLaVA-Video-178K subset (archive directory).
        member (str): Member path inside the subset's archives.
        question (str): Question text the run was given.
        answer (str): Gold letter the run was given.
        choices (dict[str, str]): Option letters the run was given.
    """

    subset: str
    member: str
    question: str
    answer: str
    choices: dict[str, str]


def member_of(video_path: str) -> str:
    """Return the archive member path of a staged video.

    Both runs extracted the archives into a ``media/`` directory, so the
    member is the path after the first ``media`` component.

    Args:
        video_path (str): ``media/<member>`` or ``<staging root>/media/<member>``.

    Returns:
        str: The member path.

    Raises:
        ValueError: If the path has no ``media`` component.
    """
    parts: tuple[str, ...] = Path(video_path).parts
    if "media" not in parts:
        raise ValueError(f"no media/ directory in {video_path}")
    return "/".join(parts[parts.index("media") + 1 :])


def full_subset(manifest: Path) -> str:
    """Find the one subset that full_v3_max's input was drawn from.

    Its input rows have no ``data_source``; the ``input.manifest.json`` next to
    them lists the archives they came from.

    Args:
        manifest (Path): full_v3_max ``input.jsonl``.

    Returns:
        str: The subset directory name of every archive.

    Raises:
        ValueError: If the archives span more than one subset.
    """
    info: JsonObject = json.loads(
        manifest.with_name("input.manifest.json").read_text(encoding="utf-8")
    )
    subsets: set[str] = {Path(item["path"]).parent.name for item in info["archives"]}
    if len(subsets) != 1:
        raise ValueError(f"full input spans subsets {sorted(subsets)}")
    return subsets.pop()


def list_parts(data_root: Path) -> list[Part]:
    """List full_v3_max and every rest_v1 part, in that order.

    pilot_v3_max is left out: it re-ran full_v3_max's sample ids.

    Args:
        data_root (Path): Root that the run and input paths in
            ``results_config.yaml`` are relative to.

    Returns:
        list[Part]: Parts to export.
    """
    config: JsonObject = yaml.safe_load(
        (EXPERIMENT_DIR / "results_config.yaml").read_text(encoding="utf-8")
    )
    full_run: Path = data_root / config["runs"]["full"]
    full_input: Path = data_root / config["inputs"]["manifest"]
    parts: list[Part] = [
        Part(
            full_run.name, full_run.name, full_run, full_input, full_subset(full_input)
        )
    ]
    rest_run: Path = full_run.parent / REST_RUN_NAME
    for path in sorted((rest_run / "runs").iterdir()):
        if (path / "run_v3.json").exists():
            manifest: Path = rest_run / "inputs" / path.name / "manifest.jsonl"
            parts.append(Part(REST_RUN_NAME, path.name, path, manifest, None))
    return parts


def load_videos(part: Part, contract: JsonObject) -> dict[str, Video]:
    """Read a part's input rows, checking they are the ones it ran on.

    Args:
        part (Part): Part to read.
        contract (JsonObject): The part's ``run_v3.json``.

    Returns:
        dict[str, Video]: Video and input fields by sample id.

    Raises:
        ValueError: If the input file's digest differs from the contract's.
    """
    if sha256_file(part.manifest) != contract["manifest_sha256"]:
        raise ValueError(f"{part.part}: input manifest digest differs from run_v3.json")
    videos: dict[str, Video] = {}
    with part.manifest.open(encoding="utf-8") as lines:
        for line in lines:
            row: JsonObject = json.loads(line)
            subset: str = part.subset if part.subset is not None else row["data_source"]
            videos[row["sample_id"]] = Video(
                subset,
                member_of(row["video_path"]),
                row["question"],
                row["answer"],
                row["choices"],
            )
    return videos


def masked_ranges(
    parsed: JsonObject, duration: float, config: JsonObject
) -> tuple[list[JsonObject] | None, str | None]:
    """Recompute the ranges one parsed proposal masked.

    Standard proposals mask their ``ranges``. Timestamp proposals mask the
    preferred interpretation's ranges, and nothing when the preferred mode
    is ``uncertain`` (as in ``parse_timestamp_localization``).

    Args:
        parsed (JsonObject): The proposal's stored ``parsed`` output.
        duration (float): Canonical video duration in seconds.
        config (JsonObject): The part's ``pipeline_config``.

    Returns:
        tuple[list[JsonObject] | None, str | None]: Sorted, merged
            ``{start_seconds, end_seconds}`` ranges (None if nothing was
            masked) and the preferred timestamp mode (None for standard).
    """
    if "ranges" in parsed:
        raw: list[JsonObject] = parsed["ranges"]
        mode: str | None = None
    else:
        mode = parsed["preferred_mode"]
        if mode == "uncertain":
            return None, mode
        raw = next(
            item["ranges"] for item in parsed["interpretations"] if item["mode"] == mode
        )
    ranges: tuple[TimeRange, ...] = parse_ranges(
        compact_json({"ranges": raw}),
        duration,
        max_ranges=config["max_ranges"],
        max_selected_fraction=config["max_selected_fraction"],
        max_selected_seconds=config["max_selected_seconds"],
    )
    return [dataclasses.asdict(item) for item in ranges], mode


def export_proposal(
    proposal: JsonObject, duration: float, canonical_digest: str, config: JsonObject
) -> JsonObject:
    """Convert one stored proposal into its export form.

    Args:
        proposal (JsonObject): One entry of the record's ``proposals``.
        duration (float): Canonical video duration in seconds.
        canonical_digest (str): SHA-256 of the canonical MP4.
        config (JsonObject): The part's ``pipeline_config``.

    Returns:
        JsonObject: Candidate number, parsed output, masked ranges, gate
            records, failure codes, and whether it was sufficient.

    Raises:
        ValueError: If the recomputed ranges do not match the mask filename.
    """
    candidate: int = proposal["candidate"]
    parsed: JsonObject | None = proposal["parsed"]
    ranges: list[JsonObject] | None = None
    mode: str | None = None
    if parsed is not None:
        ranges, mode = masked_ranges(parsed, duration, config)
    # A mask was rendered only for proposals that went to validation.
    filename: str | None = proposal.get("selected_video_filename")
    if filename is not None:
        if ranges is None:
            raise ValueError(f"candidate {candidate}: {filename} has no ranges")
        digest: str = mask_digest(canonical_digest, compact_json(ranges))
        if filename != f"c{candidate}_{digest}_selected.mp4":
            raise ValueError(f"candidate {candidate}: ranges differ from {filename}")
    development: JsonObject | None = proposal["development"]
    confirmation: JsonObject | None = proposal["confirmation"]
    gates: list[JsonObject] = [g for g in (development, confirmation) if g is not None]
    return {
        "candidate": candidate,
        "parsed": parsed,
        "preferred_mode": mode,
        "masked_ranges": ranges,
        "development": development,
        "confirmation": confirmation,
        # Codes only ("invalid_json:<parser message>" -> "invalid_json").
        # run_v3 stores parse, duplicate and development failures on the
        # proposal; a failed confirmation round is only in its gate record.
        "failures": [item.split(":", 1)[0] for item in proposal.get("failures", [])]
        + (confirmation["failures"] if confirmation is not None else []),
        "sufficient": bool(gates)
        and all(INSUFFICIENT not in g["failures"] for g in gates),
    }


def training_choice(
    record: JsonObject, proposals: list[JsonObject]
) -> tuple[str | None, int | None, list[JsonObject] | None]:
    """Pick the ranges a sample trains on (see the module docstring).

    Args:
        record (JsonObject): The stored audit record (without ``calls``).
        proposals (list[JsonObject]): The record's exported proposals.

    Returns:
        tuple[str | None, int | None, list[JsonObject] | None]: Label
            (``accepted``, ``sufficient`` or None), candidate number, ranges.

    Raises:
        ValueError: If an accepted record's final ranges differ from its last
            proposal's recomputed ranges.
    """
    if record["outcome"] == "accepted":
        # run_v3 stops right after the confirmed proposal, so it is the last.
        accepted: JsonObject = proposals[-1]
        if (
            accepted["candidate"] != record["candidate"]
            or accepted["masked_ranges"] != record["final_ranges"]
        ):
            raise ValueError("accepted ranges differ from final_ranges")
        return "accepted", accepted["candidate"], accepted["masked_ranges"]
    for proposal in proposals:
        if proposal["sufficient"]:
            return "sufficient", proposal["candidate"], proposal["masked_ranges"]
    return None, None, None


def export_sample(
    part: Part,
    config: JsonObject,
    video: Video,
    record: JsonObject,
    canonical_digest: str,
) -> JsonObject:
    """Build one ``samples.jsonl`` row.

    Args:
        part (Part): Part the sample finished in.
        config (JsonObject): The part's ``pipeline_config``.
        video (Video): The sample's input row.
        record (JsonObject): The stored audit record (without ``calls``).
        canonical_digest (str): SHA-256 of the canonical MP4.

    Returns:
        JsonObject: The exported row.

    Raises:
        ValueError: If the record and its input row disagree.
    """
    if record["schema_version"] != SOURCE_SCHEMA:
        raise ValueError(f"schema {record['schema_version']}")
    if (record["question"], record["answer"], record["choices"]) != (
        video.question,
        video.answer,
        video.choices,
    ):
        raise ValueError("question, answer or choices differ from the input row")
    if member_of(record["source_video_path"]) != video.member:
        raise ValueError("source video differs from the input row")
    duration: float = record["video_duration_seconds"]
    proposals: list[JsonObject] = [
        export_proposal(item, duration, canonical_digest, config)
        for item in record["proposals"]
    ]
    label, candidate, ranges = training_choice(record, proposals)
    return {
        "run": part.run,
        "part": part.part,
        "sample_id": record["sample_id"],
        "subset": video.subset,
        "member": video.member,
        # The canonical file is named by the SHA-256 of the source video bytes.
        "source_sha256": Path(record["canonical_video_filename"]).stem,
        "duration_seconds": duration,
        "question": record["question"],
        "choices": record["choices"],
        "answer": record["answer"],
        "route": record["route"],
        "outcome": record["outcome"],
        "reason": record["reason"],
        "validation_mode": record["validation_mode"],
        "question_only_votes": record["question_only_votes"],
        "full_video_votes": record["full_video_votes"],
        "max_candidates": config["max_candidates"],
        "proposals": proposals,
        "training_label": label,
        "training_candidate": candidate,
        "training_ranges": ranges,
    }


def read_succeeded(shard: Path) -> list[tuple[JsonObject, str]]:
    """Read one worker shard's finished records.

    Args:
        shard (Path): Worker shard path.

    Returns:
        list[tuple[JsonObject, str]]: Each record (without ``calls``) and its
            canonical video digest, ordered by sample id.

    Raises:
        ValueError: If calls[3] is not the first full_video vote.
    """
    connection: sqlite3.Connection = open_shard(shard)
    try:
        rows: list[tuple[str, str, str]] = connection.execute(
            SUCCEEDED_QUERY
        ).fetchall()
    finally:
        connection.close()
    records: list[tuple[JsonObject, str]] = []
    for record_json, stage, canonical_digest in rows:
        record: JsonObject = json.loads(record_json)
        if stage != "full_video":
            raise ValueError(f"{shard}: {record['sample_id']} calls[3] is {stage}")
        records.append((record, canonical_digest))
    return records


def status_counts(shard: Path) -> collections.Counter[str]:
    """Count one worker shard's rows by status.

    Args:
        shard (Path): Worker shard path.

    Returns:
        collections.Counter[str]: Rows per status.
    """
    connection: sqlite3.Connection = open_shard(shard)
    try:
        query: str = "SELECT status, count(*) FROM samples GROUP BY status"
        return collections.Counter(dict(connection.execute(query).fetchall()))
    finally:
        connection.close()


def git_commit() -> str | None:
    """Return the checkout's HEAD commit, if this file is in a git checkout.

    Returns:
        str | None: Commit hash, or None outside git.
    """
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        ["git", "-C", str(EXPERIMENT_DIR), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def export(data_root: Path, output_dir: Path) -> JsonObject:
    """Write ``samples.jsonl``, ``README.md`` and ``manifest.json``.

    Args:
        data_root (Path): Root that the run and input paths in
            ``results_config.yaml`` are relative to.
        output_dir (Path): New directory to create.

    Returns:
        JsonObject: The manifest that was written.

    Raises:
        FileExistsError: If ``output_dir`` already exists.
        ValueError: If a check fails (see the helpers) or a sample id repeats.
    """
    output_dir.mkdir(parents=True)
    log: logging.Logger = logging.getLogger("export_v3")
    counts: collections.Counter[tuple[str, str, str | None]] = collections.Counter()
    pairs: collections.Counter[tuple[str, str]] = collections.Counter()
    seen: set[str] = set()
    parts: list[JsonObject] = []
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as out:
        for part in list_parts(data_root):
            contract: JsonObject = read_contract(part.path)
            if contract["mask_version"] != MASK_VERSION:
                raise ValueError(
                    f"{part.part}: mask version {contract['mask_version']}"
                )
            config: JsonObject = contract["pipeline_config"]
            videos: dict[str, Video] = load_videos(part, contract)
            statuses: collections.Counter[str] = collections.Counter()
            for shard in shard_paths(part.path):
                statuses.update(status_counts(shard))
                for record, canonical_digest in read_succeeded(shard):
                    sample_id: str = record["sample_id"]
                    if sample_id in seen:
                        raise ValueError(f"{sample_id} finished in two parts")
                    seen.add(sample_id)
                    try:
                        row: JsonObject = export_sample(
                            part, config, videos[sample_id], record, canonical_digest
                        )
                    except ValueError as error:
                        raise ValueError(f"{part.part} {sample_id}: {error}") from error
                    out.write(compact_json(row) + "\n")
                    counts[(part.run, row["outcome"], row["training_label"])] += 1
                    pairs[(row["source_sha256"], row["question"])] += 1
            parts.append(
                {
                    "run": part.run,
                    "part": part.part,
                    "max_candidates": config["max_candidates"],
                    "manifest_sha256": contract["manifest_sha256"],
                    "planned": contract["count"],
                    "statuses": dict(sorted(statuses.items())),
                }
            )
            log.info("%s: %s", part.part, dict(sorted(statuses.items())))
    (output_dir / "README.md").write_text(README_TEXT, encoding="utf-8")
    manifest: JsonObject = {
        "schema": EXPORT_SCHEMA,
        "created_at": datetime.datetime.now()
        .astimezone()
        .isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "export_v3_sha256": sha256_file(Path(__file__)),
        "samples": len(seen),
        "in_training": sum(n for (_, _, label), n in counts.items() if label),
        "counts": [
            {"run": run, "outcome": outcome, "training_label": label, "samples": n}
            # str() sorts the None label without a TypeError.
            for (run, outcome, label), n in sorted(counts.items(), key=str)
        ],
        # Same video bytes and question text under more than one sample id.
        "repeated_video_question_pairs": sum(1 for n in pairs.values() if n > 1),
        "parts": parts,
        "files": {
            name: sha256_file(output_dir / name)
            for name in ("samples.jsonl", "README.md")
        },
    }
    # Human-read, so indented; written last to mark the export complete.
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    """Parse arguments and run the export.

    Returns:
        None.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    manifest: JsonObject = export(args.data_root, args.output_dir)
    logging.info(
        "%d samples, %d in training -> %s",
        manifest["samples"],
        manifest["in_training"],
        args.output_dir,
    )


if __name__ == "__main__":
    main()
