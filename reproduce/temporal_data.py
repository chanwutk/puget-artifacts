"""Classify questions, select temporal candidates, or distill evidence ranges."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from puget.data.llava import question_stem
from puget.data.temporal_labels.common import RangeLimits, compact_json, sha256_bytes
from puget.data.temporal_labels.contracts import Route, Sample, TimestampAnchor
from puget.data.temporal_labels.localization import parse_localization, salvage_range_guesses
from puget.data.temporal_labels.muse_api import MuseClient
from puget.data.temporal_labels.output_parsing import answer_letter, range_failure_code
from puget.data.temporal_labels.prompting import load_prompts, localization_prompt, render_prompt
from puget.data.temporal_labels.routing import parse_route
from puget.data.temporal_labels.video import canonicalize_video, frame_rate_hz, render_mask

from .batches import json_rows

PROMPTS = Path(__file__).parent.parent / "puget/data/muse_prompts"
TEMPORAL_CATEGORIES = {"timestamp", "relative_segment", "event_relationship"}


def classify(row, client):
    question = question_stem(row["question"])
    prompt = "QUESTION_JSON: " + json.dumps(question, ensure_ascii=False)
    instructions = (PROMPTS / "classify.md").read_text().strip()
    repair = (PROMPTS / "classify_repair.md").read_text().strip()
    extra = ""
    for _ in range(3):
        reply = client.respond(prompt=prompt, instructions=instructions + extra, file_id=None,
                               effort="max", prompt_cache_key="temporal-classification")
        try:
            route = parse_route(reply.text, question)
        except ValueError as error:
            extra = "\n\n" + render_prompt(repair, validation_error=str(error))
        else:
            return {**row, **asdict(route), "status": "succeeded",
                    "question_sha256": sha256_bytes(question.encode())}
    raise ValueError(f"Could not classify {row['sample_id']} {extra}")


def select(rows, routes, per_kind):
    llava, marathon = [], {}
    for row in rows:
        route = routes.get(row["sample_id"])
        if route is None or route.get("status", "succeeded") != "succeeded":
            continue
        if route["category"] not in TEMPORAL_CATEGORIES:
            continue
        if row["dataset"] not in ("llava_video_178k", "videomarathon"):
            raise ValueError(f"Unsupported source dataset {row['dataset']}")
        routed = {**row, "route": route}
        if row["dataset"] == "llava_video_178k":
            llava.append(routed)
        else:
            kind = row.get("kind", route["category"])
            marathon.setdefault(kind, []).append(routed)
    yield from llava
    for kind in sorted(marathon):
        ranked = sorted(marathon[kind], key=lambda row: (-(row.get("duration_seconds") or 0), row["sample_id"]))
        yield from ranked[:per_kind]


def distill(row, prompts, client, work):
    route = row.get("route")
    if route is None:
        classified = classify(row, client)
        route = {key: classified[key] for key in ("category", "subtype", "evidence", "timestamp_anchors")}
        row = {**row, "route": route}
    sample = Sample(
        row["sample_id"], str(row["video"]), Path(row["video"]), row.get("question_with_choices") or
        "\n".join([row["question"], *(f"{label}. {choice}" for label, choice in sorted(row["choices"].items()))]),
        row["answer"], row["choices"],
        Route(route["category"], route["subtype"],
              tuple(route.get("evidence", route.get("evidence_json", []))),
              tuple(TimestampAnchor(**item) for item in
                    route.get("timestamp_anchors", route.get("timestamp_anchors_json", [])))),
    )
    answer_prompt = render_prompt(prompts.answer, question=sample.question)
    canonical, _, info = canonicalize_video(sample.video_path, work / "canonical")

    def respond(prompt, file_id):
        return client.respond(prompt=prompt, file_id=file_id, effort="max",
                              prompt_cache_key=sample.sample_id).text

    def votes(file_id):
        return [answer_letter(respond(answer_prompt, file_id), sample.choices) == sample.answer for _ in range(3)]

    source_id, _ = client.upload(canonical)
    try:
        text_votes = row.get("question_only_votes")
        dense_votes = row.get("full_video_votes")
        text_votes = votes(None) if text_votes is None else text_votes
        dense_votes = votes(source_id) if dense_votes is None else dense_votes
        evidence = {**row, "question_only_votes": text_votes, "full_video_votes": dense_votes,
                    "question_only_answerable": all(text_votes)}
        if not all(dense_votes) or all(text_votes):
            return {**evidence, "outcome": "skipped" if all(dense_votes) else "dropped"}
        history, seen = [], set()
        for candidate in range(1, 4):
            reply = respond(localization_prompt(sample, prompts, info, history), source_id)
            try:
                localization = parse_localization(sample, reply, info.duration_seconds,
                                                  RangeLimits(sys.maxsize, 1.0, math.inf))
            except ValueError as error:
                history.append({"candidate": candidate, "guess": salvage_range_guesses(reply),
                                "result": f"{range_failure_code(error)}:{str(error)[:240]}"})
                continue
            if localization.preferred_mode == "uncertain":
                return {**evidence, "outcome": "ambiguous"}
            intervals = [asdict(value) for value in localization.ranges]
            key = compact_json(intervals)
            result = "duplicate_previous_proposal"
            if key not in seen:
                seen.add(key)
                selected = work / f"selected-{candidate}.mp4"
                _, selected_info = render_mask(canonical, localization.ranges, selected, selected_only=True)
                if abs(selected_info.duration_seconds - info.duration_seconds) > 2 / max(1, frame_rate_hz(info.frame_rate)):
                    raise ValueError("Masked video changed duration")
                selected_id, _ = client.upload(selected)
                try:
                    if all(votes(selected_id)):
                        return {**evidence, "outcome": "accepted", "training_label": "accepted",
                                "training_ranges": intervals, "ranges": intervals}
                finally:
                    client.delete_file(selected_id)
                result = "selected_footage_insufficient"
            history.append({"candidate": candidate, "ranges": intervals, "result": result})
        return {**evidence, "outcome": "rejected", "proposals": history}
    finally:
        client.delete_file(source_id)


def distill_rows(rows, prompts, client, *, accepted_only):
    for row in rows:
        if accepted_only and not row.get("localized", True):
            yield row
            continue
        with TemporaryDirectory() as work:
            result = distill(row, prompts, client, Path(work))
        if not accepted_only or result.get("outcome") == "accepted":
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("classify", "select", "distill"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--per-kind", type=int, default=5000)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--accepted-only", action="store_true",
                        help="Write accepted distillations and unchanged spatial replay rows")
    parser.add_argument("--base-url", default="https://api.meta.ai/v1")
    args = parser.parse_args()
    if args.accepted_only and args.mode != "distill":
        parser.error("--accepted-only applies to distillation")
    if args.mode == "select":
        if args.routes is None or args.per_kind < 1:
            parser.error("Selection requires --routes and a positive --per-kind")
        routes = {row["sample_id"]: row for row in json_rows(args.routes)}
        with args.output.open("x") as stream:
            for row in select(json_rows(args.input), routes, args.per_kind):
                stream.write(json.dumps(row) + "\n")
        return
    if args.api_key_file is None:
        parser.error("Set --api-key-file for provider calls")
    key = next((line.strip() for line in args.api_key_file.read_text().splitlines() if line.strip()), "")
    if not key:
        parser.error("No API key found in --api-key-file")
    prompts = load_prompts(PROMPTS)
    with closing(MuseClient(key, args.base_url, connections=1)) as client, args.output.open("x") as stream:
        records = json_rows(args.input)
        results = (
            (classify(row, client) for row in records) if args.mode == "classify"
            else distill_rows(records, prompts, client, accepted_only=args.accepted_only)
        )
        for result in results:
            stream.write(json.dumps(result) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
