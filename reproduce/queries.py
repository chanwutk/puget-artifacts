"""Normalize pinned source questions into JSONL for temporal data preparation."""

import argparse
import json
from pathlib import Path
import re

from puget.data.llava import parse_first_turn


def llava_records(root):
    for path in sorted(root.glob("*/*_mc_*.json")):
        for index, record in enumerate(json.loads(path.read_text())):
            sample = f"{path.parent.name}-{record['id']}-{index:05d}-00"
            yield sample, path.relative_to(root).as_posix(), index, record


def llava_rows(root, media):
    for sample, _, _, record in llava_records(root):
        turn = parse_first_turn(record["conversations"])
        video = record["video"]
        yield {
            **media.get(video, {}), "dataset": "llava_video_178k", "video_id": video,
            "sample_id": sample, "question": turn.question, "question_with_choices": turn.question,
            "choices": turn.choices, "answer": turn.answer,
        }


def marathon_question(text, answer):
    stem, _, options = text.partition("Options:")
    choices = {}
    for line in options.strip().splitlines():
        match = re.fullmatch(r"([A-Fa-f])\.\s*(.+)", line.strip())
        if match:
            choices[match[1].upper()] = match[2].strip()
    label = answer.strip()[:1].upper()
    if len(choices) < 2 or label not in choices:
        return None
    question = "\n".join([stem.strip(), *(f"{key}. {value}" for key, value in sorted(choices.items()))])
    return {"question": question, "question_with_choices": question, "choices": choices, "answer": label}


def video_marathon_rows(parquet, media):
    import duckdb

    with duckdb.connect() as db:
        records = db.execute("""
            SELECT id, video, question, answer FROM read_parquet(?)
            WHERE question_type = 'temporality/temporal-perception/mc' ORDER BY id
        """, [str(parquet)]).fetchall()
    for sample, video, text, answer in records:
        if video not in media:
            continue
        stem, _, _ = text.partition("Options:")
        if re.search(r"\d{1,2}:\d{2}", stem):
            kind = "timestamp"
        elif re.search(r"first|last|final|beginning|start|end|opening|middle|halfway", stem, re.I):
            kind = "relative"
        elif re.search(r"after|before|while|during|when", stem, re.I):
            kind = "anchored"
        else:
            continue
        question = marathon_question(text, answer)
        if question is not None:
            yield {
                **media[video], **question, "dataset": "videomarathon",
                "video_id": video, "sample_id": sample, "kind": kind,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llava", type=Path)
    parser.add_argument("--videomarathon", type=Path)
    parser.add_argument("--media-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.llava is None and args.videomarathon is None:
        parser.error("Provide --llava or --videomarathon")
    media = json.loads(args.media_index.read_text())
    with args.output.open("x") as stream:
        datasets = (
            llava_rows(args.llava, media) if args.llava else (),
            video_marathon_rows(args.videomarathon, media) if args.videomarathon else (),
        )
        for rows in datasets:
            for row in rows:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
