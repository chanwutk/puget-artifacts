"""Stage videos and attach source questions and frame metadata to selected rosters."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import NamedTemporaryFile

from puget.data.llava import parse_first_turn
from puget.verification.qwen import MAX_VISUAL_TOKENS

from .batches import json_rows
from .queries import marathon_question
from .run import HUB, digest

SOURCE_REVISIONS = {
    "lmms-lab/LLaVA-Video-178K": HUB["llava-qa"][1],
    "GarrickAI/VideoMarathon": "07827cb6bd43fd85b236a958a126a08a074d2cf0",
}


def stage_media(rows, output):
    from huggingface_hub import hf_hub_download

    output.mkdir(parents=True, exist_ok=True)
    locations = {}
    for row in rows:
        if "source" not in row:
            continue
        source = row["source"]
        key = source["repo"], source["file"]
        locations.setdefault(key, []).append(source)
    local = {}
    for (repo, file), sources in locations.items():
        path = Path(hf_hub_download(repo, file, repo_type="dataset", revision=SOURCE_REVISIONS[repo]))
        members = {source["member"]: source for source in sources if "member" in source}
        if not members:
            local[(repo, file, None)] = path
            continue
        with tarfile.open(path, "r|*") as archive:
            for item in archive:
                if item.name not in members:
                    continue
                if not item.isfile():
                    raise ValueError(f"Expected a regular file for {item.name}")
                source = members.pop(item.name)
                key = (repo, file, item.name)
                tag = hashlib.sha256(json.dumps(key).encode()).hexdigest()
                destination = output / f"{tag}{Path(item.name).suffix}"
                with archive.extractfile(item) as content, NamedTemporaryFile(dir=output) as temporary:
                    shutil.copyfileobj(content, temporary)
                    temporary.flush()
                    if source.get("sha256") and digest(Path(temporary.name)) != source["sha256"]:
                        raise ValueError(f"Archive member digest differs for {item.name}")
                    shutil.copyfile(temporary.name, destination)
                local[key] = destination
                if not members:
                    break
        if members:
            raise ValueError(f"Archive is missing {len(members)} selected files")
    for row in rows:
        if "source" in row:
            source = row["source"]
            path = local[(source["repo"], source["file"], source.get("member"))]
            if "member" not in source and source.get("sha256") and digest(path) != source["sha256"]:
                raise ValueError(f"File digest differs for {source['file']}")
            row = {**row, "video": str(path.resolve())}
        yield row


def source_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Expected a source-relative path: {name}")
    return root.joinpath(*relative.parts)


def fitted_grid(height, width, requested_frames):
    scale = min(1.0, 1440 / height, 2560 / width)
    height, width = max(1, int(height * scale)), max(1, int(width * scale))

    def grid(scale):
        return max(1, round(height * scale / 32)), max(1, round(width * scale / 32))

    def fits(shape):
        h, w = shape
        tokens_per_pair = h * w + math.ceil(h / 8) * math.ceil(w / 8)
        return requested_frames // 2 * tokens_per_pair <= MAX_VISUAL_TOKENS

    result = grid(1.0)
    if fits(result):
        return result
    low, high = 0.0, 1.0
    result = (1, 1)
    for _ in range(64):
        mid = (low + high) / 2
        candidate = grid(mid)
        if fits(candidate):
            low, result = mid, candidate
        else:
            high = mid
    return result


def sampled_video(path):
    from decord import VideoReader, cpu

    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    count = len(reader)
    if count < 2:
        raise ValueError(f"Video cannot form a frame pair: {path}")
    endpoints = reader.get_frame_timestamp([0, count - 1])
    start = float(endpoints[0][0])
    duration = float(endpoints[1][1]) - start
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {path}")
    requested = min(512, max(64, math.floor(duration)))
    requested -= requested % 2
    sampled = min(requested, count)
    sampled -= sampled % 2
    indices = [position * (count - 1) // (sampled - 1) for position in range(sampled)]
    timestamps = [float(time[0]) - start for time in reader.get_frame_timestamp(indices)]
    if any(not math.isfinite(t) or t < 0 for t in timestamps) or timestamps != sorted(timestamps):
        raise ValueError(f"Invalid sampled timestamps: {path}")
    height, width = reader[0].shape[:2]
    return {
        "frame_indices": indices, "timestamps": timestamps,
        "grid": fitted_grid(height, width, requested), "duration_seconds": duration,
    }


def complete_roster(rows, *, llava_qa, videomarathon_qa, llava_videos, videomarathon_videos):
    import duckdb

    marathon_ids = sorted({row["source_record_id"] for row in rows if row["dataset"] == "videomarathon"})
    marathon = {}
    if marathon_ids:
        with duckdb.connect() as connection:
            marathon = {
                sample: (video, marathon_question(text, answer))
                for sample, video, text, answer in connection.execute("""
                    SELECT id, video, question, answer FROM read_parquet(?)
                    WHERE id IN (SELECT unnest(?))
                """, [str(videomarathon_qa), marathon_ids]).fetchall()
            }

    @lru_cache(maxsize=2)
    def llava_file(name):
        return json.loads(source_path(llava_qa, name).read_text())

    probe = lru_cache(maxsize=128)(sampled_video)
    for row in rows:
        key = row["source_record_id"]
        if row["dataset"] == "llava_video_178k":
            record = llava_file(row["source_file"])[row["source_record_index"]]
            if str(record["id"]) != str(key):
                raise ValueError(f"LLaVA question index differs for {row['sample_id']}")
            turn = parse_first_turn(record["conversations"])
            question = {"question": turn.question, "question_with_choices": turn.question,
                        "choices": turn.choices, "answer": turn.answer}
            source_video = record["video"]
            root = llava_videos
        elif row["dataset"] == "videomarathon":
            source_video, question = marathon.get(key, (None, None))
            if question is None:
                raise ValueError(f"Missing or invalid VideoMarathon question {key}")
            root = videomarathon_videos
        else:
            raise ValueError(f"Unsupported dataset {row['dataset']}")
        if PurePosixPath(source_video) != PurePosixPath(row["video_id"]):
            raise ValueError(f"Source video differs for {row['sample_id']}: {source_video} vs {row['video_id']}")
        path = source_path(root, row["video_id"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing source video for {row['sample_id']}: {path}")
        yield {**row, **question, **probe(path), "video": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--media", type=Path, help="Download files for a roster with explicit source locators")
    fields = ("llava_qa", "videomarathon_qa", "llava_videos", "videomarathon_videos")
    for field in fields:
        parser.add_argument("--" + field.replace("_", "-"), type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = {field: getattr(args, field) for field in fields}
    if args.media is not None and any(sources.values()):
        parser.error("--media cannot be combined with the source dataset paths")
    if args.media is None and not all(sources.values()):
        parser.error("Supply both QA paths and both video roots to complete a selected roster")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = list(json_rows(args.roster))
    records = stage_media(rows, args.media) if args.media else complete_roster(rows, **sources)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete_on_close=False) as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")
        stream.flush()
        args.output.hardlink_to(stream.name)


if __name__ == "__main__":
    main()
