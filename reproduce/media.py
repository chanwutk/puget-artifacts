"""Download the loose files or archive members referenced by a video roster."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile

from .batches import json_rows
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(json_rows(args.roster))
    with args.output.open("x") as stream:
        for row in stage_media(rows, args.media):
            stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
