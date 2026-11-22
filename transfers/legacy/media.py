"""Download only Hub files or archives used by a pinned temporal split."""

import argparse
import json
from pathlib import Path

from .run import digest
from reproduce.run import HUB

SOURCE_REVISIONS = {
    "lmms-lab/LLaVA-Video-178K": HUB["llava-qa"][1],
    "GarrickAI/VideoMarathon": "07827cb6bd43fd85b236a958a126a08a074d2cf0",
}


def download_media(inventory, mapping, output):
    from huggingface_hub import hf_hub_download

    selected = {}
    for example in inventory["examples"]:
        locator = json.loads(example["row"]["media_locator_json"])
        fields = ("archive_path", "archive_index_path") if locator["kind"] == "tar_member" else ("file_path",)
        for field in fields:
            selected[locator[field]] = field
    paths = {}
    for original, field in selected.items():
        if original in mapping and isinstance(mapping[original], str):
            paths[original] = str(Path(mapping[original]).resolve(strict=True))
            continue
        if original not in mapping:
            if Path(original).is_file():
                paths[original] = original
                continue
            raise ValueError(f"Supply a local path or Hub locator for {original}")
        if field == "archive_index_path":
            raise ValueError(f"Supply the original local archive index for {original}")
        source = mapping[original]
        repo = source["repo"]
        paths[original] = hf_hub_download(
            repo_id=repo, repo_type="dataset", filename=source["file"],
            revision=SOURCE_REVISIONS[repo],
            local_dir=output / repo / SOURCE_REVISIONS[repo],
        )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--locations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.inventory) != args.inventory_sha256:
        parser.error("Inventory SHA-256 differs")
    inventory = json.loads(args.inventory.read_text())
    mapping = json.loads(args.locations.read_text())
    paths = download_media(inventory, mapping, args.output.resolve())
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "paths.json").open("x") as stream:
        json.dump(paths, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
