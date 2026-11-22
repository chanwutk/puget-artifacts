"""Download pinned datasets and print file checksums."""

import argparse
import hashlib
from pathlib import Path
import re

HUB = {
    "categories": ("puget/question-categories-llava-video-178k-core",
                   "fb7c7edfad428c82b8a53cce39aa1a6d50122ac6"),
    "categories-full": ("puget/question-categories-llava-video-178k-full",
                        "70453a96d3ebc21911dcc927126a1f5e789b14eb"),
    "ranges": ("puget/temporal-training-data-core", "6ba6b187f091b1eea24711750b6fc0566c294658"),
    "llava-qa": ("lmms-lab/LLaVA-Video-178K", "6d8c562dc26d70042a0d9704d1cae58c94b89098"),
    "videomarathon-qa": ("jylins/videomarathon", "7eb05991065527da8c76eb3c4250423ce456f09c"),
}
def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(kind, output, repo=None, revision=None):
    from huggingface_hub import snapshot_download

    if kind in HUB:
        if repo is not None or revision is not None:
            raise ValueError("The named dataset has a fixed repository and revision")
        repo, revision = HUB[kind]
    if not repo or not revision or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Roster replay requires a dataset repo and a full commit SHA")
    patterns = {
        "categories": ["manifest.json", "data/*.parquet"],
        "categories-full": ["manifest.json", "data/*.parquet"],
        "ranges": ["manifest.json", "data/*.parquet"],
        "llava-qa": ["**/*.json", "**/*.jsonl"],
        "videomarathon-qa": ["data/train-00000-of-00001.parquet"],
        "spatial-roster": ["manifest.json", "**/*.jsonl"],
        "temporal-roster": ["manifest.json", "**/*.jsonl"],
    }
    return snapshot_download(repo, repo_type="dataset", revision=revision,
                             allow_patterns=patterns[kind], local_dir=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    hub = commands.add_parser("download", help="Download a fixed dataset or archived roster")
    hub.add_argument("kind", choices=(*HUB, "spatial-roster", "temporal-roster"))
    hub.add_argument("output", type=Path)
    hub.add_argument("--repo")
    hub.add_argument("--revision")
    checksum = commands.add_parser("sha256", help="Print a plan or manifest file SHA-256")
    checksum.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "download":
        print(download(args.kind, args.output, args.repo, args.revision))
    elif args.command == "sha256":
        print(digest(args.file))


if __name__ == "__main__":
    main()
