"""Convert one authenticated original checkpoint and optionally upload its weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import CommitOperationAdd, HfApi
from safetensors.torch import load_file, save_file

from puget.weights import (
    DEPLOYMENT_SHA256, DISCARDED_TENSORS, REPOS, REVISIONS, TRANSFER_FORMAT,
    checkpoint_directory, verified_file,
)

from .equivalence import assert_bit_equal, check_scores

BRANCH = "artifacts-v1"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")


def publish(name, clean):
    report = json.loads((clean / "equivalence.json").read_text())
    config = json.loads((clean / "config.json").read_text())
    if report["cases"] < 1 or config["checkpoint"] != name:
        raise ValueError("The equivalence report does not cover the requested checkpoint")
    verified_file(clean / "model.safetensors", config["sha256"])
    api = HfApi()
    repo = REPOS[name]
    if not api.model_info(repo).private:
        raise RuntimeError(f"Expected a private destination for {repo}")
    api.create_branch(repo, branch=BRANCH, revision=REVISIONS[name], exist_ok=True)
    parent = api.model_info(repo, revision=BRANCH).sha
    operations = [
        CommitOperationAdd(path_in_repo=f"cleaned/{file.name}", path_or_fileobj=file)
        for file in (clean / "config.json", clean / "model.safetensors", clean / "equivalence.json")
    ]
    result = api.create_commit(repo, revision=BRANCH, parent_commit=parent,
                               operations=operations, commit_message=f"Transfer {name} to Puget v1")
    info = api.model_info(repo, revision=result.oid, files_metadata=True)
    uploaded = next(item for item in info.siblings if item.rfilename == "cleaned/model.safetensors")
    if uploaded.lfs is None or uploaded.lfs.sha256 != config["sha256"]:
        raise RuntimeError("The remote checkpoint SHA-256 differs from the verified local file")
    return result


def convert(name, source, output, expr, device, source_sha256=None):
    if name == "spatial":
        config = json.loads((source / "config.json").read_text())
        path = verified_file(source / "policy.pt", config["policy_sha256"])
        original = torch.load(path, map_location="cpu", weights_only=True)
    else:
        path = verified_file(source / "model.safetensors",
                             source_sha256 or DEPLOYMENT_SHA256[name])
        saved = load_file(path, device="cpu")
        prefix = "model.source." if source_sha256 else "model."
        if not saved or any(not name.startswith(prefix) for name in saved):
            raise ValueError(f"Original weights require the {prefix} key prefix")
        original = {key.removeprefix(prefix): value for key, value in saved.items()}

    kept = {key: tensor for key, tensor in original.items() if key not in DISCARDED_TENSORS}
    clean = output / "cleaned"
    clean.mkdir(parents=True, exist_ok=False)
    result = clean / "model.safetensors"
    save_file(kept, str(result), metadata={"format": "pt"})
    recovered = load_file(result, device="cpu")
    if set(recovered) != set(kept):
        raise AssertionError("Converted key coverage differs")
    for key, tensor in kept.items():
        assert_bit_equal(recovered[key], tensor, label=key)
    del recovered
    write_json(clean / "config.json", {
        "format": TRANSFER_FORMAT, "checkpoint": name, "sha256": digest(result),
        "source_sha256": digest(path), "discarded_tensors": sorted(set(original) - set(kept)),
    })
    report = check_scores(name, output, expr, original, device)
    write_json(clean / "equivalence.json", report)
    print(json.dumps(report), flush=True)
    return clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=REPOS)
    parser.add_argument("--expr", type=Path, required=True, help="Original expr checkout")
    parser.add_argument("--source", type=Path, help="Original export directory, or use pinned Hub files")
    parser.add_argument("--source-sha256", help="Trusted digest for a native temporal Trainer export")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.source_sha256 and (args.name == "spatial" or not args.source):
        parser.error("--source-sha256 requires a local native temporal checkpoint")
    source = checkpoint_directory(args.name, local_dir=args.source)
    clean = convert(args.name, source, args.output, args.expr.resolve(), args.device,
                    args.source_sha256)
    if args.publish:
        print(publish(args.name, clean).commit_url, flush=True)


if __name__ == "__main__":
    main()
