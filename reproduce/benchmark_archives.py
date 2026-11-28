"""Shared archive handling for the Figure 4 dataset preparation scripts."""

from pathlib import Path
import zipfile

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HOME


def locations(benchmark):
    """Return the archive directory and the evaluator's extracted video root."""
    cache = Path(HF_HOME)
    return cache / f"{benchmark}-archives", cache / benchmark


def download_archives(repo_id, revision, filenames, directory):
    """Download the named archives at one revision and check their presence."""
    snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=revision,
        local_dir=directory, allow_patterns=list(filenames),
    )
    return require_archives(directory, filenames)


def require_archives(directory, filenames):
    paths = [directory / name for name in filenames]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing video archives:\n" + "\n".join(missing))
    return paths


def extraction_marker(archive, destination):
    markers = destination / ".extracted"
    markers.mkdir(parents=True, exist_ok=True)
    return markers / archive.name


def extract_zip(archive, destination):
    marker = extraction_marker(archive, destination)
    if marker.exists():
        return
    print(f"Extracting {archive.name}", flush=True)
    with zipfile.ZipFile(archive) as src:
        src.extractall(destination)
    marker.touch()
