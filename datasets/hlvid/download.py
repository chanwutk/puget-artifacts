"""Download and extract the pinned HLVid video archives."""

import tarfile

from reproduce.benchmark_archives import download_archives, extraction_marker, locations

REPO_ID = "bfshi/HLVid"
REVISION = "4956b601aec0bb9d455bb8f57552f78cbd3f0338"
VIDEO_ARCHIVES = tuple(f"videos_part_{i:04}.tar" for i in range(1, 17))


def main():
    directory, destination = locations("hlvid")
    archives = download_archives(REPO_ID, REVISION, VIDEO_ARCHIVES, directory)
    destination.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        marker = extraction_marker(archive, destination)
        if marker.exists():
            continue
        print(f"Extracting {archive.name}", flush=True)
        with tarfile.open(archive) as src:
            src.extractall(destination, filter="data")
        marker.touch()
    print(f"HLVid videos are in {destination / 'videos'}")


if __name__ == "__main__":
    main()
