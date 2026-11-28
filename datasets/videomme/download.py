"""Download the pinned VideoMME archives for the video-only benchmark."""

from reproduce.benchmark_archives import download_archives, locations

REPO_ID = "lmms-lab/Video-MME"
REVISION = "ead1408f75b618502df9a1d8e0950166bf0a2a0b"
VIDEO_ARCHIVES = tuple(f"videos_chunked_{i:02}.zip" for i in range(1, 21))


def main():
    directory, _ = locations("videomme")
    download_archives(REPO_ID, REVISION, VIDEO_ARCHIVES, directory)
    print(f"VideoMME archives are in {directory}")


if __name__ == "__main__":
    main()
