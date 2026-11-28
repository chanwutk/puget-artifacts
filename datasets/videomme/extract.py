"""Extract the VideoMME video archives into the evaluator's cache."""

from download import VIDEO_ARCHIVES
from reproduce.benchmark_archives import extract_zip, locations, require_archives


def main():
    directory, destination = locations("videomme")
    archives = require_archives(directory, VIDEO_ARCHIVES)
    destination.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        extract_zip(archive, destination)
    print(f"VideoMME videos are in {destination / 'data'}")


if __name__ == "__main__":
    main()
