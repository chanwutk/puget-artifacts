"""Download the pinned LongVideoBench video archive parts."""

from string import ascii_lowercase

from reproduce.benchmark_archives import download_archives, locations

REPO_ID = "longvideobench/LongVideoBench"
REVISION = "60d1c89c1919a198b73be39c2babb213b29d6a5c"
VIDEO_ARCHIVES = tuple(
    f"videos.tar.part.{part}"
    for part in ("a" + c for c in ascii_lowercase)
) + tuple(f"videos.tar.part.b{c}" for c in "abcde")


def main():
    directory, _ = locations("longvideobench")
    download_archives(REPO_ID, REVISION, VIDEO_ARCHIVES, directory)
    print(f"LongVideoBench archives are in {directory}")


if __name__ == "__main__":
    main()
