"""Stream the LongVideoBench tar parts into the evaluator's video cache."""

import os
import shutil
import subprocess
import tarfile

from download import VIDEO_ARCHIVES
from reproduce.benchmark_archives import locations, require_archives


def main():
    directory, destination = locations("longvideobench")
    archives = require_archives(directory, VIDEO_ARCHIVES)
    marker = destination / ".videos_extracted"
    if not marker.exists():
        destination.mkdir(parents=True, exist_ok=True)
        with subprocess.Popen(["cat", *archives], stdout=subprocess.PIPE) as reader:
            with reader.stdout as stream:
                with tarfile.open(fileobj=stream, mode="r|") as video_tar:
                    video_tar.extractall(destination, filter="data")
                # Drain trailing tar padding so cat can finish and report I/O errors.
                with open(os.devnull, "wb") as sink:
                    shutil.copyfileobj(stream, sink)
            if reader.wait() != 0:
                raise RuntimeError("Reading the LongVideoBench archive parts failed")
        marker.touch()
    print(f"LongVideoBench videos are in {destination / 'videos'}")


if __name__ == "__main__":
    main()
