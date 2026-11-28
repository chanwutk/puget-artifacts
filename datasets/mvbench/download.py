"""Download and extract the pinned MVBench video archives, including NTU."""

from reproduce.benchmark_archives import download_archives, extract_zip, locations

REPO_ID = "OpenGVLab/MVBench"
REVISION = "230a2d4fac8900333c61754641c7a13e069ac9c6"
NTU_REVISION = "f6b751d0a8af80ea42331abacde0a481813eb5f1"
NTU_ARCHIVE = "video/nturgbd.zip"
VIDEO_ARCHIVES = tuple(
    f"video/{name}.zip" for name in (
        "FunQA_test", "Moments_in_Time_Raw", "clevrer", "data0613",
        "perception", "scene_qa", "ssv2_video", "sta", "star", "tvqa", "vlnqa",
    )
)


def main():
    directory, destination = locations("mvbench")
    archives = download_archives(REPO_ID, REVISION, VIDEO_ARCHIVES, directory)
    archives += download_archives(REPO_ID, NTU_REVISION, (NTU_ARCHIVE,), directory)
    destination.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        extract_zip(archive, destination)
    print(f"MVBench videos are in {destination}")


if __name__ == "__main__":
    main()
