"""Replay accepted, already-distilled M6.2 temporal labels from a pinned export."""

from pathlib import Path

from datasets import load_dataset


def accepted_rows(revision: str | None = None, *, local_parquet: Path | None = None):
    """Yield accepted labeled questions and their half-open decoded-time ranges."""
    if local_parquet is None:
        if not revision:
            raise ValueError("Specify the Hugging Face dataset commit")
        rows = load_dataset("puget/temporal-training-data-core", revision=revision,
                            split="train", streaming=True)
    else:
        rows = load_dataset("parquet", data_files=str(local_parquet), split="train",
                            streaming=True)
    for row in rows:
        if row["training_label"] == "accepted" and row["training_ranges"]:
            yield row


def frame_targets(ranges, frame_indices, fps: float) -> list[bool]:
    """Evaluate half-open evidence intervals on the sampled source frame clock."""
    if fps <= 0:
        raise ValueError("Expected a positive source frame rate")
    windows = [(r["start_seconds"], r["end_seconds"]) for r in ranges]
    return [any(start <= i / fps < end for start, end in windows) for i in frame_indices]
