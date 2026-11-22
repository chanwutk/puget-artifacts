"""Local paths and progress for the standalone corpus commands."""

import logging
import os
from pathlib import Path


def datasets_root():
    return Path(os.environ.get("PUGET_DATASETS", "datasets"))


def logs_dir(experiment):
    return Path(os.environ.get("PUGET_RUNS", "runs")) / experiment / "logs"


def results_dir(experiment):
    return Path(os.environ.get("PUGET_RUNS", "runs")) / experiment / "results"


def report(percent, **kwargs):
    logging.getLogger(__name__).info("Progress %.1f%%", percent)
