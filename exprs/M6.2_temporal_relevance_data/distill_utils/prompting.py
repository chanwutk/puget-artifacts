# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load and render the plain-Markdown prompts used by M6.2 v3."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from string import Template

from .common import (
    compact_json,
    JsonObject,
    MAX_RANGES,
    MAX_SELECTED_FRACTION,
    MAX_SELECTED_SECONDS,
    VideoInfo,
)
from .contracts import PromptBundle, Sample

# Every prompt is a standalone Markdown file so experiment behavior is auditable.
PROMPT_NAMES: tuple[str, ...] = (
    "answer",
    "localize",
    "localize_timestamp",
    "repair",
    "repair_timestamp",
)


def load_prompts(directory: Path) -> PromptBundle:
    """Load every v3 prompt from a standalone Markdown file.

    Args:
        directory (Path): Directory containing the five required prompt files.

    Returns:
        PromptBundle: Exact prompt texts and bundle digest.

    Raises:
        ValueError: If a prompt is empty.
    """
    values: dict[str, str] = {}
    digest: hashlib._Hash = hashlib.sha256()
    for name in PROMPT_NAMES:
        path: Path = directory / f"{name}.md"
        text: str = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"prompt is empty: {path}")
        values[name] = text
        digest.update(name.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
    return PromptBundle(
        values["answer"],
        values["localize"],
        values["localize_timestamp"],
        values["repair"],
        values["repair_timestamp"],
        digest.hexdigest(),
    )


def render_prompt(template: str, **values: object) -> str:
    """Render a Markdown prompt while preserving JSON Schema's ``$schema``.

    Args:
        template (str): Prompt template text.
        **values (object): Named values supplied to ``string.Template``.

    Returns:
        str: Rendered prompt.

    Raises:
        ValueError: If one of the supplied placeholders remains unresolved.
    """
    strings: dict[str, str] = {key: str(value) for key, value in values.items()}
    rendered: str = Template(template).safe_substitute(strings)
    for key in strings:
        if f"${key}" in rendered or f"${{{key}}}" in rendered:
            raise ValueError(f"prompt placeholder was not rendered: {key}")
    return rendered


def localization_prompt(
    sample: Sample,
    prompts: PromptBundle,
    info: VideoInfo,
    history: list[JsonObject],
) -> str:
    """Render the initial or repair localization prompt for a sample.

    Args:
        sample (Sample): Routed sample.
        prompts (PromptBundle): Auditable templates.
        info (VideoInfo): Canonical video metadata.
        history (list[JsonObject]): Prior failed proposals.

    Returns:
        str: Complete prompt for the next proposal.
    """
    values: dict[str, object] = {
        "question": sample.question,
        "duration": f"{info.duration_seconds:.6f}",
        "max_ranges": MAX_RANGES,
        "max_selected_seconds": f"{MAX_SELECTED_SECONDS:.1f}",
        "max_selected_percent": f"{100.0 * MAX_SELECTED_FRACTION:.0f}",
        "timestamp_anchors_json": compact_json(
            [dataclasses.asdict(item) for item in sample.route.timestamp_anchors]
        ),
    }
    timestamped: bool = bool(sample.route.timestamp_anchors)
    base: str = render_prompt(
        prompts.localize_timestamp if timestamped else prompts.localize, **values
    )
    if not history:
        return base
    repair_template: str = prompts.repair_timestamp if timestamped else prompts.repair
    repair: str = render_prompt(
        repair_template,
        failed_proposals_json=compact_json(history),
    )
    return base + "\n\n" + repair
