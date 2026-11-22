"""The archived distillation response fields used by the original parser."""

from dataclasses import dataclass

@dataclass(frozen=True)
class MuseReply:
    """The small response projection needed by the pipeline.

    Attributes:
        response_id (str): Provider response identifier.
        text (str): Concatenated output-text content.
        raw_json (str): Compact full provider response for later audit.
        cached_tokens (int): Provider-reported prefix-cache read tokens.
        input_tokens (int): Provider-reported input tokens.
        output_tokens (int): Provider-reported output tokens.
    """

    response_id: str
    text: str
    raw_json: str
    cached_tokens: int
    input_tokens: int
    output_tokens: int
