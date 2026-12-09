# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Thin synchronous client for the exact Muse Model API contract."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Literal

import httpx

from .common import compact_json, JsonObject, JsonValue, MODEL, sha256_bytes

# Workers delete each video's uploads once they finish that video, so this
# expiry is only a backstop for a delete that failed. Uploads may count
# against provider storage until they expire, so keep it short.
UPLOAD_TTL_SECONDS: int = 3 * 24 * 60 * 60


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


class MuseError(RuntimeError):
    """A sanitized Model API failure.

    Attributes:
        status_code (int | None): HTTP status when a response existed.
        ambiguous (bool): Whether the provider may have accepted the request.
        retryable (bool): Whether replay is known safe.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None,
        ambiguous: bool,
        retryable: bool,
    ) -> None:
        """Initialize a sanitized provider error.

        Args:
            message (str): Non-secret diagnostic text.
            status_code (int | None): HTTP status when available.
            ambiguous (bool): Whether submission may have succeeded.
            retryable (bool): Whether replay is safe.

        Returns:
            None.
        """
        super().__init__(message)
        self.status_code: int | None = status_code
        self.ambiguous: bool = ambiguous
        self.retryable: bool = retryable


class MuseClient:
    """Thin synchronous Model API client with no hidden retries.

    Attributes:
        base_url (str): Model API base URL.
        provider_scope (str): Endpoint/model/account cache scope digest.
    """

    def __init__(self, api_key: str, base_url: str, connections: int) -> None:
        """Create a shared thread-safe HTTP client.

        Args:
            api_key (str): LLM bearer credential.
            base_url (str): Model API v1 base URL.
            connections (int): Maximum live and keep-alive connections.

        Returns:
            None.
        """
        if not api_key.startswith("LLM|"):
            raise ValueError("Model API key must use the LLM|... format")
        self.base_url: str = base_url.rstrip("/")
        app_id: str = api_key.split("|", 2)[1]
        scope_material: str = f"{self.base_url}:{MODEL}:{app_id}"
        self.provider_scope: str = sha256_bytes(scope_material.encode("utf-8"))
        limits: httpx.Limits = httpx.Limits(
            max_connections=connections, max_keepalive_connections=connections
        )
        self._client: httpx.Client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            follow_redirects=True,
            timeout=httpx.Timeout(600.0, connect=30.0),
            limits=limits,
        )

    def close(self) -> None:
        """Close pooled HTTP connections.

        Returns:
            None.
        """
        self._client.close()

    def upload(self, path: Path) -> tuple[str, float | None]:
        """Upload one MP4 as expiring Model API user data.

        Args:
            path (Path): Silent MP4 to upload.

        Returns:
            tuple[str, float | None]: Provider file ID and expiration timestamp.

        Raises:
            MuseError: If upload fails or returns an invalid object.
        """
        try:
            with path.open("rb") as source:
                response: httpx.Response = self._client.post(
                    f"{self.base_url}/files",
                    data={
                        "purpose": "user_data",
                        "expires_after[anchor]": "created_at",
                        "expires_after[seconds]": str(UPLOAD_TTL_SECONDS),
                    },
                    files={"file": (path.name, source, "video/mp4")},
                )
        except httpx.RequestError as error:
            raise classify_transport_error(error) from error
        if response.status_code != 200:
            raise http_error(response, operation="upload")
        payload: JsonObject = json_object(response)
        file_id: JsonValue = payload.get("id")
        if not isinstance(file_id, str) or not file_id:
            raise MuseError(
                "upload response omitted file id",
                status_code=200,
                ambiguous=False,
                retryable=False,
            )
        expires_raw: JsonValue = payload.get("expires_at")
        expires_at: float | None = (
            float(expires_raw)
            if isinstance(expires_raw, (int, float))
            and not isinstance(expires_raw, bool)
            else time.time() + UPLOAD_TTL_SECONDS
        )
        return file_id, expires_at

    def delete_file(self, file_id: str) -> None:
        """Delete one uploaded file so it stops counting against storage.

        A 404 means the file is already gone, which is the goal, so it counts
        as success. Deleting twice is harmless, so replays are safe.

        Args:
            file_id (str): Provider file identifier from ``upload``.

        Returns:
            None.

        Raises:
            MuseError: If the delete fails for any other reason.
        """
        try:
            response: httpx.Response = self._client.delete(
                f"{self.base_url}/files/{file_id}"
            )
        except httpx.RequestError as error:
            raise classify_transport_error(error) from error
        if response.status_code not in {200, 404}:
            raise http_error(response, operation="delete")

    def respond(
        self,
        *,
        prompt: str,
        effort: Literal["max", "minimal"],
        file_id: str | None,
        prompt_cache_key: str,
    ) -> MuseReply:
        """Send one physical response request.

        Args:
            prompt (str): Exact user prompt.
            effort (Literal["max", "minimal"]): Reasoning effort.
            file_id (str | None): Optional uploaded video identifier.
            prompt_cache_key (str): Stable routing key, never a response cache.

        Returns:
            MuseReply: Parsed provider response.

        Raises:
            MuseError: If transport, HTTP status, or response shape fails.
        """
        content: list[JsonObject] = []
        if file_id is not None:
            content.append({"type": "input_video", "file_id": file_id})
        content.append({"type": "input_text", "text": prompt})
        body: JsonObject = {
            "model": MODEL,
            "input": [{"role": "user", "content": content}],
            "reasoning": {"effort": effort},
            "prompt_cache_key": prompt_cache_key,
            "stream": False,
            "store": False,
        }
        try:
            response: httpx.Response = self._client.post(
                f"{self.base_url}/responses", json=body
            )
        except httpx.RequestError as error:
            raise classify_transport_error(error) from error
        if response.status_code != 200:
            raise http_error(response, operation="response")
        payload: JsonObject = json_object(response)
        return parse_muse_reply(payload)


def json_object(response: httpx.Response) -> JsonObject:
    """Parse an HTTP response as a JSON object.

    Args:
        response (httpx.Response): HTTP response.

    Returns:
        JsonObject: Parsed object.

    Raises:
        MuseError: If the response is not a JSON object.
    """
    try:
        value: JsonValue = cast(JsonValue, response.json())
    except ValueError as error:
        raise MuseError(
            "provider returned non-JSON",
            status_code=response.status_code,
            ambiguous=False,
            retryable=False,
        ) from error
    if not isinstance(value, dict):
        raise MuseError(
            "provider returned non-object JSON",
            status_code=response.status_code,
            ambiguous=False,
            retryable=False,
        )
    return value


def http_error(response: httpx.Response, *, operation: str) -> MuseError:
    """Classify a non-success Model API response without retaining secrets.

    Args:
        response (httpx.Response): Failed response.
        operation (str): Upload or response label.

    Returns:
        MuseError: Sanitized classified failure.
    """
    status: int = response.status_code
    detail: str = response.text[:500].replace("\n", " ")
    # 429 (throttled), 503 (the backend says it is overloaded) and 408 (the
    # request body did not arrive in time) all mean the provider never ran the
    # request, so a replay cannot pay twice or leave an orphaned upload. These
    # errors can arrive in bursts, so they are retried with backoff.
    retryable: bool = status in (408, 429, 503)
    # A model call has no side effect (requests use store=False), so replaying
    # one the provider may have run costs at most a duplicate call. 500s and
    # 504s can also arrive in bursts, so model calls wait them out. Uploads
    # keep them ambiguous: a replay could leave an orphaned file.
    if operation == "response" and status in (500, 502, 504):
        retryable = True
    ambiguous: bool = status >= 500
    return MuseError(
        f"{operation} HTTP {status}: {detail}",
        status_code=status,
        ambiguous=ambiguous,
        retryable=retryable,
    )


def classify_transport_error(error: httpx.RequestError) -> MuseError:
    """Classify known pre-send failures separately from uncertain disconnects.

    Args:
        error (httpx.RequestError): HTTPX transport failure.

    Returns:
        MuseError: Sanitized retry classification.
    """
    # A ProxyError means a configured HTTP proxy refused or failed the CONNECT
    # tunnel, so the request never reached the provider.
    pre_send: bool = isinstance(
        error,
        (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError),
    )
    return MuseError(
        type(error).__name__,
        status_code=None,
        ambiguous=not pre_send,
        retryable=pre_send,
    )


def parse_muse_reply(payload: JsonObject) -> MuseReply:
    """Project a completed Responses API object into stable fields.

    Args:
        payload (JsonObject): Full provider response object.

    Returns:
        MuseReply: Parsed response.

    Raises:
        MuseError: If completion status or output text is invalid.
    """
    status: JsonValue = payload.get("status")
    if status != "completed":
        raise MuseError(
            f"response status was {status!r}",
            status_code=200,
            ambiguous=False,
            retryable=False,
        )
    texts: list[str] = []
    output: JsonValue = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content: JsonValue = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    part_text: JsonValue = part.get("text")
                    if isinstance(part_text, str):
                        texts.append(part_text)
    combined_text: str = "\n".join(texts).strip()
    if not combined_text:
        raise MuseError(
            "completed response omitted output text",
            status_code=200,
            ambiguous=False,
            retryable=False,
        )
    response_id_raw: JsonValue = payload.get("id")
    if not isinstance(response_id_raw, str) or not response_id_raw:
        raise MuseError(
            "completed response omitted response id",
            status_code=200,
            ambiguous=False,
            retryable=False,
        )
    response_id: str = response_id_raw
    usage: JsonValue = payload.get("usage")
    usage_object: JsonObject = usage if isinstance(usage, dict) else {}
    input_details: JsonValue = usage_object.get("input_tokens_details")
    input_object: JsonObject = input_details if isinstance(input_details, dict) else {}
    return MuseReply(
        response_id=response_id,
        text=combined_text,
        raw_json=compact_json(payload),
        cached_tokens=int(input_object.get("cached_tokens") or 0),
        input_tokens=int(usage_object.get("input_tokens") or 0),
        output_tokens=int(usage_object.get("output_tokens") or 0),
    )
