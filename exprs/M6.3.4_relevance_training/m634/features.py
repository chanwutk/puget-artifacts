# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lazy authenticated frozen-feature loading from cache shards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from safetensors import safe_open, SafetensorError

from .cache import (
    cache_dtype,
    cache_payload_identity,
    CACHE_SHARD_SCHEMA_VERSION,
    CacheDtype,
    CacheKind,
    CachePayloadIdentity,
    load_cache_manifest,
    parse_cache_payload_identity,
    TEXT_CACHE_WIDTHS,
    VISION_CACHE_DEPTHS,
    VISION_CACHE_REPRESENTATION,
)
from .hash_utils import file_sha256
from .json_utils import canonical_json


@dataclass(frozen=True)
class FrozenFeatures:
    """One cached tower output and its exact validity mask.

    Attributes:
        hidden (torch.Tensor): Legacy BF16 or prefix FP32 vision ``(F,P,768)``,
            or FP32 text ``(T,H_text)``; ``H_text`` is 768 in v1 or 1152 in v2.
        mask (torch.Tensor): Boolean vision ``(F,P)`` or text ``(T,)`` mask.
    """

    hidden: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class _Location:
    """Authenticated tensor location for one deduplicated cache record."""

    shard: Path
    payload: str
    payload_identity: CachePayloadIdentity
    hidden_key: str
    mask_key: str


class FrozenFeatureStore:
    """Context-indexed lazy reader over authenticated deterministic shards.

    The producer finalizer hashes every payload before publishing authenticated
    shard and final manifests. Training therefore authenticates those small
    manifests, the payload's regular-file identity and exact size, and its
    safetensors header; it deliberately does not hash every large payload again
    on every DDP rank. Lazy reads reject any later inode, size, mtime, or ctime
    change.

    Attributes:
        kind (CacheKind): Vision or text feature role.
        manifest (dict[str, object]): Authenticated semantic/provenance metadata.
        representation (str): Exact tower cut, including implicit legacy vision.
        vision_prefix_depth (int | None): Frozen vision boundary, or None for text.
    """

    def __init__(
        self,
        root: Path,
        *,
        expected_manifest_sha256: str,
        expected_dataset_snapshot_sha256: str,
        expected_roster_manifest_sha256: str,
        expected_labels_manifest_sha256: str,
        expected_m41_contract_sha256: str,
        kind: CacheKind,
        expected_vision_prefix_depth: int | None = None,
    ) -> None:
        """Authenticate the final manifest, index, and every completed shard.

        Args:
            root (Path): Published cache or authenticated metadata-overlay root.
            expected_manifest_sha256 (str): Exact final-manifest digest.
            expected_dataset_snapshot_sha256 (str): Pinned dataset snapshot.
            expected_roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
            expected_labels_manifest_sha256 (str): Exact M6.3.3 labels manifest.
            expected_m41_contract_sha256 (str): Exact frozen M4.1 export contract.
            kind (CacheKind): Vision or text feature role.
            expected_vision_prefix_depth (int | None): Required frozen vision cut,
                or None to accept either authenticated representation.

        Returns:
            None.

        Raises:
            RuntimeError: Index/shards/records are malformed or mismatched.
            ValueError: Final manifest identity differs.
        """
        manifest: dict[str, object] = load_cache_manifest(
            root / "manifest.json",
            expected_manifest_sha256=expected_manifest_sha256,
            expected_dataset_snapshot_sha256=expected_dataset_snapshot_sha256,
            expected_roster_manifest_sha256=expected_roster_manifest_sha256,
            expected_labels_manifest_sha256=expected_labels_manifest_sha256,
            expected_m41_contract_sha256=expected_m41_contract_sha256,
            expected_kind=kind,
            expected_vision_prefix_depth=expected_vision_prefix_depth,
        )
        self.kind: CacheKind = kind
        self.manifest: dict[str, object] = manifest
        self.representation: str = cast(
            str, manifest.get("representation", VISION_CACHE_REPRESENTATION)
        )
        self.vision_prefix_depth: int | None = (
            VISION_CACHE_DEPTHS[self.representation] if kind == "vision" else None
        )
        self._hidden_size: int = (
            TEXT_CACHE_WIDTHS[cast(str, manifest["representation"])]
            if kind == "text"
            else 768
        )
        self._dtype_name: CacheDtype = cache_dtype(kind, self.representation)
        self._safetensors_dtype: str = (
            "F32" if self._dtype_name == "float32" else "BF16"
        )
        self._torch_dtype: torch.dtype = (
            torch.float32 if self._dtype_name == "float32" else torch.bfloat16
        )
        try:
            root_resolved: Path = root.resolve(strict=True)
        except OSError as error:
            raise RuntimeError("cache root cannot be resolved") from error
        if not root_resolved.is_dir():
            raise RuntimeError("cache root is not a directory")
        index_value: object = manifest.get("example_index")
        shards_value: object = manifest.get("shards")
        cache_build_sha256: object = manifest.get("cache_build_sha256")
        if (
            not isinstance(index_value, dict)
            or not isinstance(shards_value, list)
            or not isinstance(cache_build_sha256, str)
        ):
            raise RuntimeError("cache example index or shard inventory is absent")
        index_identity: dict[str, object] = cast(dict[str, object], index_value)
        index_name: object = index_identity.get("filename")
        if not isinstance(index_name, str) or Path(index_name).name != index_name:
            raise RuntimeError("cache example-index filename is unsafe")
        index_path: Path = root / index_name
        if index_path.is_symlink() or not index_path.is_file():
            raise RuntimeError("cache example-index path is unsafe")
        try:
            if index_path.resolve(strict=True).parent != root_resolved:
                raise RuntimeError("cache example-index escapes its root")
        except OSError as error:
            raise RuntimeError("cache example-index cannot be resolved") from error
        if file_sha256(index_path) != index_identity.get("sha256"):
            raise RuntimeError("cache example-index digest mismatch")
        index_raw: str = index_path.read_text(encoding="utf-8")
        index_payload: object = json.loads(index_raw)
        if (
            not isinstance(index_payload, dict)
            or set(index_payload) != {"examples"}
            or index_raw != canonical_json(index_payload) + "\n"
        ):
            raise RuntimeError("cache example index is not canonical JSON")
        examples_value: object = index_payload.get("examples")
        if not isinstance(examples_value, dict):
            raise RuntimeError("cache example index mapping is malformed")
        self._examples: dict[str, str] = {}
        for example_id, record_key in examples_value.items():
            if (
                not isinstance(example_id, str)
                or not example_id
                or not isinstance(record_key, str)
            ):
                raise RuntimeError("cache example-to-record mapping is malformed")
            self._examples[example_id] = record_key
        self._records: dict[str, _Location] = {}
        # Relabeling keeps the original shards and inode identities untouched.
        source_cache: object = manifest.get("source_cache")
        shard_root: Path = (
            Path(cast(str, source_cache["root"]))
            if isinstance(source_cache, dict)
            else root
        )
        shard_root_resolved: Path = shard_root.resolve(strict=True)
        for shard_index, shard_value in enumerate(shards_value):
            self._load_shard(
                shard_root,
                shard_root_resolved,
                shard_value,
                expected_index=shard_index,
                expected_cache_build_sha256=cache_build_sha256,
            )
        declared_records: object = manifest.get("record_keys")
        if not isinstance(declared_records, list) or set(declared_records) != set(
            self._records
        ):
            raise RuntimeError("cache record inventory differs from its shards")
        if not set(self._examples.values()) <= set(self._records):
            raise RuntimeError("cache example index references absent records")

    def _load_shard(
        self,
        root: Path,
        root_resolved: Path,
        value: object,
        *,
        expected_index: int,
        expected_cache_build_sha256: str,
    ) -> None:
        """Authenticate and index one shard without loading feature tensors.

        Args:
            root (Path): Cache root.
            root_resolved (Path): Strictly resolved cache root.
            value (object): Final-manifest shard identity.
            expected_index (int): Canonical zero-based shard position.
            expected_cache_build_sha256 (str): Final-manifest build identity.

        Returns:
            None.

        Raises:
            RuntimeError: Shard manifest/payload/records differ.
        """
        if not isinstance(value, dict) or set(value) != {
            "directory",
            "manifest_sha256",
        }:
            raise RuntimeError("cache shard identity must be an object")
        identity: dict[str, object] = cast(dict[str, object], value)
        directory: object = identity.get("directory")
        manifest_sha256: object = identity.get("manifest_sha256")
        if directory != f"shard_{expected_index:05d}" or not isinstance(
            manifest_sha256, str
        ):
            raise RuntimeError("cache shard identity is malformed")
        assert isinstance(directory, str)
        shard: Path = root / directory
        if shard.is_symlink() or not shard.is_dir():
            raise RuntimeError("cache shard directory is unsafe")
        try:
            shard_resolved: Path = shard.resolve(strict=True)
            if shard_resolved.parent != root_resolved:
                raise RuntimeError("cache shard directory escapes its root")
        except OSError as error:
            raise RuntimeError("cache shard directory cannot be resolved") from error
        manifest_path: Path = shard / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise RuntimeError("cache shard manifest path is unsafe")
        if file_sha256(manifest_path) != manifest_sha256:
            raise RuntimeError("cache shard manifest digest mismatch")
        raw: str = manifest_path.read_text(encoding="utf-8")
        value_parsed: object = json.loads(raw)
        if (
            not isinstance(value_parsed, dict)
            or raw != canonical_json(value_parsed) + "\n"
        ):
            raise RuntimeError("cache shard manifest is not canonical JSON")
        manifest: dict[str, object] = cast(dict[str, object], value_parsed)
        if set(manifest) != {
            "schema_version",
            "cache_build_sha256",
            "index",
            "dtype",
            "payload",
            "payload_identity",
            "sha256",
            "records",
        }:
            raise RuntimeError("cache shard manifest field inventory differs")
        payload: object = manifest.get("payload")
        records: object = manifest.get("records")
        if (
            manifest.get("schema_version") != CACHE_SHARD_SCHEMA_VERSION
            or manifest.get("cache_build_sha256") != expected_cache_build_sha256
            or manifest.get("index") != expected_index
            or manifest.get("dtype") != self._dtype_name
            or payload != "features.safetensors"
            or not isinstance(records, dict)
        ):
            raise RuntimeError("cache shard schema/index/dtype contract differs")
        assert isinstance(payload, str)
        payload_path: Path = shard / payload
        try:
            payload_identity: CachePayloadIdentity = parse_cache_payload_identity(
                manifest.get("payload_identity")
            )
        except ValueError as error:
            raise RuntimeError("cache shard payload identity differs") from error
        payload_identity_before: CachePayloadIdentity = cache_payload_identity(
            payload_path
        )
        try:
            if payload_path.resolve(strict=True).parent != shard_resolved:
                raise RuntimeError("cache shard payload escapes its shard")
        except OSError as error:
            raise RuntimeError("cache shard payload cannot be resolved") from error
        payload_sha256: object = manifest.get("sha256")
        if (
            not isinstance(payload_sha256, str)
            or len(payload_sha256) != 64
            or any(character not in "0123456789abcdef" for character in payload_sha256)
            or payload_identity_before != payload_identity
        ):
            raise RuntimeError("cache shard payload identity differs")
        tensor_locations: dict[str, tuple[str, str]] = {}
        expected_tensor_keys: set[str] = set()
        for record_key, record_value in records.items():
            if (
                not isinstance(record_key, str)
                or len(record_key) != 64
                or any(character not in "0123456789abcdef" for character in record_key)
                or record_key in self._records
                or not isinstance(record_value, dict)
                or set(record_value) != {"hidden", "mask"}
            ):
                raise RuntimeError("cache shard record is duplicate or malformed")
            record: dict[str, object] = cast(dict[str, object], record_value)
            hidden_key: object = record.get("hidden")
            mask_key: object = record.get("mask")
            if hidden_key != f"{record_key}.hidden" or mask_key != f"{record_key}.mask":
                raise RuntimeError("cache shard tensor keys are malformed")
            assert isinstance(hidden_key, str) and isinstance(mask_key, str)
            expected_tensor_keys.update((hidden_key, mask_key))
            tensor_locations[record_key] = (hidden_key, mask_key)
        try:
            with safe_open(payload_path, framework="pt", device="cpu") as reader:
                if set(reader.keys()) != expected_tensor_keys:
                    raise RuntimeError("cache safetensors key inventory differs")
                expected_rank: int = 3 if self.kind == "vision" else 2
                for hidden_key, mask_key in tensor_locations.values():
                    hidden_shape: tuple[int, ...] = tuple(
                        reader.get_slice(hidden_key).get_shape()
                    )
                    mask_shape: tuple[int, ...] = tuple(
                        reader.get_slice(mask_key).get_shape()
                    )
                    if (
                        reader.get_slice(hidden_key).get_dtype()
                        != self._safetensors_dtype
                        or reader.get_slice(mask_key).get_dtype() != "BOOL"
                        or len(hidden_shape) != expected_rank
                        or hidden_shape[-1] != self._hidden_size
                        or hidden_shape[:-1] != mask_shape
                        or (
                            self.kind == "text"
                            and (
                                hidden_shape[0] == 0
                                or hidden_shape[0] % 64 != 0
                                or hidden_shape[0] > 1024
                            )
                        )
                    ):
                        raise RuntimeError(
                            "cache safetensors dtype/shape inventory differs"
                        )
        except SafetensorError as error:
            raise RuntimeError("cache safetensors payload is malformed") from error
        if cache_payload_identity(payload_path) != payload_identity:
            raise RuntimeError("cache shard payload changed during authentication")
        locations: dict[str, _Location] = {
            record_key: _Location(
                shard=shard,
                payload=payload,
                payload_identity=payload_identity,
                hidden_key=keys[0],
                mask_key=keys[1],
            )
            for record_key, keys in tensor_locations.items()
        }
        self._records.update(locations)

    def __contains__(self, example_id: str) -> bool:
        """Return whether the exact example has a cache mapping.

        Args:
            example_id (str): Label example identity.

        Returns:
            bool: Whether a cache record is mapped.
        """
        return example_id in self._examples

    def get(self, example_id: str) -> FrozenFeatures:
        """Load one immutable feature record without rescanning its values.

        Args:
            example_id (str): Exact label example identity.

        Returns:
            FrozenFeatures: CPU feature and validity tensors.

        Raises:
            KeyError: Context is absent.
            RuntimeError: Payload identity, tensor contract, or text chunks differ.

        Requirements:
            The authenticated producer zeroes padded features before publishing
            the immutable cache. Consumers do not repeat that full-tensor scan.
        """
        record_key: str = self._examples[example_id]
        location: _Location = self._records[record_key]
        payload_path: Path = location.shard / location.payload
        if cache_payload_identity(payload_path) != location.payload_identity:
            raise RuntimeError("cache shard payload changed after authentication")
        with safe_open(payload_path, framework="pt", device="cpu") as reader:
            hidden: torch.Tensor = reader.get_tensor(location.hidden_key)
            mask: torch.Tensor = reader.get_tensor(location.mask_key)
        if cache_payload_identity(payload_path) != location.payload_identity:
            raise RuntimeError("cache shard payload changed during lazy loading")
        expected_rank: int = 3 if self.kind == "vision" else 2
        if (
            hidden.dtype != self._torch_dtype
            or hidden.ndim != expected_rank
            or hidden.shape[-1] != self._hidden_size
            or mask.dtype != torch.bool
            or hidden.shape[:-1] != mask.shape
            or (
                self.kind == "text"
                and (
                    hidden.shape[0] == 0
                    or hidden.shape[0] % 64 != 0
                    or hidden.shape[0] > 1024
                )
            )
        ):
            raise RuntimeError("cached frozen feature tensor contract differs")
        if self.kind == "text" and not bool(mask.reshape(-1, 64).any(dim=1).all()):
            raise RuntimeError("cached text feature contains an empty token chunk")
        return FrozenFeatures(hidden=hidden, mask=mask)
