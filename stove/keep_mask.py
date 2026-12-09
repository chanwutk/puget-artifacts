# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pack and unpack the per-group keep mask that eval wrappers log per sample.

A pruner's decision for one sample is a boolean over ``(cubes, group_rows,
group_cols)`` -- roughly 100 K booleans at 512 frames / 1280x736, which is ~236
KB as JSON and ~29 KB bit-packed. Wrappers therefore persist it as two fields,
``group_alive_shape`` and ``group_alive_packed_hex``, and anything that wants to
overlay "which patches did the pruner keep?" on video frames reads it back here.

Pack and unpack live in ONE module on purpose: they are a serialisation pair,
and the failure mode of splitting them -- a change to the bit order or the
padding convention on one side only -- produces a mask that decodes without
error into silently wrong geometry. :func:`unpack_keep_mask` is re-exported as
``stove.report_utils.decode_keep_mask`` for report code; eval wrappers import
from here, so nothing under ``eval/`` has to depend on report helpers.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def pack_keep_mask(mask: np.ndarray) -> tuple[list[int], str]:
    """Bit-pack a boolean keep mask into the two fields wrappers persist.

    Args:
        mask (np.ndarray): Boolean array, conventionally ``(grid_t, gh_groups,
            gw_groups)``. Any nonempty, non-scalar shape round-trips because the
            shape travels alongside the bits.

    Returns:
        tuple[list[int], str]: The ``group_alive_shape`` value (the mask's shape
        as a list of ints) and the ``group_alive_packed_hex`` value (the mask
        bit-packed with ``np.packbits`` in C order, hex-encoded).

    Raises:
        ValueError: If *mask* is scalar or has no elements, either of which
            would produce a shape that :func:`unpack_keep_mask` rejects.
    """
    array: np.ndarray = np.asarray(mask)
    if array.ndim == 0 or array.size == 0:
        raise ValueError(
            "keep mask must have at least one non-empty dimension, "
            f"got shape {array.shape}"
        )
    packed: np.ndarray = np.packbits(array.astype(bool).astype(np.uint8).reshape(-1))
    return [int(d) for d in array.shape], packed.tobytes().hex()


def unpack_keep_mask(packed_hex: str, shape: Sequence[int]) -> np.ndarray:
    """Unpack a ``group_alive_packed_hex`` / ``group_alive_shape`` pair.

    Args:
        packed_hex (str): The ``group_alive_packed_hex`` field -- the mask after
            ``np.packbits(...).tobytes().hex()``. Because ``packbits`` pads the
            final byte to 8 bits, the decoded bit array is generally longer than
            ``prod(shape)``; the padding bits are discarded.
        shape (Sequence[int]): The ``group_alive_shape`` field, ``[grid_t,
            gh_groups, gw_groups]`` -- temporal cubes by 2x2-group rows by
            2x2-group columns.

    Returns:
        np.ndarray: Boolean array of ``shape``; ``True`` where that 2x2 patch
        group survived pruning and became one LLM visual token.

    Raises:
        ValueError: If *shape* is empty or non-positive, or if *packed_hex*
            holds fewer bits than ``prod(shape)`` (a truncated record).
    """
    dims: tuple[int, ...] = tuple(int(d) for d in shape)
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"group_alive_shape must be all-positive, got {shape!r}")
    n_groups: int = int(np.prod(dims))

    raw: bytes = bytes.fromhex(packed_hex)
    bits: np.ndarray = np.unpackbits(
        np.frombuffer(raw, dtype=np.uint8)
    )  # (8*len(raw),)
    if bits.size < n_groups:
        raise ValueError(
            f"packed mask holds {bits.size} bits, too few for shape {dims} "
            f"({n_groups} groups) -- record is truncated"
        )
    # Trailing bits past n_groups are packbits' zero padding, not real groups.
    mask: np.ndarray = bits[:n_groups].reshape(dims).astype(bool)  # dims
    return mask
