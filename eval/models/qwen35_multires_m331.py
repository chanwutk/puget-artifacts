# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""``qwen35_multires`` with the frame upload separated from encode-time staging.

M3.3.1 charts our pruner against Vista-LLM on an accuracy-vs-latency axis, and
that requires "time after the frames are on the GPU" to mean the same thing on
both arms. On the multires path it did not, because **two different things
accumulate into the same ``stage_ms`` bucket**:

* ``qwen35_multires.py`` ``_pack`` -- the one-time host-to-device upload of the
  whole clip as uint8, which is exactly the cost we want to exclude;
* ``multires/patchify.py:212`` -- a per-chunk slice + cast of that
  already-resident tensor, which is real GPU work inside the encode and should
  be *included*.

Subtracting ``stage_ms`` therefore also removed ~1 ms/sample of legitimate
compute; keeping it left the upload in. Neither is what the comparison wants.

(The resize is **not** part of this problem -- ``patchify`` already reports it
separately as ``resize_ms``, alongside ``patchify_ms``.)

This subclass renames the second writer to ``encode_stage_ms`` while inside
``_encode_specs``, leaving ``stage_ms`` meaning purely "upload the clip".
Nothing here changes behaviour, only which bucket a duration is added to.

**The LLM timing is not here.** The prefill/decode split and the optional
inclusive-TTFT probe sit inline in ``qwen35_multires._timed_inference``
where the two ``generate`` calls are visible in the code that runs them, so every
``qwen35_multires`` cell gets the split and there is one implementation rather
than two. Pass ``measure_ttft=true`` for the inclusive TTFT.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from eval.models.qwen35_multires import Qwen35MultiRes

# The bucket `patchify` writes to, which collides with the clip-upload bucket.
_COLLIDING_KEY: str = "stage_ms"
# Where its duration is re-homed, so `stage_ms` means only the clip upload.
_ENCODE_KEY: str = "encode_stage_ms"


class Qwen35MultiResM331(Qwen35MultiRes):
    """Multires with an unambiguous frame-upload bucket.

    Attributes:
        _in_encode (bool): True while ``_encode_specs`` is on the stack, which
            is how a ``stage_ms`` timer is attributed to the encode rather than
            to the clip upload.
    """

    _in_encode: bool = False

    @contextmanager
    def timer(self, key: str) -> Iterator[None]:
        """Time a section, re-homing the encode's ``stage_ms``.

        Args:
            key (str): Timing bucket requested by the caller.

        Yields:
            None.
        """
        if key == _COLLIDING_KEY and self._in_encode:
            key = _ENCODE_KEY
        with super().timer(key):
            yield

    def _encode_specs(self, *args: Any, **kwargs: Any) -> Any:
        """Encode every scale, flagging that we are inside the encode.

        The flag is what lets :meth:`timer` tell the two ``stage_ms`` writers
        apart. Restored in ``finally`` so an exception cannot leave the
        wrapper mis-attributing every later upload.

        Args:
            *args (Any): Forwarded to the base implementation.
            **kwargs (Any): Forwarded to the base implementation.

        Returns:
            Any: The base's ``ScaleBundle``.
        """
        self._in_encode = True
        try:
            return super()._encode_specs(*args, **kwargs)
        finally:
            self._in_encode = False
