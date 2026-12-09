# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the multi-res geometry Cython extension.

    python eval/models/multires/c/setup.py build_ext --inplace

Produces ``geom.<abi>.so`` next to ``geom.pyx`` (gitignored); ``..geom`` picks
it up automatically. Only depends on Cython + a C compiler -- no numpy headers
(the extension uses typed memoryviews via the buffer protocol, not the numpy
C-API). Run once per environment (the ``.so`` is env/ABI-specific).

Set ``STOVE_CYTHON_BUILD_DIR`` when the generated C source must live outside
this directory. The immutable-snapshot cache does that and also passes
setuptools external ``--build-lib`` / ``--build-temp`` directories, leaving
the read-only source tree untouched.
"""

from __future__ import annotations

import os
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

# Always build relative to this file's dir so the .so + build/ land in c/
# regardless of the caller's cwd. An explicit bare ``geom`` Extension name is
# required: the __init__.py chain up to eval/ would otherwise make setuptools
# infer the module as ``eval.models.multires.c.geom`` and misplace the
# --inplace copy into a nested c/eval/models/multires/c/ path.
SOURCE_DIR: Path = Path(__file__).resolve().parent
os.chdir(SOURCE_DIR)

cython_build_dir_raw: str | None = os.environ.get("STOVE_CYTHON_BUILD_DIR")
cython_build_dir: str | None = None
if cython_build_dir_raw is not None:
    requested_build_dir: Path = Path(cython_build_dir_raw).expanduser()
    if not requested_build_dir.is_absolute():
        raise ValueError("STOVE_CYTHON_BUILD_DIR must be an absolute path")
    resolved_build_dir: Path = requested_build_dir.resolve()
    if resolved_build_dir == SOURCE_DIR or SOURCE_DIR in resolved_build_dir.parents:
        raise ValueError(
            "STOVE_CYTHON_BUILD_DIR must be outside the Cython source directory"
        )
    resolved_build_dir.mkdir(parents=True, exist_ok=True)
    cython_build_dir = str(resolved_build_dir)

extensions: list[Extension] = [Extension("geom", ["geom.pyx"])]

setup(
    name="multires_geom_c",
    ext_modules=cythonize(
        extensions,
        build_dir=cython_build_dir,
        language_level=3,
        compiler_directives={
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    ),
)
