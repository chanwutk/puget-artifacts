# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compiled Cython twins for the multi-res packing helpers.

``geom`` here is built from ``geom.pyx`` (``python setup.py build_ext
--inplace``); the resulting ``.so`` is gitignored. ``..geom`` imports it when
present and falls back to its pure-Python reference otherwise.
"""
