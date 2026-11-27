"""Compiled Cython twins for the multi-res packing helpers.

``geom`` here is built from ``geom.pyx`` (``python setup.py build_ext
--inplace``); the resulting ``.so`` is gitignored. ``..geom`` imports it when
present and falls back to its pure-Python reference otherwise.
"""
