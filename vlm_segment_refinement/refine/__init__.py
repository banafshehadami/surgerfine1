"""Segment-level VLM relabeling of surgical phase predictions, with a deterministic validator.

Importing this package makes the bundled ``surgrefine`` helpers importable (see ``refine/paths.py``).
"""
from .paths import DATA, ROOT, add_surgrefine, rel, resolve

add_surgrefine()

__all__ = ["DATA", "ROOT", "add_surgrefine", "rel", "resolve"]
