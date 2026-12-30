"""Optional layers for the production viewer, found at run time.

``visualization.game_track_viewer`` imports every module in this package (in
name order, skipping names that start with ``_``) and lets each one add data
to a segment and controls or drawing to the page. Nothing here is required:
the viewer never names an extension, the public release ships this package
empty, and the private repository keeps its evaluation overlays here.

An extension module may define any of:

``add_arguments(parser, source_group)`` and ``make_source(args, parser)``
    A further data source: add its option to the exclusive ``source_group``
    (and any options it needs to ``parser``); ``make_source`` returns the
    source object when its option was given, else ``None``. A source has
    ``game_id``, ``root`` (a cache folder), ``seg_paths``, ``segment_index()``,
    ``segment_data(num)`` and ``video_path_for(num)``.
``segment_layers(source, data, payload, clip_id) -> dict | None``
    Extra keys merged into the segment JSON the page reads as ``D``.
    ``source`` is the viewer's source, ``payload`` the production track
    payload, ``clip_id`` the clip of a clip source (``None`` for a full-game
    segment).
``CONTROLS_HTML``, ``LEGEND_HTML``, ``EXPLAIN_HTML``
    Markup inserted after the core layer toggles, in the legend, and at the
    end of the "How to read this" text.
``SCRIPT``
    JavaScript run after the page script. It registers hooks with
    ``HV_EXT.push({...})``; every hook is optional:

    - ``stats()``: text appended to the stats line;
    - ``drawVideo(fi)``: draw on the broadcast canvas, under the puck layers;
    - ``drawRink(fi)``: draw on the rink canvas, under the puck layers;
    - ``puckReference(fi)``: a reference puck ``{x, y}`` (rink inches) or
      ``null``; inferred-puck labels show their distance to it and the rink
      draws a tie line.
"""

from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from types import ModuleType


@lru_cache(maxsize=1)
def load() -> tuple[ModuleType, ...]:
    """Every extension module present, imported once."""
    names = sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))
    return tuple(importlib.import_module(f"{__name__}.{name}") for name in names)
