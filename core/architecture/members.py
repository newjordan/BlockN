"""Every part of a building must be a piece somebody could make, lift and fix.

A roof is rafters and boards, tiles or sheets. It is not one polygon the size
of the roof. This module measures every placement, whatever its role, kind or
block type, and compares it with the largest unit its own substance comes in.

The measure is taken from the geometry: the three extents of the part along
its own principal axes, longest first. The limit is taken from the substance,
which is a physical property of the part and not a label a composer can pick
to pass. A stick is long and slender. A sheet is thin. A block is small in
every direction. A part that is none of these is a slab the size of a wall
or a roof plane, and it fails.

Hidden core fill is laid in lifts and is held to the size of one lift.
Two things are large by nature and say so by name. Substances that are placed
rather than made in units (rammed earth, poured concrete, plaster) have no unit
size. And a module may list ``MASSIVE`` roles with the reason each is one piece:
an obelisk is a monolith, a rock-hewn church is cut from the living rock.
"""
from __future__ import annotations

import numpy as np

from .substances import get_substance, substance_exists

# The largest unit of each category of substance, in metres. Each entry is a
# list of shapes the unit may take: (longest, middle, shortest) upper bounds.
# Brick and tile are modelled as laid panels and courses, not single bricks, so
# their limit is the largest panel one gang lays as a piece.
PANEL = (3.2, 2.5, 1.4)             # a cut stone up to a lintel or flag; a laid panel of brick
LIMITS = {
    "stone": [PANEL],
    "earth": [PANEL],
    "timber": [(15., .7, .7), (8., 1.5, .25), (2.6, 2., .3)],   # a beam or post; a plank; a framed leaf
    "roofing": [(4.5, 1.6, .8)],                                # one length of a course of tiles, slates or thatch
    "metal": [(15., .7, .7), (3.2, 1.5, .15), (1.6, 1.6, 1.6)], # a section; a sheet; a casting
    "glass": [(4., 2.6, .25)],
}
PLACED = {"soil", "binder", "textile"}                      # laid, poured or stretched: no unit size
CORE = (4.2, 4.2, 1.7)              # one lift of the hidden fill behind a faced wall or platform


def _boxes(placement):
    """Two boxes that both contain the part: its own bounds, and one along its principal axes."""
    size = np.asarray(placement.dimensions, dtype=float)
    square = tuple(sorted((float(v) for v in size), reverse=True))
    vertices = (placement.parameters or {}).get("vertices")
    if str(placement.block_type) != "MESH" or vertices is None:
        return [square]
    points = np.asarray(vertices, dtype=float) * size
    points = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(points, full_matrices=False)
    along = points @ axes.T
    return [tuple(sorted((float(v) for v in along.max(axis=0) - along.min(axis=0)), reverse=True)), square]


def extents(placement):
    """The part's three extents, longest first, in whichever containing box is smaller."""
    return min(_boxes(placement), key=lambda box: box[0] * box[1] * box[2])


def fits(placement):
    """True when the part is no larger than a unit of its own substance.

    Either containing box may be the one that fits: principal axes turn 45
    degrees on a part that is square in section, and a raking rafter only fits
    along its own length.
    """
    if not placement.substance or not substance_exists(placement.substance):
        return True                                 # no stated substance: the substance checks report that
    category = get_substance(placement.substance).category
    if category in PLACED:
        return True
    shapes = [CORE] if (placement.parameters or {}).get("unit") == "core" else LIMITS[category]
    return any(all(m <= limit + 1e-6 for m, limit in zip(box, shape)) for box in _boxes(placement) for shape in shapes)


def oversized(placements, massive=()):
    """Parts larger than a unit of their substance, leaving out roles the module names as one piece."""
    return [p for p in placements if p.role not in massive and not fits(p)]


def member_checks(document, module):
    from .quality import _check
    massive = getattr(module, "MASSIVE", {})
    bad = oversized(document.placements, massive)
    roles = sorted({p.role for p in bad})
    return [_check(
        "craft.buildable_members", not bad,
        "Every part is no larger than a unit of its own substance.",
        f"Parts are larger than a unit of their substance: {', '.join(roles)}.",
        primitive_ids=[p.id for p in bad], observed=len(bad), expected=0,
    )]


__all__ = ["LIMITS", "PLACED", "extents", "fits", "member_checks", "oversized"]
