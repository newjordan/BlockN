"""Free space over an exposed, graded channel. World Y up, metres.

A geometric gauge for an open detail, not storage, downhill flow or capacity.
"""
from dataclasses import dataclass
from itertools import pairwise
from numbers import Real

import numpy as np

from .collector import _ends
from .inundation import _connected_plan


@dataclass(frozen=True)
class ReceivingSpace:
    free_volume: float
    connected_volume: float
    minimum_depth: float
    narrowest_width: float
    connected_inlets: tuple[float, ...]
    full_width_inlets: tuple[float, ...]


@dataclass(frozen=True)
class _Course:
    left: float
    right: float
    front: float
    rear: float
    west: float
    east: float

    def height(self, x):
        return np.interp(x, (self.left, self.right), (self.west, self.east))


def _courses(beds, obstacles, datum):
    """Recover convex rectangular-plan prisms, with no hidden voids below."""
    floor = []
    for m in sorted(beds, key=lambda m: m.bounds[0, 0]):
        (a, _, f), (b, _, r) = m.bounds
        _, (west, east) = _ends(m)
        if not datum > west > east:
            raise ValueError('Expected a falling bed below the datum')
        if floor:
            p = floor[-1]
            if (p.right, p.front, p.rear, p.east) != (a, f, r, west):
                raise ValueError('Broken bed joint')
        floor.append(_Course(a, b, f, r, west, east))
    if not floor:
        raise ValueError('Missing bed')

    inserts = []
    for m in obstacles:
        (a, low, f), (b, high, r) = m.bounds
        if (b <= floor[0].left or a > floor[-1].right or low >= datum
                or f >= floor[0].rear or r <= floor[0].front or high <= floor[-1].east):
            continue
        # Include a plug even if it just abuts the east end from outside.
        if a == floor[-1].right:
            raise ValueError('Obstructed exit')
        base, (west, east) = _ends(m)
        stone = next((p for p in floor if p.left <= a and b <= p.right), None)
        if (stone is None or f < stone.front or r > stone.rear
                or max(abs(base-stone.height([a, b]))) > 1e-10):
            raise ValueError('Expected an insert seated on one bed stone')
        if any(a < p.right and b > p.left and f < p.rear and r > p.front for p in inserts):
            raise ValueError('Overlapping inserts')
        inserts.append(_Course(a, b, f, r, west, east))
    return floor, inserts


def receiving_space(beds, obstacles, inlets, *, datum, throat):
    """Survey a straight +X reach, including all solids below a horizontal cap.

    Pass world meshes for the consecutive full-width bed stones and **all**
    other members separately. Supports flat or X-graded inserts seated on
    individual stones (0.1 nm packing tolerance); reject unsupported shapes.
    Inlets are X intervals already delivered to the +Z bank at the datum.
    The banks, approach, descent and access from above need separate checks.

    Volumes (m³) are all free columns below the datum and the subset with
    at least `throat` depth connected to the open east end via shared edges.
    `narrowest_width` is the least summed clear width on open X spans,
    not at zero-length seams (even a corner contact can sever the path).
    Per-inlet lengths distinguish connection that can turn from uninterrupted
    full channel width all the way east. No minimum lateral turning radius.
    """
    if not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v)
               for v in (datum, throat)) or throat <= 0:
        raise ValueError('Expected finite datum and positive throat')
    floor, inserts = _courses(beds, obstacles, datum)
    courses = floor + inserts
    xs = {x for p in courses for x in (p.left, p.right)}
    zs = sorted({z for p in courses for z in (p.front, p.rear)})
    # Events include *interior* cuts on sloping crests, both where depth
    # vanishes and where the specified sheet of air ceases to fit.
    for p in courses:
        for y in (datum, datum-throat):
            if min(p.west, p.east) < y < max(p.west, p.east):
                xs.add(p.left+(p.right-p.left)*(y-p.west)/(p.east-p.west))
    xs = np.array(sorted(xs))
    area = np.outer(np.diff(xs), np.diff(zs))
    volume = np.empty_like(area)
    clear = np.empty_like(area, dtype=bool)
    minimum = np.inf
    for i, (a, b) in enumerate(pairwise(xs)):
        # At most one insert covers each open cell. Its top supersedes the
        # stone exactly over its footprint; never add the two free spaces.
        active = [p for p in courses if p.left <= a and b <= p.right]
        for j, (f, r) in enumerate(pairwise(zs)):
            p = next(p for p in reversed(active) if p.front <= f and r <= p.rear)
            heights = p.height([a, b])
            depths = np.maximum(0., datum-heights)
            minimum = min(minimum, min(depths))
            volume[i, j] = area[i, j]*depths.mean()
            # After splitting, the interior has one sign, even when an
            # endpoint at the threshold rounds to the opposite side.
            clear[i, j] = heights.mean() <= datum-throat
    reached = _connected_plan(clear, ((len(clear)-1, j) for j in np.flatnonzero(clear[-1])))
    full = np.logical_and.accumulate(clear.all(axis=1)[::-1])[::-1]
    connected, strict = [], []
    for left, right in inlets:
        if not xs[0] <= left < right <= xs[-1]:
            raise ValueError('Inlet outside the bed')
        span = np.maximum(0., np.minimum(right, xs[1:])-np.maximum(left, xs[:-1]))
        connected.append(span[reached[:, -1]].sum())
        strict.append(span[full].sum())
    return ReceivingSpace(volume.sum(), volume[reached].sum(), minimum,
                          (clear @ np.diff(zs)).min(), tuple(connected), tuple(strict))
