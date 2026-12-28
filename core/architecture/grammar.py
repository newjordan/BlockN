"""Transferable geometry predicates for architectural rules.

These checks use axis-aligned member envelopes in the Y-up build document.
For boxes they measure the solid exactly; rotated/concave members need a
different predicate. Contact is not a calculation of structural capacity.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import pairwise
import math

from .schema import Placement

TOL = 1e-5


@dataclass(frozen=True)
class Bounds:
    low: tuple[float, float, float]
    high: tuple[float, float, float]

    @classmethod
    def of(cls, member: Placement) -> Bounds:
        return cls(tuple(x - d / 2 for x, d in zip(member.position, member.dimensions)),
                   tuple(x + d / 2 for x, d in zip(member.position, member.dimensions)))

    def overlap(self, other: Bounds, axis: int) -> float:
        return max(0., min(self.high[axis], other.high[axis]) - max(self.low[axis], other.low[axis]))

    def span(self, axis: int) -> float:
        return self.high[axis] - self.low[axis]

    def intersects(self, other: Bounds) -> bool:
        return all(self.overlap(other, axis) > TOL for axis in range(3))


def paved_below(foot: Bounds, surfaces: Iterable[Bounds]) -> bool:
    """Is the whole rectangular foot supported by the union of level flags?

    Sweep X between the flag ends, merging the Z intervals in each strip.
    Overlapping boards cannot make up for a gap elsewhere in the joint.
    """
    x0, y, z0 = foot.low
    x1, _, z1 = foot.high
    beds = [b for b in surfaces if abs(b.high[1] - y) <= TOL and
            b.overlap(foot, 0) > TOL and b.overlap(foot, 2) > TOL]
    if not beds:
        return False
    cuts = sorted({x0, x1} | {x for b in beds for x in (b.low[0], b.high[0]) if x0 < x < x1})
    beds.sort(key=lambda b: b.low[2])
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= TOL:
            continue
        end = z0
        for bed in beds:
            if bed.low[0] <= a + TOL and bed.high[0] >= b - TOL and bed.low[2] <= end + TOL:
                end = max(end, bed.high[2])
        if end < z1 - TOL:
            return False
    return True


def contact_profile(
    panel: Bounds, beds: Iterable[Bounds], *, axis: int = 2,
) -> tuple[tuple[float, float, float], ...]:
    """Width of underside contact along a rectangular panel, including voids.

    Each row gives world start, stop and combined width across that station
    interval. Clip to the panel, merging overlaps but not bridging plan gaps.
    Only the vertical joint uses TOL. Integrate for area; check end_bearings
    separately, since continuous fill is not two independent end supports.
    """
    if axis not in (0, 2):
        raise ValueError('Expected a horizontal span')
    def validate(box):
        if not all(math.isfinite(a) and math.isfinite(b) and a < b
                   for a, b in zip(box.low, box.high)):
            raise ValueError('Expected finite solid boxes')

    validate(panel)
    across = 2-axis
    edges = {panel.low[axis], panel.high[axis]}
    patches = []
    for box in beds:
        validate(box)
        if abs(box.high[1]-panel.low[1]) > TOL:
            continue
        a, b = max(panel.low[axis], box.low[axis]), min(panel.high[axis], box.high[axis])
        x, y = max(panel.low[across], box.low[across]), min(panel.high[across], box.high[across])
        if a < b and x < y:
            patches.append((x, y, a, b))
            edges.update((a, b))
    patches.sort()
    rows = []
    for start, stop in pairwise(sorted(edges)):
        cursor = panel.low[across]
        width = 0.
        for left, right, a, b in patches:
            if a <= start and stop <= b and right > cursor:
                width += right-max(cursor, left)
                cursor = right
        rows.append((start, stop, width))
    return tuple(rows)


def end_bearings(panel: Bounds, beds: Iterable[Bounds], *, zone: float, seat: float,
                 axis: int = 2) -> tuple[bool, bool]:
    """Full-width solid contact within each end zone of a box spanning X or Z.

    Each end must bear on one transverse member on its own side of midspan.
    Two coincident supports or one continuous fill cannot count as both ends.
    """
    if axis not in (0, 2) or not 0 < seat <= zone <= panel.span(axis)/2:
        raise ValueError('Expected disjoint end zones along a horizontal span')
    across = 2-axis
    start, end = panel.low[axis], panel.high[axis]
    middle = (start+end)/2
    near = far = False
    for bed in beds:
        if (abs(bed.high[1]-panel.low[1]) > TOL or bed.low[across] > panel.low[across]+TOL
                or bed.high[across] < panel.high[across]-TOL):
            continue
        a, b = bed.low[axis], bed.high[axis]
        if b <= middle and min(start+zone, b)-max(start, a) >= seat-TOL:
            near = True
        if a >= middle and min(end, b)-max(end-zone, a) >= seat-TOL:
            far = True
        if near and far:
            break
    return near, far


def obstructing_members(void: Bounds, members: Iterable[Placement]) -> set[str]:
    """Boundary contact is allowed; positive-volume intrusion is not."""
    return {p.id for p in members if void.intersects(Bounds.of(p))}


def flush_frame_defects(members: Iterable[Placement], head: Bounds, *,
                        jamb_widths: tuple[float, float], base_levels: tuple[float, float]) -> list[str]:
    """Check one solid head butted between two posts in an XY wall.

    Each jamb runs from its own base at least to the head top. Both joints
    must be flush through the wall depth; this is not a bearing calculation.
    """
    x0, y0, z0 = head.low
    x1, y1, z1 = head.high
    sections = []
    for p in members:
        if p.block_type != 'CUBE':
            continue  # a mesh envelope is not proof of solid contact
        box = Bounds.of(p)
        if abs(box.low[2]-z0) <= TOL and abs(box.high[2]-z1) <= TOL:
            sections.append(box)

    def count(left, right, base, *, post):
        return sum(abs(box.low[0]-left) <= TOL and abs(box.high[0]-right) <= TOL
                   and abs(box.low[1]-base) <= TOL
                   and (box.high[1] >= y1-TOL if post else abs(box.high[1]-y1) <= TOL)
                   for box in sections)

    counts = {'head': count(x0, x1, y0, post=False),
              'left jamb': count(x0-jamb_widths[0], x0, base_levels[0], post=True),
              'right jamb': count(x1, x1+jamb_widths[1], base_levels[1], post=True)}
    return [name for name, n in counts.items() if n != 1]


@dataclass(frozen=True)
class Bearing:
    """An upper block seats on one lower block, with contact on its top face."""
    upper: str
    lower: str
    minimum_fraction: float = .65

    def holds(self, members: Mapping[str, Placement]) -> bool:
        if self.upper not in members or self.lower not in members:
            return False
        upper, lower = (Bounds.of(members[k]) for k in (self.upper, self.lower))
        return (abs(upper.low[1] - lower.high[1]) <= TOL
                and all(upper.overlap(lower, axis) > TOL
                        and upper.overlap(lower, axis) + TOL >= self.minimum_fraction
                        * min(upper.span(axis), lower.span(axis)) for axis in (0, 2)))


@dataclass(frozen=True)
class Datum:
    """Compare a run of labeled members to explicit positions on one axis.

    Repetition can be even, alternating or stepped: it is the relation, not a
    fixed gap, that transfers. Scale the tolerance from the program, in metres.
    """
    axis: int
    stations: tuple[tuple[str, float], ...]
    tolerance: float = .02

    def departures(self, members: Mapping[str, Placement]) -> set[str]:
        return {slot for slot, at in self.stations if slot not in members or not
                math.isclose(members[slot].position[self.axis], at, rel_tol=0, abs_tol=self.tolerance)}


@dataclass(frozen=True)
class WalkSurface:
    """A rectangular patch of a member's actual top face, not an abstract graph edge."""

    member: str
    plan: tuple[tuple[float, float], tuple[float, float]]  # near/far corners in XZ
    elevation: float
    zone: str = "walk"

    def clearance(self, headroom: float) -> Bounds:
        (x0, z0), (x1, z1) = self.plan
        return Bounds((x0, self.elevation, z0), (x1, self.elevation + headroom, z1))

    def traversable(self, solid: Bounds | None) -> bool:
        floor = self.clearance(0.)
        return (solid is not None and abs(solid.high[1] - self.elevation) <= TOL
                and all(solid.low[a] <= floor.low[a] + TOL
                        and solid.high[a] >= floor.high[a] - TOL for a in (0, 2)))

    def edge_width(self, other: WalkSurface) -> float:
        a, b = self.clearance(0.), other.clearance(0.)
        return max((a.overlap(b, along) for cross, along in ((0, 2), (2, 0))
                    if min(abs(a.high[cross] - b.low[cross]), abs(b.high[cross] - a.low[cross])) <= TOL),
                   default=0.)


@dataclass(frozen=True)
class WalkingRoute:
    surfaces: tuple[WalkSurface, ...]
    width: float = 1.2
    headroom: float = 2.1
    max_riser: float = .18
    min_going: float = .25

    def departures(self, members: Mapping[str, Bounds]) -> set[str]:
        """Diagnose missing floors, discontinuities and solids in the clear walking volume."""
        bad = set()
        for surface in self.surfaces:
            floor = surface.clearance(self.headroom)
            short = min(floor.span(0), floor.span(2))
            long = max(floor.span(0), floor.span(2))
            if (not surface.traversable(members.get(surface.member)) or long + TOL < self.width
                    or short <= TOL or (surface.zone == "stair" and short + TOL < self.min_going)):
                bad.add(surface.member)
            bad.update(member for member, solid in members.items()
                       if member != surface.member and floor.intersects(solid))
        for a, b in zip(self.surfaces, self.surfaces[1:]):
            max_riser = self.max_riser if "stair" in (a.zone, b.zone) else 0.
            if a.edge_width(b) + TOL < self.width or not -TOL <= b.elevation - a.elevation <= max_riser + TOL:
                bad.update((a.member, b.member))
        return bad
