"""Passage and swept clearance among rectangular solids, Y up, metres."""
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import isfinite


@dataclass(frozen=True)
class SquarePassage:
    """One uninterrupted usable X interval per successive Z course.

    Supply measured limits, excluding holes, steps and obstructions first.
    A square is a *plan* gauge following the ground, not a rigid skid. Its
    sides stay parallel to X and Z. Start and finish with its outer edge
    flush to the first and last stations. Boundary contact is allowed.
    """
    stations: tuple[float, ...]
    spans: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if (not self.spans or len(self.stations) != len(self.spans)+1 or
                not all(map(isfinite, self.stations)) or
                any(a >= b for a, b in pairwise(self.stations)) or
                not all(isfinite(a) and isfinite(b) and a < b for a, b in self.spans)):
            raise ValueError('expected increasing stations and one positive span per course')

    @property
    def straight(self):
        """Width of the largest fixed-X strip, independent of its length."""
        return max(0., min(b for _, b in self.spans) - max(a for a, _ in self.spans))

    def bound(self):
        """Upper bound even with free lateral travel; return limiting courses.

        A square longer than the gap between any two courses must at
        some point occupy both. Then its full width has to fit their
        intersection. Include each course alone; None means length limits.
        This is not a claim that there is a route at the bound.
        """
        upper, pinch = self.stations[-1]-self.stations[0], None
        for i, (a, b) in enumerate(self.spans):
            for j in range(i, len(self.spans)):
                c, d = self.spans[j]
                gap = max(0., self.stations[j]-self.stations[i+1])
                limit = max(gap, min(b, d)-max(a, c))
                if limit < upper:
                    upper, pinch = limit, (i, j)
        return upper, pinch

    def route(self, side, *, slides=()):
        """Centre (X,Z) waypoints, or None if these lateral moves won't work.

        Give increasing centre Z stations where a sideways translation
        is permitted. Check the *swept rectangle* of each straight leg.
        At a slide both end squares fit every touched course, hence so
        does their convex hull. This requires one interval, not a union.
        """
        if not isfinite(side) or side <= 0:
            raise ValueError('expected positive finite side')
        z = self.stations
        stops = tuple(slides)
        if (any(not z[0] < s < z[-1] for s in stops) or
                any(a >= b for a, b in pairwise(stops))):
            raise ValueError('expected increasing interior slide stations')
        h = side/2
        if side > z[-1]-z[0] or any(min(s-z[0], z[-1]-s) < h for s in stops):
            return None
        path = []
        for a, b in pairwise((z[0]+h, *stops, z[-1]-h)):
            # Test positive overlap, not mere contact at a seam.
            touched = [span for (u, v), span in zip(pairwise(z), self.spans)
                       if u-b < h and a-v < h]
            left, right = max(left for left, _ in touched), min(right for _, right in touched)
            if right-left < side:
                return None
            x = left/2+right/2
            path.extend(((x, a), (x, b)))
        return tuple(path)


def turn_windows(start, finish, side, *, blocked=()):
    """Closed Z ranges for one X traverse between two Z legs, in either direction.

    Start and finish are (X, Z) square centres. Keep the traverse between
    their stations. Supply unavailable rectangles (left, right, low Z, high Z)
    from a support and clearance survey; the rest of the swept area must be
    usable. Boundary contact is allowed, so even an isolated fit counts.
    Like SquarePassage this is a nonrotating plan gauge, not a turning radius.
    """
    x, z = start
    u, v = finish
    if not all(map(isfinite, (x, z, u, v, side))) or side <= 0:
        raise ValueError('expected finite centres and positive side')
    if z > v:
        x, z, u, v = u, v, x, z
    h = side/2
    low, high = z, v
    cuts = []
    for a, b, c, d in blocked:
        if not all(map(isfinite, (a, b, c, d))) or a >= b or c >= d:
            raise ValueError('expected a positive finite blocked rectangle')
        if max(x, u)+h <= a or min(x, u)-h >= b or v+h <= c or z-h >= d:
            continue
        # The traverse sweeps both end squares too. If a block also
        # touches a leg's interior, we must turn before it or after it.
        if x+h > a and x-h < b:
            high = min(high, c-h)
        if u+h > a and u-h < b:
            low = max(low, d+h)
        cuts.append((c-h, d+h))

    return _windows(low, high, cuts)


def _windows(low, high, cuts):
    """Subtract open intervals, retaining shared endpoints of adjacent cuts."""
    windows = []
    for left, right in sorted(cuts):
        if left > high:
            break
        if low <= left:
            windows.append((low, left))
        low = max(low, right)
    if low <= high:
        windows.append((low, high))
    return tuple(windows)


def lane_change_runs(start, finish, side, *, blocked=()):
    """Closed ranges of X run for a diagonal shift followed by a straight.

    Move a nonrotating square from (x,z) to (u,v). First travel `run`
    towards u while changing from z to v, then continue at v. Zero run
    means shifting in place. Retrace the same points to return; exchanging
    start and finish instead puts the diagonal at the other end. Supply
    unavailable plan rectangles as in turn_windows; touching is allowed.
    """
    x, z = start
    u, v = finish
    length, shift = abs(u-x), abs(v-z)
    if not all(isfinite(t) and t > 0 for t in (length, shift, side)):
        raise ValueError('expected positive finite X travel, Z shift and side')
    h = side/2
    cuts = []
    for a, b, c, d in blocked:
        if not all(map(isfinite, (a, b, c, d))) or a >= b or c >= d:
            raise ValueError('expected a positive finite blocked rectangle')
        # Work in distances from the start, both axes increasing. Expand
        # the obstruction so we need only test the centre of the square.
        a, b = (a-x-h, b-x+h) if u > x else (x-b-h, x-a+h)
        c, d = (c-z-h, d-z+h) if v > z else (z-d-h, z-c+h)
        if b <= 0 or a >= length or d <= 0 or c >= shift:
            continue
        # On the diagonal X = run * Z / shift. We must pass either
        # before X=a at Z=d or beyond X=b by Z=c. The straight tail
        # rules out the first escape if the block spans the target lane.
        left = -float('inf') if d > shift or a < 0 else a*shift/d
        right = float('inf') if c <= 0 else b*shift/c
        cuts.append((left, right))
    return _windows(0., length, cuts)


def clear_bands(solids, *, left, right, level, height):
    """World Z bands supported and unobstructed across [left, right] in X.

    Use solid axis-aligned boxes (Bounds, Y up), including furniture and
    stationary occupants. Require continuous bearing at exactly `level`
    and clear air to `level + height`. Touching is allowed. Supply the
    *outer* edges of the swept footprint; a lateral move of depth d fits
    in [a,b] iff b-a >= d, with centres from a+d/2 to b-d/2. No snapping.
    """
    head = level + height
    if not (all(map(isfinite, (left, right, level, head))) and left < right and level < head):
        raise ValueError('expected finite increasing X limits and positive headroom')
    beds, blocks, cuts = [], [], set()
    for box in solids:
        x, y, z = box.low
        u, v, w = box.high
        if not (all(map(isfinite, (x, y, z, u, v, w))) and x < u and y < v and z < w):
            raise ValueError('expected solid finite boxes')
        if x >= right or u <= left or y >= head or v < level:
            continue
        cuts.update((z, w))
        if v == level:
            beds.append((x, u, z, w))
        else:
            blocks.append((z, w))

    # Between consecutive Z faces the set of supporting and obstructing
    # pieces is constant. Union the seats, never credit overlapping area twice.
    beds.sort()
    bands = []
    for a, b in pairwise(sorted(cuts)):
        if any(z <= a and b <= w for z, w in blocks):
            continue
        edge = left
        for x, u, z, w in beds:
            if x > edge:
                break
            if z <= a and b <= w:
                edge = max(edge, u)
            if edge >= right:
                start = bands.pop()[0] if bands and bands[-1][1] == a else a
                bands.append((start, b))
                break
    return tuple(bands)


@dataclass(frozen=True)
class SweepHit:
    leg: int
    solid: int
    enter: float
    leave: float


def box_sweep(solids, offsets, path) -> tuple[SweepHit, ...]:
    """Interference along a piecewise linear XYZ translation, including rises.

    Give solid axis-aligned Bounds and one moving Bounds relative to the
    path point (e.g. shoulder box relative to feet). No rotation. Report
    indices and limiting fractions of each leg with positive-volume overlap;
    touching alone is clear. Repeated points test a stationary pose. No
    inference of footing or of the motion between successive footfalls.
    """
    points = tuple(tuple(map(float, p)) for p in path)
    if len(points) < 2 or any(len(p) != 3 or not all(map(isfinite, p)) for p in points):
        raise ValueError('expected at least two finite XYZ points')

    def box(b):
        lo, hi = tuple(map(float, b.low)), tuple(map(float, b.high))
        if len(lo) != 3 or len(hi) != 3 or not all(
                isfinite(a) and isfinite(c) and a < c for a, c in zip(lo, hi)):
            raise ValueError('expected finite solid boxes')
        return lo, hi

    # In each dimension the moving origin must be strictly inside an
    # expanded slab. Intersect the three open intervals in leg time, not
    # just the swept bounding boxes (which overstate diagonal clashes).
    low, high = box(offsets)
    slabs = []
    for b in solids:
        lo, hi = box(b)
        slabs.append(tuple((lo[i]-high[i], hi[i]-low[i]) for i in range(3)))
    hits = []
    for leg, (start, stop) in enumerate(pairwise(points)):
        for index, limits in enumerate(slabs):
            enter, leave = 0., 1.
            for x, y, (a, b) in zip(start, stop, limits):
                if x == y:
                    if not a < x < b:
                        break
                    continue
                if y < x:
                    a, b = b, a
                enter = max(enter, (a-x)/(y-x))
                leave = min(leave, (b-x)/(y-x))
                if enter >= leave:
                    break
            else:
                hits.append(SweepHit(leg, index, enter, leave))
    return tuple(hits)


def square_sweep_limit(start, stop, *, offsets, levels, plan):
    """Largest axis-aligned square side clearing one vertical convex prism.

    Follow a straight XYZ leg, even on a rise. The moving square is centred
    in plan, with (bottom, top) offsets from path Y. The solid occupies the
    convex hull of the supplied (X,Z) points between absolute Y levels.
    Touching is allowed. Return zero if no positive side fits, infinity if
    vertically separate. Intended for small footprints after a broad sweep;
    concave plans need separate convex pieces. No assessment of footing.
    """
    x, y, z = start
    u, v, w = stop
    bottom, top = offsets
    base, head = levels
    if not (all(map(isfinite, (x, y, z, u, v, w, bottom, top, base, head)))
            and bottom < top and base < head):
        raise ValueError('expected finite points and increasing vertical limits')
    points = tuple(dict.fromkeys((a, b) for a, b in plan))
    if len(points) < 3 or not all(isfinite(a) and isfinite(b) for a, b in points):
        raise ValueError('expected a finite solid plan')
    (a, b), (c, d) = points[:2]
    if not any((c-a)*(q-b) != (d-b)*(p-a) for p, q in points[2:]):
        raise ValueError('expected a positive-area plan')

    # Clip the centre segment to the closure of positive vertical overlap.
    low, high = base-top, head-bottom
    if max(y, v) <= low or min(y, v) >= high:
        return float('inf')
    dx, dz = u-x, w-z
    if y != v:
        t, s = sorted(((low-y)/(v-y), (high-y)/(v-y)))
        u, w = x+min(1., s)*dx, z+min(1., s)*dz
        x, z = x+max(0., t)*dx, z+max(0., t)*dz

    # Separating axes of the swept square and prism. All pairs include
    # every hull edge regardless of point order. Extra axes cannot increase
    # the true limit. A half-side h consumes h*(|nx|+|nz|) on each axis.
    axes = [(1., 0.), (0., 1.), (-dz, dx)]
    axes.extend((b-d, c-a) for (a, b), (c, d) in combinations(points, 2))
    radius = 0.
    for nx, nz in axes:
        scale = abs(nx)+abs(nz)
        if scale:
            ends = nx*x+nz*z, nx*u+nz*w
            shadow = [nx*a+nz*b for a, b in points]
            gap = max(min(ends)-max(shadow), min(shadow)-max(ends))
            radius = max(radius, gap/scale)
    return 2*radius
