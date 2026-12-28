"""Walking-surface sections through straight, +Z entrances (Y-up metres)."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from numbers import Real

import numpy as np

from .inundation import _connected_plan
from .passage import SquarePassage


@dataclass(frozen=True)
class Earthwork:
    """Gross m³ removed and placed per [strip, course] on common world edges."""
    across: np.ndarray
    stations: np.ndarray
    cut: np.ndarray
    fill: np.ndarray


@dataclass(frozen=True)
class StageSpace:
    """Volumes in m³ per [strip, course], each a subset of the previous one."""
    free: np.ndarray       # between the surveyed top and stage
    clear: np.ndarray      # whole columns at least throat deep
    connected: np.ndarray  # clear and accessible from the admitted boundaries


@dataclass(frozen=True)
class Retention:
    """Geometric storage after drawdown, per [strip, course]."""
    spill: np.ndarray   # least escape elevation from the low end, world Y (m)
    volume: np.ndarray  # space below that elevation and above grade (m³)


def _side_saddle(near, far):
    """Minimum of the higher of two linear grades along each shared side."""
    a, b = near[:-1], near[1:]
    c, d = far[:-1], far[1:]
    sill = np.minimum(np.maximum(a, b), np.maximum(c, d))
    # Only a reversal of order can put the minimum inside the side.
    swap = ((a < b) & (c > d)) | ((a > b) & (c < d))
    gap = abs(a[swap]-b[swap])
    t = gap / (gap + abs(c[swap]-d[swap]))
    sill[swap] = np.minimum(sill[swap], a[swap] + t*(c[swap]-a[swap]))
    return sill


@dataclass(frozen=True)
class Arrival:
    """Rectangular cells about the centre of the door, relative to its inside lip.

    ``height[i, j]`` gives the near and far surface levels of strip i between
    stations j and j+1. Keep *both* limits of a joint, not a smoothed polyline.
    """
    origin: np.ndarray  # world XYZ
    across: np.ndarray  # local X edges
    stations: np.ndarray  # local Z edges
    height: np.ndarray

    @property
    def grades(self):
        return (self.height[:, :, 1] - self.height[:, :, 0]) / np.diff(self.stations)

    @property
    def steps(self):
        """Signed jump walking inward at each interior station, by strip."""
        return self.height[:, 1:, 0] - self.height[:, :-1, 1]

    @property
    def side_steps(self):
        """Signed jump toward +X across each interior strip boundary, at both ends."""
        return np.diff(self.height, axis=0)

    def earthwork_from(self, existing: 'Arrival', *, end=None) -> Earthwork:
        """Compare solid ground at the same world X,Z, with no credit for spoil.

        Require matching footprints, or compare only through local Z=end
        of this design (same width and start, both covering that extent).
        Assumes continuous material down to a common base. Exclude decks,
        voids and overhangs; account for new work outside the survey, such
        as solid side returns, separately. No compaction or reuse model.
        """
        def grid(p):
            x = p.origin[0] + p.across
            z = p.origin[2] + p.stations
            if (min(len(x), len(z)) < 2 or not np.isfinite(p.origin).all() or
                    p.height.shape != (len(x)-1, len(z)-1, 2) or not np.isfinite(p.height).all() or
                    any(not np.isfinite(e).all() or not (np.diff(e) > 0).all() for e in (x, z))):
                raise ValueError('expected finite survey with increasing world edges')
            return x, z

        x, z = grid(self)
        old_x, old_z = grid(existing)
        if (x[0] != old_x[0] or x[-1] != old_x[-1] or z[0] != old_z[0] or
                (end is None and z[-1] != old_z[-1])):
            raise ValueError('expected matching survey footprints')
        if end is None:
            stop = z[-1]
        else:
            if isinstance(end, bool) or not isinstance(end, Real) or not np.isfinite(end):
                raise ValueError('expected finite end')
            stop = self.origin[2] + end
            if not z[0] < stop <= min(z[-1], old_z[-1]):
                raise ValueError('end must lie within both surveys after their start')
        xs = np.union1d(x, old_x)
        zs = np.union1d(z[z < stop], old_z[old_z < stop])
        zs = np.append(zs, stop)

        def limits(p, across, stations):
            # Own each rectangle by its low corner. Take BOTH heights
            # from that course, even when the next starts with a step.
            i = across.searchsorted(xs[:-1], side='right')-1
            j = stations.searchsorted(zs[:-1], side='right')-1
            near, far = np.moveaxis(p.height[i[:, None], j], 2, 0)

            def at(edge):
                t = (edge-stations[j]) / (stations[j+1]-stations[j])
                return np.where(edge == stations[j+1], far, near + t*(far-near))

            return at(zs[:-1]), at(zs[1:])

        a, b = limits(self, x, z)
        c, d = limits(existing, old_x, old_z)
        rise = self.origin[1]-existing.origin[1]
        near, far = (a-c)+rise, (b-d)+rise
        low, high = np.minimum(near, far), np.maximum(near, far)
        area = np.outer(np.diff(xs), np.diff(zs))

        def positive(lo, hi):
            # At an interior crossing only a triangle survives. Its base
            # is hi/(hi-lo) of the run; elsewhere use the full trapezoid.
            span = np.ones_like(hi)
            np.divide(hi, hi-lo, out=span, where=(lo < 0) & (hi > 0))
            return area*span*(np.maximum(lo, 0.)+np.maximum(hi, 0.))/2

        return Earthwork(xs, zs, positive(-high, -low), positive(low, high))

    def _dry_cells(self, level, max_step):
        if not np.isfinite(level) or (max_step is not None and not 0 <= max_step < np.inf):
            raise ValueError('expected finite stage and optional nonnegative finite step limit')
        # Each top and each lateral difference is linear between stations.
        # Keep both faces of a joint, even when only one is underwater.
        dry = (self.origin[1] + self.height > level).all(axis=2)
        if max_step is None:
            return dry, np.ones_like(dry[1:]), np.ones_like(dry[:, 1:])
        return dry, (abs(self.side_steps) <= max_step).all(axis=2), abs(self.steps) <= max_step

    def _bands(self, dry, join):
        bands = []
        for i in np.flatnonzero(dry):
            left = self.across[i]
            if i and dry[i-1] and join[i-1]:
                left = bands.pop()[0]
            bands.append((float(left), float(self.across[i+1])))
        return tuple(bands)

    def dry_bands(self, level, *, max_step=None):
        """Contiguous local X intervals strictly above world Y=level for the entire run.

        Assume a static stage wherever the surface is low, not a flood
        connectivity model. With a step limit, exclude strips with larger
        forward jumps and keep neighbours separated by larger side steps
        as distinct bands. No allowance for detours or grade limits.
        """
        dry, join, forward = self._dry_cells(level, max_step)
        return self._bands(dry.all(axis=1) & forward.all(axis=1), join.all(axis=1))

    def stage_contacts(self, level, *, left, right):
        """Closed local Z intervals where any of the X band is at/below world Y=level.

        Clip every overlapping strip separately: opposite grades can leave
        a dry gap between contacts. Include both faces of a transverse seam
        and keep point contacts. Static exposure only, not water connectivity
        or permission to skip a partially covered course in dry_passage.
        """
        if not (np.isfinite(level) and self.across[0] <= left < right <= self.across[-1]):
            raise ValueError('expected finite stage and positive band within survey')
        strips = (self.across[:-1] < right) & (self.across[1:] > left)
        heights = self.origin[1] + self.height[strips]
        contacts = []
        for i, j in zip(*np.nonzero((heights <= level).any(axis=2))):
            a, b = self.stations[j:j+2]
            near, far = heights[i, j]
            if near > level:
                a = np.interp(level, [far, near], [b, a])
            elif far > level:
                b = np.interp(level, [near, far], [a, b])
            contacts.append((float(a), float(b)))
        merged = []
        for a, b in sorted(contacts):
            if merged and a <= merged[-1][1]:
                a, end = merged.pop()
                b = max(end, b)
            merged.append((a, b))
        return tuple(merged)

    def _flank_boxes(self, boxes):
        walls = np.asarray(boxes, dtype=float)
        if walls.shape == (0,):
            walls = walls.reshape(0, 2, 3)
        if (walls.ndim != 3 or walls.shape[1:] != (2, 3) or not np.isfinite(walls).all()
                or not (walls[:, 0] < walls[:, 1]).all()):
            raise ValueError('expected finite, positive flank boxes')
        left, right = self.origin[0] + self.across[[0, -1]]
        edges = (walls[:, 1, 0] == left, walls[:, 0, 0] == right)
        if not (edges[0] | edges[1]).all():
            raise ValueError('flank boxes must abut the physical survey edges exactly')
        return walls, edges

    def _flank_sources(self, boxes, level, cap, start, stop, travel):
        """Find clear outer cells with a positive length of unguarded edge."""
        walls, edges = self._flank_boxes(boxes)
        blocks = (walls[:, 1, 1] > cap) & (walls[:, 0, 1] < level)
        stations = self.origin[2] + self.stations
        for i, side in zip((0, len(start)-1), edges):
            # A piece anywhere in the sheet thickness closes its interval.
            # Cover from the low-Z limit without bridging even a tiny slit.
            # Only a box's persistent core guards against every placement.
            # At any point outside *all* cores, independently shift each box
            # away to expose that point. Shrink before merging butt joints.
            runs = sorted((a+travel, b-travel) for a, b in walls[side & blocks, :, 2]
                          if a+travel < b-travel)
            for j in np.flatnonzero(start[i] < stop[i]):
                a, b = stations[j:j+2]
                cursor = a if start[i, j] == 0 else a + (b-a)*start[i, j]
                end = b if stop[i, j] == 1 else a + (b-a)*stop[i, j]
                for lo, hi in runs:
                    if lo > cursor:
                        break
                    cursor = max(cursor, hi)
                if cursor < end:
                    yield i, j

    def stage_space(self, level, *, throat, end=None, flank_boxes=None, flank_travel=0.) -> StageSpace:
        """Trace a sheet immediately below world Y=level from the −Z edge.

        Stop at an optional local station (e.g. 0 at the deck). By default
        sides are closed. Pass () to admit both flanks, or N×2×3 world
        low/high pairs of actual axis-aligned solids abutting those edges
        to admit only uncovered lengths. Survey the full physical width,
        not a cropped lane. Outside the guards assume direct exposure;
        no bypass beyond the end or path through a single point.
        With flank_travel (metres), let each box translate independently
        in Z by up to that distance either way. Connected then counts the
        union of cells reachable in any placement, not necessarily together.
        For boxes rooted below the lowest stage, testing the highest stage
        bounds exposure throughout: clear paths grow and guards can only
        be overtopped. No collision or placement constraints between boxes.
        Assumes open columns above the survey; a depth gauge, not flow,
        capacity, lateral clearance or a substitute for dry_passage.
        """
        if end is None:
            end = self.stations[-1]
        if not all(isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)
                   for x in (level, throat, end)) or throat <= 0:
            raise ValueError('expected finite stage, end and positive throat')
        if (isinstance(flank_travel, bool) or not isinstance(flank_travel, Real) or
                not 0 <= flank_travel < np.inf or (flank_travel and flank_boxes is None)):
            raise ValueError('expected finite nonnegative travel for explicit flank boxes')
        n = self.stations.searchsorted(end)
        if not 0 < n < len(self.stations) or self.stations[n] != end:
            raise ValueError('end must be a station after the path start')
        area = np.outer(np.diff(self.across), np.diff(self.stations[:n+1]))
        near, far = np.moveaxis(self.origin[1] + self.height[:, :n], 2, 0)
        low, high = np.minimum(near, far), np.maximum(near, far)

        def columns(cap):
            # One linear grade: the retained footprint runs from the low
            # end to the cut. Integrate full depth, not just the throat.
            span = (high <= cap).astype(float)
            np.divide(cap-low, high-low, out=span, where=(low < cap) & (cap < high))
            return span, area*span*(level-(low+np.minimum(high, cap))/2)

        _, free = columns(level)
        cap = level-throat
        span, clear = columns(cap)
        # Neighbours share a station interval. Compare their fractional
        # cuts directly; use both seam faces for longitudinal movement.
        start = (near > cap).astype(float)
        np.divide(near-cap, near-far, out=start, where=(far < cap) & (cap < near))
        stop = np.where(far <= cap, 1., span)
        across = np.maximum(start[:-1], start[1:]) < np.minimum(stop[:-1], stop[1:])
        forward = (far[:, :-1] <= cap) & (near[:, 1:] <= cap)
        seeds = [(i, 0) for i in np.flatnonzero(near[:, 0] <= cap)]
        if flank_boxes is not None:
            seeds.extend(self._flank_sources(flank_boxes, level, cap, start, stop, flank_travel))
        reached = _connected_plan(span > 0, seeds, across=across, forward=forward)
        return StageSpace(free, clear, np.where(reached, clear, 0.))

    def retention(self, *, end=None, flank_boxes=None) -> Retention:
        """Fill depressions to their first spill to a lower exterior.

        Open the −Z boundary; close the far end (optional local station).
        As in stage_space, sides are closed unless given () or abutting
        world boxes. Use actual fixed placements. Each guard must reach
        down to grade along its contact; escape can go over or around it.
        Assume initially filled, open air, no seepage or underpasses.
        Spill is an infimum: an arbitrarily small rise above it opens a
        path, not necessarily a positive-width passage at equality. No
        rainfall, rate, time or safety prediction.
        """
        if end is None:
            end = self.stations[-1]
        if isinstance(end, bool) or not isinstance(end, Real) or not np.isfinite(end):
            raise ValueError('expected finite end')
        n = self.stations.searchsorted(end)
        if not 0 < n < len(self.stations) or self.stations[n] != end:
            raise ValueError('end must be a station after the path start')
        m = len(self.across)-1
        z = self.origin[2] + np.asarray(self.stations[:n+1], dtype=float)
        if (m < 1 or self.height.shape != (m, len(self.stations)-1, 2) or
                not np.isfinite(self.height[:, :n]).all() or not np.isfinite(self.origin).all() or
                any(not np.isfinite(e).all() or not (np.diff(e) > 0).all() for e in (self.across, z))):
            raise ValueError('expected finite survey with increasing edges')
        surface = self.origin[1] + np.asarray(self.height[:, :n], dtype=float)
        near, far = np.moveaxis(surface, 2, 0)
        side = _side_saddle(near, far)
        step = np.maximum(far[:, :-1], near[:, 1:])
        spill = np.full((m, n), np.inf)
        queue = []

        def offer(i, j, level):
            if level < spill[i, j]:
                spill[i, j] = level
                heappush(queue, (level, i, j))

        for i in range(m):
            offer(i, 0, near[i, 0])
        if flank_boxes is not None:
            walls, edges = self._flank_boxes(flank_boxes)
            for i, mask in zip((0, m-1), edges):
                # Cut exactly at every return end. On each open piece
                # the highest overlapping wall is constant; the lowest
                # approach is at one of the two one-sided limits.
                guards = walls[mask]
                tips = guards[:, :, 2].ravel()
                cuts = np.union1d(z, tips[(z[0] < tips) & (tips < z[-1])])
                for a, b in zip(cuts[:-1], cuts[1:]):
                    j = z.searchsorted(a, side='right')-1
                    y = np.interp([a, b], z[j:j+2], [near[i, j], far[i, j]]).min()
                    cover = guards[(guards[:, 0, 2] < b) & (guards[:, 1, 2] > a)]
                    if (cover[:, 0, 1] > y).any():
                        raise ValueError('flank boxes must extend down to grade')
                    offer(i, j, cover[:, 1, 1].max(initial=y))

        # Every sublevel set in a graded rectangle is connected. Thus
        # the cost of a route is its highest shared sill, not a sum;
        # propagate the lowest such cost inward from all exits.
        while queue:
            level, i, j = heappop(queue)
            if level > spill[i, j]:
                continue
            if i:
                offer(i-1, j, max(level, side[i-1, j]))
            if i+1 < m:
                offer(i+1, j, max(level, side[i, j]))
            if j:
                offer(i, j-1, max(level, step[i, j-1]))
            if j+1 < n:
                offer(i, j+1, max(level, step[i, j]))

        # A trapezoid on a wholly submerged course, otherwise a triangle
        # ending where the grade crosses the spill plane.
        low, high = np.minimum(near, far), np.maximum(near, far)
        depth = np.maximum(spill-low, 0.)
        span = np.ones_like(spill)
        np.divide(depth, high-low, out=span, where=(low < high) & (spill < high))
        area = np.outer(np.diff(self.across), np.diff(self.stations[:n+1]))
        return Retention(spill, area*span*(depth+np.maximum(spill-high, 0.))/2)

    def dry_passage(self, level, *, min_width, max_step=None) -> SquarePassage | None:
        """Keep one wide dry band per course for a square that can move sideways.

        Like dry_bands, require whole cells above stage. Discard side pockets
        narrower than min_width. Return None if any course has no such band;
        refuse forks and forward steps in the shared strip rather than let
        a plan-only route cross them. Use bound/route to check the joins.
        Bounds apply to these retained bands only, not partially dry cells,
        and do not test grades or clearance above the walking surface.
        """
        if not 0 < min_width < np.inf:
            raise ValueError('expected finite positive minimum width')
        dry, join, forward = self._dry_cells(level, max_step)
        spans = []
        for j in range(dry.shape[1]):
            bands = [band for band in self._bands(dry[:, j], join[:, j])
                     if band[1]-band[0] >= min_width]
            if not bands:
                return None
            if len(bands) != 1:
                raise ValueError('multiple wide bands in one course')
            a, b = bands[0]
            if spans:
                c, d = spans[-1]
                shared = (self.across[:-1] < min(b, d)) & (self.across[1:] > max(a, c))
                if not forward[shared, j-1].all():
                    raise ValueError('forward step within shared band')
            spans.append((a, b))
        return SquarePassage(tuple(map(float, self.stations)), tuple(spans))

    def _slide_strips(self, x, target_x, side):
        if not np.isfinite([x, target_x, side]).all() or side <= 0:
            raise ValueError('expected finite centres and positive side')
        h = side/2
        left, right = min(x, target_x)-h, max(x, target_x)+h
        if left < self.across[0] or right > self.across[-1]:
            return None
        return self.height[(self.across[:-1] < right) & (self.across[1:] > left)]

    def level_slides(self, x, target_x, side):
        """Closed centre-Z windows for a square translating sideways on level ground.

        Require one exact surface height across the entire swept rectangle,
        including both sides of every interior seam. Contact at an outer
        boundary is allowed. Check dry access to and from the slide separately.
        """
        cells = self._slide_strips(x, target_x, side)
        if cells is None:
            return ()
        h = side/2
        levels = cells[0, :, 0]
        flat = (cells == levels[:, None]).all(axis=(0, 2))
        windows = []
        for j in np.flatnonzero(flat):
            if not j or not flat[j-1] or levels[j] != levels[j-1]:
                start = self.stations[j]
            if j+1 == len(flat) or not flat[j+1] or levels[j] != levels[j+1]:
                end = self.stations[j+1]
                if end-start >= side:
                    windows.append((float(start+h), float(end-h)))
        return tuple(windows)

    def bedding_windows(self, x, target_x, side, *, level, max_fill):
        """Closed local centre-Z windows for levelling a lateral sweep by fill alone.

        Every strip must reach world Y=level with 0..max_fill metres of
        added thickness. Clip linear courses, intersect across the sweep,
        then reserve half the square at both ends of each continuous run.
        This sizes a repair, not an as-built level slide or an access check.
        """
        if not np.isfinite([level, max_fill]).all() or max_fill < 0:
            raise ValueError('expected finite level and nonnegative finite fill')
        cells = self._slide_strips(x, target_x, side)
        if cells is None:
            return ()
        runs = []
        for j, course in enumerate(cells.transpose(1, 0, 2) + self.origin[1]):
            a, b = self.stations[j:j+2]
            start, end = a, b
            for near, far in course:
                if min(near, far) > level or max(near, far) < level-max_fill:
                    break
                if near == far:
                    continue
                # Interpolate in height order, clamping to the course ends.
                heights, zs = ((near, far), (a, b)) if near < far else ((far, near), (b, a))
                u, v = np.interp([level-max_fill, level], heights, zs)
                start, end = max(start, min(u, v)), min(end, max(u, v))
                if start >= end:
                    break
            else:
                if runs and runs[-1][1] == start:
                    start, _ = runs.pop()
                runs.append((start, end))
        return tuple((float(a+side/2), float(b-side/2)) for a, b in runs if b-a >= side)

    def eye(self, station, *, offset=0., rise=1.60):
        """World XYZ above local support. At seams take the +X, +Z side."""
        def cell(edges, value):
            if not edges[0] <= value <= edges[-1]:
                raise ValueError('outside measured route')
            return min(len(edges)-2, edges.searchsorted(value, side='right')-1)

        if not 0 < rise < np.inf:
            raise ValueError('expected a finite positive eye height')
        i, j = cell(self.across, offset), cell(self.stations, station)
        level = np.interp(station, self.stations[j:j+2], self.height[i, j])
        return self.origin + [offset, level + rise, station]


def _tops(triangles, release):
    # Prove that the adjoining halves share a diagonal before filling a
    # projected rectangle. A single triangle's bounding box is not paving.
    halves = defaultdict(list)
    for t in triangles:
        if np.cross(t[1]-t[0], t[2]-t[0])[1] <= 0:
            continue
        if t[:, 1].max() >= release:
            raise ValueError('release plane cuts a surface')
        a, _, u = t.min(axis=0)
        b, _, v = t.max(axis=0)
        near, far = t[t[:, 2] == u, 1], t[t[:, 2] == v, 1]
        corners = set(map(tuple, t[:, ::2]))
        if (not corners <= {(a, u), (a, v), (b, u), (b, v)} or
                np.ptp(near) or np.ptp(far)):
            raise ValueError('expected rectangular faces graded only along Z')
        halves[a, b, u, v, near[0], far[0]].append(corners)
    for rect, pair in halves.items():
        if len(pair) != 2 or len(pair[0] | pair[1]) != 4:
            raise ValueError('expected two triangles per rectangle')
        p, q = pair[0] & pair[1]
        if p[0] == q[0] or p[1] == q[1]:
            raise ValueError('missing shared diagonal')
        yield rect


def arrival_profile(triangles, *, x, z, release, width=1., outside=1., inside=1.):
    """Measure the top surface over a short approach, without a floor datum.

    Supply outward-wound world triangles, entrance centre (x, z) and a Y
    in clear air above the route but below lintels. Only for axis-aligned
    paving with paired triangular tops, possibly sloped along the path.
    Refuse holes and crossing planes. Does not test headroom or bearing.
    """
    t = np.asarray(triangles, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not np.isfinite(t).all():
        raise ValueError('expected finite world triangles')
    if not np.isfinite([x, z, release, width, outside, inside]).all() or min(width, outside, inside) <= 0:
        raise ValueError('expected finite entrance and positive route dimensions')
    t = t - [x, 0., z]
    lo, hi = t.min(axis=1), t.max(axis=1)
    half = width/2
    mask = ((lo[:, 0] < half) & (hi[:, 0] > -half) & (lo[:, 2] < inside) &
            (hi[:, 2] > -outside) & (lo[:, 1] < release))
    tops = list(_tops(t[mask], release))
    # Partition at every member edge. Within a cell every candidate spans
    # its full width and is linear in Z; dominance at both ends suffices.
    xs, zs = {-half, half}, {-outside, 0., inside}
    for a, b, u, v, *_ in tops:
        xs.update((max(a, -half), min(b, half)))
        zs.update((max(u, -outside), min(v, inside)))
    xs, zs = np.array(sorted(xs)), np.array(sorted(zs))
    y = np.empty((len(xs)-1, len(zs)-1, 2))
    for i, (left, right) in enumerate(zip(xs, xs[1:])):
        for j, (start, end) in enumerate(zip(zs, zs[1:])):
            levels = [np.interp([start, end], [u, v], [low, high])
                      for a, b, u, v, low, high in tops
                      if a <= left and right <= b and u <= start and end <= v]
            if not levels:
                raise ValueError(f'no support at local X={left}, Z={start}')
            top = np.max(levels, axis=0)
            if not any(np.array_equal(top, h) for h in levels):
                raise ValueError('crossing surfaces within cell')
            y[i, j] = top
    datum = y[xs.searchsorted(0., side='right')-1, zs.searchsorted(0.), 0]
    return Arrival(np.array([x, datum, z]), xs, zs, y-datum)
