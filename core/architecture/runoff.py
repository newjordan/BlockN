"""Geometric drop sections, Y-up metres. No splash, flow or capacity model."""
from itertools import combinations, pairwise, product
from typing import NamedTuple

import numpy as np


class Landing(NamedTuple):
    left: float
    right: float
    y_left: float
    y_right: float
    faces: tuple[int, ...]


def _section(triangles, left, right, y, z):
    # Cull before cutting. Work on fresh signed distances, not the mesh.
    x = triangles[:, :, 0]
    d = triangles[:, :, 2] - z
    d[abs(d) < 1e-9] = 0.  # include both sides of a coincident seam
    keep = ((x.max(axis=1) > left) & (x.min(axis=1) < right)
            & (d.min(axis=1) <= 0) & (d.max(axis=1) >= 0)
            & (triangles[:, :, 1].min(axis=1) <= y))
    for i in np.flatnonzero(keep):
        t = triangles[i]
        if np.cross(t[1]-t[0], t[2]-t[0])[1] <= 0:
            continue
        points = [tuple(p[:2]) for p in t[d[i] == 0]]
        for j in range(3):
            a, b = d[i, j], d[i, j-1]
            if a*b < 0:
                points.append(tuple((t[j] + (t[j-1]-t[j]) * (a/(a-b)))[:2]))
        if len(points) != 2:  # tangent point, or vertical within snap precision
            continue
        (x0, y0), (x1, y1) = sorted(points)
        lo, hi = max(left, x0), min(right, x1)
        if hi <= lo:
            continue
        m = (y1-y0)/(x1-x0)
        c = y0-m*x0
        if m > 0:
            hi = min(hi, (y-c)/m)
        elif m < 0:
            lo = max(lo, (y-c)/m)
        elif c > y:
            continue
        if hi > lo:
            yield lo, hi, m, c, int(i)


def vertical_landings(triangles, left, right, *, y, z):
    """First upward faces below an X-parallel release line, not sampled rays.

    Supply outward-wound world triangles. Release in air: vertical faces are
    grazed, not receivers. Returns consecutive open X intervals with linear
    hit heights and input triangle indices. Coincident tops share the hit
    (1 nm arithmetic tolerance); a miss has no indices and height -inf.
    For short sections: pairwise crossings, then a scan per interval.
    """
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.isfinite(triangles).all():
        raise ValueError('expected finite world triangles')
    if not np.isfinite([left, right, y, z]).all() or right <= left:
        raise ValueError('expected a finite release line with positive width')

    spans = list(_section(triangles, left, right, y, z))
    events = {left, right}
    for lo, hi, *_ in spans:
        events.update((lo, hi))
    # The highest surface can change between vertices, e.g. where two
    # sloping receivers cross. Split there before comparing heights.
    for (a, b, m, c, _), (u, v, n, d, _) in combinations(spans, 2):
        if m != n and max(a, u) < min(b, v):
            x = (d-c)/(m-n)
            if max(a, u) < x < min(b, v):
                events.add(x)

    hits = []
    for a, b in pairwise(sorted(events)):
        active = [(m*a+c, m*b+c, i) for lo, hi, m, c, i in spans if lo <= a and hi >= b]
        ya, yb, _ = max(active, key=lambda p: p[0]+p[1], default=(-np.inf, -np.inf, None))
        faces = tuple(i for u, v, i in active if abs(u-ya) <= 1e-9 and abs(v-yb) <= 1e-9)
        hits.append(Landing(a, b, ya, yb, faces))
    return hits


def clear_drop_bands(source, receiver, front, back, *, x):
    """Open world Z intervals of strict descent across the seam at X=x.

    Supply outward-wound world triangles of the two ground patches, source
    on +X and receiver on -X. Compare their upper envelopes *at* the seam;
    require full coverage on each side. A point of equality splits a band.
    As with vertical_landings, use both limits of steps, not isolated vertex
    hits. This checks the lip only, not the approach or onward drainage.
    """
    if not np.isfinite([x, front, back]).all() or front >= back:
        raise ValueError('expected a finite seam with positive width')

    def profile(patch, sign):
        t = np.asarray(patch, dtype=float)
        if t.ndim != 3 or t.shape[1:] != (3, 3) or not np.isfinite(t).all():
            raise ValueError('expected finite world triangles')
        depth = sign*(t[:, :, 0]-x)
        if (depth < 0).any():
            raise ValueError('ground patch crosses to wrong side of seam')
        # Rotate +Z onto +X without reversing the winding. Only edges on
        # the survey line contribute; do not bridge a gap to a nearby stone.
        edges = t[(depth == 0).sum(axis=1) >= 2]
        rotated = edges[:, :, [2, 1, 0]]
        rotated[:, :, 0] -= front
        rotated[:, :, 2] *= -1
        rows = vertical_landings(rotated, 0., back-front, y=1.+edges[:, :, 1].max(initial=0.), z=-x)
        if not all(r.faces for r in rows):
            raise ValueError('incomplete ground coverage along seam')
        return rows

    def heights(row, a, b):
        return np.interp([a, b], [row.left, row.right], [row.y_left, row.y_right])

    bands = []
    join = False
    for edge, lip in product(profile(source, 1), profile(receiver, -1)):
        a, b = max(edge.left, lip.left), min(edge.right, lip.right)
        if a >= b:
            continue
        # Between consecutive events the difference is affine, even
        # with unlike triangulations or opposing rakes. Snap only
        # arithmetic noise at equality (1 pm, below GLB precision here).
        drop = heights(edge, a, b)-heights(lip, a, b)
        drop[abs(drop) <= 1e-12] = 0.
        u, v = drop
        if max(u, v) > 0:
            if v <= 0:
                b = np.interp(0., [v, u], [b, a])
            if u <= 0:
                a = np.interp(0., [u, v], [a, b])
            elif join:
                a = bands.pop()[0]
            bands.append((a, b))
        join = v > 0
    return tuple((float(front+a), float(front+b)) for a, b in bands)
