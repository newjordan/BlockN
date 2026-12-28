"""Continuous overhead clearance for a square moving sideways. Y up, metres."""
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .arrival import arrival_profile
from .projection import _clip_near


@dataclass(frozen=True)
class LateralHeadroom:
    run: float
    supports: tuple[tuple[float, float, float], ...]  # start, end, highest footing Y
    edges: np.ndarray  # overhead constraints in (distance travelled, world Y)

    def margin(self, profile):
        """Minimum signed vertical gap over the entire move (+inf under open sky).

        Give (centre travel, height above support) pairs from zero to run.
        Interpolate linearly, repeating a station to change posture in place.
        Include boundary contact and both limits of a step at a joint. A
        negative gap is a headroom deficit, not penetration into a solid.
        """
        p = np.asarray(profile, dtype=float)
        if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
                or p[0, 0] != 0 or p[-1, 0] != self.run or (np.diff(p[:, 0]) < 0).any()
                or (p[:, 1] <= 0).any()):
            raise ValueError('expected positive heights in travel order from zero to run')
        gap = np.inf
        for (a, h), (b, k) in pairwise(p):
            for start, end, y in self.supports:
                lo, hi = max(start, a), min(end, b)
                if lo > hi:
                    continue
                # On each clipped edge the difference is affine. Keep both
                # endpoints even on vertical edges and zero-length stops.
                x = self.edges[:, :, 0]
                cut = self.edges[(x.min(axis=1) <= hi) & (x.max(axis=1) >= lo)]
                if not len(cut):
                    continue
                x, roof = cut.transpose(2, 0, 1)
                d = x.clip(lo, hi)
                dx = x[:, 1:] - x[:, :1]
                slope = np.divide(roof[:, 1:]-roof[:, :1], dx, out=np.zeros_like(dx), where=dx != 0)
                height = max(h, k) if a == b else h+(d-a)*((k-h)/(b-a))
                gap = min(gap, (roof+(d-x)*slope-y-height).min())
        return float(gap)


def _footing(section, run, radius, direction):
    cells = section.height[::direction]
    levels = cells[:, 0, 0]
    if (cells != levels[:, None, None]).any():
        raise ValueError('expected level treads spanning the full strip in Z')
    # A step affects the square from first touch of the leading edge until
    # the trailing edge leaves it. Ignore tessellation seams at equal levels.
    changes = np.flatnonzero(np.diff(levels)) + 1
    xs = section.across[::direction][changes]*direction + run/2
    ys = levels[np.r_[0, changes]] + section.origin[1]
    stops = np.unique(np.r_[0., xs-radius, xs+radius, run].clip(0., run))
    supports = []
    for a, b in pairwise(stops):
        mid = (a+b)/2
        i, j = xs.searchsorted([mid-radius, mid+radius])
        y = ys[i:j+1].max()
        if supports and y == supports[-1][2]:
            a = supports.pop()[0]
        supports.append((float(a), float(b), float(y)))
    return tuple(supports)


def lateral_headroom(triangles, *, x, target_x, z, side, release) -> LateralHeadroom:
    """Traverse from (x,z) to (target_x,z) over flat treads and steps.

    Supply outward world triangles and a free-air Y separating footing from
    obstructions. As in arrival_profile, require complete rectangular paving.
    The envelope rides the highest tread touched, not just the centreline.
    Does not establish bearing, allowable step size or human mobility.
    """
    if not np.isfinite([x, target_x, z, side, release]).all() or side <= 0 or x == target_x:
        raise ValueError('expected distinct finite centres and positive side')
    t = np.asarray(triangles, dtype=float)
    run, r = abs(target_x-x), side/2
    direction = 1 if x < target_x else -1
    section = arrival_profile(t, x=(x+target_x)/2, z=z, release=release,
                              width=run+side, outside=r, inside=r)
    supports = _footing(section, run, r, direction)
    low, high = t.min(axis=1), t.max(axis=1)
    above = ((low[:, 0] <= max(x, target_x)+r) & (high[:, 0] >= min(x, target_x)-r)
             & (low[:, 2] <= z+r) & (high[:, 2] >= z-r) & (high[:, 1] >= release))
    if (low[above, 1] <= release).any():
        raise ValueError('obstruction across release plane')
    faces = t[above] - [x, 0., z]
    faces[:, :, 0] *= direction
    for _ in range(2):
        faces[:, :, 2] *= -1
        faces, _ = _clip_near(faces, -r)
    # Project each clipped triangle along Z. A roof point at X constrains
    # every centre in [X-r, X+r]. All boundary edges of this expanded polygon
    # come from the two shifted triangles or the segments joining their tips.
    left = faces[:, :, :2] - [r, 0.]
    right = faces[:, :, :2] + [r, 0.]
    a = np.vstack((left, right, left))
    b = np.vstack((np.roll(left, 1, axis=1), np.roll(right, 1, axis=1), right))
    edges = np.stack((a, b), axis=2).reshape(-1, 2, 2)
    return LateralHeadroom(run, supports, edges)
