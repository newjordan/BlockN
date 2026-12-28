"""Static water exposure of small, rectilinear assemblies (world metres, Y up)."""
from dataclasses import dataclass
from math import prod

import numpy as np


def _connected_plan(clear, seeds, *, across=None, forward=None):
    """Trace open plan cells across positive shared edges, never corners.

    For partial cells the caller supplies masks for the links i→i+1 and
    j→j+1. Links are traversable both ways, including around a barrier.
    """
    reached = np.zeros_like(clear)
    stack = list(seeds)
    while stack:
        i, j = stack.pop()
        if reached[i, j] or not clear[i, j]:
            continue
        reached[i, j] = True
        if i and (across is None or across[i-1, j]):
            stack.append((i-1, j))
        if i+1 < clear.shape[0] and (across is None or across[i, j]):
            stack.append((i+1, j))
        if j and (forward is None or forward[i, j-1]):
            stack.append((i, j-1))
        if j+1 < clear.shape[1] and (forward is None or forward[i, j]):
            stack.append((i, j+1))
    return reached


@dataclass(frozen=True)
class WetSection:
    """X and Y breaks, with occupied and inlet-connected cells indexed [ix, iy]."""
    x: np.ndarray
    y: np.ndarray
    solid: np.ndarray
    water: np.ndarray

    @property
    def water_area(self) -> float:
        return float(np.diff(self.x) @ self.water @ np.diff(self.y))

    def wet_width(self, height, *, underside=False) -> float:
        """Horizontal contact at a course (1 µm reporting tolerance), not buried seats."""
        below, above = (self.water, self.solid) if underside else (self.solid, self.water)
        contact = below[:, :-1] & above[:, 1:]
        return float(np.diff(self.x) @ contact @ (abs(self.y[1:-1]-height) <= 1e-6))

    @property
    def wet_sides(self) -> float:
        """Length of vertical solid/water interfaces strictly inside the cut."""
        edges = (self.water[:-1] & self.solid[1:]) | (self.solid[:-1] & self.water[1:])
        return float(edges.sum(axis=0) @ np.diff(self.y))

    def _top(self, mask):
        return np.where(mask, self.y[1:], -np.inf).max(axis=1)

    @property
    def visible_width(self) -> float:
        """Water visible looking vertically down within this assembly."""
        return float(np.diff(self.x) @ (self._top(self.water) > self._top(self.solid)))

    def dry_width(self, height) -> float:
        """Uncovered top at the walking datum (±1 µm) without water above it."""
        top = self._top(self.solid)
        dry = (abs(top-height) <= 1e-6) & (self._top(self.water) < top)
        return float(np.diff(self.x) @ dry)


def toe_section(boxes, left, right, *, z, level) -> WetSection:
    """Toe-only exposure (−Z), with both flanks closed. See edge_section."""
    return edge_section(boxes, left, right, z=z, level=level, inlets=('toe',))


def edge_section(boxes, left, right, *, z, level, inlets) -> WetSection:
    """Cut the void connected to selected edges below a specified water plane.

    Pass actual axis-aligned solids as N×2×3 low/high pairs, not bounding
    boxes of other shapes. Overlaps count once. Inlets are a nonempty
    collection of 'toe' (−Z), 'left' (−X) or 'right' (+X), at the bounds
    of the whole assembly. All other boundaries are closed. No porosity,
    trapped air, time or flow model. Positive openings count at their input
    precision. A cut on a seam takes the +Z side. Crop *after* tracing:
    water can reach the cut by paths outside the requested X interval.
    """
    faces = {'toe': np.s_[:, :, 0], 'left': np.s_[0, :, :], 'right': np.s_[-1, :, :]}
    sources = set(inlets)
    if not sources or not sources <= faces.keys():
        raise ValueError('expected inlets drawn from toe, left and right')
    bounds = np.asarray(boxes, dtype=float)
    if (bounds.ndim != 3 or bounds.shape[1:] != (2, 3) or not len(bounds) or not np.isfinite(bounds).all()
            or not (bounds[:, 0] < bounds[:, 1]).all()):
        raise ValueError('expected finite, positive low/high box pairs')
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    if (not np.isfinite([left, right, z, level]).all() or not lo[0] <= left < right <= hi[0]
            or not lo[2] <= z < hi[2]):
        raise ValueError('expected finite stage and cut within the assembly')

    # The grid follows every face, even a slender sill; no pitch or ray sample.
    x = np.unique(np.r_[bounds[:, :, 0].ravel(), left, right])
    y = np.unique(np.r_[bounds[:, :, 1].ravel(), max(level, lo[1])])
    depth = np.unique(bounds[:, :, 2])
    shape = (len(x)-1, len(y)-1, len(depth)-1)
    if prod(shape) > 1_000_000:
        raise ValueError('too many cells; isolate a smaller assembly')
    solid = np.zeros(shape, dtype=bool)
    for box in bounds:
        solid[tuple(slice(*axis.searchsorted(pair))
                    for axis, pair in zip((x, y, depth), box.T))] = True

    # Only face neighbours communicate: a shared corner or edge has no aperture.
    open_cells = ~solid & (y[None, 1:, None] <= level)
    water = np.zeros_like(solid)
    for name in sources:
        face = faces[name]
        water[face] = open_cells[face]
    stack = np.argwhere(water).tolist()
    while stack:
        i, j, k = stack.pop()
        for a, b, c in ((i-1, j, k), (i+1, j, k), (i, j-1, k), (i, j+1, k),
                         (i, j, k-1), (i, j, k+1)):
            if (0 <= a < shape[0] and 0 <= b < shape[1] and 0 <= c < shape[2]
                    and open_cells[a, b, c] and not water[a, b, c]):
                water[a, b, c] = True
                stack.append((a, b, c))

    start, end = x.searchsorted([left, right])
    cut = np.s_[start:end, :, depth.searchsorted(z, side='right')-1]
    return WetSection(x[start:end+1], y, solid[cut].copy(), water[cut].copy())
