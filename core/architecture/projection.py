"""Small CPU rasterizer shared by section underlays and seed contact sheets."""
import struct
import zlib

import numpy as np


def png(rgb):
    """Unfiltered RGB scanlines, no optional imaging dependencies."""
    def chunk(label, data):
        return (struct.pack('>I', len(data)) + label + data +
                struct.pack('>I', zlib.crc32(label + data)))

    h, w, _ = rgb.shape
    payload = b''.join(b'\0' + row.tobytes() for row in rgb)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(payload)) + chunk(b'IEND', b''))


def raster(points, w, h, *, clip=None):
    """Depth and winning triangle per pixel, in bounded batches of candidates."""
    low = np.ceil(points[:, :, :2].min(axis=1)).astype(int).clip(0, [w, h])
    high = (np.floor(points[:, :, :2].max(axis=1)).astype(int) + 1).clip(0, [w, h])
    shape = high - low
    counts = shape.prod(axis=1)
    prefix = counts.cumsum()
    z = np.full(h * w, -np.inf)
    owner = np.full(h * w, -1, dtype=int)
    # Flat candidate offsets bound memory even for a full-frame triangle.
    total = prefix[-1] if len(prefix) else 0
    batch = 250_000
    for start in range(0, total, batch):
        offsets = np.arange(start, min(start + batch, total))
        ids = prefix.searchsorted(offsets, side='right')
        offset = offsets - (prefix[ids] - counts[ids])
        x = low[ids, 0] + offset % shape[ids, 0]
        y = low[ids, 1] + offset // shape[ids, 0]
        a = points[ids, 0]
        b = points[ids, 1] - a
        c = points[ids, 2] - a
        dx, dy = x - a[:, 0], y - a[:, 1]
        det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        with np.errstate(invalid='ignore', divide='ignore'):
            u = (dx * c[:, 1] - dy * c[:, 0]) / det
            v = (dy * b[:, 0] - dx * b[:, 1]) / det
        inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.00000001)
        pix = (x + y * w)[inside]
        depth = a[inside, 2] + u[inside] * b[inside, 2] + v[inside] * c[inside, 2]
        candidates = ids[inside]
        if clip is not None:
            keep = depth <= clip
            pix, depth, candidates = pix[keep], depth[keep], candidates[keep]
        np.maximum.at(z, pix, depth)
        wins = depth == z[pix]
        owner[pix[wins]] = candidates[wins]
    return z.reshape(h, w), owner.reshape(h, w)


def _clip_near(faces, near):
    """Keep the original triangle ids when a cut yields a quadrilateral."""
    front = faces[:, :, 2] >= near
    whole = np.flatnonzero(front.all(axis=1))
    cuts, source = [], []
    for i in np.flatnonzero(front.any(axis=1) & ~front.all(axis=1)):
        polygon = []
        for j, b in enumerate(faces[i]):
            a = faces[i, j-1]
            if front[i, j-1] != front[i, j]:
                p = a + (b-a) * ((near-a[2])/(b[2]-a[2]))
                p[2] = near
                polygon.append(p)
            if front[i, j]:
                polygon.append(b)
        for j in range(2, len(polygon)):
            cuts.append([polygon[0], polygon[j-1], polygon[j]])
            source.append(i)
    if not cuts:
        return faces[whole], whole
    return np.concatenate((faces[whole], cuts)), np.concatenate((whole, source))


def perspective(triangles, eye, target, w, h, *, hfov=90., near=.01, up=(0., 1., 0.)):
    """First opaque surface at each pixel centre in a Y-up pinhole view.

    Supply world triangles (N, 3, 3), horizontal FOV in degrees and a positive
    near distance. Returns (forward depth, input triangle index), (+inf, -1)
    on a miss. Two-sided; depth is along the optical axis, not radial range.
    """
    triangles = np.asarray(triangles, dtype=float)
    if triangles.shape[1:] != (3, 3) or triangles.ndim != 3 or not np.isfinite(triangles).all():
        raise ValueError('expected finite world triangles')
    if not (w > 0 and h > 0 and 0 < hfov < 180 and 0 < near < np.inf):
        raise ValueError('invalid viewport, field of view or near plane')
    camera = np.asarray([eye, target, up], dtype=float)
    if camera.shape != (3, 3) or not np.isfinite(camera).all():
        raise ValueError('expected finite camera vectors')
    eye, target, up = camera
    forward = target-eye
    right = np.cross(forward, up)
    if not np.linalg.norm(right):
        raise ValueError('view and up must be nonzero and nonparallel')
    forward /= np.linalg.norm(forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    faces, source = _clip_near((triangles-eye) @ np.column_stack((right, down, forward)), near)
    # Reciprocal depth, not distance, interpolates linearly on screen.
    focal = .5*w/np.tan(np.deg2rad(.5*hfov))
    faces[:, :, 2] = 1/faces[:, :, 2]
    faces[:, :, :2] *= focal * faces[:, :, 2:]
    faces[:, :, :2] += [(w-1)/2, (h-1)/2]
    inverse, index = raster(faces, w, h)
    hit = index >= 0
    index[hit] = source[index[hit]]
    depth = np.full((h, w), np.inf)
    depth[hit] = 1/inverse[hit]
    return depth, index


def _section_points(faces, near):
    """Intersect (side, ordinate, depth) triangles with side=0 beyond near."""
    side = faces[:, :, 0]
    eps = 1e-10  # metres, include coincident edges
    crosses = (side.min(axis=1) <= eps) & (side.max(axis=1) >= -eps)
    faces, _ = _clip_near(faces[crosses], near)
    # The extrema occur on cut edges, or at existing vertices if the
    # section runs along an edge or contains the entire triangle.
    side = faces[:, :, 0]
    side[np.abs(side) <= eps] = 0.
    rows, cols = np.nonzero(side * np.roll(side, 1, axis=1) < 0)
    a, b = faces[rows, cols], faces[rows, cols-1]
    cut = a + (b-a) * (a[:, :1]/(a[:, :1]-b[:, :1]))
    on, vertex = np.nonzero(side == 0)
    points = np.concatenate((cut, faces[on, vertex]))
    ids = np.concatenate((rows, on))
    return points, ids, len(faces)


def _open_spans(values, ids, count, low, high, tol):
    """Subtract the union of the per-face intervals, not its envelope."""
    start, end = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(start, ids, values)
    np.maximum.at(end, ids, values)
    windows = []
    cursor = low
    for i in np.argsort(start):
        if start[i] >= high or cursor >= high:
            break
        if end[i] <= cursor or end[i] <= start[i]:
            continue
        if start[i] > cursor + tol:
            windows.append((cursor, float(start[i])))
        cursor = float(end[i])
    if high > cursor + tol:
        windows.append((cursor, high))
    return windows


def _rain_faces(triangles, centre, drift, **lengths):
    """Shear along the rain into (relative Z, world X, rise)."""
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.isfinite(triangles).all():
        raise ValueError('expected finite world triangles')
    centre, drift = np.asarray(centre, float), np.asarray(drift, float)
    if (centre.shape != (3,) or drift.shape != (2,) or not np.isfinite(centre).all()
            or not np.isfinite(drift).all()):
        raise ValueError('expected finite XYZ centre and XZ drift')
    for name, length in lengths.items():
        if np.asarray(length).dtype.kind not in 'iuf' or np.ndim(length) or not 0 < length < np.inf:
            raise ValueError(f'expected positive finite {name}')
    x, y, z = centre
    dx, dz = drift
    rise = triangles[:, :, 1]-y
    faces = np.stack((triangles[:, :, 2]-z + dz*rise,
                      triangles[:, :, 0] + dx*rise, rise), axis=2)
    return x, faces


def rain_gaps(triangles, centre, width, *, drift=(0., 0.), near=.01):
    """Exposed world X intervals along a level line centred on XYZ (Y-up m).

    Drift is (travel in X, travel in Z) per metre of fall. Count any
    two-sided interception at least `near` metres above the line; exclude
    the receiving surface. Grazing edges count, isolated points do not.
    Join seams within 1e-10 m. This is direct exposure, not runoff or splash.
    """
    x, faces = _rain_faces(triangles, centre, drift, width=width, near=near)
    points, ids, count = _section_points(faces, near)
    return _open_spans(points[:, 1], ids, count, float(x-width/2), float(x+width/2), 1e-10)


def _shadow_cuts(a, b, half):
    """Depths where projected edges start, end, cross or meet a side."""
    # The two X limits participate in the ordering like any other edge.
    z, x = np.vstack((a, [[-half[0], -half[1]], [-half[0], half[1]]])).T
    end, far = np.vstack((b, [[half[0], -half[1]], [half[0], half[1]]])).T
    dz, dx = end-z, far-x
    low, high = np.maximum(z, -half[0]), np.minimum(end, half[0])
    cuts = [low, high]
    for i in range(len(a)):
        # Compare only over the common span. No slope division for
        # parallel edges, including duplicate and reversed triangles.
        j = np.arange(i+1, len(z))
        lo, hi = np.maximum(low[i], low[j]), np.minimum(high[i], high[j])
        use = lo < hi
        if not use.any():
            continue
        j, lo, hi = j[use], lo[use], hi[use]

        def separation(at):
            return (x[i] + dx[i]*((at-z[i])/dz[i])) - (x[j] + dx[j]*((at-z[j])/dz[j]))

        u, v = separation(lo), separation(hi)
        swap = ((u < 0) & (v > 0)) | ((u > 0) & (v < 0))
        if swap.any():
            cuts.append(lo[swap] + (hi-lo)[swap]*(u[swap]/(u[swap]-v[swap])))
    return np.unique(np.concatenate(cuts))


def rain_sheltered_area(triangles, centre, width, depth, *, drift=(0., 0.), near=.01):
    """Directly sheltered m² of a level XZ rectangle centred on XYZ (Y-up).

    Same drift and height cut as rain_gaps. Integrate the union of projected
    triangles, not their sum or envelope. Lines have zero area; check edges
    separately. Intended for local footprints (pairwise edge crossings).
    """
    x, faces = _rain_faces(triangles, centre, drift, width=width, depth=depth, near=near)
    faces[:, :, 1] -= x
    half = np.array([depth, width], float)/2
    plan = faces[:, :, :2]
    keep = ((plan.max(axis=1) > -half) & (plan.min(axis=1) < half)).all(axis=1)
    faces, _ = _clip_near(faces[keep], near)

    # Orient each edge front to back. Within an open slab each active
    # triangle contributes two consecutive edges, regardless of winding.
    a = faces[:, :, :2].reshape(-1, 2)
    b = np.roll(faces[:, :, :2], -1, axis=1).reshape(-1, 2)
    flip = a[:, 0] > b[:, 0]
    a[flip], b[flip] = b[flip], a[flip]
    span = (a[:, 0] < b[:, 0]) & (a[:, 0] < half[0]) & (b[:, 0] > -half[0])
    a, b = a[span], b[span]
    grid = _shadow_cuts(a, b, half)
    area = 0.
    for lo, hi in zip(grid, grid[1:]):
        # The edge order is fixed, so union width is affine and the
        # midpoint rule is exact. Do not bridge disjoint intervals.
        live = (a[:, 0] < hi) & (b[:, 0] > lo)
        if not live.any():
            continue
        z, x = a[live].T
        dz, dx = (b[live]-a[live]).T
        at = x + dx*(((lo+hi)/2-z)/dz)
        pairs = np.sort(at.clip(-half[1], half[1]).reshape(-1, 2), axis=1)
        left, right = pairs[np.argsort(pairs[:, 0])].T
        previous = np.maximum.accumulate(right)[:-1]
        left[1:] = np.maximum(left[1:], previous)
        area += (hi-lo)*np.maximum(0., right-left).sum()
    return float(min(area, width*depth))


def open_elevations(triangles, eye, heading, *, limits=(-90., 90.), near=.01):
    """Unobstructed elevation intervals in a vertical sight section (degrees).

    Y-up world triangles, horizontal (X, Z) heading. Like perspective(),
    surfaces are opaque on both sides and near is a forward distance. Limit
    the fan to the angles subtended by an opening to exclude unrelated
    misses (e.g. through another window below a court's roofline).
    Returns ordered (low, high) pairs; grazing endpoints aren't clear rays.
    """
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.isfinite(triangles).all():
        raise ValueError('expected finite world triangles')
    eye = np.asarray(eye, dtype=float)
    dx, dz = heading
    length = np.hypot(dx, dz)
    low, high = limits
    if eye.shape != (3,) or not np.isfinite(eye).all() or not 0 < length < np.inf:
        raise ValueError('expected a finite eye and a nonzero horizontal heading')
    if not (-90 <= low < high <= 90 and 0 < near < np.inf):
        raise ValueError('invalid elevation limits or near plane')

    # Work in (side, rise, run). Clip before angular projection so no
    # segment ever wraps behind the eye. Only clip possible section hits.
    x, z = dx/length, dz/length
    faces = (triangles-eye) @ np.array([[z, 0., x], [0., 1., 0.], [-x, 0., z]])
    points, ids, count = _section_points(faces, near)
    angle = np.degrees(np.arctan2(points[:, 1], points[:, 2]))
    return _open_spans(angle, ids, count, low, high, 1e-9)


def occluded_legs(eye, heading, window, offsets, path, *, near=.01):
    """Where does one translating box hide an entire vertical sky window?

    Use a fixed eye, (X, Z) heading and one open_elevations pair in degrees.
    The opaque axis-aligned Bounds is relative to each XYZ path point. Return
    (leg index, first fraction, last fraction) for each positive-duration
    blackout. Grazing counts as opaque; a single instant is not reported.
    This measures one bearing, not the entire view or the time spent walking.
    """
    eye, direction = np.asarray(eye, float), np.asarray(heading, float)
    if eye.shape != (3,) or not np.isfinite(eye).all() or direction.shape != (2,):
        raise ValueError('expected finite eye and horizontal heading')
    length = np.hypot(*direction)
    low, high = window
    if not (0 < length < np.inf and -90 < low < high < 90 and 0 < near < np.inf):
        raise ValueError('invalid heading, elevation window or near plane')
    box = np.asarray([offsets.low, offsets.high], float)
    points = np.asarray(path, float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or not (box[0] < box[1]).all():
        raise ValueError('expected a finite solid box')
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('expected at least two finite XYZ points')

    # The section of the box beyond the near plane is convex. If it meets
    # both limiting rays it must also meet every ray in between. Along a leg
    # each slab gives affine bounds on forward run as a function of fraction
    # t. Every lower bound must be <= every upper bound *on that ray*.
    x, z = direction / length
    spans = []
    for i, (start, stop) in enumerate(zip(points, points[1:])):
        constraints = []  # constant + rate * t <= 0
        for rise in np.tan(np.deg2rad([low, high])):
            entries, exits = [(near, 0.)], []
            for (a, b), rate, d in zip((box + (start-eye)).T, stop-start, (x, rise, z)):
                if d == 0:
                    constraints.extend(((a, rate), (-b, -rate)))
                else:
                    if d < 0:
                        a, b = b, a
                    entries.append((a/d, rate/d))
                    exits.append((b/d, rate/d))
            constraints.extend((a-b, u-v) for a, u in entries for b, v in exits)
        first, last = 0., 1.
        for c, rate in constraints:
            if rate > 0:
                last = min(last, -c/rate)
            elif rate < 0:
                first = max(first, -c/rate)
            elif c > 0:
                break
        else:
            if first < last:
                spans.append((i, float(first), float(last)))
    return tuple(spans)


def sky_window(triangles, eye, heading, *, hfov=90., bearings=None, divisions=4096, near=.01):
    """Bound open sky in the upper half of a square, level pinhole (sr).

    As for open_elevations, use Y up and an (X, Z) heading. Count only
    the clear interval descending from the top of the frame per bearing:
    lateral openings count, but not gaps below a roof or through a door.
    Optional bearing limits in degrees (positive right) restrict the sky
    strip without changing the vertical framing. Not hemispherical sky
    view or illuminance. Increase divisions to narrow the returned
    (lower, upper) bounds on projected sloping silhouettes.
    """
    t = np.asarray(triangles, dtype=float)
    eye = np.asarray(eye, dtype=float)
    direction = np.asarray(heading, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not np.isfinite(t).all():
        raise ValueError('expected finite world triangles')
    if eye.shape != (3,) or not np.isfinite(eye).all() or direction.shape != (2,):
        raise ValueError('expected finite eye and horizontal heading')
    length = np.hypot(*direction)
    if not (0 < length < np.inf and 0 < hfov < 180 and 0 < near < np.inf
            and isinstance(divisions, int) and divisions > 0):
        raise ValueError('invalid heading, viewport or near plane')

    a, b = bearings if bearings is not None else (-hfov/2, hfov/2)
    if not -hfov/2 <= a < b <= hfov/2:
        raise ValueError('expected increasing bearings inside frame')
    left, right = np.tan(np.deg2rad([a, b]))
    x, z = direction / length
    faces, _ = _clip_near((t-eye) @ np.array([[-z, 0., x], [0., 1., 0.], [x, 0., z]]), near)
    cap = np.tan(np.deg2rad(.5*hfov))
    # Project to unit forward depth. Clip at the frame top too: an eave
    # entirely above the view must not blot out the whole street.
    faces[:, :, :2] /= faces[:, :, 2:]
    faces = faces[faces[:, :, 1].max(axis=1) > 0.]
    faces[:, :, 2] = cap - faces[:, :, 1]
    faces, _ = _clip_near(faces, 0.)

    # Between successive projected vertices every crossing edge spans
    # the whole strip. Its rise is linear. Max of edge minima <= skyline
    # <= max of edge maxima, even if the winning edge changes inside.
    edges = faces[:, [[0, 1], [1, 2], [2, 0]], :2].reshape(-1, 2, 2)
    ends = edges[:, :, 0].clip(left, right)
    spans = ends[:, 0] != ends[:, 1]
    edges, ends = edges[spans], ends[spans]
    grid = np.unique(np.concatenate((np.linspace(left, right, divisions+1), ends.ravel())))
    lo, hi = np.sort(grid.searchsorted(ends), axis=1).T
    lower = np.zeros(len(grid)-1)
    upper = np.zeros_like(lower)
    prefix = (hi-lo).cumsum()
    total = prefix[-1] if len(prefix) else 0
    for start in range(0, total, 250_000):
        offsets = np.arange(start, min(start+250_000, total))
        ids = prefix.searchsorted(offsets, side='right')
        cell = hi[ids] - (prefix[ids]-offsets)
        u, v = edges[ids, 0].T
        du, dv = (edges[ids, 1]-edges[ids, 0]).T
        a = v + dv*((grid[cell]-u)/du)
        b = v + dv*((grid[cell+1]-u)/du)
        np.maximum.at(lower, cell, np.minimum(a, b))
        np.maximum.at(upper, cell, np.maximum(a, b))

    # Integrate (1 + u² + v²)^(-3/2) over each bounded rectangle, not
    # pixel counts (which overweight the edges of a perspective image).
    def corner(u, v):
        return np.arctan2(u*v, np.sqrt(1 + u*u + v*v))

    def clear(bound):
        y = np.minimum(cap, bound)
        blocked = corner(grid[1:], y) - corner(grid[:-1], y)
        return float(max(0., corner(right, cap) - corner(left, cap) - blocked.sum()))

    return clear(upper), clear(lower)
