"""Measure the Rainwrights' repeatable moulds from the finished ceramic solids.

Do not group by bounding box. Survey each unit in the local horizontal frame
of its inner chord. Y stays up, so a mirror, a different vertical build-up or
a change of fall cannot silently substitute for a matching tile.
"""
from collections import defaultdict
from math import atan2, degrees, dist, hypot, sqrt

from .castleworks import vertices
from .rainbell import TILES


def _difference(a, b):
    return tuple(u - v for u, v in zip(a, b))


def _dot(a, b):
    return sum(u * v for u, v in zip(a, b))


def _local(corners):
    x, y, z = corners[4]
    dx, _, dz = _difference(corners[5], corners[4])
    run = hypot(dx, dz)
    if run < 1e-9:
        return None
    c, s = dx / run, dz / run
    # Quantize after removing translation and yaw. One unit = 0.1 mm.
    return tuple((round(10000 * ((u - x) * c + (w - z) * s)), round(10000 * (v - y)),
                  round(10000 * ((w - z) * c - (u - x) * s))) for u, v, w in corners)


def _unfold(corners):
    """Lay both top triangles flat on opposite sides of the common A–C cut."""
    a, b, c, d = corners[4:]
    length = dist(c, a)
    if length < 1e-9:
        return None
    axis = tuple(v / length for v in _difference(c, a))

    def project(p):
        v = _difference(p, a)
        u = _dot(v, axis)
        residual = tuple(k - u * q for k, q in zip(v, axis))
        return u, sqrt(_dot(residual, residual)), residual

    xb, yb, b_normal = project(b)
    xd, yd, d_normal = project(d)
    if min(yb, yd) < 1e-9:
        return None
    u, v, w = b_normal
    i, j, k = d_normal
    cross = (v * k - w * j, w * i - u * k, u * j - v * i)
    angle = degrees(atan2(_dot(axis, cross), -_dot(b_normal, d_normal)))
    outline = [(0., 0.), (xb, yb), (length, 0.), (xd, -yd)]
    return dict(flat_mm=[[round(u * 1000, 3), round(v * 1000, 3)] for u, v in outline],
                fold_degrees=round(angle, 4), face_m2=round(length * (yb + yd) / 2, 7))


def mould_schedule(placements):
    """A reusable jig per collector, ordered by course and first strip.

    Group by all eight corners and glaze, never by the author's petal count.
    Even on a damaged model the report identifies all unmeasurable pieces.
    """
    groups = defaultdict(dict)
    rejected = []
    for p in placements:
        if p.role not in TILES:
            continue
        corners = vertices(p)
        local = _local(corners) if len(corners) == 8 else None
        if local is None:
            rejected.append(p.id)
            continue
        params = p.parameters
        batch = groups[params.get('bell', 'unassigned')]
        key = (p.role, p.substance, tuple(p.material), local)
        if key not in batch:
            pattern = _unfold(corners)
            if pattern is None:
                rejected.append(p.id)
                continue
            batch[key] = dict(**pattern, glaze=p.role, substance=p.substance, rgba=list(p.material),
                              xyz_mm=[[k / 10 for k in row] for row in local], placements=[])
        batch[key]['placements'].append([params.get('course'), params.get('strip'), p.id])
    moulds = []
    for name, batch in sorted(groups.items()):
        for row in batch.values():
            row['placements'].sort()
        for row in sorted(batch.values(), key=lambda row: row['placements'][0]):
            moulds.append(dict(collector=name, mould=f'M{len(moulds) + 1:04d}', **row))
    return dict(templates=moulds, unmeasured=rejected)
