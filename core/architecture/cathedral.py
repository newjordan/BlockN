"""A proportioned Gothic architect: plan, elevation, openings, and carved members.

The mesh is authored from profiles and spatial ribs, with genuinely open portals
and windows. Dimensions describe the whole composition, including its spires.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
import random

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile, mesh_parameters, tube_path
from .masonry import (AshlarStone, MAX_COURSE, MAX_STRETCHER, MIN_STONE, fill_box,
                      iter_shell_wedges, shell_cell_meshes, wall_axis)
from .schema import ArchitectInfo, BuildDocument, BuildRequest, Placement

ARCHITECT = ArchitectInfo("cathedral", "1.2.0", "Cathedral Architect")
PRODUCT = "gothic-cathedral"
VARIANTS = ("high-gothic", "early-english", "rayonnant")
DEFAULTS = (32, 50, 64)
REQUIRED_ROLES = {
    "foundation", "nave_pier", "nave_arcade", "clerestory_frame",
    "aisle_window", "flying_buttress", "buttress_pier", "west_portal",
    "west_tower", "spire", "rose_tracery", "transept", "apse_window",
    "vault_rib", "vault_web", "nave_roof",
}
KINDS = {
    "porch_spur": "pier",
    "bell": "ornament", "bell_beam": "beam",
    "chapter_frame": "beam", "chapter_slate": "roof",
    "cloister_portal": "arch", "cloister_floor": "slab", "cloister_pier": "pier",
    "cloister_rib": "arch", "cloister_web": "roof", "cloister_spur": "pier",
    "foundation": "foundation", "floor": "slab", "approach_step": "circulation",
    "nave_pier": "column", "pier_shaft": "column", "pier_capital": "column",
    "nave_arcade": "arch", "clerestory_frame": "wall", "aisle_window": "wall",
    "window_tracery": "wall", "sill": "wall", "wall_spandrel": "wall",
    "flying_buttress": "arch", "buttress_pier": "pier", "buttress_cap": "roof",
    "pinnacle": "roof", "finial": "roof", "west_portal": "arch",
    "portal_gable": "roof", "west_tower": "wall", "tower_lancet": "wall",
    "tower_shaft": "pier", "tower_cornice": "entablature", "spire": "roof",
    "spire_rib": "roof", "rose_tracery": "wall", "rose_surround": "wall",
    "facade_gallery": "arch", "facade_gable": "roof", "transept": "wall",
    "apse_window": "wall", "apse_pier": "pier", "apse_roof": "roof",
    "vault_web": "roof", "vault_rib": "roof", "vault_boss": "roof", "nave_roof": "roof",
    "roof_seam": "roof", "aisle_roof": "roof", "transept_roof": "roof",
    "ridge": "roof", "crossing_lantern": "wall",
    "glazing": "wall", "aisle_dado": "wall", "facade_mullion": "wall",
}

# The physical substance behind every cathedral role.  High Gothic work is
# limestone ashlar throughout; the steep roofs are laid as slate courses and
# the apse hips and eave rolls are lead, exactly as the geometry courses them.
CATHEDRAL_SUBSTANCES = {
    "bell": "bell-bronze", "bell_beam": "oak",
    "chapter_frame": "oak", "chapter_slate": "slate",
    "foundation": "limestone", "floor": "limestone", "approach_step": "limestone",
    "nave_pier": "limestone", "pier_shaft": "limestone", "pier_capital": "limestone",
    "nave_arcade": "limestone", "clerestory_frame": "limestone", "aisle_window": "limestone",
    "window_tracery": "limestone", "sill": "limestone", "wall_spandrel": "limestone",
    "flying_buttress": "limestone", "buttress_pier": "limestone", "buttress_cap": "limestone",
    "pinnacle": "limestone", "finial": "limestone", "west_portal": "limestone",
    "portal_gable": "limestone", "west_tower": "limestone", "tower_lancet": "limestone",
    "tower_shaft": "limestone", "tower_cornice": "limestone", "spire": "limestone",
    "spire_rib": "limestone", "rose_tracery": "limestone", "rose_surround": "limestone",
    "facade_gallery": "limestone", "facade_gable": "limestone", "transept": "limestone",
    "apse_window": "limestone", "apse_pier": "limestone",
    "vault_web": "limestone", "vault_rib": "limestone", "vault_boss": "limestone",
    "nave_roof": "slate", "transept_roof": "slate", "aisle_roof": "slate",
    "apse_roof": "slate", "roof_seam": "lead-sheet", "ridge": "limestone",
    "crossing_lantern": "limestone", "aisle_dado": "limestone", "facade_mullion": "limestone",
    "glazing": "window-glass",
}
CATHEDRAL_DEFAULT_SUBSTANCE = "limestone"

# Tall thin piers and wall ribs use fewer drums than the cubit runner.
# Stay at the human-scale course cap so an 8 m pier is ~10 stones, not 20.
TALL_COURSE = MAX_COURSE
_TALL_MIN_HEIGHT = 3.0
_EPS = 1e-9


def _r(value):
    result = round(float(value), 6)
    return 0.0 if result == -0.0 else result


def _tall_course_count(span, limit=TALL_COURSE):
    span = float(span)
    if span <= _EPS:
        raise ValueError("stack height must be positive")
    count = max(1, math.ceil(span / limit - 1e-9))
    while span / count > limit + 1e-9:
        count += 1
    return count


def _iter_tall_stack(bottom, height, limit=TALL_COURSE):
    """Split a vertical member into ~0.75–0.80 m drums. Returns (center_y, height, course)."""
    count = _tall_course_count(height, limit)
    size = float(height) / count
    bottom = float(bottom)
    return [(bottom + (index + 0.5) * size, size, index) for index in range(count)]


def _is_tall_thin(dimensions):
    """True for a shaft or wall rib whose height dominates its plan, not a long low band."""
    width, height, depth = (float(value) for value in dimensions)
    return height >= _TALL_MIN_HEIGHT and height >= max(width, depth) * 1.25


def _bond_edges(start, end, count, offset):
    start, end = float(start), float(end)
    if count <= 1:
        return [start, end]
    module = (end - start) / count
    if not offset or module / 2.0 < 0.08:
        return [start + module * index for index in range(count)] + [end]
    half = module / 2.0
    edges = [start, start + half]
    x = start + half
    remaining = count - 1
    while remaining > 1 and x + module < end - 0.08:
        x += module
        edges.append(x)
        remaining -= 1
    if edges[-1] < end - _EPS:
        edges.append(end)
    else:
        edges[-1] = end
    return edges


def _iter_tall_box(center, dimensions):
    """Course a tall thin box as stacked ashlars; stagger only if a face needs two stretchers."""
    cx, cy, cz = (float(value) for value in center)
    dx, dy, dz = (float(value) for value in dimensions)
    axis = wall_axis(dimensions)
    ny = _tall_course_count(dy)
    course_h = dy / ny
    along = dx if axis == "x" else dz
    n_along = _tall_course_count(along, MAX_STRETCHER) if along > MIN_STONE * 1.5 else 1
    origin = (cx if axis == "x" else cz) - along / 2.0
    y0 = cy - dy / 2.0
    stones = []
    for course in range(ny):
        edges = _bond_edges(origin, origin + along, n_along, course % 2 == 1)
        y = y0 + (course + 0.5) * course_h
        index = 0
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a <= _EPS:
                continue
            if axis == "x":
                position = (_r((a + b) / 2.0), _r(y), _r(cz))
                dims = (_r(b - a), _r(course_h), _r(dz))
            else:
                position = (_r(cx), _r(y), _r((a + b) / 2.0))
                dims = (_r(dx), _r(course_h), _r(b - a))
            stones.append(AshlarStone(position, dims, course, index, "ashlar", axis))
            index += 1
    if not stones:
        raise ValueError("tall masonry produced no stones")
    return stones


def _clean_ring(points, eps=1e-9):
    """Drop consecutive (and closing) duplicates so extrude_profile stays simple."""
    if not points:
        return []
    out = [points[0]]
    for point in points[1:]:
        if abs(point[0] - out[-1][0]) > eps or abs(point[1] - out[-1][1]) > eps:
            out.append(point)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= eps and abs(out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def _intersect_x(a, b, x):
    dx = b[0] - a[0]
    if abs(dx) <= _EPS:
        return (x, a[1])
    t = (x - a[0]) / dx
    return (x, a[1] + t * (b[1] - a[1]))


def _intersect_y(a, b, y):
    dy = b[1] - a[1]
    if abs(dy) <= _EPS:
        return (a[0], y)
    t = (y - a[1]) / dy
    return (a[0] + t * (b[0] - a[0]), y)


def _clip_side(points, inside, intersect):
    if len(points) < 3:
        return []
    out = []
    prev = points[-1]
    prev_in = inside(prev)
    for curr in points:
        curr_in = inside(curr)
        if curr_in:
            if not prev_in:
                out.append(intersect(prev, curr))
            out.append(curr)
        elif prev_in:
            out.append(intersect(prev, curr))
        prev, prev_in = curr, curr_in
    return _clean_ring(out)


def _clip_poly(polygon, x0=None, x1=None, y0=None, y1=None):
    """Sutherland–Hodgman clip of an elevation polygon to an axis-aligned band."""
    pts = _clean_ring([(float(p[0]), float(p[1])) for p in np.asarray(polygon, dtype=float)])
    if y0 is not None:
        cut = float(y0)
        pts = _clip_side(pts, lambda p: p[1] >= cut - _EPS, lambda a, b: _intersect_y(a, b, cut))
    if y1 is not None:
        cut = float(y1)
        pts = _clip_side(pts, lambda p: p[1] <= cut + _EPS, lambda a, b: _intersect_y(a, b, cut))
    if x0 is not None:
        cut = float(x0)
        pts = _clip_side(pts, lambda p: p[0] >= cut - _EPS, lambda a, b: _intersect_x(a, b, cut))
    if x1 is not None:
        cut = float(x1)
        pts = _clip_side(pts, lambda p: p[0] <= cut + _EPS, lambda a, b: _intersect_x(a, b, cut))
    return pts


def _clip_convex(subject, clipper):
    """Sutherland–Hodgman clip of ``subject`` to a convex ``clipper`` of either winding."""
    clip = [(float(p[0]), float(p[1])) for p in clipper]
    area = sum(clip[i][0] * clip[(i + 1) % len(clip)][1] - clip[(i + 1) % len(clip)][0] * clip[i][1]
               for i in range(len(clip)))
    sign = 1.0 if area >= 0 else -1.0
    pts = _clean_ring([(float(p[0]), float(p[1])) for p in subject])
    for a, b in zip(clip, clip[1:] + clip[:1]):
        ex, ey = b[0] - a[0], b[1] - a[1]
        if abs(ex) + abs(ey) <= _EPS:
            continue

        def side(p, a=a, ex=ex, ey=ey):
            return sign * (ex * (p[1] - a[1]) - ey * (p[0] - a[0]))

        def cut(p, q, side=side):
            sp, sq = side(p), side(q)
            t = sp / (sp - sq)
            return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)

        pts = _clip_side(pts, lambda p, side=side: side(p) >= -_EPS, cut)
        if len(pts) < 3:
            return []
    return pts


def _point_in_poly(x, z, poly):
    inside = False
    previous = poly[-1]
    for current in poly:
        x0, z0 = previous
        x1, z1 = current
        if (z0 > z) != (z1 > z) and x < (x1 - x0) * (z - z0) / (z1 - z0 + 1e-30) + x0:
            inside = not inside
        previous = current
    return inside


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _reverse_overlap(a, b, c, d, eps=1e-8):
    """True when AB and CD are collinear, opposite, and overlap in their interiors."""
    ab = (b[0] - a[0], b[1] - a[1])
    cd = (d[0] - c[0], d[1] - c[1])
    lab, lcd = math.hypot(*ab), math.hypot(*cd)
    if lab < eps or lcd < eps:
        return False
    if abs(_cross2(ab, cd)) > eps * lab * lcd:
        return False
    ac = (c[0] - a[0], c[1] - a[1])
    if abs(_cross2(ab, ac)) > eps * lab:
        return False
    if ab[0] * cd[0] + ab[1] * cd[1] >= 0:
        return False
    axis = 0 if abs(ab[0]) >= abs(ab[1]) else 1
    a0, b0, c0, d0 = a[axis], b[axis], c[axis], d[axis]
    if a0 > b0:
        a0, b0 = b0, a0
    if c0 > d0:
        c0, d0 = d0, c0
    return min(b0, d0) - max(a0, c0) > eps


def _simple_rings(ring):
    """Split a clip result that joined disjoint pieces with a doubled clip edge."""
    ring = _clean_ring([(float(p[0]), float(p[1])) for p in ring])
    if len(ring) < 3:
        return []
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        for j in range(i + 2, n if i else n - 1):
            if (j + 1) % n == i:
                continue
            c, d = ring[j], ring[(j + 1) % n]
            if not _reverse_overlap(a, b, c, d):
                continue
            left = [ring[k % n] for k in range(i + 1, j + 1)]
            right = [ring[k % n] for k in range(j + 1, i + n + 1)]
            pieces = []
            for part in (left, right):
                pieces.extend(_simple_rings(part))
            return pieces
    if _poly_area(ring) < MIN_STONE * MIN_STONE * 0.25:
        return []
    return [ring]


def _poly_area(points):
    if len(points) < 3:
        return 0.0
    x, y = zip(*points)
    return abs(sum(x[i] * y[(i + 1) % len(points)] - x[(i + 1) % len(points)] * y[i]
                   for i in range(len(points)))) * 0.5


def _strict_courses(span, limit):
    """Divide span into equal parts that never exceed limit (no +eps slack)."""
    span = float(span)
    if span <= _EPS:
        return 1
    count = max(1, math.ceil(span / limit))
    while span / count > limit:
        count += 1
    return count


def _polyline_samples(points, spacing, closed=False):
    """Resample a 3D polyline so consecutive samples are at most ``spacing`` apart."""
    pts = [np.asarray(p, dtype=float).reshape(3) for p in points]
    if closed and len(pts) >= 2 and float(np.linalg.norm(pts[0] - pts[-1])) <= 1e-9:
        pts = pts[:-1]
    if closed and pts:
        pts = pts + [np.array(pts[0], dtype=float, copy=True)]
    if len(pts) < 2:
        return pts
    spacing = max(float(spacing), MIN_STONE)
    samples = [np.array(pts[0], dtype=float, copy=True)]
    remaining = spacing
    for start, end in zip(pts[:-1], pts[1:]):
        vec = end - start
        dist = float(np.linalg.norm(vec))
        if dist <= 1e-12:
            continue
        direction = vec / dist
        consumed = 0.0
        while dist - consumed >= remaining - 1e-12:
            consumed += remaining
            samples.append(start + direction * consumed)
            remaining = spacing
        remaining -= dist - consumed
    end = pts[-1]
    if float(np.linalg.norm(samples[-1] - end)) > 1e-9:
        samples.append(np.array(end, dtype=float, copy=True))
    return samples


_SLATED = {"nave_roof", "transept_roof", "aisle_roof"}


def _vault_runs(points, radius):
    """Cut at the first cubit envelope plane, not at the prior sample.

    Preserve the authored bends while using full beds on steep haunches.
    """
    limit = np.array([MAX_STRETCHER, MAX_COURSE, MAX_STRETCHER]) - 2*radius
    run = [points[0]]
    for end in points[1:]:
        while True:
            delta = end - run[-1]
            if np.linalg.norm(delta) < 1e-9:
                break
            plane = np.where(delta > 0, np.min(run,axis=0)+limit,
                             np.max(run,axis=0)-limit)
            moving = abs(delta) > 1e-10
            t = np.min((plane-run[-1])[moving]/delta[moving])
            if t >= 1-1e-9:
                run.append(end)
                break
            if t > 1e-9:
                run.append(run[-1]+t*delta)
            yield run
            run = [run[-1]]
    if len(run)>1:
        yield run


def _cubit_runs(samples, radius):
    """Group consecutive rib samples into curved runs that each fit one stone.

    The tube adds at most ``radius`` on every side of its centerline, so the
    padded point bounds are a conservative envelope for the swept member.
    """
    pad = 2.0 * float(radius)

    def fits(points):
        extent = np.ptp(np.asarray(points), axis=0) + pad
        return (float(extent[1]) <= MAX_COURSE + 1e-6
                and max(float(extent[0]), float(extent[2])) <= MAX_STRETCHER + 1e-6)

    runs, run = [], [samples[0]]
    for point in samples[1:]:
        if float(np.linalg.norm(point - run[-1])) <= 1e-9:
            continue
        if len(run) == 1 or fits([*run, point]):
            run.append(point)
        else:
            runs.append(run)
            run = [run[-1], point]
    if len(run) >= 2:
        runs.append(run)
    return runs


def _octagon_ring(x, z, y0, y1, outer0, outer1, inner0, inner1, angles):
    """A closed, hollow frustum course with outward-facing normals."""
    k = len(angles)
    rings = ((outer0, y0), (outer1, y1), (inner1, y1), (inner0, y0))
    verts = [[x + r * math.cos(a), y, z + r * math.sin(a)] for r, y in rings for a in angles]
    faces = []
    for ring in range(4):
        nxt = (ring + 1) % 4
        for i in range(k):
            j = (i + 1) % k
            a, b, c, d = ring * k + i, ring * k + j, nxt * k + j, nxt * k + i
            faces.extend(((a, b, c), (a, c, d)))
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _xz_along(width, depth, angle):
    cosine, sine = abs(math.cos(angle)), abs(math.sin(angle))
    return max(width * cosine + depth * sine, width * sine + depth * cosine)


def _rect_world_box(polygon, depth, x, y, z, angle):
    """World center/dims for an axis-aligned elevation rectangle; otherwise None.

    Cubes cannot follow an oblique apse facet, so only k·π/2 walls become ashlars.
    """
    poly = np.asarray(polygon, dtype=float)
    if len(poly) < 4:
        return None
    rolled = np.roll(poly, -1, axis=0)
    edges = rolled - poly
    if not np.all((np.abs(edges[:, 0]) <= 1e-8) | (np.abs(edges[:, 1]) <= 1e-8)):
        return None
    if np.any((np.abs(edges[:, 0]) <= 1e-8) & (np.abs(edges[:, 1]) <= 1e-8)):
        return None
    ux = np.unique(np.round(poly[:, 0], 8))
    uy = np.unique(np.round(poly[:, 1], 8))
    if len(ux) != 2 or len(uy) != 2:
        return None
    quarter = angle / (math.pi / 2.0)
    if abs(quarter - round(quarter)) > 1e-8:
        return None
    k = int(round(quarter)) % 4
    px0, px1 = float(ux.min()), float(ux.max())
    py0, py1 = float(uy.min()), float(uy.max())
    dx, dy = px1 - px0, py1 - py0
    if min(dx, dy, float(depth)) < MIN_STONE * 0.5:
        return None
    px_c, py_c = (px0 + px1) / 2.0, (py0 + py1) / 2.0
    cosine, sine = math.cos(angle), math.sin(angle)
    center = (x + px_c * cosine, y + py_c, z - px_c * sine)
    dims = (dx, dy, float(depth)) if k % 2 == 0 else (float(depth), dy, dx)
    return center, dims


def iter_profile_pieces(polygon, depth, angle=0, max_course=MAX_COURSE, max_stretcher=MAX_STRETCHER):
    """Yield (ring, course) bands that stay inside a cubit ashlar AABB."""
    polygon = np.asarray(polygon, dtype=float)
    max_course = float(max_course)
    max_stretcher = float(max_stretcher)
    y0, y1 = float(polygon[:, 1].min()), float(polygon[:, 1].max())
    ny = _strict_courses(y1 - y0, max_course) if y1 - y0 > _EPS else 1
    y_edges = _bond_edges(y0, y1, ny, False)
    course = 0
    depth = float(depth)
    for ya, yb in zip(y_edges[:-1], y_edges[1:]):
        yb = min(yb, ya + max_course - 1e-9)
        if yb - ya < MIN_STONE * 0.5:
            continue
        for band in _simple_rings(_clip_poly(polygon, y0=ya, y1=yb)):
            if len(band) < 3 or _poly_area(band) < MIN_STONE * MIN_STONE * 0.25:
                continue
            xs = [p[0] for p in band]
            x0, x1 = min(xs), max(xs)
            if x1 - x0 < MIN_STONE * 0.5:
                continue
            nx = 1
            while _xz_along((x1 - x0) / nx, depth, angle) > max_stretcher and (x1 - x0) / nx > MIN_STONE:
                nx += 1
            x_edges = _bond_edges(x0, x1, nx, False)
            for xa, xb in zip(x_edges[:-1], x_edges[1:]):
                piece = band if nx == 1 else _clip_poly(band, x0=xa, x1=xb)
                rings = [piece] if nx == 1 else _simple_rings(piece)
                for ring in rings:
                    if len(ring) < 3 or _poly_area(ring) < MIN_STONE * MIN_STONE * 0.25:
                        continue
                    yield ring, course
                    course += 1


def _profile_mesh(polygon, depth, angle=0, x=0, y=0, z=0):
    mesh = extrude_profile(polygon, depth)
    if angle:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
    mesh.apply_translation([x, y, z])
    return mesh


def _cubit_aabb(mesh):
    extent = mesh.bounds[1] - mesh.bounds[0]
    return (float(extent[1]) <= MAX_COURSE + 1e-6
            and max(float(extent[0]), float(extent[2])) <= MAX_STRETCHER + 1e-6)


def iter_fitted_profile_pieces(polygon, depth, angle=0, x=0, y=0, z=0):
    """Yield elevation rings whose extruded AABB stays inside a cubit ashlar.

    ``iter_profile_pieces`` can drop thin pointed-arch slivers; the leftover
    whole plate used to be emitted as one MESH. Binary-split only rings that
    actually extrude oversized — do not subdivide failed slivers into dust.
    """
    rings = []
    try:
        rings = [np.asarray(ring, dtype=float) for ring, _ in iter_profile_pieces(polygon, depth, angle)]
    except ValueError:
        rings = []
    if not rings:
        rings = [np.asarray(polygon, dtype=float)]

    def try_mesh(ring):
        try:
            return _profile_mesh(ring, depth, angle, x, y, z)
        except ValueError:
            return None

    pending = [(np.asarray(ring, dtype=float), 0) for ring in rings if len(ring) >= 3]
    course = 0
    yielded = False
    while pending:
        ring, level = pending.pop()
        if len(ring) < 3:
            continue
        mesh = try_mesh(ring)
        if mesh is not None and _cubit_aabb(mesh):
            yield ring, course
            course += 1
            yielded = True
            continue
        if level >= 6:
            continue
        xs = [float(p[0]) for p in ring]
        ys = [float(p[1]) for p in ring]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        if span_y < MIN_STONE * 2 and span_x < MIN_STONE * 2:
            continue
        if mesh is None and span_y <= MAX_COURSE + 1e-6 and span_x <= MAX_STRETCHER + 1e-6:
            continue
        if span_y >= span_x and span_y > MIN_STONE * 2:
            mid = (min(ys) + max(ys)) / 2.0
            parts = (_clip_poly(ring, y1=mid), _clip_poly(ring, y0=mid))
        else:
            mid = (min(xs) + max(xs)) / 2.0
            parts = (_clip_poly(ring, x1=mid), _clip_poly(ring, x0=mid))
        for part in parts:
            if len(part) < 3:
                continue
            for simple in _simple_rings(part):
                pending.append((np.asarray(simple, dtype=float), level + 1))
    if not yielded:
        mesh = try_mesh(polygon)
        if mesh is not None and _cubit_aabb(mesh):
            yield np.asarray(polygon, dtype=float), 0


def _annulus_strip_polygon(outer, inner, start, n_edges):
    """Simple elevation ring for one radial masonry strip (void stays outside)."""
    count = len(outer)
    idxs = [int((start + k) % count) for k in range(n_edges + 1)]
    ring_o = [(float(outer[i][0]), float(outer[i][1])) for i in idxs]
    ring_i = [(float(inner[i][0]), float(inner[i][1])) for i in reversed(idxs)]
    return _clean_ring(ring_o + ring_i)


def _annulus_strip_mesh(outer, inner, depth, start, n_edges):
    """Closed radial strip of an outer/inner elevation ring, extruded through depth."""
    count = len(outer)
    n = n_edges + 1
    idxs = [int((start + k) % count) for k in range(n)]
    ring_o = [np.asarray(outer[i], dtype=float) for i in idxs]
    ring_i = [np.asarray(inner[i], dtype=float) for i in idxs]
    vertices = [[float(u), float(v), zz]
                for zz in (depth / 2.0, -depth / 2.0)
                for boundary in (ring_o, ring_i)
                for u, v in boundary]
    faces = []

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    for i in range(n_edges):
        j = i + 1
        fo, fi, bo, bi = i, n + i, 2 * n + i, 3 * n + i
        foj, fij, boj, bij = j, n + j, 2 * n + j, 3 * n + j
        quad(fo, foj, fij, fi)
        quad(bo, bi, bij, boj)
        quad(fo, bo, boj, foj)
        quad(fi, fij, bij, bi)
    quad(0, n, 3 * n, 2 * n)
    end = n_edges
    quad(end, 2 * n + end, 3 * n + end, n + end)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals(multibody=False)
    return mesh


def list_products():
    return [{"name": PRODUCT, "category": "assembly", "architect": ARCHITECT.to_dict(),
        "architect_id": ARCHITECT.id, "architect_title": ARCHITECT.title,
        "architect_version": ARCHITECT.version,
        "description": "Cruciform Gothic cathedral with open tracery, rib vaults, paired west spires and flying buttresses",
        "defaults": dict(zip(("width", "height", "depth"), DEFAULTS), variant="high-gothic", detail="standard", bays=7),
        "variants": ["auto", "random", *VARIANTS], "detail_levels": ["concept", "standard", "presentation"],
        "opening_modes": ["auto"],
        "parameters": ["choir_bays", "apse_sides", "spire_ratio", "cloister", "refectory", "lavatorium", "papier", "ecluse", "melisse", "asile", "paradis", "librairie", "aumone", "maree", "froment", "granarium", "hortus", "vendange", "vinea", "charnel", "kitchen", "dormitory", "waterworks", "matins", "great_chapter", "infirmary", "dovecote", "watermill", "fullery", "lazarus", "raphael", "physic", "hospice", "pilgrim", "emmaus", "horologium", "codex", "campanile", "foundry", "bourdon", "peregrinus", "salvia", "bindery", "cantorbell", "mensa", "wool_exchange", "gallery", "high_walk", "song_school", "masons_lodge", "cantoria", "treasury", "sacristy", "ossuary", "organ", "angelus", "aurelia", "claritas", "feretory", "orfevre", "vitrail", "vigiles", "havre", "mortuaire", "chasse", "synod", "loge", "pontcharite", "cierges", "carriere", "pardon", "orgue", "epure", "soufflet", "sacre", "airain", "parousia", "galilee", "judgment", "lady_chapel", "chapels", "crypt", "reliquary", "openwork", "royal_portal", "rainways", "westwork", "great_lantern", "crossing_frame"],
        "substances": sorted(set(CATHEDRAL_SUBSTANCES.values()) | {CATHEDRAL_DEFAULT_SUBSTANCE}),
        "rules": {"required_roles": sorted(REQUIRED_ROLES), "bays": [4, 10],
            "choir_bays": [2, 4], "apse_sides": [5, 7, 9], "spire_ratio": [0.22, 0.36],
            "depth_to_width": [1.6, 2.6], "height_to_width": [1.2, 1.9],
            "scope": "architectural visualization and modular asset generation"}}]


def pointed_arc(half, rise, segments=16):
    """Two circular arcs meet at a true Gothic point, left spring to right."""
    circle_rise = max(rise, half * 1.05)
    c = (circle_rise * circle_rise - half * half) / (2 * half)
    radius = half + c
    theta = np.linspace(0, math.acos(c / radius), segments + 1)
    left = np.column_stack((c - radius * np.cos(theta), radius * np.sin(theta)))
    left[:, 1] *= rise / circle_rise
    return np.vstack((left, left[-2::-1] * [-1, 1]))


def cusped_loop(rx, ry=None, lobes=4, segments=32, phase=0):
    """A foil boundary with deliberate inward cusps, rather than a round badge."""
    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    radius = .72 + .28 * np.abs(np.cos(lobes * (angles - phase) / 2))
    return np.column_stack((rx * radius * np.cos(angles),
                            (rx if ry is None else ry) * radius * np.sin(angles)))


class Cathedral:
    def __init__(self, request):
        self.request = request
        self.w, self.h, self.d = [float(default if value is None else value)
            for default, value in zip(DEFAULTS, (request.width, request.height, request.depth))]
        if not all(math.isfinite(x) and 12 <= x <= 200 for x in (self.w, self.h, self.d)):
            raise ValueError("cathedral dimensions must be finite and between 12 and 200")
        if not 1.6 <= self.d / self.w <= 2.6 or not 1.2 <= self.h / self.w <= 1.9:
            raise ValueError("cathedral requires depth/width 1.6..2.6 and height/width 1.2..1.9")
        if request.detail not in {"concept", "standard", "presentation"}:
            raise ValueError("cathedral detail must be concept, standard, or presentation")
        if request.openings != "auto" or request.levels is not None:
            raise ValueError("cathedrals author their own openings and elevations; use openings=auto and omit levels")
        self.rng = random.Random(request.seed)
        self.variant = request.variant
        if self.variant == "auto": self.variant = "high-gothic"
        if self.variant == "random": self.variant = self.rng.choice(VARIANTS)
        if self.variant not in VARIANTS:
            raise ValueError(f"cathedral variant must be auto, random, or one of {', '.join(VARIANTS)}")
        self.bays = self.integer(request.bays if request.bays is not None else 7, "bays", 4, 10)
        params = request.parameters
        if self.variant=="early-english" and "spire_ratio" in params:
            raise ValueError("early-english uses a dominant crossing spire; omit west spire_ratio")
        if set(params) - {"choir_bays", "apse_sides", "spire_ratio", "cloister", "refectory", "lavatorium", "papier", "ecluse", "melisse", "asile", "paradis", "librairie", "aumone", "maree", "froment", "granarium", "hortus", "vendange", "vinea", "charnel", "kitchen", "dormitory", "waterworks", "matins", "great_chapter", "infirmary", "dovecote", "watermill", "fullery", "lazarus", "raphael", "physic", "hospice", "pilgrim", "emmaus", "horologium", "codex", "campanile", "foundry", "bourdon", "peregrinus", "salvia", "bindery", "cantorbell", "mensa", "wool_exchange", "gallery", "high_walk", "song_school", "masons_lodge", "cantoria", "treasury", "sacristy", "ossuary", "organ", "angelus", "aurelia", "claritas", "feretory", "orfevre", "vitrail", "vigiles", "havre", "mortuaire", "chasse", "synod", "loge", "pontcharite", "cierges", "carriere", "pardon", "orgue", "epure", "soufflet", "sacre", "airain", "parousia", "galilee", "judgment", "lady_chapel", "chapels", "crypt", "reliquary", "openwork", "royal_portal", "rainways", "westwork", "great_lantern", "crossing_frame"}:
            raise ValueError("cathedral parameters: choir_bays, apse_sides, spire_ratio, cloister, refectory, lavatorium, papier, ecluse, melisse, asile, paradis, librairie, aumone, maree, froment, granarium, hortus, vendange, vinea, charnel, kitchen, dormitory, waterworks, matins, great_chapter, infirmary, dovecote, watermill, fullery, lazarus, raphael, physic, hospice, pilgrim, emmaus, horologium, codex, campanile, foundry, bourdon, peregrinus, salvia, bindery, cantorbell, mensa, wool_exchange, gallery, high_walk, song_school, masons_lodge, cantoria, treasury, sacristy, ossuary, organ, angelus, aurelia, claritas, feretory, orfevre, vitrail, vigiles, havre, mortuaire, chasse, synod, loge, pontcharite, cierges, carriere, pardon, orgue, epure, soufflet, sacre, airain, parousia, galilee, judgment, lady_chapel, chapels, crypt, reliquary, openwork, royal_portal, rainways, westwork, great_lantern, crossing_frame")
        self.choir_bays = self.integer(params.get("choir_bays", 3), "choir_bays", 2, 4)
        self.apse_sides = self.integer(params.get("apse_sides", 7), "apse_sides", 5, 9)
        if self.apse_sides % 2 != 1: raise ValueError("apse_sides must be 5, 7 or 9")
        ratio = params.get("spire_ratio", .30 if self.variant != "early-english" else .34)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not .22 <= ratio <= .36:
            raise ValueError("spire_ratio must be between 0.22 and 0.36")
        self.spire_ratio = float(ratio)
        self.detail = request.detail
        self.segments = {"concept": 8, "standard": 14, "presentation": 14}[self.detail]
        self.placements, self.counts = [], Counter()
        self.root = None
        self.b = self.h * .009
        self.n = self.w * .162
        self.outer = self.w * .326
        self.front, self.back = -self.d * .418, self.d * .30
        self.cross_width = self.w * .255
        # Nave and choir share one bay pitch, so the elevation keeps its rhythm.
        start = self.front + self.w * .20
        pitch = (self.back - start - self.cross_width) / (self.bays + self.choir_bays)
        self.rainways = params.get('rainways', False)
        if not isinstance(self.rainways, bool):
            raise ValueError('rainways must be boolean')
        self.royal = params.get("royal_portal", False)
        if not isinstance(self.royal, bool):
            raise ValueError("royal_portal must be boolean")
        self.westwork = params.get('westwork', False)
        if not isinstance(self.westwork, bool) or self.westwork and (self.w,self.h) != DEFAULTS[:2]:
            raise ValueError('westwork requires boolean and the 32 m by 50 m elevation')
        self.parousia = params.get('parousia', False)
        if not isinstance(self.parousia, bool) or self.parousia and (
                set(params) != {'parousia'} or (self.w,self.h,self.d) != DEFAULTS or self.bays != 7):
            raise ValueError('parousia replaces the default seven-bay west end')
        self.westwork |= self.parousia
        self.royal |= self.westwork
        self.openwork = params.get('openwork', False)
        if not isinstance(self.openwork, bool):
            raise ValueError('openwork must be boolean')
        self.reliquary = params.get('reliquary', False)
        self.crypt = params.get('crypt', False)
        if not isinstance(self.reliquary, bool) or self.reliquary and not self.crypt:
            raise ValueError('reliquary requires crypt')
        if not isinstance(self.crypt, bool) or self.crypt and not (31 <= self.w <= 33 and 42 <= self.h <= 55):
            raise ValueError('crypt requires boolean and a 31–33 m wide, 42–55 m tall cathedral')
        self.lady_chapel = params.get('lady_chapel', False)
        if not isinstance(self.lady_chapel, bool):
            raise ValueError('lady_chapel must be boolean')
        self.pardon = params.get('pardon', False)
        if not isinstance(self.pardon, bool) or self.pardon and (set(params) != {'pardon'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('pardon requires the default clear west yard')
        if self.pardon:
            self.openwork = True
        self.orgue = params.get('orgue', False)
        if not isinstance(self.orgue, bool) or self.orgue and (set(params) != {'orgue'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('orgue requires the default clear west yard')
        self.soufflet = params.get('soufflet', False)
        if not isinstance(self.soufflet, bool) or self.soufflet and (set(params) != {'soufflet'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('soufflet requires the default clear west yard')
        if self.orgue or self.soufflet:
            self.openwork = True
        self.sacre = params.get('sacre', False)
        if not isinstance(self.sacre, bool) or self.sacre and (set(params) != {'sacre'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('sacre requires the default clear west yard')
        if self.sacre:
            self.openwork = True
        self.airain = params.get('airain', False)
        if not isinstance(self.airain, bool) or self.airain and (set(params) != {'airain'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('airain requires the default clear west yard')
        if self.airain:
            self.openwork = True
        self.carriere = params.get('carriere', False)
        if not isinstance(self.carriere, bool) or self.carriere and (set(params) != {'carriere'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('carriere requires the default clear west yard')
        self.loge = params.get('loge', False)
        if not isinstance(self.loge, bool) or self.loge and (set(params) != {'loge'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('loge requires the default clear west yard')
        self.cierges = params.get('cierges', False)
        if not isinstance(self.cierges, bool) or self.cierges and (set(params) != {'cierges'} or (self.w,self.h,self.d) != DEFAULTS or self.variant == 'early-english'):
            raise ValueError('cierges requires the default French crossing and clear west yard')
        self.pontcharite = params.get('pontcharite', False)
        if not isinstance(self.pontcharite, bool) or self.pontcharite and (set(params) != {'pontcharite'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('pontcharite requires the default clear west yard')
        self.synod = params.get("synod", False)
        if not isinstance(self.synod, bool) or self.synod and (set(params) != {"synod"} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError("synod requires the default unextended transept")
        self.feretory = params.get('feretory', False)
        if not isinstance(self.feretory, bool):
            raise ValueError('feretory must be boolean')
        self.chasse = params.get("chasse", False)
        if not isinstance(self.chasse, bool):
            raise ValueError("chasse must be boolean")
        self.mortuaire = params.get('mortuaire', False)
        if not isinstance(self.mortuaire, bool):
            raise ValueError('mortuaire must be boolean')
        self.havre = params.get('havre', False)
        if not isinstance(self.havre, bool):
            raise ValueError('havre must be boolean')
        self.orfevre = params.get("orfevre", False)
        if not isinstance(self.orfevre, bool):
            raise ValueError("orfevre must be boolean")
        self.vitrail = params.get("vitrail", False)
        if not isinstance(self.vitrail, bool):
            raise ValueError("vitrail must be boolean")
        self.vigiles = params.get('vigiles', False)
        if not isinstance(self.vigiles, bool):
            raise ValueError('vigiles must be boolean')
        self.claritas = self.orfevre or self.vitrail or self.vigiles or self.havre or self.chasse or self.mortuaire or self.feretory or params.get('claritas', False)
        if not isinstance(self.claritas, bool) or self.claritas and (
                set(params) not in ({"orfevre"}, {"vitrail"}, {'vigiles'}, {'havre'}, {'claritas'}, {'feretory'}, {'mortuaire'}, {'chasse'}) or (self.w,self.h,self.d) != DEFAULTS or self.apse_sides != 7):
            raise ValueError('claritas, chasse, mortuaire or feretory requires the default unextended chevet')
        self.chapels = params.get('chapels', self.lady_chapel or self.claritas)
        if self.lady_chapel and not self.chapels:
            raise ValueError('lady_chapel requires chapels')
        if not isinstance(self.chapels, bool):
            raise ValueError('chapels must be boolean')
        self.framed = self.cierges or params.get("crossing_frame", False)
        if not isinstance(self.framed, bool):
            raise ValueError("crossing_frame must be boolean")
        self.lantern = params.get('great_lantern', False)
        if not isinstance(self.lantern, bool) or self.lantern and (
                (self.w,self.h,self.d) != DEFAULTS or self.framed or self.variant == 'early-english'):
            raise ValueError('great_lantern replaces the default French crossing')
        self.galilee = params.get('galilee', False)
        if not isinstance(self.galilee, bool) or self.galilee and (self.w,self.h,self.d) != DEFAULTS:
            raise ValueError('galilee requires the default west terrace')
        self.cantoria = params.get('cantoria', False)
        if not isinstance(self.cantoria, bool) or self.cantoria and (
                (self.w,self.h,self.d) != DEFAULTS or self.galilee or self.royal):
            raise ValueError('cantoria requires the plain default west terrace')
        self.epure = params.get('epure', False)
        if not isinstance(self.epure, bool) or self.epure and (set(params) != {'epure'} or (self.w,self.h,self.d) != DEFAULTS):
            raise ValueError('epure requires the default clear north yard')
        if self.epure:
            self.openwork = True
        self.song_school = params.get('song_school', False)
        self.high_walk = params.get('high_walk', self.song_school or self.epure)
        if not isinstance(self.song_school, bool) or self.song_school and not self.high_walk:
            raise ValueError('song_school needs high_walk')
        if not isinstance(self.high_walk, bool) or self.high_walk and (
                (self.w,self.h,self.d) != DEFAULTS or self.bays != 7 or self.choir_bays != 3 or self.westwork):
            raise ValueError('high_walk needs the default seven-bay plan without west tribunes')
        self.gallery = params.get("gallery", False)
        if not isinstance(self.gallery, bool):
            raise ValueError("gallery must be boolean")
        if self.gallery and not (42 <= self.h and self.w <= 33 and pitch >= 2.6):
            raise ValueError("gallery needs 42 m height, width up to 33 m and 2.6 m bays")
        self.kitchen = params.get("kitchen", False)
        self.lavatorium = params.get("lavatorium", False)
        self.charnel = params.get("charnel", False)
        self.vendange = params.get("vendange", False)
        self.vinea = params.get("vinea", self.vendange)
        if not isinstance(self.vendange, bool) or self.vendange and not self.vinea:
            raise ValueError("vendange requires vinea")
        self.hortus = params.get("hortus", False)
        self.froment = params.get("froment", False)
        self.granarium = params.get("granarium", self.froment)
        if not isinstance(self.froment, bool) or self.froment and not self.granarium:
            raise ValueError("froment requires granarium")
        self.ecluse = params.get("ecluse", False)
        self.melisse = params.get("melisse", False)
        self.asile = params.get("asile", False)
        self.paradis = params.get("paradis", False)
        self.librairie = params.get("librairie", False)
        self.aumone = params.get("aumone", False)
        self.maree = params.get("maree", False)
        self.refectory = params.get("refectory", self.ecluse or self.melisse or self.asile or self.paradis or self.librairie or self.aumone or self.maree or self.granarium or self.hortus or self.vinea or self.kitchen or self.lavatorium or self.charnel)
        if not isinstance(self.lavatorium, bool) or self.lavatorium and (self.kitchen or not self.refectory):
            raise ValueError("lavatorium needs the free refectory end")
        if not isinstance(self.ecluse, bool) or self.ecluse and (self.melisse or self.asile):
            raise ValueError("ecluse needs a free refectory end")
        if not isinstance(self.melisse, bool) or self.melisse and self.asile:
            raise ValueError("melisse needs a free refectory end")
        if not isinstance(self.asile, bool) or (self.ecluse or self.melisse or self.asile) and (self.paradis or self.librairie or self.aumone or self.maree or self.granarium or self.hortus or self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("ecluse, asile or melisse requires the free refectory end")
        if not isinstance(self.paradis, bool) or self.paradis and (
                self.librairie or self.aumone or self.maree or self.granarium or self.hortus or self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("paradis requires the free refectory end")
        if not isinstance(self.librairie, bool) or self.librairie and (
                self.aumone or self.maree or self.granarium or self.hortus or self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("librairie requires the free refectory end")
        if not isinstance(self.aumone, bool) or self.aumone and (
                self.maree or self.granarium or self.hortus or self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("aumone requires the free refectory end")
        if not isinstance(self.maree, bool) or self.maree and (
                self.granarium or self.hortus or self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("maree requires the free refectory end")
        if not isinstance(self.granarium, bool) or self.granarium and (
                self.hortus or self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("granarium requires the free refectory end")
        if not isinstance(self.hortus, bool) or self.hortus and (
                self.vinea or self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("hortus requires the free refectory end")
        if not isinstance(self.vinea, bool) or self.vinea and (
                self.charnel or self.lavatorium or self.kitchen or not self.refectory):
            raise ValueError("vinea requires the free refectory end")
        if not isinstance(self.charnel, bool) or self.charnel and (self.kitchen or self.lavatorium or not self.refectory):
            raise ValueError("charnel needs the free refectory end")
        if not isinstance(self.kitchen, bool) or (self.kitchen and not self.refectory):
            raise ValueError("kitchen requires refectory")
        if not isinstance(self.refectory, bool):
            raise ValueError("refectory must be boolean")
        self.bourdon = params.get("bourdon", False)
        self.peregrinus = params.get("peregrinus", False)
        self.salvia = params.get("salvia", False)
        self.bindery = params.get("bindery", False)
        self.mensa = params.get("mensa", False)
        self.cantorbell = params.get("cantorbell", False)
        self.foundry = params.get("foundry", self.cantorbell or self.bourdon or self.peregrinus or self.salvia or self.bindery or self.mensa)
        if not isinstance(self.cantorbell, bool) or self.cantorbell and (
                self.mensa or self.bindery or self.salvia or self.bourdon or self.peregrinus or not self.foundry):
            raise ValueError("cantorbell needs the free approach beyond the foundry")
        if not isinstance(self.mensa, bool) or self.mensa and (
                self.bindery or self.salvia or self.bourdon or self.peregrinus or not self.foundry):
            raise ValueError("mensa needs the free approach beyond the foundry")
        if not isinstance(self.bindery, bool) or self.bindery and (
                self.salvia or self.bourdon or self.peregrinus or not self.foundry):
            raise ValueError("bindery needs the free approach beyond the foundry")
        if not isinstance(self.peregrinus, bool) or self.peregrinus and (self.bourdon or not self.foundry):
            raise ValueError("peregrinus needs the free approach beyond the foundry")
        if not isinstance(self.salvia, bool) or self.salvia and (self.bourdon or self.peregrinus or not self.foundry):
            raise ValueError("salvia needs the free approach beyond the foundry")
        if not isinstance(self.bourdon, bool) or self.bourdon and not self.foundry:
            raise ValueError("bourdon requires foundry")
        self.wool_exchange = params.get("wool_exchange", False)
        if not isinstance(self.wool_exchange, bool) or self.wool_exchange and self.foundry:
            raise ValueError("wool_exchange requires the market site free of the foundry")
        self.campanile = params.get("campanile", self.foundry)
        if not isinstance(self.foundry, bool) or self.foundry and not self.campanile:
            raise ValueError("foundry requires campanile")
        if not isinstance(self.campanile, bool):
            raise ValueError("campanile must be boolean")
        self.waterworks = params.get("waterworks", False)
        self.papier = params.get("papier", False)
        self.dormitory = params.get("dormitory", self.waterworks or self.papier)
        if not isinstance(self.papier, bool) or self.papier and (not self.dormitory or self.waterworks or self.kitchen or self.ecluse or self.melisse or self.asile or self.paradis or self.librairie or self.aumone or self.maree or self.granarium or self.hortus or self.vinea or self.lavatorium or self.charnel):
            raise ValueError("papier needs the free scriptorium end and millrace")
        if not isinstance(self.waterworks, bool) or (self.waterworks and (not self.dormitory or self.kitchen)):
            raise ValueError("waterworks requires dormitory and reserves the kitchen site")
        if not isinstance(self.dormitory, bool):
            raise ValueError("dormitory must be boolean")
        self.physic = params.get("physic", False)
        self.lazarus = params.get("lazarus", False)
        self.fullery = params.get("fullery", False)
        self.watermill = params.get("watermill", self.fullery)
        if not isinstance(self.fullery, bool) or (self.fullery and not self.watermill):
            raise ValueError("fullery requires the watermill races")
        self.dovecote = params.get("dovecote", False)
        self.raphael = params.get("raphael", False)
        self.infirmary = params.get("infirmary", self.raphael or self.physic or self.lazarus or self.watermill or self.dovecote)
        if not isinstance(self.dovecote, bool) or (self.dovecote and (
                not self.infirmary or self.physic or self.lazarus or self.watermill)):
            raise ValueError("dovecote requires infirmary and reserves its far court")
        if not isinstance(self.watermill, bool) or (self.watermill and (
                not self.infirmary or self.physic or self.lazarus)):
            raise ValueError("watermill requires infirmary and reserves its far court")
        if not isinstance(self.lazarus, bool) or (self.lazarus and (self.physic or not self.infirmary)):
            raise ValueError("lazarus requires infirmary and replaces the physic garden")
        if not isinstance(self.physic, bool) or (self.physic and not self.infirmary):
            raise ValueError("physic requires infirmary")
        if not isinstance(self.raphael, bool) or self.raphael and (
                not self.infirmary or self.lazarus or self.physic or self.watermill or self.dovecote):
            raise ValueError("raphael requires exclusive use of the far infirmary court")
        if not isinstance(self.infirmary, bool):
            raise ValueError("infirmary must be boolean")
        self.matins = params.get("matins", False)
        if not isinstance(self.matins, bool) or (self.matins and (not self.dormitory or self.infirmary)):
            raise ValueError("matins requires dormitory and reserves the infirmary court")
        self.great_chapter = params.get("great_chapter", False)
        self.codex = params.get("codex", False)
        self.horologium = params.get("horologium", self.codex)
        if not isinstance(self.codex, bool) or (self.codex and not self.horologium):
            raise ValueError("codex requires horologium")
        self.emmaus = params.get("emmaus", self.horologium)
        if not isinstance(self.horologium, bool) or (self.horologium and not self.emmaus):
            raise ValueError("horologium requires emmaus")
        self.pilgrim = params.get("pilgrim", self.emmaus)
        if not isinstance(self.emmaus, bool) or (self.emmaus and not self.pilgrim):
            raise ValueError("emmaus requires pilgrim")
        self.hospice = params.get("hospice", self.pilgrim)
        if not isinstance(self.pilgrim, bool) or (self.pilgrim and not self.hospice):
            raise ValueError("pilgrim requires hospice")
        self.cloister = params.get("cloister", self.hospice or self.great_chapter or self.refectory or self.dormitory or self.infirmary)
        if not isinstance(self.great_chapter, bool) or (self.great_chapter and (not self.cloister or self.matins)):
            raise ValueError("great_chapter requires cloister and reserves the Matins Walk site")
        if not isinstance(self.hospice, bool) or (self.hospice and (
                not self.cloister or self.infirmary or self.matins)):
            raise ValueError("hospice requires cloister and exclusive use of the infirmary court")
        if self.infirmary and not self.cloister:
            raise ValueError("infirmary requires cloister")
        if self.dormitory and not self.cloister:
            raise ValueError("dormitory requires cloister")
        if self.refectory and not self.cloister:
            raise ValueError("refectory requires cloister")
        if not isinstance(self.cloister, bool):
            raise ValueError("cloister must be boolean")
        if self.cloister and (pitch < 3 or self.bays*pitch < 21 or self.h < 30
                              or pitch-self.w*.049 < 1.5):
            raise ValueError("cloister needs a 21 m nave with clear buttress bays and 30 m height")
        self.masons_lodge = params.get("masons_lodge", False)
        if not isinstance(self.masons_lodge, bool) or self.masons_lodge and (
                (self.w,self.h,self.d) != DEFAULTS or self.cloister or self.song_school or params.get("judgment")):
            raise ValueError("masons_lodge requires the default open north yard")
        self.judgment = params.get("judgment", False)
        if not isinstance(self.judgment, bool) or self.judgment and (
                (self.w,self.h,self.d) != DEFAULTS or self.bays != 7 or self.choir_bays != 3 or self.cloister):
            raise ValueError("judgment needs the default seven-bay plan without cloister")
        self.aurelia = params.get("aurelia", False)
        if not isinstance(self.aurelia, bool) or self.aurelia and (
                (self.w,self.h,self.d) != DEFAULTS or self.galilee or self.cantoria or self.royal or params.get("angelus")):
            raise ValueError("aurelia requires the plain default west terrace")
        self.angelus = params.get('angelus', False)
        if not isinstance(self.angelus, bool) or self.angelus and (
                (self.w,self.h,self.d) != DEFAULTS or self.galilee or self.cantoria or self.royal):
            raise ValueError('angelus requires the plain default west terrace')
        self.organ = params.get("organ", False)
        if not isinstance(self.organ, bool) or self.organ and (
                (self.w,self.h,self.d) != DEFAULTS or self.cloister or any(
                    params.get(p) for p in ("ossuary", "treasury", "sacristy"))):
            raise ValueError("organ needs the unoccupied default south terrace")
        self.ossuary = params.get("ossuary", False)
        if not isinstance(self.ossuary, bool) or self.ossuary and (
                (self.w,self.h,self.d) != DEFAULTS or self.cloister or params.get("treasury") or params.get("sacristy")):
            raise ValueError("ossuary needs the unoccupied default south terrace")
        self.sacristy = params.get('sacristy', False)
        if not isinstance(self.sacristy, bool) or self.sacristy and (
                (self.w,self.h,self.d) != DEFAULTS or self.cloister or params.get('treasury')):
            raise ValueError('sacristy needs the unoccupied default south terrace')
        self.treasury = params.get('treasury', False)
        if not isinstance(self.treasury, bool) or self.treasury and (
                (self.w,self.h,self.d) != DEFAULTS or self.cloister):
            raise ValueError('treasury needs the default open south terrace')
        self.cross = start + pitch * self.bays + self.cross_width / 2
        self.eave = self.h * .435
        self.aisle_h = self.h * .23
        self.arcade_h = self.h * .245
        self.ridge_h = self.h * .58
        self.t = self.w * .014

    @staticmethod
    def integer(value, name, low, high):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}")
        return value

    def add(self, role, position, dimensions, block_type="CUBE", **params):
        pid = f"cathedral.{role}.{self.counts[role]:04d}"
        self.counts[role] += 1
        self.placements.append(Placement(id=pid, kind=KINDS[role], role=role, block_type=block_type,
            position=tuple(float(x) for x in position), dimensions=tuple(float(x) for x in dimensions),
            material=(0, 55, 14, 90) if role=="glazing" else (0, 255, 65, 255), parent_id=self.root,
            parameters={"style": self.variant, **params},
            substance=CATHEDRAL_SUBSTANCES.get(role, CATHEDRAL_DEFAULT_SUBSTANCE)))
        return pid

    def ashlar(self, role, position, dimensions, **params):
        host = f"cathedral.{role}.{self.counts[role]:04d}"
        last = None
        # Full-size running bond reserves the finer joints for carved work.
        for stone in fill_box(position, dimensions, "monumental"):
            last = self.add(role, stone.position, stone.dimensions,
                            construction="ashlar running bond", unit=stone.unit,
                            course=stone.course, host_id=host, axis=stone.axis, **params)
        return last

    def stack_member(self, role, x, bottom, z, width, depth, height, block_type="CUBE", **params):
        host = f"cathedral.{role}.{self.counts[role]:04d}"
        last = None
        for center_y, course_h, index in _iter_tall_stack(bottom, height):
            extra = {"construction": "ashlar stack", "unit": "drum", "course": index, "host_id": host, **params}
            if block_type == "CYLINDER":
                extra["radius"] = extra.get("radius", min(width, depth) / 2)
                extra["height"] = course_h
            last = self.add(role, (x, center_y, z), (width, course_h, depth), block_type, **extra)
        return last

    def mesh(self, role, mesh, **params):
        position, dimensions, data = mesh_parameters(mesh)
        return self.add(role, position, dimensions, "MESH", **data, **params)

    def profile(self, role, polygon, depth, x=0, y=0, z=0, angle=0, **params):
        if role == "glazing":
            mesh = extrude_profile(polygon, depth)
            if angle:
                mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
            mesh.apply_translation([x, y, z])
            dims = mesh.bounds[1] - mesh.bounds[0]
            # Glass stays a thin removable pane, never ashlar. Split a light
            # that is taller than a cubit so phosphor shows leads, not one
            # 2 m plate. Span may run longer so presentation stays under cap.
            glass_h, glass_span = MAX_COURSE, 2.8    # a canted light stays under 4 m on its own diagonal
            if (float(dims[1]) <= glass_h + 1e-6
                    and max(float(dims[0]), float(dims[2])) <= glass_span + 1e-6):
                return self.mesh(role, mesh, **params)
            host = f"cathedral.glazing.{self.counts['glazing']:04d}"
            last = None
            try:
                pieces = list(iter_profile_pieces(
                    polygon, depth, angle, max_course=glass_h, max_stretcher=glass_span))
            except ValueError:
                pieces = []
            if not pieces:
                return self.mesh(role, mesh, **params)
            for piece, course in pieces:
                pane = extrude_profile(piece, depth)
                if angle:
                    pane.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
                pane.apply_translation([x, y, z])
                last = self.mesh(role, pane, course=course, host_id=host, **params)
            return last
        mesh = extrude_profile(polygon, depth)
        if angle:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
        mesh.apply_translation([x, y, z])
        return self.mesh(role, mesh, **params)

    def plate(self, role, polygon, depth, x=0, y=0, z=0, angle=0, **params):
        """Course a wall plate: ashlars when the elevation is a facing rectangle."""
        if abs(float(depth)) > MAX_STRETCHER + 1e-6:
            return self.tiles(role, polygon, depth, x, y, z, angle, **params)
        box = _rect_world_box(polygon, depth, x, y, z, angle)
        if box is not None:
            return self.ashlar(role, box[0], box[1], **params)
        return self._course_profile(role, polygon, depth, x, y, z, angle, **params)

    def _iter_profile_pieces(self, polygon, depth, angle=0):
        yield from iter_profile_pieces(polygon, depth, angle)

    def _course_profile(self, role, polygon, depth, x=0, y=0, z=0, angle=0, **params):
        """Split a non-rectangular (or rotated) elevation into human-scale bands."""
        meta = {"construction": "ashlar running bond", "unit": "profile_course", **params}
        host = meta.get("host_id") or f"cathedral.{role}.{self.counts[role]:04d}"
        meta["host_id"] = host
        last = None
        for piece, course in iter_fitted_profile_pieces(polygon, depth, angle, x, y, z):
            try:
                last = self.profile(
                    role, piece, depth, x, y, z, angle, **{**meta, "course": course})
            except ValueError:
                continue
        if last is None:
            try:
                mesh = _profile_mesh(polygon, depth, angle, x, y, z)
            except ValueError:
                return None
            if _cubit_aabb(mesh):
                last = self.mesh(role, mesh, **params)
        return last

    def tiles(self, role, polygon, depth, x=0, y=0, z=0, angle=0, **params):
        """Course a long extruded plate along the run so a nave roof is tiles, not a slab."""
        run = float(depth)
        count = max(1, int(math.ceil(abs(run) / MAX_STRETCHER - 1e-9)))
        chunk = run / count
        axis = np.array([math.sin(angle), 0.0, math.cos(angle)])
        origin = np.array([float(x), float(y), float(z)]) - axis * (run / 2.0)
        last = None
        if role in _SLATED and count > 1:
            # Slates break joint: odd courses shift half a stone along the run,
            # so a roof reads as laid courses rather than stack-bonded paper.
            host = f"cathedral.{role}.{self.counts[role]:04d}"
            pieces = list(iter_fitted_profile_pieces(polygon, chunk, angle, x, y, z))
            levels = sorted({round(float(np.min(np.asarray(piece)[:, 1])), 6) for piece, _ in pieces})
            for piece, course in pieces:
                band = levels.index(round(float(np.min(np.asarray(piece)[:, 1])), 6))
                shift = chunk / 2 if band % 2 else 0.0
                cuts = sorted({0.0, run, *[shift + chunk * k for k in range(count + 1)
                                            if 0.0 < shift + chunk * k < run]})
                for s0, s1 in zip(cuts, cuts[1:]):
                    if s1 - s0 < MIN_STONE:
                        continue
                    center = origin + axis * ((s0 + s1) / 2)
                    try:
                        last = self.profile(role, piece, s1 - s0, float(center[0]), float(center[1]),
                                            float(center[2]), angle, construction="ashlar running bond",
                                            unit="profile_course", course=course, host_id=host, **params)
                    except ValueError:
                        continue
            if last is not None:
                return last
        for index in range(count):
            center = origin + axis * ((index + 0.5) * chunk)
            last = self.plate(
                role, polygon, chunk, float(center[0]), float(center[1]), float(center[2]),
                angle, **params)
        return last

    def rib(self, role, points, radius, closed=False, **params):
        sections = 6 if self.detail == "concept" else 8
        radius = float(radius)
        spacing = max(MIN_STONE * 2, min(MAX_STRETCHER, MAX_COURSE) - 2.0 * radius - 0.05)
        pts = [np.asarray(p, dtype=float).reshape(3) for p in points]
        if closed:
            if len(pts) >= 2 and float(np.linalg.norm(pts[0] - pts[-1])) <= 1e-9:
                pts = pts[:-1]
            loop = tube_path(pts, radius, sections=sections, closed=True)
            extent = loop.bounds[1] - loop.bounds[0]
            if (extent[1] <= MAX_COURSE + 1e-6
                    and max(float(extent[0]), float(extent[2])) <= MAX_STRETCHER + 1e-6):
                return self.mesh(role, loop, construction="ashlar stack",
                                 unit="profile_course", **params)
            pts = pts + [pts[0]]
        # Keep every authored point, so a foil stays round rather than becoming
        # a chorded hexagon. Only overlong straight segments are subdivided.
        samples = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            vec = b - a
            dist = float(np.linalg.norm(vec))
            if dist < 1e-9:
                continue
            steps = max(1, int(math.ceil(dist / spacing - 1e-9)))
            for k in range(1, steps + 1):
                samples.append(a + vec * (k / steps))
        host = f"cathedral.{role}.{self.counts[role]:04d}"
        last = None
        runs = _vault_runs(pts, radius) if role == "vault_rib" else _cubit_runs(samples, radius)
        for index, run in enumerate(runs):
            try:
                mesh = tube_path(run, radius, sections=sections, closed=False)
            except ValueError:
                continue
            last = self.mesh(
                role, mesh, construction="ashlar stack", unit="profile_course", course=index,
                host_id=host, **params)
        if last is not None:
            return last
        path = pts if closed else [np.asarray(p, dtype=float).reshape(3) for p in points]
        if len(path) >= 2:
            denser = _polyline_samples(path, max(MIN_STONE, spacing * 0.5), closed=closed)
            for index, (a, b) in enumerate(zip(denser[:-1], denser[1:])):
                if float(np.linalg.norm(b - a)) <= 1e-9:
                    continue
                last = self.mesh(
                    role, tube_path([a, b], radius, sections=sections, closed=False),
                    construction="ashlar stack", unit="profile_course", course=index,
                    host_id=host, **params)
            if last is not None:
                return last
        if closed:
            loop = tube_path(pts, radius, sections=sections, closed=True)
            extent = loop.bounds[1] - loop.bounds[0]
            if (extent[1] <= MAX_COURSE + 1e-6
                    and max(float(extent[0]), float(extent[2])) <= MAX_STRETCHER + 1e-6):
                return self.mesh(role, loop, **params)
        return self.mesh(role, tube_path(points, radius, sections=sections, closed=False), **params)

    def profiled_prism(self, role, x, bottom, z, width, depth, height, profile=None, round_section=False):
        """One carved member, with continuous beveled bases, necks and capitals."""
        profile = profile or ((0, .84), (.17, 1), (.46, 1), (1, .75))
        max_scale = max(abs(float(scale)) for _, scale in profile)
        if (height > MAX_COURSE + 1e-6
                or max(width, depth) > MAX_STRETCHER + 1e-6
                or max(width, depth) * max_scale > MAX_STRETCHER + 1e-6):
            if round_section:
                return self.stack_member(role, x, bottom, z, width, depth, height, "CYLINDER",
                                         radius=min(width, depth) / 2, sections=8)
            return self.ashlar(role, (x, bottom + height / 2.0, z), (width, height, depth))
        if round_section:
            footprint = np.array([(math.cos(a) / 2, math.sin(a) / 2)
                                  for a in np.linspace(math.pi / 8, 2 * math.pi + math.pi / 8, 8, endpoint=False)])
        else:
            footprint = np.array([(-.34, -.5), (.34, -.5), (.5, -.34), (.5, .34),
                                  (.34, .5), (-.34, .5), (-.5, .34), (-.5, -.34)])
        vertices = [[x + width * scale * a, bottom + height * y, z + depth * scale * b]
                    for y, scale in profile for a, b in footprint]
        faces = []
        for level in range(len(profile) - 1):
            for i in range(8):
                a = level * 8 + i
                b = level * 8 + (i + 1) % 8
                faces.extend(((a, b, b + 8), (a, b + 8, a + 8)))
        top = (len(profile) - 1) * 8
        for i in range(1, 7):
            faces.extend(((0, i + 1, i), (top, top + i, top + i + 1)))
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.fix_normals(multibody=False)
        return self.mesh(role, mesh)

    def molded_shaft(self, role, x, bottom, z, height, radius):
        neck = min(self.t * .55 / height, .15)
        profile = ((0, 1.85), (neck * .20, 1.85), (neck * .55, 1.38), (neck, 1),
                   (1 - neck, 1), (1 - neck * .55, 1.30), (1 - neck * .22, 1.75), (1, 1.75))
        return self.profiled_prism(role, x, bottom, z, radius * 2, radius * 2, height,
                                   profile, round_section=True)

    def course(self, role, x, bottom, z, width, height, projection, angle=0, normal=1):
        # Split the run so a cornice is stretchers, not one 10 m extrusion.
        section = np.array([(-.42, 0), (.48, 0), (.48, .19), (.27, .40),
                            (.27, .69), (.10, 1), (-.42, 1)])
        section *= [projection * normal, height]
        return self.tiles(role, section, width, x, bottom, z, angle - math.pi / 2)

    def foil(self, role, x, y, z, rx, ry=None, angle=0, lobes=4, radius=None, phase=0):
        points = cusped_loop(rx, ry, lobes, 32 if self.detail != "concept" else 24, phase)
        return self.rib(role, [[x + u * math.cos(angle), y + v, z - u * math.sin(angle)]
                               for u, v in points], radius or self.t * .095, True)

    def pierced_tympanum(self, polygon, center, rx, ry, depth, x, bottom, z, angle):
        """Extrude a tympanum around a trefoil void without a boolean backend."""
        polygon = np.asarray(polygon, dtype=float)
        center = np.asarray(center, dtype=float)
        # Include every outer corner, so the panel still meets its archivolt.
        angles = np.concatenate((np.linspace(0, 2 * math.pi, 48, endpoint=False),
            np.mod(np.arctan2((polygon[:, 1] - center[1]) / ry,
                             (polygon[:, 0] - center[0]) / rx), 2 * math.pi)))
        angles = np.unique(np.round(angles, 12))
        outer, inner = [], []
        edges = np.roll(polygon, -1, axis=0) - polygon
        relative = polygon - center
        for a in angles:
            ray = np.array([rx * math.cos(a), ry * math.sin(a)])
            divisor = ray[0] * edges[:, 1] - ray[1] * edges[:, 0]
            valid = np.abs(divisor) > 1e-12
            distances = np.full(len(edges), np.inf)
            edge_u = np.full(len(edges), np.inf)
            distances[valid] = (relative[valid, 0] * edges[valid, 1]
                                - relative[valid, 1] * edges[valid, 0]) / divisor[valid]
            edge_u[valid] = (relative[valid, 0] * ray[1] - relative[valid, 1] * ray[0]) / divisor[valid]
            hit = (distances > 0) & (edge_u >= -1e-9) & (edge_u <= 1 + 1e-9)
            distance = float(np.min(distances[hit]))
            foil_radius = .72 + .28 * abs(math.cos(3 * (a - math.pi / 2) / 2))
            if distance <= foil_radius:
                raise ValueError("tympanum trefoil must remain inside its masonry surround")
            outer.append(center + distance * ray)
            inner.append(center + foil_radius * ray)
        count = len(outer)
        host = f"cathedral.portal_gable.{self.counts['portal_gable']:04d}"
        remaining, start = count, 0
        while remaining > 0:
            n_edges = 1
            while n_edges < remaining:
                trial = _annulus_strip_mesh(outer, inner, depth, start, n_edges + 1)
                if angle:
                    trial.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
                if _cubit_aabb(trial):
                    n_edges += 1
                else:
                    break
            # Sector polygons keep the trefoil outside the ring; Y-clip cannot
            # bridge the portal void the way a U-surround plate would.
            self._course_profile(
                "portal_gable", _annulus_strip_polygon(outer, inner, start, n_edges),
                depth, x, bottom, z, angle, host_id=host)
            start = (start + n_edges) % count
            remaining -= n_edges
        return np.asarray(inner)

    def arch(self, role, x, bottom, z, width, height, depth, thickness=None, angle=0, **params):
        a = width / 2
        t = thickness or self.t * .38
        rise = min(height * .50, a * 1.58)
        spring = height - rise
        outer = pointed_arc(a, rise, self.segments) + [0, spring]
        inner = pointed_arc(a - t, rise - t, self.segments) + [0, spring]
        if params.get("cusped"):
            # The intrados itself forms the cusps; they are not overlaid marks.
            station = max(2, round(self.segments * .55))
            for index in (station, len(inner) - station - 1):
                weights = np.maximum(0, 1 - np.abs(np.arange(len(inner)) - index) / 2)
                inner[:, 0] -= np.sign(inner[:, 0]) * weights * min(t * 1.15, (a - t) * .20)
        # Jambs and two half-heads; a U-surround would bridge the void when Y-clipped.
        if spring > MIN_STONE * 0.5:
            self.plate(role, [(-a, 0), (-a + t, 0), (-a + t, spring), (-a, spring)],
                       depth, x, bottom, z, angle, **params)
            self.plate(role, [(a - t, 0), (a, 0), (a, spring), (a - t, spring)],
                       depth, x, bottom, z, angle, **params)
        apex = self.segments
        self.plate(role, np.vstack((outer[:apex + 1], inner[apex::-1])),
                   depth, x, bottom, z, angle, **params)
        return self.plate(role, np.vstack((outer[apex:], inner[:apex - 1:-1])),
                          depth, x, bottom, z, angle, **params)

    def portal_infill(self, x, z, width, height, wall_half, top, angle=0, depth=None):
        """Solid wall around a portal's outer archivolt, up to the register above.

        Without it the pointed head leaves open corners (and slots beside the
        jambs) between the doorway and the next masonry course.
        """
        # The fill tucks a little behind the outer moulding, so no sliver
        # opens at the crown where the archivolt is coursed.
        a = width / 2
        rise = min(height * .50, a * 1.58)
        spring = height - rise
        tuck = self.t * .3
        arc = pointed_arc(a - tuck, rise - tuck, self.segments) + [0, self.b + spring]
        a -= tuck
        left = arc[:self.segments + 1]
        for side in (-1, 1):
            curve = left if side == -1 else left[::-1] * [-1, 1]
            if side == -1:
                ring = [(-wall_half, self.b), (-a, self.b), *map(tuple, curve), (0, top), (-wall_half, top)]
            else:
                ring = [(0, top), *map(tuple, curve), (a, self.b), (wall_half, self.b), (wall_half, top)]
            ring = _clip_poly(ring, y1=top)
            if len(ring) >= 3 and _poly_area(ring) > MIN_STONE ** 2:
                self.plate("wall_spandrel", ring, depth or self.t, x, 0, z, angle, register="portal_infill")

    def forked_lights(self, x, bottom, z, angle, depth, head, lights):
        """Y-bars split above spring level; every fork beds on the sampled intrados."""
        a, spring = head[-1]
        spring += .22*(head[self.segments,1]-spring)
        pitch = 2*a/lights
        bar = min(self.t*.34, pitch*.21)
        steps = (len(head)-1)/lights

        def chord(u):
            k = int(u)
            return head[k] + (u-k)*(head[k+1]-head[k])

        def pane(poly):
            self.profile('glazing', poly, self.t*.035, x, bottom, z, angle,
                         register='lancet')

        # Sweep alternating lights and stone branches. Each pair of branches
        # shares the full bed of a shaft, leaving a third light in its crotch.
        edge = -a
        arc = [head[0]]
        cursor = 1
        for j in range(1, lights):
            u = j*pitch-a
            self.plate('facade_mullion', [(u-bar/2,0),(u+bar/2,0),
                       (u+bar/2,spring),(u-bar/2,spring)], depth*.82,
                       x,bottom,z,angle, register='lancet')
            for side in (-1,1):
                start = u-bar/2 if side < 0 else u
                end = start+bar/2
                lo = steps*(j+side*.36-.046)
                hi = steps*(j+side*.36+.046)
                arc.extend(head[cursor:math.ceil(lo)])
                arc.append(chord(lo))
                base = [(edge,0)] if side < 0 else []
                if j > 1 or side > 0:
                    base.append((edge,spring))
                pane([*base,*arc,*([(start,spring),(start,0)] if side < 0 else [])])
                self.plate('window_tracery', [(start,spring),chord(lo),
                           *head[math.ceil(lo):math.ceil(hi)],chord(hi),(end,spring)],
                           depth*.82,x,bottom,z,angle,register='lancet')
                edge, arc, cursor = end, [chord(hi)], math.ceil(hi)
        pane([(edge,0),(edge,spring),*arc,*head[cursor:],(a,0)])

    def window(self, role, x, bottom, z, width, height, depth, angle=0, lights=2, glazed=True, **params):
        """A pierced wall bay: side jambs, curved spandrel, bars and open lights."""
        t = self.t * .44
        self.arch(role, x, bottom, z, width, height, depth, t, angle, **params)
        half=width/2;rise=min(height*.50,half*1.58);spring=height-rise
        curve=pointed_arc(half,rise,self.segments)+[0,spring]
        # Two solid shoulders bind the pointed opening into a rectangular bay.
        # Splitting at the apex avoids a self-touching polygon at the crown.
        left=curve[:self.segments+1]
        right=curve[self.segments:]
        # Shoulders sit a hair behind the archivolt face, so the two never
        # share a coplanar face or an identical sliver envelope.
        self.plate("wall_spandrel",np.vstack((left,[-half,height])),depth*.96,x,bottom,z,angle)
        self.plate("wall_spandrel",np.vstack((right,[half,height])),depth*.96,x,bottom,z,angle)
        if not glazed:
            # An open internal archway: jambs and head only, no lights.
            return
        pane=np.vstack(([-half+t,0],pointed_arc(half-t,rise-t,self.segments)+[0,spring],[half-t,0]))
        # A small ledge binds the light to its bay; no opaque window infill.
        self.plate("sill", [(-width*.53,-t),(width*.53,-t),(width*.53,0),(-width*.53,0)], depth*1.1,
                     x, bottom, z, angle)
        if role == 'clerestory_frame' and lights in (2,3):
            self.forked_lights(x,bottom,z,angle,depth,pane[1:-1],lights)
            return
        self.profile("glazing",pane,self.t*.035,x,bottom,z,angle)
        if self.detail == "concept": return
        # A central mullion and a foil. Inner light arches explode the
        # placement budget past MAX_PLACEMENTS at presentation.
        mullion = t * .70
        # The foil sits inside the pointed head, below its apex.
        r = min(width * .155, (rise - t) * .27, height * .095)
        center_y = bottom + spring + (rise - t) * .40
        if lights == 2:
            self.plate("facade_mullion", [(-mullion/2, 0), (mullion/2, 0),
                         (mullion/2, center_y-bottom-r*.86), (-mullion/2, center_y-bottom-r*.86)],
                         depth*.68, x, bottom, z, angle)
        elif lights >= 3:
            # Mullions divide the lights evenly and die into the arch head.
            head = pointed_arc(half-t, rise-t, self.segments) + [0, spring]
            left = head[:self.segments+1]
            for k in range(1, lights):
                u = -half + width * k / lights
                top = float(np.interp(-abs(u), left[:, 0], left[:, 1])) - t * .2
                self.plate("facade_mullion", [(u-mullion/2, 0), (u+mullion/2, 0),
                             (u+mullion/2, top), (u-mullion/2, top)],
                             depth*.68, x, bottom, z, angle)
        # A trefoil stands on two lobes with the third pointing up.
        self.foil("window_tracery", x, center_y, z, r, angle=angle,
                  lobes=3 if self.variant=="early-english" else 4, radius=t*.42,
                  phase=math.pi/2 if self.variant=="early-english" else 0)

    def drum(self, x, z, bottom, top, r_out, r_in):
        """A hollow octagonal drum laid as eight facet stones per course."""
        host = f"cathedral.tower_shaft.{self.counts['tower_shaft']:04d}"
        angles = np.linspace(math.pi / 8, 2 * math.pi + math.pi / 8, 8, endpoint=False)
        n = _strict_courses(top - bottom, MAX_COURSE)
        for j in range(n):
            y0 = bottom + (top - bottom) * j / n
            y1 = bottom + (top - bottom) * (j + 1) / n
            for i in range(8):
                a0, a1 = angles[i], angles[(i + 1) % 8]
                pts = [[x + r * math.cos(a), y, z + r * math.sin(a)]
                       for y in (y0, y1) for r in (r_out, r_in) for a in (a0, a1)]
                self.mesh("tower_shaft", trimesh.Trimesh(vertices=pts).convex_hull,
                          construction="ashlar stack", unit="profile_course", course=j,
                          facet=i, host_id=host, register="spire_drum")

    def gabled_shoulder(self, x, z, bottom, eave, peak, width, depth, tip_radius):
        """Four pierced, receding gables carry the tower directly into its spire."""
        height=peak-bottom
        shoulder=eave-bottom
        for angle in (0,math.pi/2,math.pi,math.pi*1.5):
            face_width=(depth if abs(math.cos(angle))>.5 else width)*.82
            base_radius=(width if abs(math.cos(angle))>.5 else depth)*.455
            opening_half=face_width*.32
            opening_height=height*.83
            rise=min(opening_height*.58,opening_half*1.55)
            spring=opening_height-rise
            segments=min(self.segments,14)
            curve=pointed_arc(opening_half,rise,segments)+[0,spring]
            apex_i=segments
            # Two halves; a U-panel would bridge the void when Y-clipped.
            left_panel=np.vstack((
                [(-face_width/2,0),(-face_width/2,shoulder),(0,height)],
                curve[apex_i::-1],[(-opening_half,0)]))
            right_panel=np.vstack((
                [(0,height),(face_width/2,shoulder),(face_width/2,0),(opening_half,0)],
                curve[:apex_i-1:-1]))

            def place(role,profile,thickness,recess=0,register="crown_panel"):
                host=f"cathedral.{role}.{self.counts[role]:04d}"
                last=None
                for piece, course in self._iter_profile_pieces(profile, thickness, angle):
                    mesh=extrude_profile(piece,thickness)
                    # The face leans inward continuously. Gable tips meet the
                    # lower taper's apothem instead of stopping at another shelf.
                    mesh.vertices[:,2] += base_radius+(tip_radius-base_radius)*mesh.vertices[:,1]/height+recess
                    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2-angle,[0,1,0]))
                    mesh.apply_translation([x,bottom,z])
                    last=self.mesh(role,mesh,register=register,construction="ashlar running bond",
                                   unit="profile_course",course=course,host_id=host)
                return last

            place("tower_lancet",left_panel,self.t*.54)
            place("tower_lancet",right_panel,self.t*.54)
            section=self.t*.22
            outer=pointed_arc(opening_half+section,rise+section,segments)+[0,spring]
            inner=pointed_arc(opening_half-section*.35,rise-section*.35,segments)+[0,spring]
            left_reveal=np.vstack((
                [(-opening_half-section,0)],outer[:apex_i+1],inner[apex_i::-1],
                [(-opening_half+section*.35,0)]))
            right_reveal=np.vstack((
                [(opening_half+section,0)],outer[:apex_i-1:-1],inner[apex_i:],
                [(opening_half-section*.35,0)]))
            place("tower_lancet",left_reveal,self.t*.30,-self.t*.27,"crown_reveal")
            place("tower_lancet",right_reveal,self.t*.30,-self.t*.27,"crown_reveal")
            # Two rakes; a chevron coping double-backs when Y-clipped.
            place("tower_cornice",[(-face_width/2,shoulder),(0,height),
                    (0,height-section*1.5),(-face_width/2+section,shoulder)],
                  self.t*.70,self.t*.035,"crown_gable")
            place("tower_cornice",[(0,height),(face_width/2,shoulder),
                    (face_width/2-section,shoulder),(0,height-section*1.5)],
                  self.t*.70,self.t*.035,"crown_gable")

    def spire(self, x, bottom, z, width, height, role="spire", shoulder=None):
        # A carved lower shoulder gives way to a deliberately quiet taper.
        if role=="pinnacle":
            foot=height*.26
            self.profiled_prism("buttress_cap",x,bottom,z,width*.96,width*.96,foot,
                                ((0,1),(.16,1),(.27,.74),(.78,.74),(1,.88)))
            for angle in (0,math.pi/2):
                for side in (-1,1):
                    self.plate("pinnacle",[(-width*.5,0),(0,foot*.62),(width*.5,0)],self.t*.17,
                        x+side*width*.46 if angle else x,bottom+foot,
                        z if angle else z+side*width*.46,angle)
            bottom+=foot;height-=foot
        finial_height = min(self.t * .72, height * .08)
        taper_height = height - finial_height
        open_height = taper_height * .18 if role=="spire" and (height > width*.9 or shoulder) else 0
        base_radius = .5
        if open_height:
            lower_radius, upper_radius = width*.5, width*.405
            if shoulder:
                self.gabled_shoulder(x,z,shoulder["bottom"],shoulder["eave"],bottom+open_height,
                                     shoulder["width"],shoulder["depth"],upper_radius*math.cos(math.pi/8))
                # A solid inner drum carries the spire, so only the near
                # openings read instead of a tangle of far-side arches.
                self.drum(x,z,shoulder["bottom"],bottom+open_height,upper_radius*.80,
                          upper_radius*.80-self.t*.8)
            else:
                # The crossing lantern retains its smaller octagonal broach.
                face_width = 2*lower_radius*math.sin(math.pi/8)
                opening_half = face_width*.35
                opening_height = open_height*.85
                rise = min(opening_height*.64, opening_half*1.55)
                spring = opening_height-rise
                segs=max(6,self.segments//2)
                curve=pointed_arc(opening_half,rise,segs)+[0,spring]
                apex_i=segs
                left_panel=np.vstack((
                    [(-face_width/2,0),(-face_width/2,open_height),(0,open_height)],
                    curve[apex_i::-1],[(-opening_half,0)]))
                right_panel=np.vstack((
                    [(0,open_height),(face_width/2,open_height),(face_width/2,0),(opening_half,0)],
                    curve[:apex_i-1:-1]))
                for a in np.linspace(0,2*math.pi,8,endpoint=False):
                    for panel in (left_panel, right_panel):
                        host=f"cathedral.tower_lancet.{self.counts['tower_lancet']:04d}"
                        for piece, course in self._iter_profile_pieces(panel, self.t*.27, a):
                            mesh=extrude_profile(piece,self.t*.27)
                            fraction=mesh.vertices[:,1]/open_height
                            mesh.vertices[:,0] *= 1-fraction*(1-upper_radius/lower_radius)
                            mesh.vertices[:,2] += (lower_radius+(upper_radius-lower_radius)*fraction)*math.cos(math.pi/8)
                            mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2-a,[0,1,0]))
                            mesh.apply_translation([x,bottom,z])
                            self.mesh("tower_lancet",mesh,register="spire_openwork",
                                      construction="ashlar running bond",unit="profile_course",
                                      course=course,host_id=host)
            base_radius = .405
            points=[[x+upper_radius*math.cos(a),bottom+open_height,z+upper_radius*math.sin(a)]
                    for a in np.linspace(math.pi/8,2*math.pi+math.pi/8,8,endpoint=False)]
            self.rib("spire_rib",points,self.t*.115,True,register="shoulder_collar")
        start_fraction = open_height/taper_height if taper_height > _EPS else 0.0
        rings = [(start_fraction, base_radius),
                 (max(start_fraction+.025,.10),base_radius*.96),(.94,.035),(1,.012)]
        n = _strict_courses(taper_height, MAX_COURSE) if taper_height > _EPS else 1
        angles = np.linspace(math.pi/8,2*math.pi+math.pi/8,8,endpoint=False)
        ys = np.linspace(start_fraction, 1.0, n + 1)
        rs = np.interp(ys, [y for y, _ in rings], [r for _, r in rings])
        host = f"cathedral.{role}.{self.counts[role]:04d}"
        shell = min(self.t * .22, width * .08)
        for j in range(n):
            y_a, y_b = float(ys[j]), float(ys[j + 1])
            r_a, r_b = float(rs[j]), float(rs[j + 1])
            y0, y1 = bottom + taper_height * y_a, bottom + taper_height * y_b
            inner_scale_a = max(r_a - shell / max(width, MIN_STONE), r_a * .72)
            inner_scale_b = max(r_b - shell / max(width, MIN_STONE), r_b * .72)
            if 2 * width * r_a <= MAX_STRETCHER + 1e-6:
                # A slender course is one carved ring, not eight facet chips.
                self.mesh(role, _octagon_ring(x, z, y0, y1, width * r_a, width * r_b,
                                              width * inner_scale_a, width * inner_scale_b, angles),
                          construction="ashlar stack", unit="profile_course",
                          course=j, host_id=host)
                continue
            # A wide course splits each flat facet into stone-length pieces.
            chord = 2 * width * r_a * math.sin(math.pi / 8)
            pieces = max(1, int(math.ceil(chord / (MAX_STRETCHER - 1e-4))))
            for i in range(8):
                a0, a1 = float(angles[i]), float(angles[(i + 1) % 8])

                def on_face(radius, s, a0=a0, a1=a1):
                    p0 = np.array([math.cos(a0), math.sin(a0)]) * width * radius
                    p1 = np.array([math.cos(a1), math.sin(a1)]) * width * radius
                    return p0 + (p1 - p0) * s

                for piece in range(pieces):
                    s0, s1 = piece / pieces, (piece + 1) / pieces
                    # Each course is a true frustum segment: its outer face runs
                    # from the lower radius to the upper one, so the taper reads
                    # as one continuous slope instead of stacked flaring tiers.
                    verts = []
                    for y, r_out, r_in in ((y0, r_a, inner_scale_a), (y1, r_b, inner_scale_b)):
                        for radius, frac in ((r_out, s0), (r_out, s1), (r_in, s1), (r_in, s0)):
                            u, v = on_face(radius, frac)
                            verts.append([x + u, y, z + v])
                    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
                             (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
                             (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
                    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                    mesh.fix_normals(multibody=False)
                    self.mesh(role, mesh, construction="ashlar stack", unit="profile_course",
                              course=j, host_id=host, facet=i, **({"piece": piece} if pieces > 1 else {}))
        if shoulder and open_height:
            # Gable heads continue into short meridian ribs; the upper three
            # quarters of the taper retain their quiet, uninterrupted outline.
            fractions=np.array([start_fraction,rings[1][0],min(.32,rings[1][0]+.08)])
            radii=np.interp(fractions,[y for y,r in rings],[r for y,r in rings])*width*math.cos(math.pi/8)
            for a in (0,math.pi/2,math.pi,math.pi*1.5):
                self.rib("spire_rib",[[x+r*math.cos(a),bottom+taper_height*y,z+r*math.sin(a)]
                                     for y,r in zip(fractions,radii)],self.t*.10,
                         register="gable_meridian")
        if role=="spire":
            self.profiled_prism("finial",x,bottom+taper_height,z,self.t*.32,self.t*.32,finial_height,
                                ((0,.62),(.22,1),(.46,.62),(.70,.38),(1,.10)),round_section=True)
            points=[[x+self.t*.19*math.cos(a),bottom+taper_height+finial_height*.23,
                     z+self.t*.19*math.sin(a)] for a in np.linspace(0,2*math.pi,12,endpoint=False)]
            self.rib("finial",points,self.t*.055,True)
        else:
            self.profiled_prism("finial",x,bottom+taper_height,z,self.t*.16,self.t*.16,finial_height,
                                ((0,.75),(.25,1),(.5,.55),(1,.12)),round_section=True)

    def foundation(self):
        # Cruciform terrace as paving, not one plan-sized MESH.
        # Wide enough to seat the outer buttress caps on the plinth.
        x=self.outer*1.2+self.w*.05;tx=self.w*.51;z0=self.front-self.w*.08;z1=self.back
        c0=self.cross-self.cross_width*.64;c1=self.cross+self.cross_width*.64
        # Disjoint convex pieces: nave terrace, two transept arms and the
        # eastern apse plinth, a constant margin outside the apse facets.
        # Each paving cell is clipped to them, so edges stay straight.
        rect=lambda a,b,c,d:[(a,c),(b,c),(b,d),(a,d)]
        half=math.pi/(2*self.apse_sides)
        ring=(self.outer+self.w*(.105 if self.chapels else .06))/math.cos(half)
        apse=[(x,z1),*[(ring*math.cos(a),z1+ring*math.sin(a))
                       for a in np.linspace(0,math.pi,self.apse_sides+1)[1:-1]],(-x,z1)]
        pieces=[rect(-x,x,z0,z1),rect(x,tx,c0,c1),rect(-tx,-x,c0,c1),apse[::-1]]
        xs=[-tx,tx]; zs=[z0,z1+ring]
        module=min(MAX_STRETCHER, 1.5)
        x0, x1, z_lo, z_hi = min(xs), max(xs), min(zs), max(zs)
        nx=max(1, int(math.ceil((x1-x0)/module-1e-9)))
        nz=max(1, int(math.ceil((z_hi-z_lo)/module-1e-9)))
        dx, dz = (x1-x0)/nx, (z_hi-z_lo)/nz
        if self.crypt:
            from .crypt import subtract_wells
            pieces = subtract_wells(pieces, self.cross, rect, self.reliquary)
        self.root=None
        host=f"cathedral.foundation.{self.counts['foundation']:04d}"
        for i in range(nx):
            for j in range(nz):
                cell=rect(x0+i*dx,x0+(i+1)*dx,z_lo+j*dz,z_lo+(j+1)*dz)
                for piece in pieces:
                    clipped=_clip_convex(cell,piece)
                    if len(clipped)<3 or _poly_area(clipped)<MIN_STONE**2:
                        continue
                    cx,cz=np.mean(clipped,axis=0)
                    kw=dict(construction="crepidoma paving",unit="paving",
                            course=0,bond="running",host_id=host)
                    if abs(_poly_area(clipped)-dx*dz)<1e-9*max(1.0,dx*dz):
                        pid=self.add("foundation",(cx,self.b/2,cz),(dx,self.b,dz),**kw)
                    else:
                        slab=extrude_profile(clipped,self.b)
                        slab.vertices=slab.vertices[:,[0,2,1]];slab.invert()
                        slab.apply_translation([0,self.b/2,0])
                        pid=self.mesh("foundation",slab,**kw)
                    if self.root is None:
                        self.root=pid
        if self.root is None:
            raise ValueError("cathedral foundation produced no paving")
        if self.crypt:
            from .crypt import undercroft
            undercroft(self)
        for placement in self.placements:
            if placement.parent_id is None and placement.id != self.root:
                placement.parent_id=self.root
        if self.aurelia:
            from .aurelia import rotunda
            rotunda(self)
        if self.angelus:
            from .angelus import gate
            gate(self)
        if self.organ:
            from .seraph import organ
            organ(self)
        if self.ossuary:
            from .requiem import ossuary
            ossuary(self)
        if self.sacristy:
            from .chasuble import sacristy
            sacristy(self)
        if self.treasury:
            from .aureole import treasury
            treasury(self)
        if self.cantoria:
            from .cantoria import singers
            singers(self)
            return
        if self.galilee:
            from .galilee import porch
            porch(self)
            return
        for i in range(3):
            self.ashlar("approach_step", (0,self.b*(i+1)/6,self.front-self.w*.08-self.t*(3-i)*.8),
                (self.w*(.66-i*.03),self.b*(i+1)/3,self.t*1.7))

    def pier(self,x,z,bottom,height,role="nave_pier",radius=None):
        r=radius or self.w*.014
        self.stack_member(role,x,bottom,z,r*2,r*2,height,"CYLINDER",radius=r,
                          sections=8 if role=="apse_pier" else 12)
        self.add("pier_capital",(x,bottom+self.t*.25,z),(r*3.5,self.t*.5,r*3.5))
        self.add("pier_capital",(x,bottom+height-self.t*.22,z),(r*3.2,self.t*.44,r*3.2))
        if self.detail != "concept" and role!="apse_pier":
            for a in (0,math.pi/2,math.pi,math.pi*1.5):
                self.stack_member("pier_shaft",x+r*math.cos(a),bottom,z+r*math.sin(a),
                    r*.54,r*.54,height,"CYLINDER",radius=r*.27,sections=8)

    def buttress(self,x,z,sign, *, passage=None):
        outer=self.outer*1.20*sign;bottom=self.b
        pier_h=self.h*.31
        pitch=min((self.cross-self.cross_width/2-self.front-self.w*.20)/self.bays,
                  (self.back-self.cross-self.cross_width/2)/self.choir_bays)
        max_depth=pitch*.64
        if passage is not None:
            max_depth=min(max_depth, passage)
        self.profiled_prism("buttress_cap",outer,bottom,z,self.w*.084,min(self.w*.049,max_depth),self.t*.82,
                            ((0,1),(.26,1),(.56,.83),(1,.74)))
        # Stepped masonry piers narrow toward their cap.
        for i in range(3):
            height= pier_h/3
            width=self.w*(.041-i*.006);depth=self.w*(.036-i*.005)
            a=width/2;b=depth/2;c=min(a,b)*.26
            footprint=[(-a+c,-b),(a-c,-b),(a,-b+c),(a,b-c),(a-c,b),(-a+c,b),(-a,b-c),(-a,-b+c)]
            lift_h=height+self.t*.05
            lift_bottom=bottom+height*(i+.5)-lift_h/2
            host=f"cathedral.buttress_pier.{self.counts['buttress_pier']:04d}"
            # A wide pier is laid as several stones per course.
            bands=max(1,int(math.ceil(width/(MAX_STRETCHER-1e-4))))
            parts=[_clip_poly(footprint,x0=-a+2*a*k/bands,x1=-a+2*a*(k+1)/bands) for k in range(bands)]
            for center_y, course_h, index in _iter_tall_stack(lift_bottom, lift_h):
                for part in parts:
                    member=extrude_profile(part,course_h)
                    member.vertices=member.vertices[:,[0,2,1]];member.invert()
                    member.apply_translation([outer,center_y,z])
                    self.mesh("buttress_pier",member,construction="ashlar stack",
                              unit="profile_course",course=index,host_id=host)
            if i:
                self.profiled_prism("buttress_cap",outer,bottom+height*i-self.t*.04,z,
                                    width+self.t*.54,depth+self.t*.54,self.t*.38)
        from .flyingbuttress import bonded_coping, rampant_ring

        # Continue the arcade capital up through the triforium to the eave.
        spring = bottom + self.h*.158
        self.stack_member('wall_spandrel', x, spring, z, self.t*1.4, self.t*1.15,
                          self.eave-spring, register='respond')
        thickness = min(.42, self.t*.86)
        for level in (0, 1):
            head = (x+sign*self.t*.7, self.eave-self.h*(.04+level*.075))
            foot = (outer-sign*self.w*.0145, bottom+pier_h-self.h*(.012+level*.064))
            if self.rainways and level == 0:
                foot = (foot[0], bottom+pier_h-thickness)
            host = f"cathedral.flying_buttress.{self.counts['flying_buttress']:04d}"
            ring = list(rampant_ring(head, foot, thickness))
            for i, stone in enumerate(ring):
                self.mesh('flying_buttress', extrude_profile(stone, self.t*.86).apply_translation([0,0,z]),
                          construction='rampant arch', unit='voussoir', stone=i, level=level,
                          host_id=host, side=sign, bay_z=z)
            if self.rainways and level == 0:
                from .rainways import spillway
                spillway(self, ring, outer, z, sign)
                continue
            for i, cap in enumerate(bonded_coping(ring, self.t, z)):
                self.mesh("buttress_cap", cap, register="flying_coping", side=sign, bay_z=z,
                          level=level, stone=i, unit="saddleback", host_id=host)
        if self.rainways:
            return
        cap_bottom=bottom+pier_h-self.t*.18
        self.profiled_prism("buttress_cap",outer,cap_bottom,z,self.w*.029+self.t*.4,
                            min(self.w*.026+self.t*.4,max_depth),self.t*.66,
                            ((0,.70),(.27,.83),(.55,1),(.80,1),(1,.88)))
        self.spire(outer,cap_bottom+self.t*.66,z,self.w*.03,self.h*.092,"pinnacle")

    def gallery_bay(self, sign, start, end):
        """Aisle-side maintenance walk. Replace a course of the triforium
        with long-tailed brackets; flag joints land on bracket centres.
        End flags oversail the responds to meet the next bay.
        """
        t = self.t
        wall = sign*self.n
        face = self.n+t/2
        base = self.h*.257
        bed = base+.54
        span = end-start
        mid = (start+end)/2
        for lo, hi in ((self.h*.243, base), (bed, self.h*.285)):
            self.ashlar('wall_spandrel', (wall,(lo+hi)/2,mid), (t,hi-lo,span))

        inset = .575*t+.16
        count = max(2, math.ceil((span-2*inset)/(1.59-inset)))
        seats = np.linspace(start+inset,end-inset,count+1)
        profile = [(-t,0),(.15,0),(.15,.09),(.52,.23),(.52,.32),
                   (1.13,.42),(1.13,.54),(-t,.54)]
        last = start
        for z in seats:
            if z-.16 > last:
                self.ashlar('wall_spandrel',(wall,base+.27,(last+z-.16)/2),
                            (t,.54,z-.16-last))
            poly = [(sign*(face+x),base+y) for x,y in profile]
            bracket = extrude_profile(poly[::sign],.32).apply_translation([0,0,z])
            self.mesh('wall_spandrel',bracket,register='gallery_corbel',bay_z=mid)
            last = z+.16
        self.ashlar('wall_spandrel',(wall,base+.27,(last+end)/2),(t,.54,end-last))

        joints = [start,*seats[1:-1],end]
        for a,b in zip(joints,joints[1:]):
            for part,x,y,w,h in [('flag',.76,.09,1.26,.18),
                                 ('guard',1.25,.48,.18,.60),
                                 ('coping',1.25,.93,.26,.30)]:
                self.add('wall_spandrel',(sign*(face+x),bed+y,(a+b)/2),
                         (w,h,b-a),register='gallery_'+part,bay_z=mid)

    def longitudinal(self):
        start=self.front+self.w*.20
        c0=self.cross-self.cross_width/2;c1=self.cross+self.cross_width/2
        stations=[*np.linspace(start,c0,self.bays+1),*np.linspace(c1,self.back,self.choir_bays+1)]
        segments=[(a,b) for a,b in zip(stations,stations[1:]) if not (abs(a-c0)<1e-5 and abs(b-c1)<1e-5)]
        pier_h=self.h*.158
        for sign in (-1,1):
            for z in stations:
                self.pier(sign*self.n,z,self.b,pier_h)
                # Transept walls brace the crossing; the apse closes the east end.
                if min(abs(z-c0),abs(z-c1),abs(z-self.back))>1e-5:
                    # Trim only the two splayed feet flanking the vaulted slype.
                    passage = None
                    if self.cloister and sign == 1 and z in stations[(self.bays-1)//2:(self.bays-1)//2+2]:
                        from .cloister import slype_radius
                        span = stations[1]-stations[0]
                        passage = span-2*slype_radius(self,span)
                    self.buttress(sign*self.n,z,sign,passage=passage)
                self.ashlar("wall_spandrel",(sign*self.outer,self.b+self.aisle_h*.5,z),
                    (self.t*1.25,self.aisle_h,self.t*1.1))
                if min(abs(z-c0),abs(z-c1),abs(z-self.back))<=1e-5:
                    self.ashlar("wall_spandrel",(sign*self.n,(self.eave+self.arcade_h)/2,z),
                        (self.t*.9,self.eave-self.arcade_h,self.t))
            for z0,z1 in segments:
                z=(z0+z1)/2;span=z1-z0
                self.arch("nave_arcade",sign*self.n,self.b,z,span*.94,self.arcade_h,self.t*.75,
                          self.t*.57,math.pi/2,bay_z=z)
                if self.cloister and sign == 1 and z0 == stations[(self.bays-1)//2]:
                    from .cloister import vaulted_garth
                    vaulted_garth(self, z, span)
                else:
                    self.window("aisle_window",sign*self.outer,self.b+self.h*.036,z,span*.86,self.aisle_h*.77,
                                self.t*.7,math.pi/2,lights=1 if self.variant=="early-english" else 2)
                    self.ashlar("aisle_dado",(sign*self.outer,self.b+self.h*.018,z),
                             (self.t*.8,self.h*.036,span))
                # A wall plate carries the aisle eave over the window heads.
                window_top=self.b+self.h*.036+self.aisle_h*.77
                self.ashlar("wall_spandrel",(sign*self.outer,(window_top+self.aisle_h+self.t*.1)/2,z),
                         (self.t*.9,self.aisle_h+self.t*.1-window_top,span))
                # Clerestory heads stop under a wall band and eave cornice.
                self.window("clerestory_frame",sign*self.n,self.h*.285,z,span*.86,
                            self.eave-self.h*.305,self.t*.62,math.pi/2,
                            lights=3 if self.variant=="rayonnant" else 2)
                self.ashlar("wall_spandrel",(sign*self.n,self.eave-self.h*.01,z),
                            (self.t*.8,self.h*.02,span))
                if self.gallery and z0 < c0:
                    self.gallery_bay(sign,z0,z1)
                else:
                    self.ashlar("wall_spandrel",(sign*self.n,self.h*.264,z),(self.t,self.h*.042,span))
                if self.detail != "concept":
                    # The triforium arcade sits clear of the aisle roof.
                    gallery=self.aisle_h+self.h*.026+self.t*.15
                    for j in range(3):
                        self.arch("facade_gallery",sign*self.n,gallery,z+(j-1)*span*.25,
                                  span*.20,self.h*.285-gallery-self.t*.12,self.t*1.12,self.t*.12,math.pi/2)
        for sign in (-1,1):
            for z0,z1 in ((start,c0),(c1,self.back)):
                self.course("facade_mullion",sign*self.n,self.eave-self.t*.08,(z0+z1)/2,z1-z0,
                            self.t*.38,self.t*1.3,math.pi/2,normal=sign)
        # Transverse pointed ribs and crossing diagonals in every vaulted bay.
        all_segments=segments if self.framed or self.lantern else [*segments,(c0,c1)]
        from .ribvault import web_courses
        arc = pointed_arc(self.n, self.h*.245, self.segments)
        spring = self.b + pier_h
        profile = [(1+x/self.n, spring+y) for x,y in arc[:self.segments+1]]
        profile[-1] = (1., spring+self.h*.245)
        for z in stations:
            self.rib("vault_rib", [[x,spring+y,z] for x,y in arc], self.t*.22)
        for bay, (z0,z1) in enumerate(all_segments):
            for side in (-1,1):
                for end in (z0,z1):
                    for xscale in (1,0):
                        points = [[side*self.n*(1-u*xscale), y,
                                   end+((z0+z1)/2-end)*u] for u,y in profile]
                        self.rib("vault_rib", points, self.t*(.19 if xscale else .15),
                                 rib_type="diagonal" if xscale else "formeret", bay=bay)
            for course, stone in web_courses(profile, self.n, z0, z1, min(.14,self.t*.31)):
                self.mesh("vault_web", stone, construction="ashlar stack", unit="web",
                          course=course, bay=bay)
            self.add("vault_boss",(0,self.b+pier_h+self.h*.245,(z0+z1)/2),
                     (self.t*.9,self.t*.45,self.t*.9),"CYLINDER",radius=self.t*.45,height=self.t*.45,sections=10)
        # Two slope quads, tiled along the nave — a chevron shell double-backs when Y-clipped.
        rise = self.ridge_h - self.eave
        thick = self.t * .35
        left = [(-self.n-self.t, 0), (0, rise), (0, rise-thick), (-self.n-self.t, -thick)]
        right = [(0, rise), (self.n+self.t, 0), (self.n+self.t, -thick), (0, rise-thick)]
        ranges = [(self.front,c0),(c1,self.back)] if self.lantern else [(self.front,self.back)]
        for a,b in ranges:
            for slope in (left,right):
                self.tiles("nave_roof", slope, b-a, 0, self.eave, (a+b)/2)
            self.ashlar("ridge",(0,self.ridge_h,(a+b)/2),(self.t*.3,self.t*.38,b-a))
        for sign in (-1,1):
            poly=[(self.n*sign,self.aisle_h+self.h*.026),(self.outer*sign,self.aisle_h),
                  (self.outer*sign,self.aisle_h-self.t*.25),(self.n*sign,self.aisle_h+self.h*.026-self.t*.25)]
            for z0,z1 in ((start,c0),(c1,self.back)):
                self.tiles("aisle_roof",poly,z1-z0,z=(z1+z0)/2)
    def rose(self,x,y,z,r,angle=0,role="rose_tracery"):
        def point(u,v):return [x+u*math.cos(angle),y+v,z-u*math.sin(angle)]
        # The load-bearing outer roll, radial mullions, and outer foil band
        # occupy separate registers. Fine ornament does not repeat every spoke.
        rings=((r,self.t*.29),(r*.92,self.t*.09),(r*.68,self.t*.13),(r*.22,self.t*.15))
        for radius,thick in rings:
            self.rib(role,[point(radius*math.cos(a),radius*math.sin(a))
                          for a in np.linspace(0,2*math.pi,48,endpoint=False)],thick,True)
        petals=12 if self.variant=="rayonnant" else 10 if self.variant=="high-gothic" else 8
        for a in np.linspace(0,2*math.pi,petals,endpoint=False):
            radial=np.array([math.cos(a),math.sin(a)]); tangent=np.array([-math.sin(a),math.cos(a)])
            # Mullions meet the outer roll so coursed rings stay envelope-connected.
            self.rib(role,[point(*(radial*r*.22)),point(*(radial*r))],self.t*.14)
            if self.detail!="concept":
                # Foils sit between the spokes, never bisected by them.
                b=a+math.pi/petals
                radial=np.array([math.cos(b),math.sin(b)]); tangent=np.array([-math.sin(b),math.cos(b)])
                foil=cusped_loop(r*.115,r*.125,lobes=3,segments=24)
                self.rib(role,[point(*(radial*(r*.795+u)+tangent*v)) for u,v in foil],
                         self.t*.095,True)
        if self.detail!="concept":
            self.foil(role,x,y,z,r*.18,angle=angle,radius=self.t*.08)

    def wheel(self, x, y, z, r, angle, petals, glazed=True):
        """Flush bar tracery. Share chord beds across stone and removable glass."""
        pitch = math.tau / petals
        # Eight chords per petal, matching the surrounding spandrels. Fractional
        # stations lie ON a chord, so even narrow spoke ends have full bearing.
        def point(i, radius):
            k = math.floor(i)
            def vertex(j):
                a = j * pitch / 8
                return np.array([math.cos(a), math.sin(a)])
            return r * radius * ((1-i+k)*vertex(k) + (i-k)*vertex(k+1))

        def band(a, b, lo, hi, unit, depth):
            steps = [a, *range(math.floor(a)+1, math.ceil(b)), b]
            poly = [point(i, hi) for i in steps] + [point(i, lo) for i in reversed(steps)]
            if unit == 'light':
                if not glazed:
                    return
                self.profile('glazing', poly, self.t*.035, x,y,z,angle, light=a, register=lo)
            else:
                self.plate('rose_tracery', poly, self.t*depth, x,y,z,angle,
                           unit=unit, station=a, register=lo)

        if glazed:
            self.profile('glazing', [point(i,.17) for i in range(8*petals)],
                     self.t*.035, x,y,z,angle, light='eye')
        for i in range(0, 8*petals, 8):
            for lo, hi, name in ((.17,.23,'hub'), (.65,.70,'belt'), (.94,1,'rim')):
                band(i,i+8,lo,hi,name,1)
            band(i-.38,i+.38,.23,.65,'mullion',.81)
            band(i+.38,i+7.62,.23,.65,'light',0)
            # Bifurcate at the belt into paired shorter lights.
            for j in (i, i+4):
                band(j-.19,j+.19,.70,.94,'bar',.62)
                band(j+.19,j+3.81,.70,.94,'light',0)

    def rose_wall(self,x,bottom,z,width,height,angle=0, *, glazed=True):
        r=width*.35; cy=height*.57
        register_height=cy-r
        petals = {"early-english":8, "high-gothic":10, "rayonnant":12}[self.variant]
        pierced_register=bool(angle)
        # Four curved spandrels leave a true circular aperture through the wall.
        for i in range(4):
            a0=i*math.pi/2; a1=(i+1)*math.pi/2
            arc=np.array([[r*math.cos(a),cy+r*math.sin(a)] for a in np.linspace(a0,a1,2*petals+1)])
            register_bottom=register_height if pierced_register else 0
            corners=[[(width/2,cy),(width/2,height),(0,height)],
                     [(0,height),(-width/2,height),(-width/2,cy)],
                     [(-width/2,cy),(-width/2,register_bottom),(0,register_bottom)],
                     [(0,register_bottom),(width/2,register_bottom),(width/2,cy)]][i]
            if pierced_register and i==2:
                corners=corners[:-1]
            elif pierced_register and i==3:
                corners=corners[1:]
            self.plate("rose_surround",np.vstack((arc[::-1],corners)),self.t,x,bottom,z,angle)
        self.wheel(x,bottom+cy,z,r,angle,petals,glazed)
        normal=-1 if angle==0 or x<0 else 1
        for j in range(3 if self.detail!="concept" else 1):
            r_min, r_max = r*(1.01+j*.036), r*(1.048+j*.036)
            thick=self.t*.22
            offset=self.t*(.45+j*.23)*normal
            cx=x+math.sin(angle)*offset; cz=z+math.cos(angle)*offset
            # Chord ≤ course so a face-mounted roll is ashlars, not one 7 m ring.
            # The ring's own width adds to each facet's height near the sides.
            module=min(MAX_COURSE, MAX_STRETCHER)-(r_max-r_min)-.02
            facets=max(8, int(math.ceil(math.tau * r_max / module - 1e-9)))
            host=f"cathedral.rose_surround.{self.counts['rose_surround']:04d}"
            for i in range(facets):
                a0=math.tau*i/facets; a1=math.tau*(i+1)/facets
                samples=max(2, int(round((a1-a0)/(math.pi/12))))
                angs=np.linspace(a0, a1, samples+1)
                poly=[(r_max*math.cos(t), r_max*math.sin(t)) for t in angs]
                poly+=[(r_min*math.cos(t), r_min*math.sin(t)) for t in reversed(angs)]
                mesh=extrude_profile(poly, thick)
                if angle:
                    mesh.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,1,0]))
                mesh.apply_translation([cx, bottom+cy, cz])
                self.mesh("rose_surround", mesh, construction="ashlar running bond",
                          unit="radial_ashlar", course=j, facet=i, host_id=host)
        if pierced_register:
            # The lower transept register is cut through the wall, with two
            # paired lights and continuous masonry at their sill and lintel.
            window_bottom=bottom+self.t*.72
            window_height=register_height-self.t*.76
            for side in (-1,1):
                offset=side*width*.25
                self.window("transept",x+offset*math.cos(angle),window_bottom,
                            z-offset*math.sin(angle),width*.43,window_height,self.t*.85,angle,lights=2,
                            register="transept_lower")
            for offset,jamb_width in ((-width*.477,width*.046),(0,width*.07),(width*.477,width*.046)):
                self.plate("wall_spandrel",[(offset-jamb_width/2,0),(offset+jamb_width/2,0),
                             (offset+jamb_width/2,register_height),(offset-jamb_width/2,register_height)],
                             self.t,x,bottom,z,angle)
            self.plate("wall_spandrel",[(-width/2,0),(width/2,0),
                         (width/2,self.t*.74),(-width/2,self.t*.74)],self.t,x,bottom,z,angle)
        for offset,scale in ((0,1.0),(register_height,.80),(height,1.20)):
            self.course("facade_mullion",x,bottom+offset-self.t*.08,z,width*1.04,
                        self.t*.43*scale,self.t*(1.6 if offset==height else 1.35),angle,normal)
        # Recessed panel borders give the facade a legible stone frame.
        for side in (-1,1):
            self.plate("facade_mullion",[(side*width*.46-self.t*.11,0),(side*width*.46-self.t*.11,height),
                         (side*width*.46+self.t*.11,height),(side*width*.46+self.t*.11,0)],self.t*1.3,
                         x,bottom,z,angle)

    def west_orders(self, z, width, height, opening_id):
        """Three recessed orders, with shared beds and a single key across each apex."""
        half = width / 2
        rise = min(height / 2, half * 1.58)
        spring = height - rise
        rear = self.front - self.t / 2
        # Use identical stations on both sides of each order boundary. Unlike
        # horizontal profile clipping, every joint runs through the ring.
        n = max(self.segments, math.ceil(max(half, rise) * math.pi / .82))
        rings = [pointed_arc(half - d*self.t, rise - d*self.t, n) + [0, spring]
                 for d in (0, .32, .65, 1.04)]
        for order, (outer, inner) in enumerate(zip(rings, rings[1:])):
            front = z - self.t * (1.025 - order * .37)
            tags = dict(opening_id=opening_id, order=order, construction='ordered archivolt')
            # Stagger the vertical stacks; the proud impost unites the spring line.
            band = self.t * .42
            count = math.ceil((spring - 2*band) / .46)
            beds = list(np.linspace(band, spring-band, count+1))
            if order % 2:
                beds = [band, *((a+b)/2 for a, b in zip(beds, beds[1:])), spring-band]
            beds = [0, *beds, spring]
            for side in (-1, 1):
                for j, (lo, hi) in enumerate(zip(beds, beds[1:])):
                    unit = 'base' if j == 0 else 'impost' if hi == spring else 'jamb'
                    face = front - self.t * (.24 if unit != 'jamb' else 0)
                    self.add('west_portal', (side * abs(outer[0,0]+inner[0,0])/2,
                             self.b+(lo+hi)/2, (face+rear)/2),
                             (inner[0,0]-outer[0,0], hi-lo, rear-face),
                             unit=unit, course=j, side=side, **tags)
            stations = [i for i in range(2*n+1) if i != n]
            for j, (a, b) in enumerate(zip(stations, stations[1:])):
                key = a < n < b
                face = front - self.t * (.35 if key else .06*(j%2))
                polygon = np.vstack((outer[a:b+1], inner[a:b+1][::-1]))
                stone = _profile_mesh(polygon, rear-face, z=(face+rear)/2, y=self.b)
                self.mesh('west_portal', stone, unit='keystone' if key else 'voussoir',
                          stone=j, **tags)

    def portal(self,x,z,width,height,role="west_portal",angle=0,wall_face=0.0,gable_top=None):
        """``wall_face``: outward offset of the host wall's face from ``x, z``."""
        layers=3
        normal=-1 if angle==0 or x<0 else 1
        opening_id=f"{role}:{_r(x)}:{_r(z)}:{_r(angle)}"
        central = angle == 0 and x == 0
        if central:
            self.west_orders(z, width, height, opening_id)
            width_i, height_i = width - 2.08*self.t, height - 1.04*self.t
        else:
            for i in range(layers):
                width_i=width*(1-i*.050);height_i=height-i*self.t*.34
                offset=(layers-1-i)*self.t*.28*normal
                px=x+math.sin(angle)*offset;pz=z+math.cos(angle)*offset
                substantial=i%2==0
                section=self.t*(.32 if substantial else .15)
                member_depth=self.t*(.93 if substantial else .50)
                self.arch(role,px,self.b,pz,width_i,height_i,member_depth,section,angle,
                          section="chamfered_roll" if substantial else "fillet",
                          opening_id=opening_id)
        if self.detail!="concept" or (central and self.royal):
            rise=min(height_i*.50,width_i*.79);spring=height_i-rise
            if central:
                spring = height - min(height*.50, width*.79)
                rise = height_i - spring
            panel=pointed_arc(width_i/2 if central else width_i/2-self.t*.25,
                              rise,self.segments)+[0,spring]
            inner=self.pierced_tympanum(panel,[0,spring+rise*.40],width_i*.30,rise*.38,
                                       self.t*.42,x,self.b,z,angle)
            offset=self.t*.25*normal
            self.rib("window_tracery",[[x+u*math.cos(angle)+math.sin(angle)*offset,self.b+v,
                      z-u*math.sin(angle)+math.cos(angle)*offset] for u,v in inner],self.t*.105,True)
            # A blind, recessed trefoil: tympana are carved stone, not glass.
            back=-self.t*.12*normal
            self.plate("portal_gable",inner,self.t*.3,x+math.sin(angle)*back,self.b,
                       z+math.cos(angle)*back,angle,register="tympanum_field")
        # Two rakes; a chevron double-backs when Y-clipped and would seal the portal.
        normal=-1 if angle==0 or x<0 else 1
        # Rakes bed into the wall face rather than standing proud of it.
        front=(layers-1)*self.t*.28+self.t*.465
        gable_depth=front-wall_face+self.t*.1
        seat=(wall_face-self.t*.1+gable_depth/2)*normal
        gx=x+math.sin(angle)*seat
        gz=z+math.cos(angle)*seat
        # Bold rakes (a wimperg) bedded on the wall, crowned by a finial.
        outer_w, inner_w = width*.70, width*.60
        finial=self.t*1.1 if self.detail=="presentation" else 0.0
        y0=height*.61
        y_outer=height*1.19 if gable_top is None else min(height*1.19,gable_top-self.b-finial)
        y_inner=y_outer-height*.12
        self.plate("portal_gable", [(-outer_w, y0), (0, y_outer), (0, y_inner), (-inner_w, y0)],
                   gable_depth, gx, self.b, gz, angle)
        self.plate("portal_gable", [(0, y_outer), (outer_w, y0), (inner_w, y0), (0, y_inner)],
                   gable_depth, gx, self.b, gz, angle)
        if self.detail=="presentation":
            self.profiled_prism("finial",gx,self.b+y_outer-self.t*.1,gz,self.t*.42,self.t*.42,self.t*1.1,
                                ((0,.6),(.18,1),(.42,.55),(1,.1)),round_section=True)
            # Each rake lands on a small pinnacle stop rather than in mid-air.
            for sign in (-1,1):
                u=sign*(outer_w+inner_w)/2
                self.profiled_prism("finial",gx+u*math.cos(angle),self.b+y0-self.t*.55,gz-u*math.sin(angle),
                                    self.t*.5,self.t*.5,self.t*1.6,
                                    ((0,.8),(.3,1),(.5,.7),(1,.12)),round_section=True)

    def tower(self,x,z):
        tw=self.w*.184; td=self.w*.193
        # Early English towers still clear the nave ridge before their caps.
        top=self.h*(.69 if self.variant=="early-english" else 1-self.spire_ratio)
        bottom=self.b
        elevations=[bottom,self.h*.25,self.h*.45]
        if self.variant!="early-english": elevations.append(top-self.h*.13)
        elevations.append(top)
        for level,(lo,hi) in enumerate(zip(elevations,elevations[1:])):
            for dx in (-1,1):
                for dz in (-1,1):
                    self.stack_member("tower_shaft",x+dx*tw*.44,lo,z+dz*td*.44,
                             self.t*.95,self.t*.95,hi-lo)
            # Windows stop under the frieze, so their pointed heads stay whole.
            head=hi-(self.h*.037+self.t*.2 if self.detail!="concept" else self.t*.9)
            belfry=level>=2
            lights=(3 if self.variant=="rayonnant" else 2) if belfry else 2 if level else 1
            for side in (-1,1):
                if (self.orgue or self.soufflet) and level==1 and side==-1:
                    self.window('nave_arcade',x,lo,z-td*.5,tw*.79,hi-lo,self.t*.8,glazed=False)
                elif level==0 and side==-1:
                    # The tower's entrance remains a doorway, set in solid wall.
                    self.portal_infill(x,z-td*.5,tw*.72,self.h*.145,tw*.5,self.h*.184,depth=self.t*.8)
                    self.ashlar("wall_spandrel",(x,(self.h*.184+hi)/2,z-td*.5),
                                (tw*.79,hi-self.h*.184,self.t*.8))
                elif level==0:
                    # At ground level the inner face opens into the aisle.
                    self.window("west_tower",x,lo+self.t,z+side*td*.5,tw*.79,head-lo-self.t,self.t*.8,
                                lights=1,glazed=False,tower_x=x)
                    self.ashlar("wall_spandrel",(x,(head+hi)/2,z+side*td*.5),(tw*.79,hi-head,self.t*.8))
                else:
                    self.tower_face("west_tower",x,z+side*td*.5,0,tw*.79,lo,head,hi,
                                    .64 if belfry else .52,.06 if belfry else .16,lights,tower_x=x)
                # Lower stages are mostly wall; only the belfry opens wide.
                if (self.pardon or self.sacre or self.airain or self.carriere or self.loge or self.pontcharite or self.cierges) and x>0 and side==1 and level==1:
                    self.window('nave_arcade',x+tw*.5,lo,z,td*.79,hi-lo,self.t*.8,math.pi/2,glazed=False)
                    continue
                self.tower_face("tower_lancet",x+side*tw*.5,z,math.pi/2,td*.79,lo,head,hi,
                                .64 if belfry else .52 if level else .30,
                                .06 if belfry else .16 if level else .42,lights)
            if self.detail!="concept":
                # Small blind arcades below each cornice establish a second
                # scale of detail against the tall principal lancets.
                self.ashlar("tower_cornice",(x,hi-self.h*.037,z),
                         (tw*1.03,self.t*.25,td*1.03))
                for angle in (0,math.pi/2):
                    for side in (-1,1):
                        for j in range(3):
                            u=(j-1)*tw*.27
                            self.arch("facade_gallery",x+(side*tw*.515 if angle else u),
                                      hi-self.h*.037,z+(-u if angle else side*td*.515),
                                      tw*.24,self.h*.033,self.t*.30,self.t*.105,angle)
            for j in range(3):
                self.ashlar("tower_cornice",(x,hi-self.t*.12+j*self.t*.16,z),
                         (tw+self.t*(.2+j*.13),self.t*.15,td+self.t*(.2+j*.13)))
        spire_height=self.h*(.075 if self.variant=="early-english" else self.spire_ratio)-self.t
        crown_height=min(self.h*.046,spire_height*.22)
        # One base cornice anchors the gabled shoulder; its upper courses are
        # receding pointed face panels instead of shelves beneath a pyramid.
        self.profiled_prism("tower_cornice",x,top,z,tw*1.09,td*1.09,self.t*.50)
        for dx in (-1,1):
            for dz in (-1,1):
                self.molded_shaft("tower_shaft",x+dx*tw*.43,top,z+dz*td*.43,
                                  crown_height+self.t*.35,self.t*.30)
        capped=self.variant=="early-english"
        if self.parousia:
            from .parousia import lattice
            lattice(self,x,z)
        elif self.openwork:
            from .stone_lace import needle
            needle(self, x, z)
        else:
            # A short Early English cap is a plain octagon; gabled shoulders only
            # read on a tall spire and splay into a starfish on a low one.
            # The plain cap sits directly on its base cornice.
            cap_base=top+self.t*.45 if capped else top+crown_height
            self.spire(x,cap_base,z,tw*.80,spire_height-(cap_base-top),
                       shoulder=None if capped else
                       {"bottom":top+self.t*.09,"eave":top+crown_height*.88,"width":tw,"depth":td})
        for dx in (-1,1):
            for dz in (-1,1):
                self.spire(x+dx*tw*.45,top+crown_height*.43,z+dz*td*.45,
                           self.t*1.47,self.h*.096,"pinnacle")
        for dx,dz in (() if capped or self.openwork else ((-1,0),(1,0),(0,-1),(0,1))):
            self.molded_shaft("tower_shaft",x+dx*tw*.32,top,z+dz*td*.32,
                              crown_height*.90,self.t*.19)
            self.spire(x+dx*tw*.32,top+crown_height*.90,z+dz*td*.32,
                       self.t*.82,self.h*.055,"pinnacle")
        self.portal(x,z-td*.5-self.t*.7,tw*.72,self.h*.145,wall_face=-self.t*.3)

    def tower_face(self,role,x,z,angle,face,lo,head,hi,frac,sill,lights,**params):
        """One tower face: a centered lancet bay set in solid coursed wall."""
        bottom=lo+self.t+(head-lo-self.t)*sill
        width=face*frac
        self.window(role,x,bottom,z,width,head-bottom,self.t*.8,angle,lights=lights,**params)
        half=face/2;inner=width/2
        panels=[(-half,-inner,lo,hi),(inner,half,lo,hi),(-inner,inner,lo,bottom),(-inner,inner,head,hi)]
        for u0,u1,y0,y1 in panels:
            if u1-u0>MIN_STONE and y1-y0>MIN_STONE:
                self.plate("wall_spandrel",[(u0,y0),(u1,y0),(u1,y1),(u0,y1)],self.t*.8,x,0,z,angle)

    def west(self):
        z=self.front; top=self.h*.44
        for x in (-self.w*.253,self.w*.253):self.tower(x,z+self.w*.097)
        self.portal(0,z-self.t,self.n*1.23,self.h*.182,wall_face=-self.t*.5)
        if self.royal:
            from .royal_portal import carve
            carve(self)
        if self.westwork:
            from .westwork import tribunes
            tribunes(self)
        # The central portal has open flanks tied into the tower plinths.
        portal_top=self.h*.19
        self.portal_infill(0,z,self.n*1.23,self.h*.182,self.n,portal_top)
        self.rose_wall(0,portal_top,z,self.n*2,top-portal_top)
        for i in range(9):
            self.arch("facade_gallery",(i-4)*self.n*.215,top-self.t*.5,z-self.t*.7,
                      self.n*.20,self.h*.048,self.t*.5,self.t*.12)
        gable_bottom=top+self.h*.052
        # The gallery is a blind arcade: a wall behind it closes the nave end.
        self.ashlar("wall_spandrel",(0,(top+gable_bottom)/2,z+self.t*.1),
                    (self.n*2,gable_bottom-top+self.t*.2,self.t*.8))
        # A screen gable rises above the ridge, at least as steep as the roof,
        # so it reads as Gothic rather than as a low classical pediment.
        apex=self.ridge_h+self.h*.04
        self.plate("facade_gable",[(-self.n-self.t,0),(0,apex-gable_bottom),(self.n+self.t,0)],self.t,0,gable_bottom,z)
        self.rib("ridge",[[-self.n-self.t,gable_bottom,z-self.t*.6],[0,apex,z-self.t*.6],
                         [self.n+self.t,gable_bottom,z-self.t*.6]],self.t*.18)
        if self.detail!="concept":self.rose(0,gable_bottom+(apex-gable_bottom)*.33,z-self.t*.6,self.n*.19)

    def crossing_frame(self, width, soffit):
        """Four independent pointed orders and a contracting square curb."""
        t = self.t
        radius, depth = 6*t, 1.6*t
        spring, bed = self.h*.29, self.h*.428
        cap = .6*t
        for sx in (-1,1):
            for sz in (-1,1):
                x, z = sx*radius, self.cross+sz*radius
                for y, size, unit in [(self.b,3.4*t,'foot'), (spring-cap,3.4*t,'impost')]:
                    self.add('pier_capital',(x,y+cap/2,z),(size,cap,size),register=unit)
                self.stack_member('nave_pier',x,self.b+cap,z,2.6*t,2.6*t,
                                  spring-self.b-2*cap,'CYLINDER',sections=12,register='cross_drum')
                self.stack_member('crossing_lantern',x,spring,z,depth,depth,bed-spring,
                                  register='quoin')

        half = radius-depth/2
        rise = (bed-spring)*.91
        steps = math.ceil(3*rise/MAX_COURSE)
        ring = min(.84*t,MAX_COURSE*.52)
        outer = pointed_arc(half,rise,steps)
        inner = pointed_arc(half-ring,rise-ring,steps)
        for face in range(4):
            turn = trimesh.transformations.rotation_matrix(face*math.pi/2,[0,1,0])
            turn[:3,3] = [0,spring,self.cross]

            def stone(profile, unit):
                mesh = extrude_profile(profile,depth)
                mesh.apply_translation([0,0,radius])
                mesh.apply_transform(turn)
                self.mesh('nave_arcade',mesh,register='cross_order',face=face,unit=unit)

            for j in range(2*steps):
                if j == steps:
                    continue
                k = j+2 if j == steps-1 else j+1
                stone(np.vstack((outer[j:k+1],inner[j:k+1][::-1])),
                      'key' if k-j==2 else 'voussoir')
            for side in (-1,1):
                cheek = np.array([*outer[:steps+1],(0,bed-spring),(-half,bed-spring)])
                for profile,_ in iter_profile_pieces(cheek*[side,1],depth):
                    stone(profile,'spandrel')

        # Alternate through stones at each corner. The last course carries
        # the full perimeter of the narrower tambour, not just its corners.
        count = max(5,math.ceil((soffit-bed)/MAX_COURSE))
        height = (soffit-bed)/count
        for i,r in enumerate(np.linspace(radius,width/2-depth/2,count)):
            y = bed+(i+.5)*height
            for sign in (-1,1):
                lap = depth if i%2 else -depth
                self.ashlar('crossing_lantern',(sign*r,y,self.cross),
                            (depth,height,2*r+lap),register='curb')
                self.ashlar('crossing_lantern',(0,y,self.cross+sign*r),
                            (2*r-lap,height,depth),register='curb')

    def transept(self):
        if self.synod:
            from .synod import extend
            extend(self)
        span=self.w*.49
        for sign in (-1,1):
            x=span*sign
            # The doorway is sized so its full wimperg clears the lights above.
            finial=self.t*1.1 if self.detail=="presentation" else 0.0
            door=min(self.h*.17,(self.h*.19+self.t*.5-self.b-finial)/1.19)
            self.portal(x,self.cross,self.cross_width*.59,door,"west_portal",math.pi/2,
                        wall_face=self.t*.5)
            if (self.song_school or self.epure) and sign < 0:
                from .song_school import doorway
                doorway(self,x)
            else:
                self.rose_wall(x,self.h*.19,self.cross,self.cross_width,self.h*.245,math.pi/2)
            # Masonry flanks join the entrance, rose registers and outer piers.
            self.portal_infill(x,self.cross,self.cross_width*.59,door,
                               self.cross_width/2,self.h*.19,math.pi/2)
            for z in (self.cross-self.cross_width/2,self.cross+self.cross_width/2):
                self.ashlar("transept",(x,(self.b+self.eave)/2,z),
                            (self.t*1.18*1.34,self.eave-self.b,self.t*1.65*1.34))
                self.transept_side(sign,z,span)
            # The gable stands a coping's height proud of the roof slopes.
            proud=self.t*.7
            self.plate("facade_gable",[(-self.cross_width/2,0),(0,self.ridge_h-self.eave+proud),
                         (self.cross_width/2,0)],self.t,x,self.eave,self.cross,math.pi/2)
            self.rib("ridge",[[x+sign*self.t*.62,self.eave,self.cross-self.cross_width/2],
                     [x+sign*self.t*.62,self.ridge_h+proud,self.cross],
                     [x+sign*self.t*.62,self.eave,self.cross+self.cross_width/2]],self.t*.17)
            if self.detail!="concept":
                for j in (-1,0,1):
                    self.arch("facade_gallery",x+sign*self.t*.5,self.eave+self.t*.2,
                              self.cross+j*self.cross_width*.23,self.cross_width*.19,
                              self.h*(.072 if j==0 else .047),self.t*.3,self.t*.16,math.pi/2)
        rise = self.ridge_h - self.eave
        thick = self.t * .3
        left = [(-self.cross_width/2, 0), (0, rise), (0, rise-thick), (-self.cross_width/2, -thick)]
        right = [(0, rise), (self.cross_width/2, 0), (self.cross_width/2, -thick), (0, rise-thick)]
        if self.lantern:
            from .lucerna import crossing
            for a,b in [(-span,-self.n),(13.2,span)]:
                for slope in (left,right):
                    self.tiles('transept_roof',slope,b-a,(a+b)/2,self.eave,self.cross,math.pi/2)
            crossing(self)
            return
        self.tiles("transept_roof", left, span*2, y=self.eave, z=self.cross, angle=math.pi/2)
        self.tiles("transept_roof", right, span*2, y=self.eave, z=self.cross, angle=math.pi/2)
        # A slim crossing lantern gives a third, secondary skyline accent.
        # Early English carries its dominant spire on a broader tower.
        width=self.n*(1.05 if self.variant=="early-english" else .72)
        hi=self.h*(.73 if self.variant=="early-english" else .70)
        # A solid tambour seats the lantern below the lowest roof valley.
        valley=self.ridge_h-(width/2)*(self.ridge_h-self.eave)/(self.cross_width/2)
        lo=self.ridge_h+self.t*.5
        if self.framed:
            self.crossing_frame(width,valley-self.t*.3)
        self.ashlar("crossing_lantern",(0,(valley-self.t*.3+lo)/2,self.cross),
                    (width,lo-valley+self.t*.3,width))
        self.ashlar("tower_cornice",(0,lo-self.t*.15,self.cross),(width+self.t*.4,self.t*.3,width+self.t*.4))
        for angle in (0,math.pi/2):
            for sign in (-1,1):
                fx,fz=(sign*width*.5 if angle else 0),self.cross+(0 if angle else sign*width*.5)
                if self.variant=="early-english":
                    # A broad crossing tower: paired lights set in masonry.
                    self.tower_face("crossing_lantern",fx,fz,angle,width,lo,hi-self.t*.3,hi,
                                    .62,.0,2)
                else:
                    self.window("crossing_lantern",fx,lo,fz,width,hi-lo,self.t*.55,angle)
        self.ashlar("tower_cornice",(0,hi,self.cross),(width*1.14,self.t*.35,width*1.14))
        self.spire(0,hi,self.cross,width*(1.0 if self.variant=="early-english" else 1.1),
                   self.h*(.27 if self.variant=="early-english" else .14))

    def transept_side(self,sign,z,span):
        """An arm's flank: aisle-height lights outside the aisle, a solid
        triforium band, and clerestory lights on the nave's bay rhythm."""
        pitch=(self.cross-self.cross_width/2-self.front-self.w*.20)/self.bays
        face=span-self.t*1.18*.67
        sill=self.b+self.h*.036; low_top=sill+self.aisle_h*.77
        upper=self.h*.285

        def bays(u0,u1,bottom,height,lights):
            count=max(1,int(round((u1-u0)/pitch)))
            bay=(u1-u0)/count
            for k in range(count):
                u=u0+bay*(k+.5)
                self.window("transept",sign*u,bottom,z,bay*.86,height,self.t,lights=lights)
            for k in range(count+1):
                u=u0+bay*k
                lo,hi=(u-bay*.07,u+bay*.07)
                lo,hi=max(lo,u0),min(hi,u1)
                if hi-lo>MIN_STONE:
                    self.ashlar("wall_spandrel",(sign*(lo+hi)/2,bottom+height/2,z),(hi-lo,height,self.t))
        # Below the aisle roof the arm is interior; only its outer reach is lit.
        bays(self.outer,face,sill,low_top-sill,1 if self.variant=="early-english" else 2)
        panels = [(self.n,self.outer,self.b)]
        if self.reliquary and z > self.cross:
            panels = [(self.n,7.2,self.b),(7.2,9,self.b+2.6),(9,self.outer,self.b)]
        for left,right,bottom in panels:
            self.ashlar("wall_spandrel",(sign*(left+right)/2,(bottom+low_top)/2,z),
                        (right-left,low_top-bottom,self.t))
        self.ashlar("aisle_dado",(sign*(self.outer+face)/2,(self.b+sill)/2,z),
                    (face-self.outer,sill-self.b,self.t*.8))
        self.ashlar("wall_spandrel",(sign*(self.n+face)/2,(low_top+upper)/2,z),
                    (face-self.n,upper-low_top,self.t))
        bays(self.n,face,upper,self.eave-upper-self.h*.02,3 if self.variant=="rayonnant" else 2)
        self.ashlar("wall_spandrel",(sign*(self.n+face)/2,self.eave-self.h*.01,z),
                    (face-self.n,self.h*.02,self.t))
        self.course("facade_mullion",sign*(self.n+face)/2,self.eave-self.t*.08,z,face-self.n,
                    self.t*.38,self.t*1.3,normal=1 if z>self.cross else -1)
        self.course("facade_mullion",sign*(self.n+face)/2,upper-self.t*.08,z,face-self.n,
                    self.t*.40,self.t*1.3,normal=1 if z>self.cross else -1)

    def hemicycle_arcade(self, angles):
        """Continue the choir spring line under the polygonal clerestory."""
        spring = self.b + self.h*.158
        # End piers belong to the longitudinal arcade. Intermediate drums
        # stop at the abacus soffit, not inside the capital.
        for i, a in enumerate(angles[1:-1], 1):
            x, z = self.n*math.cos(a), self.back+self.n*math.sin(a)
            seat = self.t*.5
            self.stack_member('apse_pier', x, self.b+seat, z, self.t*1.6, self.t*1.6,
                              spring-self.b-2*seat, 'CYLINDER', radius=self.t*.8,
                              sections=12, register='choir_drum', station=i)
            for y, part in [(self.b,'base'), (spring-seat,'abacus')]:
                self.add('pier_capital', (x,y+seat/2,z), (self.t*2.3,seat,self.t*2.3),
                         register='choir_'+part, station=i)

        half = math.pi/(2*self.apse_sides)
        span = self.n*math.sin(half)
        bed = self.aisle_h-spring
        rise = min(bed*.8, span*1.42)
        ring = min(self.t*.64, rise*.32)
        steps = max(5, math.ceil(2*rise/MAX_COURSE))
        outer = pointed_arc(span, rise, steps)
        inner = pointed_arc(span-ring, rise-ring, steps)
        depth = self.t*.8
        radius = self.n*math.cos(half)
        for bay, (a,b) in enumerate(zip(angles,angles[1:])):
            mid = (a+b)/2
            turn = trimesh.transformations.rotation_matrix(math.pi/2-mid, [0,1,0])
            turn[:3,3] = [radius*math.cos(mid), spring, self.back+radius*math.sin(mid)]

            def stone(profile, unit):
                mesh = extrude_profile(profile, depth)
                # Mitre both ends on radial planes, including the skewbacks.
                v = mesh.vertices
                ends = np.isclose(abs(v[:,0]), span)
                v[ends,0] *= 1+v[ends,2]/radius
                mesh.apply_transform(turn)
                self.mesh('nave_arcade', mesh, register='choir_head', bay=bay, unit=unit)

            for j in range(2*steps):
                if j == steps:
                    continue
                k = j+2 if j == steps-1 else j+1
                stone(np.vstack((outer[j:k+1],inner[j:k+1][::-1])),
                      'keystone' if k-j == 2 else 'voussoir')
            for side in (-1,1):
                cheek = [*outer[:steps+1], (0,bed), (-span,bed)]
                for profile, _ in iter_profile_pieces(np.array(cheek)*[side,1], depth,
                                                       math.pi/2-mid):
                    stone(profile, 'haunch')

    def apse(self):
        radius=self.outer
        angles=np.linspace(0,math.pi,self.apse_sides+1)
        self.hemicycle_arcade(angles)
        window_bottom=self.b+self.h*.04
        window_top=self.aisle_h-self.t*.22
        roof_edge=self.aisle_h+self.t*.52
        for bay,(a0,a1) in enumerate(zip(angles,angles[1:])):
            mid=(a0+a1)/2
            r=radius*math.cos((a1-a0)/2);width=2*radius*math.sin((a1-a0)/2)
            # Local facade horizontal vector is tangent to the apse.
            angle=math.pi/2-mid
            x=r*math.cos(mid);z=self.back+r*math.sin(mid)
            if self.chapels and (bay-self.apse_sides//2)%2 == 0:
                from .radiant import chapel
                chapel(self, bay, x, z, angle, width)
                continue
            self.window("apse_window",x,window_bottom,z,width*.80,window_top-window_bottom,self.t*.86,angle,
                        register="apse_facet")
            self.plate("wall_spandrel",[(-width/2,self.b),(width/2,self.b),
                         (width/2,window_bottom),(-width/2,window_bottom)],self.t,x,0,z,angle)
            for side in (-1,1):
                lo,hi=sorted((side*width*.40,side*width*.5))
                self.plate("wall_spandrel",[(lo,window_bottom),(hi,window_bottom),
                             (hi,self.aisle_h),(lo,self.aisle_h)],self.t,x,0,z,angle)
            self.plate("wall_spandrel",[(-width/2,window_top),(width/2,window_top),
                         (width/2,self.aisle_h+self.t*.04),(-width/2,self.aisle_h+self.t*.04)],
                         self.t,x,0,z,angle)
            for bottom,height,projection in ((self.b,self.t*.38,self.t*1.3),
                    (window_bottom-self.t*.23,self.t*.29,self.t*1.20),
                    (self.aisle_h,self.t*.55,self.t*1.62)):
                self.course("facade_mullion",x,bottom,z,width+self.t*.24,height,projection,angle)
        # Radiating buttresses stand just proud of each interior apse corner
        # and fly to the hemicycle, matching the straight choir bays. The end
        # corners are left to the last choir buttresses beside them.
        pier_top=self.h*.29
        for a in angles[1:-1]:
            reach=radius+self.t*1.0
            x=reach*math.cos(a);z=self.back+reach*math.sin(a)
            self.pier(x,z,self.b,pier_top-self.b,"apse_pier",self.t*.9)
            self.profiled_prism("buttress_cap",x,pier_top,z,self.t*2.2,self.t*2.2,self.t*.6,
                                ((0,.75),(.4,1),(1,.85)))
            self.spire(x,pier_top+self.t*.6,z,self.t*1.5,self.h*.092,"pinnacle")
            self.radial_flyer(a,reach,pier_top)
        # A chevet: the low ring is the ambulatory under a lean-to, and an
        # upper hemicycle on the nave wall line carries the clerestory round
        # the east end under a half-cone that continues the nave roof.
        amb_in=self.aisle_h+self.h*.026
        upper_sill=self.h*.285
        head=self.eave-self.h*.02
        lights=3 if self.variant=="rayonnant" else 2
        for i,(a0,a1) in enumerate(zip(angles,angles[1:])):
            mid=(a0+a1)/2;half=(a1-a0)/2
            self.slate_facet("apse_roof",
                [self.n*math.cos(a0),amb_in,self.back+self.n*math.sin(a0)],
                [self.n*math.cos(a1),amb_in,self.back+self.n*math.sin(a1)],
                [radius*math.cos(a0),roof_edge,self.back+radius*math.sin(a0)],
                [radius*math.cos(a1),roof_edge,self.back+radius*math.sin(a1)],self.t*.3,i)
            width=2*self.n*math.sin(half);r=self.n*math.cos(half)
            angle=math.pi/2-mid
            x=r*math.cos(mid);z=self.back+r*math.sin(mid)
            self.plate("wall_spandrel",[(-width/2,self.aisle_h),(width/2,self.aisle_h),
                         (width/2,upper_sill-self.t),(-width/2,upper_sill-self.t)],self.t*.8,x,0,z,angle)
            self.tower_face("apse_window",x,z,angle,width,upper_sill-self.t,head,self.eave,.86,0,lights,
                            register="hemicycle")
            self.course("facade_mullion",x,self.eave-self.t*.08,z,width+self.t*.24,self.t*.38,self.t*1.3,angle)
            self.slate_facet("apse_roof",[0,self.ridge_h,self.back],[0,self.ridge_h,self.back],
                [(self.n+self.t)*math.cos(a0),self.eave,self.back+(self.n+self.t)*math.sin(a0)],
                [(self.n+self.t)*math.cos(a1),self.eave,self.back+(self.n+self.t)*math.sin(a1)],
                self.t*.35,i)
        for a in angles[1:-1]:
            self.stack_member("apse_pier",self.n*math.cos(a),self.aisle_h,self.back+self.n*math.sin(a),
                              self.t*.9,self.t*.9,self.eave-self.aisle_h,"CYLINDER",radius=self.t*.45,
                              sections=8,register="hemicycle_shaft")
            # Explicit, shallow hip rolls survive hidden-line feature thresholds.
            reach=self.n+self.t
            self.rib("roof_seam",[[reach*.03*math.cos(a),self.ridge_h-(self.ridge_h-self.eave)*.03+self.t*.025,
                                   self.back+reach*.03*math.sin(a)],
                                  [reach*math.cos(a),self.eave+self.t*.025,self.back+reach*math.sin(a)]],
                     self.t*.065,register="apse_hip")
        self.rib("roof_seam",[[radius*math.cos(a),roof_edge+self.t*.03,self.back+radius*math.sin(a)]
                              for a in angles],self.t*.075,register="apse_eave")
        # The hemicycle vault: half-ribs from each pier to one boss.
        spring=self.b+self.h*.158;crown=spring+self.h*.245
        for a in angles:
            self.rib("vault_rib",[[self.n*(1-u)*math.cos(a),spring+(crown-spring)*math.sin(math.pi/2*u)**.78,
                                   self.back+self.n*(1-u)*math.sin(a)]
                                  for u in np.linspace(0,.97,self.segments+1)],self.t*.19,register="hemicycle")

    def radial_flyer(self,a,reach,pier_top):
        """One flying buttress from a chevet pier to the hemicycle wall."""
        us=np.linspace(0,1,self.segments+1)
        start=np.array([self.n+self.t*.45,self.eave-self.h*.03])
        end=np.array([reach-self.t*.8,pier_top+self.t*.9])
        thickness=self.t*.56+self.h*.0015
        end_depth=self.h*.025+self.t*.35
        top=start+(end-start)*us[:,None]
        lower=top.copy();lower[:,1]-=end_depth-(end_depth-thickness)*np.sin(us*math.pi)
        side=1 if math.cos(a)>=0 else -1
        # Stones are cut once for the canonical side and reused mirrored, so
        # the pair matches exactly instead of differing by float noise.
        poly=np.vstack((top,lower[::-1]));depth=self.t*.61
        canonical=-(a if side>0 else math.pi-a)
        host=f"cathedral.flying_buttress.{self.counts['flying_buttress']:04d}"
        for piece,course in iter_fitted_profile_pieces(poly,depth,canonical):
            mesh=extrude_profile(piece,depth)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(canonical,[0,1,0]))
            mesh.apply_translation([0,0,self.back])
            if side<0:
                # An exact reflection of the canonical stone, not a re-rotation.
                mesh.vertices[:,0]*=-1;mesh.invert()
            self.mesh("flying_buttress",mesh,side=side,register="chevet",
                      construction="ashlar running bond",unit="profile_course",course=course,
                      host_id=host)
        coping=top.copy();coping[:,1]+=self.t*.24
        self.plate("buttress_cap",np.vstack((coping,top[::-1])),self.t*.88,0,0,self.back,-a,
                   register="flying_coping")

    def slate_facet(self,role,in_a,in_b,out_a,out_b,thick,facet):
        """Course one roof facet in eave-parallel slates, alternate courses
        broken half a stone, each stone a convex cubit-scale hull."""
        host=f"cathedral.{role}.{self.counts[role]:04d}"
        top=[np.asarray(p,dtype=float) for p in (in_a,in_b,out_a,out_b)]
        low=[p-[0,thick,0] for p in top]

        def at(surface,f,s):
            inner=surface[0]+(surface[1]-surface[0])*s
            outer=surface[2]+(surface[3]-surface[2])*s
            return inner+(outer-inner)*f
        rise=abs(float(top[0][1]-top[2][1]))
        run=float(np.linalg.norm(((top[2]+top[3])/2-(top[0]+top[1])/2)[[0,2]]))
        # Course rise plus slate thickness must stay within one course height,
        # and a shallow facet still needs courses no deeper than a stone.
        rings=max(1,int(math.ceil(rise/(MAX_COURSE*.95-thick))),
                  int(math.ceil(run/(MAX_STRETCHER*.6))))
        for ring in range(rings):
            f0,f1=ring/rings,(ring+1)/rings
            chord=float(np.linalg.norm(at(top,f1,1)-at(top,f1,0)))
            count=max(1,int(math.ceil(chord/(MAX_STRETCHER*.6))))
            while True:
                cuts=sorted({0.0,1.0,*[min(1.0,max(0.0,(k+.5*(ring%2))/count)) for k in range(1,count+1)]})
                stones=[]
                for s0,s1 in zip(cuts,cuts[1:]):
                    if s1-s0<1e-6: continue
                    pts=[at(surface,f,s) for surface in (top,low) for f in (f0,f1) for s in (s0,s1)]
                    stones.append(trimesh.Trimesh(vertices=np.unique(np.round(pts,9),axis=0)).convex_hull)
                if all(_cubit_aabb(m) for m in stones) or count>64: break
                count+=1
            for k,mesh in enumerate(stones):
                self.mesh(role,mesh,facet=facet,construction="ashlar running bond",
                          unit="profile_course",course=ring,stone=k,host_id=host)

    def compose(self):
        self.foundation();self.longitudinal();self.west();self.transept();self.apse()
        if self.cierges:
            from .cierges import extend
            extend(self)
        if self.pontcharite:
            from .pontcharite import extend
            extend(self)
        if self.pardon:
            from .pardon import extend
            extend(self)
        if self.soufflet:
            from .soufflet import extend
            extend(self)
        if self.orgue:
            from .orgue import extend
            extend(self)
        if self.sacre:
            from .sacre import extend
            extend(self)
        if self.airain:
            from .airain import extend
            extend(self)
        if self.carriere:
            from .carriere import extend
            extend(self)
        if self.loge:
            from .loge import extend
            extend(self)
        if self.masons_lodge:
            from .masons_lodge import lodge
            lodge(self)
        if self.judgment:
            from .judgment import porch
            porch(self)
        if self.high_walk:
            from .high_walk import circuit
            circuit(self)
            if self.epure:
                from .epure import extend
                extend(self)
            if self.song_school:
                from .song_school import school
                school(self)
        if self.wool_exchange:
            from .wool_exchange import exchange
            exchange(self)
        if self.foundry:
            from .abbey_tower import belfry
            from .foundry import mould_house
            first = len(self.placements)
            belfry(self)
            mould_house(self)
            if self.bourdon:
                from .bourdon import casting_hall
                casting_hall(self)
            if self.cantorbell:
                from .cantorbell import cantorbell
                cantorbell(self)
            if self.mensa:
                from .mensa import mensa
                mensa(self)
            if self.bindery:
                from .bindery import bindery
                bindery(self)
            if self.salvia:
                from .salvia import gardens
                gardens(self)
            if self.peregrinus:
                from .peregrinus import hospice
                hospice(self)
            for stone in self.placements[first:]:
                x,y,z = stone.position
                stone.position = (x,y+2.52-self.b,z)
        elif self.campanile:
            from .abbey_tower import belfry
            belfry(self)
        if self.crypt:
            from .crypt import DATUM
            for stone in (self.placements[:first] if self.foundry else self.placements):
                x,y,z = stone.position
                stone.position = (x,y+DATUM,z)
        if self.papier or self.ecluse or self.melisse or self.asile or self.paradis or self.librairie or self.aumone or self.maree or self.granarium or self.hortus or self.vinea or self.synod or (self.charnel or self.lavatorium) or self.claritas or self.lady_chapel or self.watermill or self.aurelia or self.horologium:
            depth = 20 if self.froment or self.asile else 11.45 if self.orfevre or self.vitrail or self.havre or self.vigiles else 22 if self.chasse else 12 if self.papier or self.ecluse or self.melisse or self.asile or self.paradis or self.librairie or self.aumone or self.maree or self.granarium or self.hortus or self.vinea else 10 if (self.synod or self.mortuaire) else 8 if (self.charnel or self.lavatorium) else 5.4 if self.claritas else 7.4 if self.horologium else 5.5 if self.watermill else 5.4 if self.lady_chapel else 4.4
            lift = max(0, depth-self.b-(DATUM if self.crypt else 0))
            for stone in self.placements:
                x,y,z = stone.position
                stone.position = (x,y+lift,z)
        return BuildDocument(ARCHITECT,self.request,self.placements,metadata={
            "cathedral_rules": {"variant":self.variant,"nave_bays":self.bays,"choir_bays":self.choir_bays,
                "apse_sides":self.apse_sides,"spire_ratio":self.spire_ratio,
                "plan":"cruciform nave, flanking aisles, transept, chevet with ambulatory and clerestoried hemicycle",
                "openings":"pierced surrounds with separate removable glazing; portals remain open",
                "vaults":"transverse pointed ribs and diagonal ribs at every nave and choir bay",
                "scope":"visual architecture; geometric checks are not structural engineering"},
            "invariants":{"required_roles":sorted(REQUIRED_ROLES)}})


def build_document(request: BuildRequest):
    return Cathedral(request).compose()


def random_controls(rng=None):
    rng=rng or random
    w=rng.randint(26,42)
    return {"width":w,"height":round(w*rng.uniform(1.4,1.7)),"depth":round(w*rng.uniform(1.9,2.3)),
            "bays":rng.randint(5,9),"detail":rng.choice(("concept","standard","presentation")),"levels":None}
