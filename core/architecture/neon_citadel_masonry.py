"""Pure-Python watertight stonecraft primitives for monumental European & Crusader citadels.

Every helper yields `(role, trimesh.Trimesh)` pairs in Y-up metres where every
solid is strictly watertight (`mesh.is_volume == True`, positive volume).
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np
import trimesh

_UNIT = trimesh.creation.box()
_U, _V, _W = (_UNIT.vertices + 0.5).T
_UNIT_FACES = _UNIT.faces.copy()
_UNIT_FACES_FLIP = _UNIT_FACES[:, ::-1].copy()


def hex_solid(vertices: np.ndarray) -> trimesh.Trimesh:
    """Create a watertight hexahedron from 8 vertices matching (_U, _V, _W) order."""
    v = np.asarray(vertices, dtype=float)
    tris = v[_UNIT_FACES]
    vol6 = float(np.einsum('ij,ij->i', tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum())
    if abs(vol6) <= 1e-12:
        raise ValueError('degenerate hexahedron')
    faces = _UNIT_FACES if vol6 > 0 else _UNIT_FACES_FLIP
    return trimesh.Trimesh(v, faces.copy(), process=False)


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    """Axis-aligned watertight stone/timber block."""
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    if z0 > z1:
        z0, z1 = z1, z0
    if min(x1 - x0, y1 - y0, z1 - z0) <= 1e-7:
        raise ValueError(f'empty box {(x0, x1, y0, y1, z0, z1)}')
    v = np.column_stack((x0 + (x1 - x0) * _U, y0 + (y1 - y0) * _V, z0 + (z1 - z0) * _W))
    return trimesh.Trimesh(v, _UNIT_FACES.copy(), process=False)


def prism_quad(p00, p10, p11, p01, y0: float, y1: float) -> trimesh.Trimesh:
    """Extrude a 2D XZ quad (p00, p10, p11, p01) vertically from y0 to y1."""
    if y0 > y1:
        y0, y1 = y1, y0
    q00, q10, q11, q01 = [np.asarray(p, dtype=float) for p in (p00, p10, p11, p01)]
    bot = (1 - _U)[:, None] * ((1 - _W)[:, None] * q00 + _W[:, None] * q01) + _U[:, None] * (
        (1 - _W)[:, None] * q10 + _W[:, None] * q11
    )
    y = y0 + (y1 - y0) * _V
    v = np.column_stack((bot[:, 0], y, bot[:, 1]))
    return hex_solid(v)


def tapered_quad_prism(b00, b10, b11, b01, t00, t10, t11, t01, y0: float, y1: float) -> trimesh.Trimesh:
    """Frustum/battered masonry stone between bottom quad (at y0) and top quad (at y1)."""
    b00, b10, b11, b01 = [np.asarray(p, dtype=float) for p in (b00, b10, b11, b01)]
    t00, t10, t11, t01 = [np.asarray(p, dtype=float) for p in (t00, t10, t11, t01)]
    bot = (1 - _U)[:, None] * ((1 - _W)[:, None] * b00 + _W[:, None] * b01) + _U[:, None] * (
        (1 - _W)[:, None] * b10 + _W[:, None] * b11
    )
    top = (1 - _U)[:, None] * ((1 - _W)[:, None] * t00 + _W[:, None] * t01) + _U[:, None] * (
        (1 - _W)[:, None] * t10 + _W[:, None] * t11
    )
    xz = (1 - _V)[:, None] * bot + _V[:, None] * top
    y = y0 + (y1 - y0) * _V
    return hex_solid(np.column_stack((xz[:, 0], y, xz[:, 1])))


def cylinder_y(radius: float, y0: float, y1: float, cx: float = 0.0, cz: float = 0.0, sections: int = 18) -> trimesh.Trimesh:
    """Watertight vertical cylinder along Y."""
    h = abs(y1 - y0)
    yc = 0.5 * (y0 + y1)
    m = trimesh.creation.cylinder(radius=radius, height=h, sections=sections)
    rot = np.array([[1, 0, 0, cx], [0, 0, 1, yc], [0, -1, 0, cz], [0, 0, 0, 1]], dtype=float)
    m.apply_transform(rot)
    return m


def cone_y(radius: float, y0: float, height: float, cx: float = 0.0, cz: float = 0.0, sections: int = 18) -> trimesh.Trimesh:
    """Watertight vertical cone along +Y starting at y0."""
    m = trimesh.creation.cone(radius=radius, height=height, sections=sections)
    # trimesh.creation.cone has base at z=0, apex at z=height
    rot = np.array([[1, 0, 0, cx], [0, 0, 1, y0], [0, -1, 0, cz], [0, 0, 0, 1]], dtype=float)
    m.apply_transform(rot)
    return m


def transform_parts(parts, *, angle: float = 0.0, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0):
    """Rotate around Y (by angle radians) then translate (tx, ty, tz)."""
    c, s = cos(angle), sin(angle)
    rot = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=float)
    shift = np.array([tx, ty, tz], dtype=float)
    for role, mesh in parts:
        m = mesh.copy()
        m.vertices = m.vertices @ rot.T + shift
        yield role, m


def place_on_segment(parts, p0, p1, y0: float = 0.0):
    """Map local X along p0->p1 (origin at p0), local Y to world Y+y0, local Z to outward normal."""
    x0, z0 = p0
    x1, z1 = p1
    dx, dz = x1 - x0, z1 - z0
    L = hypot(dx, dz)
    ux, uz = dx / L, dz / L
    # Outward normal (to the right of p0->p1 in XZ when Y is up): (uz, -ux).
    # Since det([u, y, n]) = -1, invert face winding to preserve outward normals & watertightness.
    nx, nz = uz, -ux
    mat = np.array([[ux, 0.0, nx], [0.0, 1.0, 0.0], [uz, 0.0, nz]], dtype=float)
    shift = np.array([x0, y0, z0], dtype=float)
    for role, mesh in parts:
        m = mesh.copy()
        m.vertices = m.vertices @ mat.T + shift
        m.faces = m.faces[:, ::-1].copy()
        yield role, m


def _subtract_intervals(s0: float, s1: float, holes):
    spans = [(s0, s1)]
    for h0, h1 in sorted(holes):
        out = []
        for a, b in spans:
            if h1 <= a + 1e-6 or h0 >= b - 1e-6:
                out.append((a, b))
            else:
                if h0 > a + 1e-6:
                    out.append((a, h0))
                if h1 < b - 1e-6:
                    out.append((h1, b))
        spans = out
    return spans


def ashlar_wall(
    p0,
    p1,
    y0: float,
    y1: float,
    thick_bot: float,
    thick_top: float | None = None,
    *,
    course_h: float = 0.72,
    block_len: float = 1.65,
    role: str = 'ashlar',
    band_role: str | None = None,
    band_every: int = 0,
    band_offset: int = 0,
    openings=(),
    batter_outer_only: bool = True,
    stringcourse_ys=(),
    string_role: str = 'trim',
    quoin_ends: bool = False,
    quoin_role: str = 'quoin',
):
    """Build a coursed running-bond ashlar wall from p0 to p1 with optional outward batter.

    Wall local frame: X in [0, L] along p0->p1, Z=0 is inner face if batter_outer_only
    else centerline. Wait: for clarity, Z in [-thick/2, +thick/2] centered on segment p0->p1
    when `batter_outer_only=False`, OR Z_in = -thick_top/2 (vertical inner face) and
    Z_out = +thick_bot/2 at y0 tapering to +thick_top/2 at y1 when `batter_outer_only=True`.
    Outward normal (+Z) points to the RIGHT of p0->p1 in XZ (so CCW polygon perimeter
    has outward normal facing out!).

    `openings`: sequence of `(s0, s1, oy0, oy1)` rectangles skipped in wall local (X, Y).
    """
    if thick_top is None:
        thick_top = thick_bot
    x0, z0 = p0
    x1, z1 = p1
    L = hypot(x1 - x0, z1 - z0)
    if L <= 1e-4 or y1 <= y0 + 1e-4:
        return
    ux, uz = (x1 - x0) / L, (z1 - z0) / L
    nx, nz = uz, -ux  # outward normal (right of p0->p1)

    n_courses = max(1, round((y1 - y0) / course_h))
    dy = (y1 - y0) / n_courses

    def z_bounds(y_val: float):
        t = (y_val - y0) / (y1 - y0)
        th = thick_bot + (thick_top - thick_bot) * t
        if batter_outer_only:
            z_in = -0.5 * thick_top
            z_out = z_in + th
        else:
            z_in = -0.5 * th
            z_out = 0.5 * th
        return z_in, z_out

    def pt(s: float, z_local: float):
        return (x0 + ux * s + nx * z_local, z0 + uz * s + nz * z_local)

    for c in range(n_courses):
        cy0 = y0 + c * dy
        cy1 = y0 + (c + 1) * dy
        c_role = band_role if (band_role and band_every > 0 and (c + band_offset) % band_every == 0) else role
        holes = [(h0, h1) for (h0, h1, oy0, oy1) in openings if oy1 > cy0 + 1e-4 and oy0 < cy1 - 1e-4]
        zin0, zout0 = z_bounds(cy0)
        zin1, zout1 = z_bounds(cy1)

        stagger = 0.5 * block_len if (c % 2 == 1) else 0.0
        for sa, sb in _subtract_intervals(0.0, L, holes):
            # Subdivide [sa, sb] into running-bond cut stones
            cuts = [sa]
            pos = stagger
            while pos < sa + 0.25:
                pos += block_len
            while pos < sb - 0.25:
                cuts.append(pos)
                pos += block_len
            cuts.append(sb)
            for k in range(len(cuts) - 1):
                a, b = cuts[k], cuts[k + 1]
                if b - a < 0.05:
                    continue
                is_quoin = quoin_ends and (
                    (a <= 0.02 and b - a < block_len * 1.2) or (b >= L - 0.02 and b - a < block_len * 1.2)
                )
                extra = 0.04 if is_quoin else 0.0
                r = quoin_role if is_quoin else c_role
                b00 = pt(a, zin0)
                b10 = pt(b, zin0)
                b11 = pt(b, zout0 + extra)
                b01 = pt(a, zout0 + extra)
                t00 = pt(a, zin1)
                t10 = pt(b, zin1)
                t11 = pt(b, zout1 + extra)
                t01 = pt(a, zout1 + extra)
                yield r, tapered_quad_prism(b00, b10, b11, b01, t00, t10, t11, t01, cy0, cy1)

    # Projecting moulded stringcourses
    for sy in stringcourse_ys:
        if y0 <= sy <= y1:
            zin, zout = z_bounds(sy)
            segs = max(1, round(L / 2.2))
            for k in range(segs):
                a, b = L * k / segs, L * (k + 1) / segs
                yield string_role, prism_quad(
                    pt(a, zout - 0.05), pt(b, zout - 0.05), pt(b, zout + 0.14), pt(a, zout + 0.14),
                    sy - 0.12, sy + 0.12,
                )


def crenellated_parapet(
    p0,
    p1,
    y_base: float,
    wall_thick: float,
    *,
    breast_h: float = 0.85,
    merlon_w: float = 1.25,
    embrasure_w: float = 0.72,
    merlon_h: float = 1.25,
    parapet_t: float = 0.55,
    role: str = 'ashlar',
    cap_role: str = 'coping',
    corbel_role: str = 'corbel',
    machicolation: bool = False,
    corbel_proj: float = 0.52,
    corbel_spacing: float = 1.1,
    inner_parapet: bool = False,
    loopholes: bool = True,
):
    """Build a walk-level crenellated parapet with optional stepped machicolations."""
    x0, z0 = p0
    x1, z1 = p1
    L = hypot(x1 - x0, z1 - z0)
    if L <= 0.3:
        return
    ux, uz = (x1 - x0) / L, (z1 - z0) / L
    nx, nz = uz, -ux

    def pt(s: float, z_local: float):
        return (x0 + ux * s + nx * z_local, z0 + uz * s + nz * z_local)

    z_outer = 0.5 * wall_thick
    if machicolation:
        # Stepped 3-tier stone corbels projecting outward from z_outer
        n_corb = max(2, round(L / corbel_spacing))
        step_s = L / n_corb
        for i in range(n_corb + 1):
            sc = min(L - 0.15, max(0.15, i * step_s))
            cw = 0.16
            for tier in range(3):
                ty0 = y_base - 1.05 + tier * 0.35
                ty1 = ty0 + 0.35
                proj = corbel_proj * (tier + 1) / 3.0
                yield corbel_role, prism_quad(
                    pt(sc - cw, z_outer - 0.15),
                    pt(sc + cw, z_outer - 0.15),
                    pt(sc + cw, z_outer + proj),
                    pt(sc - cw, z_outer + proj),
                    ty0,
                    ty1,
                )
        # Machicolation lintel band spanning corbels (leaving drop slots behind)
        z_front = z_outer + corbel_proj
        z_back = z_front - parapet_t
        n_lint = max(1, round(L / 1.8))
        for k in range(n_lint):
            a, b = L * k / n_lint, L * (k + 1) / n_lint
            yield cap_role, prism_quad(
                pt(a, z_back), pt(b, z_back), pt(b, z_front + 0.05), pt(a, z_front + 0.05),
                y_base, y_base + 0.24,
            )
        y_breast0 = y_base + 0.24
    else:
        z_front = z_outer
        z_back = z_outer - parapet_t
        y_breast0 = y_base

    # Breast wall (coursed blocks)
    y_breast1 = y_breast0 + breast_h
    n_b = max(1, round(L / 1.6))
    for k in range(n_b):
        a, b = L * k / n_b, L * (k + 1) / n_b
        yield role, prism_quad(
            pt(a, z_back), pt(b, z_back), pt(b, z_front), pt(a, z_front),
            y_breast0, y_breast1,
        )

    # Merlons + coping stones
    pitch = merlon_w + embrasure_w
    n_merlons = max(1, int((L + embrasure_w * 0.5) // pitch))
    actual_pitch = L / n_merlons
    mw = min(merlon_w, actual_pitch * 0.65)
    for k in range(n_merlons):
        a = k * actual_pitch + 0.5 * (actual_pitch - mw)
        b = a + mw
        if loopholes and mw >= 0.95:
            # Split merlon around a central narrow arrow slit
            mid = 0.5 * (a + b)
            slit = 0.075
            yield role, prism_quad(pt(a, z_back), pt(mid - slit, z_back), pt(mid - slit, z_front), pt(a, z_front), y_breast1, y_breast1 + merlon_h * 0.8)
            yield role, prism_quad(pt(mid + slit, z_back), pt(b, z_back), pt(b, z_front), pt(mid + slit, z_front), y_breast1, y_breast1 + merlon_h * 0.8)
            yield role, prism_quad(pt(a, z_back), pt(b, z_back), pt(b, z_front), pt(a, z_front), y_breast1 + merlon_h * 0.8, y_breast1 + merlon_h)
        else:
            yield role, prism_quad(pt(a, z_back), pt(b, z_back), pt(b, z_front), pt(a, z_front), y_breast1, y_breast1 + merlon_h)
        # Beveled coping cap
        yield cap_role, tapered_quad_prism(
            pt(a - 0.06, z_back - 0.05), pt(b + 0.06, z_back - 0.05), pt(b + 0.06, z_front + 0.06), pt(a - 0.06, z_front + 0.06),
            pt(a - 0.02, z_back + 0.06), pt(b + 0.02, z_back + 0.06), pt(b + 0.02, z_front - 0.06), pt(a - 0.02, z_front - 0.06),
            y_breast1 + merlon_h, y_breast1 + merlon_h + 0.18,
        )

    # Embrasure sill stones
    for k in range(n_merlons - 1):
        ea = k * actual_pitch + 0.5 * (actual_pitch + mw)
        eb = (k + 1) * actual_pitch + 0.5 * (actual_pitch - mw)
        if eb - ea > 0.12:
            yield cap_role, prism_quad(
                pt(ea, z_back - 0.03), pt(eb, z_back - 0.03), pt(eb, z_front + 0.04), pt(ea, z_front + 0.04),
                y_breast1 - 0.10, y_breast1 + 0.05,
            )

    if inner_parapet:
        zi_out = -0.5 * wall_thick + 0.35
        zi_in = -0.5 * wall_thick
        for k in range(n_b):
            a, b = L * k / n_b, L * (k + 1) / n_b
            yield role, prism_quad(pt(a, zi_in), pt(b, zi_in), pt(b, zi_out), pt(a, zi_out), y_base, y_base + 0.95)


def wall_walk_paving(p0, p1, y_top: float, wall_thick: float, slab_t: float = 0.22, role: str = 'flagstone'):
    """Flagstone slabs along the wall-walk (allure) atop a curtain wall."""
    x0, z0 = p0
    x1, z1 = p1
    L = hypot(x1 - x0, z1 - z0)
    if L <= 0.2:
        return
    ux, uz = (x1 - x0) / L, (z1 - z0) / L
    nx, nz = uz, -ux

    def pt(s, z):
        return (x0 + ux * s + nx * z, z0 + uz * s + nz * z)

    n = max(1, round(L / 1.5))
    hw = 0.5 * wall_thick - 0.05
    for k in range(n):
        a, b = L * k / n, L * (k + 1) / n
        yield role, prism_quad(pt(a, -hw), pt(b, -hw), pt(b, hw), pt(a, hw), y_top - slab_t, y_top)


def round_tower(
    cx: float,
    cz: float,
    r_bot: float,
    r_top: float,
    y0: float,
    y1: float,
    wall_t: float,
    *,
    segs: int = 20,
    course_h: float = 0.78,
    role: str = 'ashlar',
    band_role: str | None = None,
    band_every: int = 0,
    band_offset: int = 0,
    openings=(),
    stringcourse_ys=(),
    string_role: str = 'trim',
    hollow: bool = True,
):
    """Hollow coursed cylindrical or battered round tower built of running-bond stone rings.

    `openings`: sequence of `(a0, a1, oy0, oy1)` angular intervals in radians (0..tau)
    that skip masonry blocks (arrow loops, doorways, window bays).
    """
    n_courses = max(1, round((y1 - y0) / course_h))
    dy = (y1 - y0) / n_courses

    def radii(y_val: float):
        t = (y_val - y0) / (y1 - y0)
        ro = r_bot + (r_top - r_bot) * t
        ri = max(0.35, (r_top - wall_t) if hollow else 0.15)
        return ri, ro

    def _subtract_angles(sa0: float, sa1: float, cy0: float, cy1: float):
        spans = [(sa0, sa1)]
        for oa0, oa1, oy0, oy1 in openings:
            if not (oy1 > cy0 + 1e-4 and oy0 < cy1 - 1e-4):
                continue
            # Unwrap opening interval to overlap [sa0, sa1]
            width = (oa1 - oa0) % tau
            base = oa0 % tau
            for shift_k in (-tau, 0.0, tau):
                h0 = base + shift_k
                h1 = h0 + width
                if h1 <= sa0 + 1e-5 or h0 >= sa1 - 1e-5:
                    continue
                nxt = []
                for u0, u1 in spans:
                    if h1 <= u0 + 1e-5 or h0 >= u1 - 1e-5:
                        nxt.append((u0, u1))
                    else:
                        if h0 > u0 + 1e-4:
                            nxt.append((u0, h0))
                        if h1 < u1 - 1e-4:
                            nxt.append((h1, u1))
                spans = nxt
        return spans

    for c in range(n_courses):
        cy0 = y0 + c * dy
        cy1 = y0 + (c + 1) * dy
        ri0, ro0 = radii(cy0)
        ri1, ro1 = radii(cy1)
        shift = (0.5 * tau / segs) if (c % 2 == 1) else 0.0
        c_role = band_role if (band_role and band_every > 0 and (c + band_offset) % band_every == 0) else role
        for i in range(segs):
            sa0 = shift + i * tau / segs
            sa1 = shift + (i + 1) * tau / segs
            for a0, a1 in _subtract_angles(sa0, sa1, cy0, cy1):
                if a1 - a0 < 0.015:
                    continue
                ca0, sa0_v = cos(a0), sin(a0)
                ca1, sa1_v = cos(a1), sin(a1)
                b00 = (cx + ri0 * ca0, cz + ri0 * sa0_v)
                b10 = (cx + ri0 * ca1, cz + ri0 * sa1_v)
                b11 = (cx + ro0 * ca1, cz + ro0 * sa1_v)
                b01 = (cx + ro0 * ca0, cz + ro0 * sa0_v)
                t00 = (cx + ri1 * ca0, cz + ri1 * sa0_v)
                t10 = (cx + ri1 * ca1, cz + ri1 * sa1_v)
                t11 = (cx + ro1 * ca1, cz + ro1 * sa1_v)
                t01 = (cx + ro1 * ca0, cz + ro1 * sa0_v)
                yield c_role, tapered_quad_prism(b00, b10, b11, b01, t00, t10, t11, t01, cy0, cy1)

    for sy in stringcourse_ys:
        if y0 <= sy <= y1:
            _, ro = radii(sy)
            for i in range(segs):
                a0 = i * tau / segs
                a1 = (i + 1) * tau / segs
                ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
                yield string_role, prism_quad(
                    (cx + (ro - 0.06) * ca0, cz + (ro - 0.06) * sa0),
                    (cx + (ro - 0.06) * ca1, cz + (ro - 0.06) * sa1),
                    (cx + (ro + 0.16) * ca1, cz + (ro + 0.16) * sa1),
                    (cx + (ro + 0.16) * ca0, cz + (ro + 0.16) * sa0),
                    sy - 0.13,
                    sy + 0.13,
                )


def round_tower_crown(
    cx: float,
    cz: float,
    r_outer: float,
    y_base: float,
    *,
    segs: int = 20,
    corbel_proj: float = 0.55,
    breast_h: float = 0.85,
    merlon_h: float = 1.25,
    parapet_t: float = 0.52,
    role: str = 'ashlar',
    cap_role: str = 'coping',
    corbel_role: str = 'corbel',
    machicolation: bool = True,
    deck_role: str = 'flagstone',
    deck_r_inner: float = 0.0,
):
    """Machicolated or crenellated battlement crown + stone roof deck for a round tower."""
    if machicolation:
        for i in range(segs):
            a = (i + 0.5) * tau / segs
            da = 0.16 * tau / segs
            for tier in range(3):
                ty0 = y_base - 1.05 + tier * 0.35
                ty1 = ty0 + 0.35
                ro = r_outer + corbel_proj * (tier + 1) / 3.0
                ri = r_outer - 0.15
                ca0, sa0 = cos(a - da), sin(a - da)
                ca1, sa1 = cos(a + da), sin(a + da)
                yield corbel_role, prism_quad(
                    (cx + ri * ca0, cz + ri * sa0),
                    (cx + ri * ca1, cz + ri * sa1),
                    (cx + ro * ca1, cz + ro * sa1),
                    (cx + ro * ca0, cz + ro * sa0),
                    ty0,
                    ty1,
                )
        r_front = r_outer + corbel_proj
        r_back = r_front - parapet_t
        for i in range(segs):
            a0, a1 = i * tau / segs, (i + 1) * tau / segs
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            yield cap_role, prism_quad(
                (cx + r_back * ca0, cz + r_back * sa0),
                (cx + r_back * ca1, cz + r_back * sa1),
                (cx + (r_front + 0.05) * ca1, cz + (r_front + 0.05) * sa1),
                (cx + (r_front + 0.05) * ca0, cz + (r_front + 0.05) * sa0),
                y_base,
                y_base + 0.24,
            )
        y_b0 = y_base + 0.24
    else:
        r_front = r_outer
        r_back = r_outer - parapet_t
        y_b0 = y_base

    y_b1 = y_b0 + breast_h
    # Breast ring
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield role, prism_quad(
            (cx + r_back * ca0, cz + r_back * sa0),
            (cx + r_back * ca1, cz + r_back * sa1),
            (cx + r_front * ca1, cz + r_front * sa1),
            (cx + r_front * ca0, cz + r_front * sa0),
            y_b0,
            y_b1,
        )
    # Merlons (every other half-segment or 2/3 of each pair)
    n_merl = max(6, segs // 2)
    for k in range(n_merl):
        a0 = (k + 0.14) * tau / n_merl
        a1 = (k + 0.86) * tau / n_merl
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield role, prism_quad(
            (cx + r_back * ca0, cz + r_back * sa0),
            (cx + r_back * ca1, cz + r_back * sa1),
            (cx + r_front * ca1, cz + r_front * sa1),
            (cx + r_front * ca0, cz + r_front * sa0),
            y_b1,
            y_b1 + merlon_h,
        )
        yield cap_role, tapered_quad_prism(
            (cx + (r_back - 0.04) * ca0, cz + (r_back - 0.04) * sa0),
            (cx + (r_back - 0.04) * ca1, cz + (r_back - 0.04) * sa1),
            (cx + (r_front + 0.06) * ca1, cz + (r_front + 0.06) * sa1),
            (cx + (r_front + 0.06) * ca0, cz + (r_front + 0.06) * sa0),
            (cx + (r_back + 0.06) * ca0, cz + (r_back + 0.06) * sa0),
            (cx + (r_back + 0.06) * ca1, cz + (r_back + 0.06) * sa1),
            (cx + (r_front - 0.05) * ca1, cz + (r_front - 0.05) * sa1),
            (cx + (r_front - 0.05) * ca0, cz + (r_front - 0.05) * sa0),
            y_b1 + merlon_h,
            y_b1 + merlon_h + 0.18,
        )

    # Flagstone fighting deck
    r_deck_in = max(0.25, deck_r_inner)
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield deck_role, prism_quad(
            (cx + r_deck_in * ca0, cz + r_deck_in * sa0),
            (cx + r_deck_in * ca1, cz + r_deck_in * sa1),
            (cx + (r_outer - 0.15) * ca1, cz + (r_outer - 0.15) * sa1),
            (cx + (r_outer - 0.15) * ca0, cz + (r_outer - 0.15) * sa0),
            y_base - 0.35,
            y_base,
        )


def conical_spire(
    cx: float,
    cz: float,
    r_base: float,
    y_base: float,
    height: float,
    *,
    segs: int = 20,
    tiers: int = 9,
    role: str = 'slate',
    trim_role: str = 'copper',
    finial_h: float = 1.6,
    bell_flare: float = 0.0,
):
    """Layered coursed conical slate spire with eaves drip ring and turned finial."""
    for j in range(tiers):
        t0 = j / tiers
        t1 = (j + 1) / tiers
        # Optional slight bell-cast flare at eaves
        f0 = 1.0 - t0 + bell_flare * (1.0 - t0) ** 3
        f1 = 1.0 - t1 + bell_flare * (1.0 - t1) ** 3
        r0 = max(0.08, r_base * f0 / (1.0 + bell_flare))
        r1 = max(0.05, r_base * f1 / (1.0 + bell_flare))
        y0 = y_base + t0 * height
        y1 = y_base + t1 * height + 0.04
        thick = 0.14
        for i in range(segs):
            a0 = i * tau / segs
            a1 = (i + 1) * tau / segs
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            ri0 = max(0.02, r0 - thick)
            ri1 = max(0.02, r1 - thick)
            yield role, tapered_quad_prism(
                (cx + ri0 * ca0, cz + ri0 * sa0),
                (cx + ri0 * ca1, cz + ri0 * sa1),
                (cx + r0 * ca1, cz + r0 * sa1),
                (cx + r0 * ca0, cz + r0 * sa0),
                (cx + ri1 * ca0, cz + ri1 * sa0),
                (cx + ri1 * ca1, cz + ri1 * sa1),
                (cx + r1 * ca1, cz + r1 * sa1),
                (cx + r1 * ca0, cz + r1 * sa0),
                y0,
                y1,
            )
    if finial_h > 0:
        yt = y_base + height
        yield trim_role, cylinder_y(0.11, yt - 0.15, yt + finial_h * 0.72, cx, cz, sections=10)
        yield trim_role, cylinder_y(0.24, yt + finial_h * 0.18, yt + finial_h * 0.38, cx, cz, sections=10)
        yield trim_role, cone_y(0.14, yt + finial_h * 0.70, finial_h * 0.35, cx, cz, sections=10)


def pointed_arch_ring(
    span: float,
    rise: float,
    depth: float,
    ring_t: float,
    *,
    n_voussoirs: int = 13,
    role: str = 'voussoir',
    key_role: str = 'keystone',
    pointed: bool = True,
):
    """Tapered stone voussoir arch in local XY plane (springing y=0, centered x=0, z in [-depth/2, +depth/2])."""
    half = 0.5 * span
    if n_voussoirs % 2 == 0:
        n_voussoirs += 1

    def curve_pt(u: float):
        # u in [-1, 1] from left spring (-half, 0) through apex (0, rise) to right spring (+half, 0)
        if not pointed:
            ang = pi * 0.5 * (1.0 - u)  # pi -> 0
            return -half * cos(ang), rise * sin(ang)
        # Equilateral/lancet two-center pointed arch parameterized smoothly by u
        s = abs(u)  # 0 at apex, 1 at springing
        # Circular arc on right side centered at (-xc, 0) with radius R = half + xc
        # Passing through (half, 0) and (0, rise): (xc)^2 + rise^2 = (half + xc)^2 => xc = (rise^2 - half^2)/(2*half)
        if rise <= half + 1e-4:
            ang = pi * 0.5 * (1.0 - u)
            return -half * cos(ang), rise * sin(ang)
        xc = (rise * rise - half * half) / (2.0 * half)
        R = half + xc
        ang_apex = atan2(rise, xc)  # angle from center to apex
        ang = ang_apex * (1.0 - s)  # 0 at springing, ang_apex at apex
        x = R * cos(ang) - xc
        y = R * sin(ang)
        return (x if u >= 0 else -x), y

    def outward_normal(u: float):
        eps = 1e-3
        u0 = max(-1.0, u - eps)
        u1 = min(1.0, u + eps)
        x0, y0 = curve_pt(u0)
        x1, y1 = curve_pt(u1)
        tx, ty = x1 - x0, y1 - y0
        L = hypot(tx, ty)
        # As u goes -1 -> +1 (left to right), outward normal is (-ty, tx)
        return -ty / L, tx / L

    z0, z1 = -0.5 * depth, 0.5 * depth
    mid_k = n_voussoirs // 2
    for k in range(n_voussoirs):
        u0 = -1.0 + 2.0 * k / n_voussoirs
        u1 = -1.0 + 2.0 * (k + 1) / n_voussoirs
        is_key = (k == mid_k)
        rt = ring_t * (1.28 if is_key else 1.0)
        zd0 = z0 - (0.06 if is_key else 0.0)
        zd1 = z1 + (0.06 if is_key else 0.0)
        ix0, iy0 = curve_pt(u0)
        ix1, iy1 = curve_pt(u1)
        nx0, ny0 = outward_normal(u0)
        nx1, ny1 = outward_normal(u1)
        ox0, oy0 = ix0 + nx0 * rt, iy0 + ny0 * rt
        ox1, oy1 = ix1 + nx1 * rt, iy1 + ny1 * rt
        # Build hexahedron directly in (x, y, z)
        # U: u0->u1, V: inner->outer, W: zd0->zd1
        px = (1 - _U) * ((1 - _V) * ix0 + _V * ox0) + _U * ((1 - _V) * ix1 + _V * ox1)
        py = (1 - _U) * ((1 - _V) * iy0 + _V * oy0) + _U * ((1 - _V) * iy1 + _V * oy1)
        pz = zd0 + (zd1 - zd0) * _W
        yield (key_role if is_key else role), hex_solid(np.column_stack((px, py, pz)))


def barrel_vault(
    length: float,
    span: float,
    rise: float,
    thick: float,
    *,
    bays: int = 5,
    n_voussoirs: int = 11,
    pointed: bool = True,
    role: str = 'vault',
    rib_role: str = 'rib',
    key_role: str = 'keystone',
):
    """Vaulted hall in local frame: span along X (centered 0), springing at Y=0, length along Z in [0, length]."""
    bay_len = length / bays
    for b in range(bays):
        zc = (b + 0.5) * bay_len
        for r, m in pointed_arch_ring(span, rise, bay_len - 0.04, thick, n_voussoirs=n_voussoirs, role=role, key_role=role, pointed=pointed):
            yield r, m.apply_translation((0.0, 0.0, zc))
    # Transverse stone ribs at bay boundaries
    for b in range(bays + 1):
        zc = b * bay_len
        rib_d = 0.34 if 0 < b < bays else 0.24
        for r, m in pointed_arch_ring(span - 0.14, rise - 0.08, rib_d, 0.28, n_voussoirs=n_voussoirs, role=rib_role, key_role=key_role, pointed=pointed):
            yield r, m.apply_translation((0.0, 0.0, zc))


def rib_vault_bay(
    wx: float,
    wz: float,
    y_spring: float,
    rise: float,
    *,
    rib_t: float = 0.22,
    web_t: float = 0.18,
    role: str = 'vault',
    rib_role: str = 'rib',
    boss_role: str = 'keystone',
):
    """Gothic quadripartite rib-vault bay centered at (0, y_spring, 0) spanning [-wx/2, wx/2] x [-wz/2, wz/2]."""
    hx, hz = 0.5 * wx, 0.5 * wz
    diag_span = hypot(wx, wz)
    diag_ang = atan2(wz, wx)
    # Two crossed diagonal ribs
    for ang in (diag_ang, -diag_ang):
        yield from transform_parts(
            pointed_arch_ring(diag_span, rise, rib_t, rib_t * 1.15, n_voussoirs=11, role=rib_role, key_role=boss_role, pointed=True),
            angle=ang,
            ty=y_spring,
        )
    # Four perimeter transverse/wall arches
    for sz in (-hz, hz):
        yield from transform_parts(
            pointed_arch_ring(wx, rise * 0.92, rib_t * 0.9, rib_t, n_voussoirs=9, role=rib_role, key_role=rib_role, pointed=True),
            ty=y_spring,
            tz=sz,
        )
    for sx in (-hx, hx):
        yield from transform_parts(
            pointed_arch_ring(wz, rise * 0.92, rib_t * 0.9, rib_t, n_voussoirs=9, role=rib_role, key_role=rib_role, pointed=True),
            angle=pi * 0.5,
            tx=sx,
            ty=y_spring,
        )
    # Carved central stone boss
    yield boss_role, cylinder_y(0.32, y_spring + rise - 0.14, y_spring + rise + 0.24, 0.0, 0.0, sections=10)

    # Four triangular/quadrilateral curved stone web severies (4 strips each)
    n_s = 5
    for q in range(4):
        # Quadrant corners around (0,0)
        corners = [(-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz)]
        c0 = np.array(corners[q], dtype=float)
        c1 = np.array(corners[(q + 1) % 4], dtype=float)
        mid = 0.5 * (c0 + c1)
        for s in range(n_s):
            t0, t1 = s / n_s, (s + 1) / n_s
            # Interpolate from corner edge (t=0) up to apex crown (t=1)
            def arch_y(t):
                return y_spring + rise * (1.0 - (1.0 - t) ** 2.0)

            a0 = c0 * (1 - t0)
            b0 = c1 * (1 - t0)
            a1 = c0 * (1 - t1)
            b1 = c1 * (1 - t1)
            # Keep tiny tip non-degenerate at apex
            if t1 > 0.98:
                a1 = mid * 0.05 + c0 * 0.02
                b1 = mid * 0.05 + c1 * 0.02
            y0_w = arch_y(t0)
            y1_w = arch_y(t1)
            # Build sloped web stone
            bot_xz = (1 - _U)[:, None] * ((1 - _W)[:, None] * a0 + _W[:, None] * a1) + _U[:, None] * (
                (1 - _W)[:, None] * b0 + _W[:, None] * b1
            )
            y_lo = y0_w + (y1_w - y0_w) * _W
            y = y_lo + web_t * _V
            yield role, hex_solid(np.column_stack((bot_xz[:, 0], y, bot_xz[:, 1])))


def spiral_stair(
    cx: float,
    cz: float,
    r_inner: float,
    r_outer: float,
    y0: float,
    y1: float,
    n_steps: int,
    *,
    start_angle: float = 0.0,
    turns: float = 1.0,
    role: str = 'stair',
    newel_role: str | None = 'ashlar',
    step_overlap: float = 1.12,
):
    """Stone spiral staircase (vis stair) with individual monolithic wedge treads."""
    dy = (y1 - y0) / n_steps
    d_ang = turns * tau / n_steps
    for i in range(n_steps):
        a0 = start_angle + i * d_ang
        a1 = start_angle + (i + step_overlap) * d_ang
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        sy0 = y0 + i * dy
        sy1 = y0 + (i + 1) * dy
        yield role, prism_quad(
            (cx + r_inner * ca0, cz + r_inner * sa0),
            (cx + r_inner * ca1, cz + r_inner * sa1),
            (cx + r_outer * ca1, cz + r_outer * sa1),
            (cx + r_outer * ca0, cz + r_outer * sa0),
            sy0 - 0.04,
            sy1,
        )
    if newel_role and r_inner > 0.12:
        yield newel_role, cylinder_y(r_inner + 0.04, y0, y1 + 1.1, cx, cz, sections=16)


def floor_disk(cx: float, cz: float, r_in: float, r_out: float, y0: float, y1: float, segs: int = 16, role: str = 'flagstone'):
    """Annular or full circular stone floor slab split into radial flagstones."""
    ri = max(0.05, r_in)
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield role, prism_quad(
            (cx + ri * ca0, cz + ri * sa0),
            (cx + ri * ca1, cz + ri * sa1),
            (cx + r_out * ca1, cz + r_out * sa1),
            (cx + r_out * ca0, cz + r_out * sa0),
            y0,
            y1,
        )


def timber_hoarding(
    p0,
    p1,
    y_walk: float,
    wall_thick: float,
    *,
    proj: float = 1.15,
    height: float = 2.35,
    bay_w: float = 1.85,
    timber_role: str = 'timber',
    plank_role: str = 'hoard',
    roof_role: str = 'shingle',
):
    """Cantilevered medieval oak hoarding gallery (hourds) projecting over a curtain parapet."""
    x0, z0 = p0
    x1, z1 = p1
    L = hypot(x1 - x0, z1 - z0)
    if L <= 0.6:
        return
    ux, uz = (x1 - x0) / L, (z1 - z0) / L
    nx, nz = uz, -ux

    def pt(s, z):
        return (x0 + ux * s + nx * z, z0 + uz * s + nz * z)

    z_out = 0.5 * wall_thick
    z_front = z_out + proj
    n_bays = max(1, round(L / bay_w))
    bw = L / n_bays

    # Putlog beams, angled knee braces, vertical corner posts
    for i in range(n_bays + 1):
        s = min(L - 0.14, max(0.14, i * bw))
        # Putlog horizontal beam passing through wall and projecting outward
        yield timber_role, prism_quad(
            pt(s - 0.10, z_out - 0.9), pt(s + 0.10, z_out - 0.9),
            pt(s + 0.10, z_front + 0.1), pt(s - 0.10, z_front + 0.1),
            y_walk - 0.18, y_walk + 0.02,
        )
        # Diagonal knee strut under putlog
        b00, b10, b11, b01 = pt(s - 0.08, z_out - 0.05), pt(s + 0.08, z_out - 0.05), pt(s + 0.08, z_out + 0.15), pt(s - 0.08, z_out + 0.15)
        t00, t10, t11, t01 = pt(s - 0.08, z_front - 0.25), pt(s + 0.08, z_front - 0.25), pt(s + 0.08, z_front - 0.05), pt(s - 0.08, z_front - 0.05)
        yield timber_role, tapered_quad_prism(b00, b10, b11, b01, t00, t10, t11, t01, y_walk - 1.05, y_walk - 0.18)
        # Vertical stud at front
        yield timber_role, prism_quad(
            pt(s - 0.09, z_front - 0.18), pt(s + 0.09, z_front - 0.18),
            pt(s + 0.09, z_front), pt(s - 0.09, z_front),
            y_walk, y_walk + height,
        )

    # Top plate & sill rail + front plank wall with drop slots & arrow loops + pitched pent roof
    for k in range(n_bays):
        a, b = k * bw, (k + 1) * bw
        # Floor deck leaving outer drop slot open for boiling oil / stones
        yield plank_role, prism_quad(
            pt(a, z_out - 0.2), pt(b, z_out - 0.2),
            pt(b, z_front - 0.35), pt(a, z_front - 0.35),
            y_walk + 0.02, y_walk + 0.12,
        )
        # Outer boarding split around central shutter/loophole
        mid = 0.5 * (a + b)
        yield plank_role, prism_quad(pt(a, z_front - 0.08), pt(b, z_front - 0.08), pt(b, z_front), pt(a, z_front), y_walk, y_walk + 1.05)
        yield plank_role, prism_quad(pt(a, z_front - 0.08), pt(mid - 0.22, z_front - 0.08), pt(mid - 0.22, z_front), pt(a, z_front), y_walk + 1.05, y_walk + 1.85)
        yield plank_role, prism_quad(pt(mid + 0.22, z_front - 0.08), pt(b, z_front - 0.08), pt(b, z_front), pt(mid + 0.22, z_front), y_walk + 1.05, y_walk + 1.85)
        yield plank_role, prism_quad(pt(a, z_front - 0.08), pt(b, z_front - 0.08), pt(b, z_front), pt(a, z_front), y_walk + 1.85, y_walk + height)
        # Sloped shingle roof spanning back over wall-walk
        z_r_in = -0.5 * wall_thick - 0.15
        z_r_out = z_front + 0.28
        # Build sloped roof plank using hex_solid directly
        p_in_a, p_in_b = pt(a, z_r_in), pt(b, z_r_in)
        p_out_a, p_out_b = pt(a, z_r_out), pt(b, z_r_out)
        xz = (1 - _U)[:, None] * ((1 - _W)[:, None] * np.array(p_in_a) + _W[:, None] * np.array(p_out_a)) + _U[:, None] * (
            (1 - _W)[:, None] * np.array(p_in_b) + _W[:, None] * np.array(p_out_b)
        )
        y_slope = (y_walk + height + 1.05) * (1 - _W) + (y_walk + height - 0.10) * _W
        yield roof_role, hex_solid(np.column_stack((xz[:, 0], y_slope + 0.14 * _V, xz[:, 1])))


def portcullis_grate(
    width: float,
    height: float,
    *,
    n_bars: int = 5,
    n_rails: int = 4,
    bar_t: float = 0.09,
    role: str = 'iron',
):
    """Iron-shod oak portcullis lattice centered at X=0, Y in [0, height], Z=0."""
    hw = 0.5 * width
    for i in range(n_bars):
        x = -hw + width * (i + 0.5) / n_bars
        yield role, box(x - bar_t * 0.5, x + bar_t * 0.5, 0.18, height, -bar_t * 0.5, bar_t * 0.5)
        # Iron spike tip at bottom
        yield role, tapered_quad_prism(
            (x - 0.015, -0.015), (x + 0.015, -0.015), (x + 0.015, 0.015), (x - 0.015, 0.015),
            (x - bar_t * 0.5, -bar_t * 0.5), (x + bar_t * 0.5, -bar_t * 0.5), (x + bar_t * 0.5, bar_t * 0.5), (x - bar_t * 0.5, bar_t * 0.5),
            0.0, 0.20,
        )
    for j in range(n_rails):
        y = 0.35 + (height - 0.55) * j / max(1, n_rails - 1)
        yield role, box(-hw, hw, y - bar_t * 0.5, y + bar_t * 0.5, -bar_t * 0.65, bar_t * 0.65)


def bartizan_turret(
    cx: float,
    cz: float,
    y_corbel: float,
    body_h: float,
    radius: float,
    spire_h: float,
    *,
    segs: int = 12,
    role: str = 'ashlar',
    corbel_role: str = 'corbel',
    roof_role: str = 'slate',
    trim_role: str = 'copper',
):
    """Overhanging corbeled watch turret (échauguette / bartizan) with witch-hat spire."""
    # Stepped inverted-cone corbel base (4 rings)
    for k in range(4):
        r0 = radius * (0.28 + 0.18 * k)
        r1 = radius * (0.46 + 0.18 * k)
        cy0 = y_corbel - 1.35 + k * 0.34
        cy1 = cy0 + 0.34
        for i in range(segs):
            a0, a1 = i * tau / segs, (i + 1) * tau / segs
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            yield corbel_role, tapered_quad_prism(
                (cx + 0.05 * ca0, cz + 0.05 * sa0), (cx + 0.05 * ca1, cz + 0.05 * sa1),
                (cx + r0 * ca1, cz + r0 * sa1), (cx + r0 * ca0, cz + r0 * sa0),
                (cx + 0.05 * ca0, cz + 0.05 * sa0), (cx + 0.05 * ca1, cz + 0.05 * sa1),
                (cx + r1 * ca1, cz + r1 * sa1), (cx + r1 * ca0, cz + r1 * sa0),
                cy0, cy1,
            )
    # Cylindrical body with small lookouts
    yield from round_tower(
        cx, cz, radius, radius, y_corbel, y_corbel + body_h, wall_t=0.28,
        segs=segs, course_h=0.55, role=role,
        openings=[(k * pi / 2 - 0.14, k * pi / 2 + 0.14, y_corbel + body_h * 0.45, y_corbel + body_h * 0.82) for k in range(4)],
    )
    # Conical spire
    yield from conical_spire(
        cx, cz, radius + 0.18, y_corbel + body_h, spire_h,
        segs=segs, tiers=6, role=roof_role, trim_role=trim_role, finial_h=0.95, bell_flare=0.14,
    )
