"""Shared watertight masonry, vaulting, tracery, and dome primitives for neon cathedral monuments.

All coordinates are Y-up in metres. Every yielded mesh is a watertight solid
(`mesh.is_volume == True`) with positive volume and outward normals.
"""
from math import atan2, cos, pi, sin, sqrt, tau
import numpy as np
import trimesh

_UNIT = trimesh.creation.box()
_U, _V, _W = (_UNIT.vertices + 0.5).T
_UNIT_FACES = _UNIT.faces.copy()


def _solid_from_verts(verts):
    m = trimesh.Trimesh(np.asarray(verts, dtype=float), _UNIT_FACES.copy(), process=False)
    if m.volume < 0:
        m.invert()
    return m


def block(x0, x1, y0, y1, z0, z1):
    """Axis-aligned watertight stone/timber/glass block."""
    if min(x1 - x0, y1 - y0, z1 - z0) <= 1e-6:
        raise ValueError(f"degenerate block: {(x0, x1, y0, y1, z0, z1)}")
    verts = np.column_stack((x0 + (x1 - x0) * _U, y0 + (y1 - y0) * _V, z0 + (z1 - z0) * _W))
    return _solid_from_verts(verts)


def hexa(p000, p100, p010, p110, p001, p101, p011, p111):
    """General 8-corner watertight hexahedron via trilinear interpolation."""
    u = _U[:, None]
    v = _V[:, None]
    w = _W[:, None]
    verts = (
        (1 - u) * (1 - v) * (1 - w) * np.asarray(p000, float)
        + u * (1 - v) * (1 - w) * np.asarray(p100, float)
        + (1 - u) * v * (1 - w) * np.asarray(p010, float)
        + u * v * (1 - w) * np.asarray(p110, float)
        + (1 - u) * (1 - v) * w * np.asarray(p001, float)
        + u * (1 - v) * w * np.asarray(p101, float)
        + (1 - u) * v * w * np.asarray(p011, float)
        + u * v * w * np.asarray(p111, float)
    )
    return _solid_from_verts(verts)


def cylinder(radius, y0, y1, x=0.0, z=0.0, sections=16):
    """Vertical Y-up watertight cylinder."""
    h = y1 - y0
    if radius <= 1e-5 or h <= 1e-5:
        raise ValueError("degenerate cylinder")
    m = trimesh.creation.cylinder(radius=radius, height=h, sections=sections)
    # trimesh cylinder is Z-up; swap Y and Z so it is Y-up.
    v = m.vertices
    m.vertices = np.column_stack((v[:, 0] + x, v[:, 2] + 0.5 * (y0 + y1), -v[:, 1] + z))
    if m.volume < 0:
        m.invert()
    return m


def frustum(r0, r1, y0, y1, x=0.0, z=0.0, sections=8, phase=0.0):
    """Watertight polygonal frustum (octagonal shaft, spirelet, lantern, or tapered drum)."""
    h = y1 - y0
    if min(r0, r1) <= 1e-5 or h <= 1e-5:
        raise ValueError("degenerate frustum")
    angles = np.linspace(0, tau, sections, endpoint=False) + phase
    ca, sa = np.cos(angles), np.sin(angles)
    bot = np.column_stack((x + r0 * ca, np.full(sections, y0), z + r0 * sa))
    top = np.column_stack((x + r1 * ca, np.full(sections, y1), z + r1 * sa))
    c_bot = np.array([[x, y0, z]])
    c_top = np.array([[x, y1, z]])
    verts = np.vstack((bot, top, c_bot, c_top))
    ib, it = 2 * sections, 2 * sections + 1
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        # Side quad (outward normal)
        faces.append([i, j, sections + j])
        faces.append([i, sections + j, sections + i])
        # Bottom cap
        faces.append([ib, j, i])
        # Top cap
        faces.append([it, sections + i, sections + j])
    m = trimesh.Trimesh(verts, np.asarray(faces, dtype=np.int64), process=False)
    if m.volume < 0:
        m.invert()
    return m


def regular_ring_block(r0, r1, y0, y1, a0, a1, cx=0.0, cz=0.0, y0_out=None, y1_out=None):
    """Curved annular wedge hexahedron between radii (r0, r1) and angles (a0, a1)."""
    yo0 = y0 if y0_out is None else y0_out
    yo1 = y1 if y1_out is None else y1_out
    c0, s0 = cos(a0), sin(a0)
    c1, s1 = cos(a1), sin(a1)
    p000 = (cx + r0 * c0, y0, cz + r0 * s0)
    p100 = (cx + r1 * c0, yo0, cz + r1 * s0)
    p010 = (cx + r0 * c0, y1, cz + r0 * s0)
    p110 = (cx + r1 * c0, yo1, cz + r1 * s0)
    p001 = (cx + r0 * c1, y0, cz + r0 * s1)
    p101 = (cx + r1 * c1, yo0, cz + r1 * s1)
    p011 = (cx + r0 * c1, y1, cz + r0 * s1)
    p111 = (cx + r1 * c1, yo1, cz + r1 * s1)
    return hexa(p000, p100, p010, p110, p001, p101, p011, p111)


def rot_y(parts, angle, cx=0.0, cy=0.0, cz=0.0):
    """Rotate (role, mesh) stream around Y axis passing through (cx, 0, cz) and shift Y by cy."""
    c, s = cos(angle), sin(angle)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    shift = np.array([cx, 0.0, cz])
    out_shift = np.array([cx, cy, cz])
    for role, m in parts:
        m.vertices = (m.vertices - shift) @ rot + out_shift
        yield role, m


def translate_parts(parts, dx=0.0, dy=0.0, dz=0.0):
    shift = np.array([dx, dy, dz], dtype=float)
    for role, m in parts:
        m.vertices = m.vertices + shift
        yield role, m


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 1.0, 0.0])


def rib_chain(points, width, height, role, closed=False, ref_normal=None):
    """Sweep a mitered chain of watertight stone voussoir hexahedra along a 3D polyline."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < 2:
        return
    # Compute smooth tangents at each vertex
    tangents = np.zeros((n, 3))
    for i in range(n):
        if closed:
            t_prev = _normalize(pts[i] - pts[(i - 1) % n])
            t_next = _normalize(pts[(i + 1) % n] - pts[i])
            t = _normalize(t_prev + t_next)
        elif i == 0:
            t = _normalize(pts[1] - pts[0])
        elif i == n - 1:
            t = _normalize(pts[-1] - pts[-2])
        else:
            t_prev = _normalize(pts[i] - pts[i - 1])
            t_next = _normalize(pts[i + 1] - pts[i])
            s = t_prev + t_next
            t = _normalize(s) if np.linalg.norm(s) > 1e-6 else t_next
        tangents[i] = t

    # Parallel-transport orthonormal frames (N, B) along the polyline
    normals = np.zeros((n, 3))
    binormals = np.zeros((n, 3))
    if ref_normal is not None:
        seed = np.asarray(ref_normal, dtype=float)
        seed = seed - np.dot(seed, tangents[0]) * tangents[0]
        if np.linalg.norm(seed) < 1e-4:
            seed = np.array([0.0, 1.0, 0.0]) - tangents[0][1] * tangents[0]
            if np.linalg.norm(seed) < 1e-4:
                seed = np.array([1.0, 0.0, 0.0]) - tangents[0][0] * tangents[0]
        n0 = _normalize(seed)
    else:
        up = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(tangents[0], up)) > 0.92:
            up = np.array([1.0, 0.0, 0.0])
        n0 = _normalize(np.cross(tangents[0], up))
    normals[0] = n0
    binormals[0] = _normalize(np.cross(tangents[0], n0))

    for i in range(1, n):
        # Project previous normal perpendicular to new tangent
        ni = normals[i - 1] - np.dot(normals[i - 1], tangents[i]) * tangents[i]
        if np.linalg.norm(ni) < 1e-5:
            ni = np.cross(binormals[i - 1], tangents[i])
        normals[i] = _normalize(ni)
        binormals[i] = _normalize(np.cross(tangents[i], normals[i]))

    hw, hh = 0.5 * width, 0.5 * height
    seg_count = n if closed else n - 1
    for i in range(seg_count):
        j = (i + 1) % n
        if np.linalg.norm(pts[j] - pts[i]) < 1e-5:
            continue
        pi, ni, bi = pts[i], normals[i], binormals[i]
        pj, nj, bj = pts[j], normals[j], binormals[j]
        yield role, hexa(
            pi - hw * ni - hh * bi,
            pi + hw * ni - hh * bi,
            pi - hw * ni + hh * bi,
            pi + hw * ni + hh * bi,
            pj - hw * nj - hh * bj,
            pj + hw * nj - hh * bj,
            pj - hw * nj + hh * bj,
            pj + hw * nj + hh * bj,
        )


def strut(p0, p1, width, height, role, ref_normal=None):
    """Single watertight rectangular stone/timber member between p0 and p1."""
    yield from rib_chain([p0, p1], width, height, role, ref_normal=ref_normal)


def pointed_arch_half(half_span, rise, n=8):
    """Points along the right half of a two-centered pointed arch from (half_span, 0) to (0, rise)."""
    s = float(half_span)
    r = float(rise)
    if r <= s * 1.0001:
        # Semicircular or segmental fallback
        angles = np.linspace(0.0, pi / 2, n + 1)
        return [(s * cos(a), r * sin(a)) for a in angles]
    c = (r * r - s * s) / (2.0 * s)
    R = s + c
    theta_max = atan2(r, c)
    angles = np.linspace(0.0, theta_max, n + 1)
    return [(R * cos(a) - c, R * sin(a)) for a in angles]


def pointed_arch_y(u_abs, half_span, rise):
    """Height y(u_abs) on a two-centered pointed arch for u_abs in [0, half_span]."""
    s = float(half_span)
    r = float(rise)
    u = min(max(float(u_abs), 0.0), s)
    if r <= s * 1.0001:
        val = max(0.0, 1.0 - (u / s) ** 2)
        return r * sqrt(val)
    c = (r * r - s * s) / (2.0 * s)
    R = s + c
    val = max(0.0, R * R - (u + c) ** 2)
    return sqrt(val)


def pointed_arch_points(span, rise, n_half=8):
    """Full 2D pointed arch polyline from (-span/2, 0) through (0, rise) to (+span/2, 0)."""
    right = pointed_arch_half(span * 0.5, rise, n_half)
    left = [(-u, y) for u, y in right[:-1]]
    return left + list(reversed(right))


def clustered_pier(
    x,
    z,
    y0,
    y1,
    r_core=0.36,
    n_shafts=4,
    r_shaft=0.14,
    shaft_phase=0.0,
    role_stone="limestone",
    role_shaft="shaft",
    role_cap="carving",
    annulet_ys=(),
):
    """Gothic compound pier with moulded octagonal plinth, core, engaged shafts, rings & capital."""
    # Stepped plinth base
    plinth_r = r_core + r_shaft + 0.16
    yield role_stone, frustum(plinth_r * 1.08, plinth_r, y0, y0 + 0.34, x, z, sections=8, phase=pi / 8)
    yield role_stone, frustum(plinth_r, r_core + r_shaft + 0.04, y0 + 0.34, y0 + 0.62, x, z, sections=8, phase=pi / 8)
    # Core shaft
    cap_y0 = y1 - 0.58
    yield role_stone, cylinder(r_core, y0 + 0.55, cap_y0, x, z, sections=12)
    # Engaged colonnettes
    for k in range(n_shafts):
        a = shaft_phase + k * tau / n_shafts
        sx = x + (r_core + r_shaft * 0.58) * cos(a)
        sz = z + (r_core + r_shaft * 0.58) * sin(a)
        yield role_shaft, cylinder(r_shaft, y0 + 0.52, cap_y0 + 0.06, sx, sz, sections=8)
        yield role_cap, frustum(r_shaft * 1.25, r_shaft * 1.55, cap_y0, y1 - 0.22, sx, sz, sections=8)
    # Mid-height shaft rings (annulets)
    for ay in annulet_ys:
        if y0 + 0.8 < ay < cap_y0 - 0.3:
            yield role_cap, cylinder(r_core + r_shaft * 1.12, ay - 0.07, ay + 0.07, x, z, sections=12)
    # Bell capital & overhanging abacus
    yield role_cap, frustum(r_core * 1.06, r_core + r_shaft + 0.18, cap_y0, y1 - 0.18, x, z, sections=8, phase=pi / 8)
    yield role_cap, frustum(r_core + r_shaft + 0.22, r_core + r_shaft + 0.26, y1 - 0.18, y1, x, z, sections=8, phase=pi / 8)


def pinnacle(x, z, y0, shaft_h=2.4, spire_h=3.2, width=0.82, role_stone="limestone", role_trim="carving"):
    """Gothic buttress pinnacle with panelled shaft, gablets, crocket spirelet, and finial."""
    hw = width * 0.5
    # Moulded base & square shaft
    yield role_stone, block(x - hw * 1.12, x + hw * 1.12, y0, y0 + 0.24, z - hw * 1.12, z + hw * 1.12)
    yield role_stone, block(x - hw, x + hw, y0 + 0.24, y0 + shaft_h, z - hw, z + hw)
    # Corner angle shafts / gablet cornice
    yc = y0 + shaft_h
    yield role_trim, block(x - hw * 1.14, x + hw * 1.14, yc - 0.16, yc + 0.14, z - hw * 1.14, z + hw * 1.14)
    # Four miniature gablets around the spire base
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        gx0, gx1 = x + dx * hw * 0.92 - 0.16, x + dx * hw * 0.92 + 0.16
        gz0, gz1 = z + dz * hw * 0.92 - 0.16, z + dz * hw * 0.92 + 0.16
        yield role_trim, block(gx0, gx1, yc + 0.10, yc + 0.62, gz0, gz1)
    # Tapered octagonal spirelet
    r_base = hw * 0.96
    yield role_stone, frustum(r_base, 0.08, yc + 0.12, yc + spire_h, x, z, sections=8, phase=pi / 8)
    # Carved crocket lugs ascending the 4 diagonal edges
    n_crockets = max(3, int(spire_h * 1.4))
    for k in range(n_crockets):
        t = (k + 0.5) / (n_crockets + 0.4)
        cy = yc + 0.2 + t * (spire_h - 0.35)
        r_at = r_base * (1.0 - t) + 0.08 * t
        lug = 0.09 + 0.05 * (1.0 - t)
        for a in (pi / 4, 3 * pi / 4, 5 * pi / 4, 7 * pi / 4):
            cx_l = x + (r_at + lug * 0.5) * cos(a)
            cz_l = z + (r_at + lug * 0.5) * sin(a)
            yield role_trim, block(cx_l - lug, cx_l + lug, cy - lug * 0.7, cy + lug * 0.9, cz_l - lug, cz_l + lug)
    # Finial fleur-de-lis / cross
    yf = yc + spire_h
    yield role_trim, frustum(0.16, 0.04, yf - 0.05, yf + 0.58, x, z, sections=8)
    yield role_trim, block(x - 0.22, x + 0.22, yf + 0.16, yf + 0.28, z - 0.05, z + 0.05)
    yield role_trim, block(x - 0.05, x + 0.05, yf + 0.16, yf + 0.28, z - 0.22, z + 0.22)


def quadripartite_vault(
    x0,
    x1,
    z0,
    z1,
    y_spring,
    y_crown,
    role_rib="rib",
    role_web="vault",
    role_boss="gold",
    n_seg=8,
    n_courses=6,
    rib_w=0.22,
    rib_h=0.28,
    web_t=0.14,
    include_transverse=(True, True),
    include_formeret=(True, True),
    include_ridge=True,
    wall_apex_drop=0.28,
):
    """Watertight Gothic ribbed quadripartite groin vault over [x0, x1] x [z0, z1].

    Yields transverse arches, wall formerets, diagonal ogives, optional ridge ribs,
    central carved keystone boss, and coursed masonry vault webs (severies).
    """
    xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    hx, hz = 0.5 * (x1 - x0), 0.5 * (z1 - z0)
    rise = y_crown - y_spring
    wall_rise = max(rise - wall_apex_drop, rise * 0.75)

    # Transverse ribs at z=z0 and z=z1 (spanning X)
    arch_x = pointed_arch_points(2 * hx, wall_rise, n_seg)
    for flag, z_pos in zip(include_transverse, (z0, z1)):
        if flag:
            pts = [(xm + u, y_spring + y, z_pos) for u, y in arch_x]
            yield from rib_chain(pts, rib_w * 1.15, rib_h * 1.12, role_rib, ref_normal=(0, 0, 1))

    # Longitudinal formeret / arcade ribs at x=x0 and x=x1 (spanning Z)
    arch_z = pointed_arch_points(2 * hz, wall_rise, n_seg)
    for flag, x_pos in zip(include_formeret, (x0, x1)):
        if flag:
            pts = [(x_pos, y_spring + y, zm + u) for u, y in arch_z]
            yield from rib_chain(pts, rib_w, rib_h, role_rib, ref_normal=(1, 0, 0))

    # Two diagonal ogive ribs meeting at central boss
    diag_half = sqrt(hx * hx + hz * hz)
    diag_pts_2d = pointed_arch_points(2 * diag_half, rise, n_seg)
    for sgn in (-1.0, 1.0):
        pts = [
            (xm + (u / diag_half) * hx, y_spring + y, zm + sgn * (u / diag_half) * hz)
            for u, y in diag_pts_2d
        ]
        yield from rib_chain(pts, rib_w * 0.92, rib_h * 0.96, role_rib, ref_normal=(-sgn * hz, 0, hx))

    # Optional longitudinal & transverse ridge ribs
    if include_ridge:
        for sx in (-1.0, 1.0):
            pts = []
            for k in range(5):
                t = k / 4.0
                y = y_crown - wall_apex_drop * (t * t)
                pts.append((xm + sx * t * hx, y, zm))
            yield from rib_chain(pts, rib_w * 0.72, rib_h * 0.74, role_rib, ref_normal=(0, 0, 1))
        for sz in (-1.0, 1.0):
            pts = []
            for k in range(5):
                t = k / 4.0
                y = y_crown - wall_apex_drop * (t * t)
                pts.append((xm, y, zm + sz * t * hz))
            yield from rib_chain(pts, rib_w * 0.72, rib_h * 0.74, role_rib, ref_normal=(1, 0, 0))

    # Carved central keystone boss
    yield role_boss, frustum(rib_w * 1.45, rib_w * 1.15, y_crown - rib_h * 0.85, y_crown + web_t * 0.9, xm, zm, sections=8)

    # Four coursed masonry vaulting webs (East, West, North, South)
    def y_diag(u):
        return y_spring + pointed_arch_y(u * diag_half, diag_half, rise)

    def y_ridge(u):
        return y_crown - wall_apex_drop * (u * u)

    def f_wall_z(v_abs):
        return pointed_arch_y(v_abs * hz, hz, wall_rise) / wall_rise

    def f_wall_x(v_abs):
        return pointed_arch_y(v_abs * hx, hx, wall_rise) / wall_rise

    u_grid = np.linspace(0.10, 1.0, n_courses + 1)
    v_grid = np.linspace(-1.0, 1.0, 5)
    lift = rib_h * 0.36  # seat web on rib extrados so ribs stand proud below!

    # East/West triangular cells
    for sx in (-1.0, 1.0):
        for iu in range(n_courses):
            u0, u1 = u_grid[iu], u_grid[iu + 1]
            for iv in range(len(v_grid) - 1):
                v0, v1 = v_grid[iv], v_grid[iv + 1]
                pts_bot = []
                pts_top = []
                for u_val, v_val in ((u0, v0), (u1, v0), (u0, v1), (u1, v1)):
                    px = xm + sx * u_val * hx
                    pz = zm + u_val * v_val * hz
                    py = y_diag(u_val) + (y_ridge(u_val) - y_diag(u_val)) * f_wall_z(abs(v_val)) + lift
                    pts_bot.append((px, py, pz))
                    pts_top.append((px, py + web_t, pz))
                yield role_web, hexa(
                    pts_bot[0], pts_bot[1], pts_top[0], pts_top[1],
                    pts_bot[2], pts_bot[3], pts_top[2], pts_top[3],
                )

    # North/South triangular cells
    for sz in (-1.0, 1.0):
        for iu in range(n_courses):
            u0, u1 = u_grid[iu], u_grid[iu + 1]
            for iv in range(len(v_grid) - 1):
                v0, v1 = v_grid[iv], v_grid[iv + 1]
                pts_bot = []
                pts_top = []
                for u_val, v_val in ((u0, v0), (u1, v0), (u0, v1), (u1, v1)):
                    px = xm + u_val * v_val * hx
                    pz = zm + sz * u_val * hz
                    py = y_diag(u_val) + (y_ridge(u_val) - y_diag(u_val)) * f_wall_x(abs(v_val)) + lift
                    pts_bot.append((px, py, pz))
                    pts_top.append((px, py + web_t, pz))
                yield role_web, hexa(
                    pts_bot[0], pts_bot[1], pts_top[0], pts_top[1],
                    pts_bot[2], pts_bot[3], pts_top[2], pts_top[3],
                )


def gothic_lancet_window(
    cx,
    y0,
    z_center,
    width,
    height,
    n_lancets=4,
    depth=0.38,
    axis="z",
    role_tracery="tracery",
    glass_roles=("glass_blue", "glass_red", "glass_gold"),
    n_transoms=4,
):
    """Rayonnant Gothic traceried stained-glass bay (mullions, pointed lancets, rose oculus, glass).

    When axis == 'z', the window lies in the X-Y plane at Z = z_center (spanning X around cx).
    When axis == 'x', the window lies in the Z-Y plane at X = cx (spanning Z around z_center).
    """
    hw = width * 0.5
    head_h = min(width * 0.62, height * 0.32)
    spring_y = y0 + height - head_h
    lancet_w = width / n_lancets
    lancet_arch_h = min(lancet_w * 0.92, head_h * 0.45)

    def pt(u, y, t):
        if axis == "z":
            return (cx + u, y, z_center + t)
        return (cx + t, y, z_center + u)

    def box_local(u0, u1, ya, yb, t0, t1):
        if axis == "z":
            return block(cx + u0, cx + u1, ya, yb, z_center + t0, z_center + t1)
        return block(cx + t0, cx + t1, ya, yb, z_center + u0, z_center + u1)

    # Outer pointed hood arch
    outer_arch = pointed_arch_points(width, head_h, n_half=8)
    outer_pts = [pt(u, spring_y + y, 0.0) for u, y in outer_arch]
    ref_n = (0, 0, 1) if axis == "z" else (1, 0, 0)
    yield from rib_chain(outer_pts, 0.16, depth, role_tracery, ref_normal=ref_n)

    # Sill & jamb mullions
    yield role_tracery, box_local(-hw - 0.08, hw + 0.08, y0 - 0.14, y0 + 0.06, -depth * 0.6, depth * 0.6)
    for k in range(n_lancets + 1):
        u = -hw + k * lancet_w
        mw = 0.085 if k in (0, n_lancets) or (n_lancets % 2 == 0 and k == n_lancets // 2) else 0.055
        top_y = spring_y + pointed_arch_y(abs(u), hw, head_h)
        yield role_tracery, box_local(u - mw, u + mw, y0, min(top_y, spring_y), -depth * 0.36, depth * 0.36)

    # Pointed lancet heads & stained glass lancet panes
    glass_t = 0.04
    for k in range(n_lancets):
        u_mid = -hw + (k + 0.5) * lancet_w
        sub_arch = pointed_arch_points(lancet_w * 0.92, lancet_arch_h, n_half=5)
        sub_pts = [pt(u_mid + u, spring_y - lancet_arch_h * 0.15 + y, 0.0) for u, y in sub_arch]
        yield from rib_chain(sub_pts, 0.085, depth * 0.55, role_tracery, ref_normal=ref_n)

        # Horizontal iron saddle bars / transoms & jewel stained-glass panes
        dy = (spring_y - y0) / n_transoms
        for j in range(n_transoms):
            ya = y0 + j * dy
            yb = ya + dy
            if j > 0:
                yield role_tracery, box_local(
                    u_mid - lancet_w * 0.46, u_mid + lancet_w * 0.46, ya - 0.035, ya + 0.035, -0.06, 0.06
                )
            g_role = glass_roles[(k + j) % len(glass_roles)]
            yield g_role, box_local(
                u_mid - lancet_w * 0.45, u_mid + lancet_w * 0.45, ya + 0.03, yb - 0.03, -glass_t, glass_t
            )
        # Glaze the pointed lancet arch head so there is no unglazed gap under the oculus
        g_head = glass_roles[(k + n_transoms) % len(glass_roles)]
        y_head0 = spring_y - lancet_arch_h * 0.12
        y_head1 = spring_y + lancet_arch_h * 0.72
        lw_b = lancet_w * 0.42
        lw_t = lancet_w * 0.10
        yield g_head, hexa(
            pt(u_mid - lw_b, y_head0, -glass_t),
            pt(u_mid + lw_b, y_head0, -glass_t),
            pt(u_mid - lw_t, y_head1, -glass_t),
            pt(u_mid + lw_t, y_head1, -glass_t),
            pt(u_mid - lw_b, y_head0, glass_t),
            pt(u_mid + lw_b, y_head0, glass_t),
            pt(u_mid - lw_t, y_head1, glass_t),
            pt(u_mid + lw_t, y_head1, glass_t),
        )

    # Tracery rose/oculus in the upper tympanum
    r_oc = min(hw * 0.44, head_h * 0.34)
    cy_oc = spring_y + head_h * 0.54
    if r_oc > 0.22:
        n_ring = 16
        ring_pts = [pt(r_oc * cos(i * tau / n_ring), cy_oc + r_oc * sin(i * tau / n_ring), 0.0) for i in range(n_ring)]
        yield from rib_chain(ring_pts, 0.09, depth * 0.55, role_tracery, closed=True, ref_normal=ref_n)
        # Radial rose spokes & glass petals
        n_petals = 8
        for p in range(n_petals):
            a0 = p * tau / n_petals
            a1 = (p + 1) * tau / n_petals
            am = 0.5 * (a0 + a1)
            yield from strut(
                pt(0.14 * cos(a0), cy_oc + 0.14 * sin(a0), 0.0),
                pt(r_oc * cos(a0), cy_oc + r_oc * sin(a0), 0.0),
                0.06,
                depth * 0.45,
                role_tracery,
                ref_normal=ref_n,
            )
            # Jewel glass petal wedge
            g_role = glass_roles[p % len(glass_roles)]
            r_in, r_out = 0.16, r_oc * 0.90
            yield g_role, hexa(
                pt(r_in * cos(a0 + 0.08), cy_oc + r_in * sin(a0 + 0.08), -glass_t),
                pt(r_out * cos(a0 + 0.08), cy_oc + r_out * sin(a0 + 0.08), -glass_t),
                pt(r_in * cos(a1 - 0.08), cy_oc + r_in * sin(a1 - 0.08), -glass_t),
                pt(r_out * cos(a1 - 0.08), cy_oc + r_out * sin(a1 - 0.08), -glass_t),
                pt(r_in * cos(a0 + 0.08), cy_oc + r_in * sin(a0 + 0.08), glass_t),
                pt(r_out * cos(a0 + 0.08), cy_oc + r_out * sin(a0 + 0.08), glass_t),
                pt(r_in * cos(a1 - 0.08), cy_oc + r_in * sin(a1 - 0.08), glass_t),
                pt(r_out * cos(a1 - 0.08), cy_oc + r_out * sin(a1 - 0.08), glass_t),
            )
        # Central oculus medallion
        yield glass_roles[-1], box_local(-0.15, 0.15, cy_oc - 0.15, cy_oc + 0.15, -glass_t * 1.1, glass_t * 1.1)


def rose_window(
    cx,
    cy,
    cz,
    radius,
    depth=0.45,
    axis="z",
    n_spokes=12,
    role_tracery="tracery",
    glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
):
    """Monumental Gothic wheel/rose window with concentric tracery rings, spokes, cusps & stained glass."""
    ref_n = (0, 0, 1) if axis == "z" else (1, 0, 0)

    def pt(u, v, t):
        if axis == "z":
            return (cx + u, cy + v, cz + t)
        return (cx + t, cy + v, cz + u)

    # Outer stone frame ring, inner tracery ring, central hub ring
    for r_ring, w_r, d_r, segs in (
        (radius, 0.24, depth, 32),
        (radius * 0.62, 0.12, depth * 0.72, 24),
        (radius * 0.24, 0.11, depth * 0.72, 16),
    ):
        pts = [pt(r_ring * cos(i * tau / segs), r_ring * sin(i * tau / segs), 0.0) for i in range(segs)]
        yield from rib_chain(pts, w_r, d_r, role_tracery, closed=True, ref_normal=ref_n)

    # Radial spokes + bifoliate outer sub-spokes + stained glass petals
    glass_t = 0.045
    for k in range(n_spokes):
        a0 = k * tau / n_spokes
        a1 = (k + 1) * tau / n_spokes
        am = 0.5 * (a0 + a1)
        # Main spoke
        yield from strut(
            pt(radius * 0.24 * cos(a0), radius * 0.24 * sin(a0), 0.0),
            pt(radius * 0.98 * cos(a0), radius * 0.98 * sin(a0), 0.0),
            0.09,
            depth * 0.65,
            role_tracery,
            ref_normal=ref_n,
        )
        # Secondary outer spoke
        yield from strut(
            pt(radius * 0.62 * cos(am), radius * 0.62 * sin(am), 0.0),
            pt(radius * 0.98 * cos(am), radius * 0.98 * sin(am), 0.0),
            0.075,
            depth * 0.58,
            role_tracery,
            ref_normal=ref_n,
        )
        # Inner stained-glass petal
        g_in = glass_roles[k % len(glass_roles)]
        r0, r1 = radius * 0.27, radius * 0.59
        da = 0.04
        yield g_in, hexa(
            pt(r0 * cos(a0 + da), r0 * sin(a0 + da), -glass_t),
            pt(r1 * cos(a0 + da), r1 * sin(a0 + da), -glass_t),
            pt(r0 * cos(a1 - da), r0 * sin(a1 - da), -glass_t),
            pt(r1 * cos(a1 - da), r1 * sin(a1 - da), -glass_t),
            pt(r0 * cos(a0 + da), r0 * sin(a0 + da), glass_t),
            pt(r1 * cos(a0 + da), r1 * sin(a0 + da), glass_t),
            pt(r0 * cos(a1 - da), r0 * sin(a1 - da), glass_t),
            pt(r1 * cos(a1 - da), r1 * sin(a1 - da), glass_t),
        )
        # Two outer stained-glass petals
        for sub, (sa0, sa1) in enumerate(((a0 + da, am - da), (am + da, a1 - da))):
            g_out = glass_roles[(k + sub + 1) % len(glass_roles)]
            ro0, ro1 = radius * 0.65, radius * 0.94
            yield g_out, hexa(
                pt(ro0 * cos(sa0), ro0 * sin(sa0), -glass_t),
                pt(ro1 * cos(sa0), ro1 * sin(sa0), -glass_t),
                pt(ro0 * cos(sa1), ro0 * sin(sa1), -glass_t),
                pt(ro1 * cos(sa1), ro1 * sin(sa1), -glass_t),
                pt(ro0 * cos(sa0), ro0 * sin(sa0), glass_t),
                pt(ro1 * cos(sa0), ro1 * sin(sa0), glass_t),
                pt(ro0 * cos(sa1), ro0 * sin(sa1), glass_t),
                pt(ro1 * cos(sa1), ro1 * sin(sa1), glass_t),
            )
    # Central rosette glass medallion
    yield glass_roles[2 % len(glass_roles)], hexa(
        pt(-radius * 0.21, -radius * 0.21, -glass_t),
        pt(radius * 0.21, -radius * 0.21, -glass_t),
        pt(-radius * 0.21, radius * 0.21, -glass_t),
        pt(radius * 0.21, radius * 0.21, -glass_t),
        pt(-radius * 0.21, -radius * 0.21, glass_t),
        pt(radius * 0.21, -radius * 0.21, glass_t),
        pt(-radius * 0.21, radius * 0.21, glass_t),
        pt(radius * 0.21, radius * 0.21, glass_t),
    )
