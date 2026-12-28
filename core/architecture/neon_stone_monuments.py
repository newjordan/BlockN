"""Standalone lazy index and shared watertight masonry primitives for Neon World Stone."""
from importlib import import_module
from math import cos, pi, sin, tau

import numpy as np
import trimesh

from .kigumi import _U, _V, _W, _UNIT

STREAMS = (
    'hagia_sophia',
    'angkor_quincunx',
    'isfahan_four_iwan',
    'petra_khazneh',
    'taj_charbagh',
    'pont_du_gard',
    'roman_pantheon',
    'florence_cupola',
    'chichen_el_castillo',
    'cordoba_hypostyle',
    'borobudur_mandala',
    'chartres_choir',
    'colosseum_flavian',
    'abu_simbel_great',
    'parthenon_acropolis',
    'lalibela_giorgis',
    'kailasa_ellora',
    'machu_picchu_torreon',
    'samarkand_registan',
    'sanchi_great_stupa',
    'karnak_hypostyle',
    'pisa_campanile',
    'alhambra_lions',
    'great_zimbabwe_enclosure',
    'dome_of_the_rock',
    'st_basil_pokrovsky',
    'djenne_sudano',
    'brihadisvara_thanjavur',
    'krak_des_chevaliers',
    'mont_saint_michel',
    'epidaurus_theatre',
    'baalbek_bacchus',
    'persepolis_apadana',
    'ziggurat_ur',
    'sagrada_nativity',
    'stonehenge_trilithons',
    'giza_khufu_pyramid',
    'potala_lhasa',
    'qutb_minar_delhi',
    'palmyra_bel',
)

_FACES_POS = _UNIT.faces.copy()
_FACES_NEG = _UNIT.faces[:, [0, 2, 1]].copy()


def builder(name):
    """Resolve members(**options) for a registered world-stone monument."""
    if name not in STREAMS:
        raise KeyError(f'unknown world-stone monument: {name}')
    return import_module(f'.neon_stone_{name}', __package__).members


def hex_solid(verts):
    """Build a guaranteed outward-oriented watertight hexahedron from 8 vertices."""
    v = np.asarray(verts, dtype=float)
    tris = v[_FACES_POS]
    vol6 = np.einsum('ij,ij->i', tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()
    if abs(vol6) < 1e-11:
        raise ValueError(f'degenerate hexahedron (6*vol={vol6})')
    faces = _FACES_POS if vol6 > 0 else _FACES_NEG
    return trimesh.Trimesh(v, faces.copy(), process=False)


def block(x0, x1, y0, y1, z0, z1):
    """Axis-aligned watertight stone block."""
    if min(x1 - x0, y1 - y0, z1 - z0) <= 1e-9:
        raise ValueError(f'empty block: {(x0, x1, y0, y1, z0, z1)}')
    v = np.column_stack((x0 + (x1 - x0) * _U, y0 + (y1 - y0) * _V, z0 + (z1 - z0) * _W))
    return trimesh.Trimesh(v, _FACES_POS.copy(), process=False)


def cylinder_y(r_bot, y0, y1, x=0.0, z=0.0, sections=16, r_top=None):
    """Watertight vertical cylinder or frustum centered at (x, y, z), Y-up."""
    if y1 <= y0 + 1e-9 or r_bot <= 1e-9:
        raise ValueError('invalid cylinder dimensions')
    rt = r_bot if r_top is None else r_top
    if rt <= 1e-9:
        raise ValueError('invalid cylinder top radius')
    angles = np.linspace(0.0, tau, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    bot = np.column_stack((x + r_bot * ca, np.full(sections, y0), z + r_bot * sa))
    top = np.column_stack((x + rt * ca, np.full(sections, y1), z + rt * sa))
    c_bot = np.array([[x, y0, z]])
    c_top = np.array([[x, y1, z]])
    verts = np.vstack((bot, top, c_bot, c_top))
    cb, ct = 2 * sections, 2 * sections + 1
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        # Outward normals: angle increases from +X toward +Z (CW from +Y),
        # so tangent (+angle) x (+Y) points radially INWARD; reverse for outward.
        faces.append([i, j, sections + j])
        faces.append([i, sections + j, sections + i])
        faces.append([cb, j, i])
        faces.append([ct, sections + i, sections + j])
    f = np.asarray(faces, dtype=np.int64)
    tris = verts[f]
    vol6 = np.einsum('ij,ij->i', tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()
    if vol6 < 0:
        f = f[:, [0, 2, 1]]
    return trimesh.Trimesh(verts, f, process=False)


def prism_y(poly_xz, y0, y1):
    """Watertight vertical prism from a 2D convex polygon of (x, z) vertices."""
    pts = np.asarray(poly_xz, dtype=float)
    n = len(pts)
    if n < 3 or y1 <= y0 + 1e-9:
        raise ValueError('invalid prism')
    cx, cz = pts.mean(axis=0)
    bot = np.column_stack((pts[:, 0], np.full(n, y0), pts[:, 1]))
    top = np.column_stack((pts[:, 0], np.full(n, y1), pts[:, 1]))
    verts = np.vstack((bot, top, [[cx, y0, cz], [cx, y1, cz]]))
    cb, ct = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([cb, j, i])
        faces.append([ct, n + i, n + j])
    f = np.asarray(faces, dtype=np.int64)
    tris = verts[f]
    vol6 = np.einsum('ij,ij->i', tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()
    if vol6 < 0:
        f = f[:, [0, 2, 1]]
    return trimesh.Trimesh(verts, f, process=False)


def ring_wedge(r0, r1, y0, y1, a0, a1, cx=0.0, cz=0.0, drop=0.0, r_top_shift=0.0):
    """Curved annular masonry block spanning angle [a0, a1] and radius [r0, r1]."""
    r = r0 + (r1 - r0) * _U + r_top_shift * _V
    a = a0 + (a1 - a0) * _W
    y = y0 + (y1 - y0) * _V + drop * _U
    return hex_solid(np.column_stack((cx + r * np.cos(a), y, cz + r * np.sin(a))))


def voussoir_arch(cx, cy, cz, r_in, r_out, depth, n, *,
                  axis='z', a0=0.0, a1=pi, role='voussoir',
                  keystone_role=None, keystone_boost=0.0, gap=0.0):
    """Yield n radial stone voussoirs forming an arch in the XY (axis='z') or ZY (axis='x') plane."""
    half = depth * 0.5
    da = (a1 - a0) / n
    mid = n // 2
    for i in range(n):
        t0 = a0 + i * da + gap
        t1 = a0 + (i + 1) * da - gap
        ro = r_out + (keystone_boost if (keystone_role and i == mid) else 0.0)
        r = r_in + (ro - r_in) * _U
        ang = t0 + (t1 - t0) * _V
        s = (-half) + depth * _W
        u_coord = r * np.cos(ang)
        v_coord = r * np.sin(ang)
        if axis == 'z':
            verts = np.column_stack((cx + u_coord, cy + v_coord, cz + s))
        elif axis == 'x':
            verts = np.column_stack((cx + s, cy + v_coord, cz + u_coord))
        else:
            raise ValueError(f'unsupported arch axis: {axis}')
        rname = keystone_role if (keystone_role and i == mid) else role
        yield rname, hex_solid(verts)


def pointed_voussoir_arch(cx, cy, cz, half_span, rise, thick, depth, n_half, *,
                          axis='z', role='voussoir', keystone_role=None):
    """Two-center pointed arch built from radial stone voussoirs (both halves)."""
    # Circle center offset inward from springing so arc passes through (half_span, 0) and (0, rise).
    # (half_span + d)^2 = R^2 and d^2 + rise^2 = R^2 => d = (rise^2 - half_span^2) / (2 * half_span)
    d = (rise * rise - half_span * half_span) / (2.0 * half_span)
    r_in = half_span + d
    r_out = r_in + thick
    a_max = float(np.arctan2(rise, d))
    half_d = depth * 0.5
    for side in (-1, 1):
        for i in range(n_half):
            t0 = a_max * i / n_half
            t1 = a_max * (i + 1) / n_half
            r = r_in + (r_out - r_in) * _U
            ang = t0 + (t1 - t0) * _V
            s = -half_d + depth * _W
            u_local = side * (-d + r * np.cos(ang))
            v_local = r * np.sin(ang)
            # Clamp apex plane x=0 on last voussoir for tight crown joint
            if i == n_half - 1:
                if side > 0:
                    u_local = np.maximum(u_local, 0.0)
                else:
                    u_local = np.minimum(u_local, 0.0)
            if axis == 'z':
                verts = np.column_stack((cx + u_local, cy + v_local, cz + s))
            else:
                verts = np.column_stack((cx + s, cy + v_local, cz + u_local))
            rname = keystone_role if (keystone_role and i == n_half - 1) else role
            yield rname, hex_solid(verts)


def dome_course_block(cx, cy, cz, r0_in, y0_in, r0_out, y0_out,
                      r1_in, y1_in, r1_out, y1_out, a0, a1):
    """Single curved masonry block between two latitude circles (0=lower, 1=upper)."""
    r_in = r0_in + (r1_in - r0_in) * _V
    r_out = r0_out + (r1_out - r0_out) * _V
    y_in = y0_in + (y1_in - y0_in) * _V
    y_out = y0_out + (y1_out - y0_out) * _V
    r = r_in + (r_out - r_in) * _U
    y = y_in + (y_out - y_in) * _U
    a = a0 + (a1 - a0) * _W
    return hex_solid(np.column_stack((cx + r * np.cos(a), cy + y, cz + r * np.sin(a))))


def rotate_y(parts, angle, origin=(0.0, 0.0, 0.0), shift=(0.0, 0.0, 0.0)):
    """Rotate (role, mesh) stream around vertical Y axis passing through origin."""
    c, s = cos(angle), sin(angle)
    ox, oy, oz = origin
    sx, sy, sz = shift
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    orig = np.array([ox, oy, oz])
    dest = np.array([ox + sx, oy + sy, oz + sz])
    for role, mesh in parts:
        m = mesh.copy()
        m.vertices = (m.vertices - orig) @ rot + dest
        yield role, m


def mirror_parts(parts, mx=False, mz=False):
    """Mirror (role, mesh) stream across X=0 and/or Z=0 while preserving outward normals."""
    sx = -1.0 if mx else 1.0
    sz = -1.0 if mz else 1.0
    flip = mx ^ mz
    for role, mesh in parts:
        m = mesh.copy()
        m.vertices = m.vertices * [sx, 1.0, sz]
        if flip:
            m.faces = m.faces[:, [0, 2, 1]]
        yield role, m
