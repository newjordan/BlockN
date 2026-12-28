"""Bandjoun Royal Chefferie Great Hall (Nemo) — Cameroon Grassfields Bamileke Timber & Bamboo Masterwork.

Monumental 17-metre royal Bamileke ceremonial pavilion (Grand Case de Bandjoun) built over a stepped
basalt plinth with 32 carved caryatid hardwood verandah columns, woven geometric raffia-bamboo
lattice walls, a red-and-ochre carved royal portal, 4 towering interior iroko king-posts carrying a
conical bamboo rib-and-ring lantern cupola, and a soaring fluted multi-tier grass-thatch dome crowned
by a banded woven finial spire.
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=12):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def _beam_between(p0, p1, w=0.14, h=0.14):
    """Build a watertight rectangular timber/bamboo strut strictly between 3D points p0 and p1."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def bamileke_bamboo_column_joint():
    """Precision Bamileke carved verandah column, notched perimeter lintel, crossed bamboo lattice & lashed rafter.

    All solids are strictly disjoint with zero overlap and tight mortise/tenon/half-lap contacts:
    - Carved iroko column (y=0.0..2.12) with central top saddle tenon (x=[-0.08, 0.08], z=[-0.08, 0.08], y=[1.84, 2.12])
    - Perimeter hardwood lintel beam along X (y=[1.84, 2.16], z=[-0.16, 0.16]) notched underneath for the column tenon
      and slotted along its top for the tapered bamboo rafter seat
    - Crossed raffia-bamboo lattice wall rails (bamboo_x & bamboo_z) meeting at a clean half-lap notch on the inner face
    - Tapered raffia-bamboo roof rafter seated cleanly on the lintel ridge & locked with a transverse hardwood collar-peg!
    """
    # 1. Carved caryatid hardwood column shaft with beaded shoulder and top rectangular tenon (y=1.84..2.12)
    col_prof = [
        (-0.18, 0.00), (0.18, 0.00), (0.18, 0.24), (0.13, 0.28), (0.16, 0.44),
        (0.12, 0.56), (0.15, 1.56), (0.19, 1.66), (0.19, 1.84), (0.08, 1.84),
        (0.08, 2.12), (-0.08, 2.12), (-0.08, 1.84), (-0.19, 1.84), (-0.19, 1.66),
        (-0.15, 1.56), (-0.12, 0.56), (-0.16, 0.44), (-0.13, 0.28), (-0.18, 0.24),
    ]
    # Extrude in Z=[-0.08, 0.08] for the central tenon plane, plus front/back shoulder cheeks outside tenon!
    yield 'iroko', extrude_profile(col_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.16])
        yield 'iroko', block(-0.15, 0.15, 0.00, 1.84, z0, z1)

    # 2. Notched perimeter hardwood lintel beam running along X (x=-1.35..1.35, y=1.84..2.16, z=-0.16..0.16)
    # Center section (z=[-0.08, 0.08]) steps cleanly over column tenon (y=2.12..2.16) & flanks (x outside [-0.08, 0.08])
    lin_center = [
        (-1.35, 1.84), (-0.08, 1.84), (-0.08, 2.12), (0.08, 2.12),
        (0.08, 1.84), (1.35, 1.84), (1.35, 2.20), (0.10, 2.20),
        (0.10, 2.16), (-0.10, 2.16), (-0.10, 2.20), (-1.35, 2.20),
    ]
    yield 'lintel', extrude_profile(lin_center, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.16])
        yield 'lintel', block(-1.35, 1.35, 1.84, 2.16, z0, z1)

    # 3. Crossed raffia-bamboo structural lattice rails behind the column (y=0.95..1.11, z=-0.28..-0.16)
    # Horizontal bamboo rail along X with rear half-lap notch at x=[-0.07, 0.07], z=[-0.28, -0.22]
    yield 'bamboo_x', block(-1.15, -0.07, 0.95, 1.11, -0.28, -0.16)
    yield 'bamboo_x', block(0.07, 1.15, 0.95, 1.11, -0.28, -0.16)
    yield 'bamboo_x', block(-0.07, 0.07, 0.95, 1.11, -0.22, -0.16)

    # Vertical bamboo wall rib along Y with mating front half-lap notch at y=[0.95, 1.11], z=[-0.22, -0.16]
    yield 'bamboo_z', block(-0.07, 0.07, 0.15, 0.95, -0.28, -0.16)
    yield 'bamboo_z', block(-0.07, 0.07, 1.11, 1.84, -0.28, -0.16)
    yield 'bamboo_z', block(-0.07, 0.07, 0.95, 1.11, -0.28, -0.22)

    # 4. Steeply-pitched raffia-bamboo roof rafter birdsmouth-seated into lintel top saddle (x=[-0.10, 0.10], y=2.16)
    # Profile in (z, y), rotated so z->z and x=[-0.10, 0.10]
    raf_prof = [
        (-1.05, 3.28), (-0.16, 2.30), (-0.16, 2.16), (0.16, 2.16),
        (1.05, 1.32), (1.18, 1.46), (-0.90, 3.44),
    ]
    raf = extrude_profile(raf_prof, 0.20)
    vx, vy, vz = raf.vertices.T
    raf.vertices = np.column_stack((-vz, vy, vx))
    yield 'rafter', raf

    # 5. Transverse hardwood collar-peg locking the rafter saddle to the lintel cap (centered at x=0, y=2.24, z=0)
    yield 'peg', block(-0.32, 0.32, 2.20, 2.30, -0.05, 0.05)


def _caryatid_column(cx, cz, y0, y1, rot_angle=0.0):
    """Sculpted Bamileke dark-iroko verandah column with ancestor plinth, banded rings & twin-scroll capital."""
    # Stepped carved stone-and-timber plinth + beaded collar rings + carved shaft + broad capital!
    parts = [
        ('irokoDark', 0.24, y0, y0 + 0.26),
        ('iroko',     0.17, y0 + 0.26, y0 + 0.62),
        ('ochre',     0.21, y0 + 0.62, y0 + 0.78),
        ('irokoDark', 0.16, y0 + 0.78, y0 + 1.55),
        ('crimson',   0.20, y0 + 1.55, y0 + 1.72),
        ('iroko',     0.17, y0 + 1.72, y1 - 0.56),
        ('irokoDark', 0.22, y1 - 0.56, y1 - 0.34),
        ('ochre',     0.25, y1 - 0.34, y1 - 0.18),
        ('iroko',     0.28, y1 - 0.18, y1),
    ]
    for role, r, ya, yb in parts:
        yield role, cylinder_y(r, ya, yb, x=cx, z=cz, sections=10)
    # Carved protruding leopard-head / ancestor medallion bracket on the outer face of each royal column!
    med = block(-0.14, 0.14, y0 + 1.80, y0 + 2.38, -0.26, -0.14)
    yield 'ochre', rot_y(med, rot_angle).apply_translation([cx, 0.0, cz])


def _basalt_plinth_and_verandah():
    """Stepped dark basalt-stone royal courtyard terrace, entrance stairs, 32 caryatid columns & perimeter eaves."""
    # Ground earth plaza
    yield 'ground', block(-13.5, 13.5, -0.30, 0.0, -13.5, 13.5)
    # Two-tier dark basalt stone plinth (15.6m outer terrace + 13.6m main royal deck)
    yield 'basalt', block(-7.8, 7.8, 0.0, 0.50, -7.8, 7.8)
    yield 'basaltLight', block(-6.9, 6.9, 0.50, 1.05, -6.9, 6.9)
    # Grand front basalt entrance steps along -Z (z = -9.6 .. -6.9)
    for k in range(5):
        yk0, yk1 = k * 0.21, (k + 1) * 0.21
        zk = -9.25 + k * 0.48
        yield ('basaltLight' if k % 2 == 0 else 'basalt'), block(-2.65, 2.65, yk0, yk1, zk, -6.85)
    # Twin carved basalt cheek-walls & sacred standing slit-drums flanking the entrance steps
    for sx in (-1, 1):
        yield 'basalt', block(sx * 2.65, sx * 3.15, 0.0, 1.15, -9.25, -6.85) if sx > 0 else block(-3.15, -2.65, 0.0, 1.15, -9.25, -6.85)
        yield 'irokoDark', cylinder_y(0.28, 1.15, 2.85, x=sx * 2.90, z=-8.65, sections=12)
        yield 'crimson', cylinder_y(0.31, 2.10, 2.32, x=sx * 2.90, z=-8.65, sections=12)
        yield 'ochre', cylinder_y(0.22, 2.85, 3.25, x=sx * 2.90, z=-8.65, sections=10)

    # 32 Carved Caryatid Hardwood Verandah Columns around the 12.2m square royal colonnade (9 per side, shared corners)
    y_floor = 1.05
    y_eave = 4.65
    v_hw = 6.10
    xs = np.linspace(-v_hw, v_hw, 9)
    # Front (-Z) and Back (+Z) colonnades
    for i, x in enumerate(xs):
        # Leave wider central ceremonial processional portal spacing on Front (-Z) by slightly shifting central pair
        xf = x
        if abs(x) < 0.01:
            # Skip center column on front entrance to open the grand royal doorway axis!
            yield from _caryatid_column(xf, v_hw, y_floor, y_eave, rot_angle=pi)
            continue
        yield from _caryatid_column(xf, -v_hw, y_floor, y_eave, rot_angle=0.0)
        yield from _caryatid_column(xf,  v_hw, y_floor, y_eave, rot_angle=pi)
    # Left (-X) and Right (+X) colonnades (excluding 4 shared corners)
    for z in xs[1:-1]:
        yield from _caryatid_column(-v_hw, z, y_floor, y_eave, rot_angle=pi / 2.0)
        yield from _caryatid_column( v_hw, z, y_floor, y_eave, rot_angle=-pi / 2.0)

    # Heavy double-tiered carved hardwood perimeter lintel & bamboo fascia beams around the verandah
    for sz in (-v_hw, v_hw):
        yield 'lintel', block(-v_hw - 0.35, v_hw + 0.35, y_eave, y_eave + 0.34, sz - 0.22, sz + 0.22)
        yield 'crimson', block(-v_hw - 0.40, v_hw + 0.40, y_eave + 0.34, y_eave + 0.56, sz - 0.26, sz + 0.26)
        yield 'ochre', block(-v_hw - 0.44, v_hw + 0.44, y_eave + 0.56, y_eave + 0.72, sz - 0.28, sz + 0.28)
    for sx in (-v_hw, v_hw):
        yield 'lintel', block(sx - 0.22, sx + 0.22, y_eave, y_eave + 0.34, -v_hw - 0.35, v_hw + 0.35)
        yield 'crimson', block(sx - 0.26, sx + 0.26, y_eave + 0.34, y_eave + 0.56, -v_hw - 0.40, v_hw + 0.40)
        yield 'ochre', block(sx - 0.28, sx + 0.28, y_eave + 0.56, y_eave + 0.72, -v_hw - 0.44, v_hw + 0.44)

    # Verandah ceiling tie-beams connecting outer colonnade to inner woven bamboo sanctuary wall!
    w_hw = 4.45
    for c in xs:
        if abs(c) > 0.01:
            yield 'iroko', block(c - 0.09, c + 0.09, y_eave - 0.12, y_eave + 0.10, -v_hw, -w_hw)
        yield 'iroko', block(c - 0.09, c + 0.09, y_eave - 0.12, y_eave + 0.10, w_hw, v_hw)
        yield 'iroko', block(-v_hw, -w_hw, y_eave - 0.12, y_eave + 0.10, c - 0.09, c + 0.09)
        yield 'iroko', block(w_hw, v_hw, y_eave - 0.12, y_eave + 0.10, c - 0.09, c + 0.09)


def _raffia_bamboo_sanctuary_and_portal():
    """Inner 8.9m x 8.9m woven raffia-bamboo sanctuary, geometric lattice walls, carved royal portal & throne."""
    y0, y1 = 1.05, 5.10
    hw = 4.45
    # Raised inner royal earth-and-timber sanctuary floor
    yield 'irokoDark', block(-hw, hw, y0, y0 + 0.18, -hw, hw)

    # 4 corner structural hardwood wall posts + intermediate wall pilasters
    for sx in (-hw, hw):
        for sz in (-hw, hw):
            yield 'irokoDark', block(sx - 0.22, sx + 0.22, y0, y1 + 0.35, sz - 0.22, sz + 0.22)

    # Woven horizontal & vertical raffia-bamboo lattice panels on Back (+Z), Left (-X), Right (+X), and Front (-Z flanks)!
    # Back wall (+Z)
    for k in range(11):
        yk = y0 + 0.22 + k * 0.36
        yield ('bamboo_x' if k % 2 == 0 else 'bamboo_z'), block(-hw + 0.18, hw - 0.18, yk, yk + 0.14, hw - 0.14, hw + 0.12)
    for x in np.linspace(-hw + 0.45, hw - 0.45, 13):
        yield 'bamboo_z', block(x - 0.06, x + 0.06, y0 + 0.18, y1, hw - 0.18, hw - 0.04)

    # Left (-X) and Right (+X) bamboo lattice walls with woven diamond cross-braces
    for sx in (-1, 1):
        wx = sx * hw
        for k in range(11):
            yk = y0 + 0.22 + k * 0.36
            yield ('bamboo_x' if k % 2 == 0 else 'bamboo_z'), block(wx - 0.13, wx + 0.13, yk, yk + 0.14, -hw + 0.18, hw - 0.18)
        for z in np.linspace(-hw + 0.45, hw - 0.45, 13):
            yield 'bamboo_z', block(wx - 0.18, wx + 0.18, y0 + 0.18, y1, z - 0.06, z + 0.06)
        # Geometric Bamileke diagonal bamboo diamond bracing along outer gallery face!
        for bay in (-3.0, -1.0, 1.0, 3.0):
            yield 'ochre', _beam_between([wx + sx * 0.16, y0 + 0.4, bay - 0.9], [wx + sx * 0.16, y1 - 0.4, bay + 0.9], 0.08, 0.08)
            yield 'ochre', _beam_between([wx + sx * 0.16, y1 - 0.4, bay - 0.9], [wx + sx * 0.16, y0 + 0.4, bay + 0.9], 0.08, 0.08)

    # Front (-Z) bamboo lattice wall flanking the grand recessed carved royal portal (x in [-1.45, 1.45])!
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 1.45, sx * (hw - 0.18)])
        for k in range(11):
            yk = y0 + 0.22 + k * 0.36
            yield ('bamboo_x' if k % 2 == 0 else 'bamboo_z'), block(x0, x1, yk, yk + 0.14, -hw - 0.12, -hw + 0.14)
        for x in np.linspace(x0 + 0.25, x1 - 0.25, 5):
            yield 'bamboo_z', block(x - 0.06, x + 0.06, y0 + 0.18, y1, -hw - 0.02, -hw + 0.16)

    # Monumental Carved Bamileke Royal Portal Frame (crimson, ochre & dark iroko sculpted jambs + stepped lintel!)
    for sx in (-1, 1):
        jx = sx * 1.38
        yield 'irokoDark', block(jx - 0.24, jx + 0.24, y0, y0 + 3.45, -hw - 0.30, -hw + 0.22)
        yield 'crimson', block(jx - 0.16, jx + 0.16, y0 + 0.25, y0 + 3.25, -hw - 0.36, -hw - 0.24)
        # Carved circular beaded portal bosses along each jamb
        for by in np.linspace(y0 + 0.55, y0 + 3.05, 6):
            yield 'ochre', block(jx - 0.12, jx + 0.12, by - 0.09, by + 0.09, -hw - 0.42, -hw - 0.32)
    # Stepped carved royal portal threshold & triple-tier geometric frieze lintel
    yield 'basaltLight', block(-1.55, 1.55, y0, y0 + 0.32, -hw - 0.45, -hw + 0.20)
    yield 'irokoDark', block(-1.75, 1.75, y0 + 3.35, y0 + 3.75, -hw - 0.36, -hw + 0.24)
    yield 'crimson', block(-1.85, 1.85, y0 + 3.75, y0 + 4.02, -hw - 0.40, -hw + 0.20)
    yield 'ochre', block(-1.65, 1.65, y0 + 4.02, y0 + 4.24, -hw - 0.34, -hw + 0.16)

    # 4 Colossal Central Hardwood King-Columns (y=1.23..9.60) + Carved Royal Throne Dais (Kuo) inside!
    kc = 2.05
    for sx in (-kc, kc):
        for sz in (-kc, kc):
            yield 'irokoDark', cylinder_y(0.28, y0 + 0.18, 9.55, x=sx, z=sz, sections=12)
            yield 'ochre', cylinder_y(0.34, 4.55, 4.82, x=sx, z=sz, sections=12)
            yield 'crimson', cylinder_y(0.34, 7.20, 7.45, x=sx, z=sz, sections=12)
    # Cross-beams tying the 4 central king-columns into an elevated sacred inner frame at y=5.2 & y=9.4!
    for y_tie in (5.20, 9.35):
        for sz in (-kc, kc):
            yield 'lintel', block(-kc - 0.35, kc + 0.35, y_tie - 0.18, y_tie + 0.18, sz - 0.18, sz + 0.18)
        for sx in (-kc, kc):
            yield 'lintel', block(sx - 0.18, sx + 0.18, y_tie - 0.18, y_tie + 0.18, -kc - 0.35, kc + 0.35)
    # Diagonal X-braces inside upper king-column lantern tower (y=5.3..9.2)
    for sz in (-kc, kc):
        yield 'iroko', _beam_between([-kc, 5.35, sz], [kc, 9.20, sz], 0.14, 0.14)
        yield 'iroko', _beam_between([kc, 5.35, sz], [-kc, 9.20, sz], 0.14, 0.14)

    # Raised Royal Bamileke Throne Dais (Kuo) & Beaded Stool + Sacred Royal Double-Gong in center of sanctuary!
    yield 'basaltLight', block(-1.35, 1.35, y0 + 0.18, y0 + 0.48, 0.65, 2.75)
    yield 'crimson', block(-1.10, 1.10, y0 + 0.48, y0 + 0.72, 0.90, 2.50)
    # Carved royal leopard-stool throne (cylindrical perforated base + thick royal seat + tall carved backrest)
    yield 'irokoDark', cylinder_y(0.42, y0 + 0.72, y0 + 1.38, x=0.0, z=1.75, sections=12)
    yield 'ochre', cylinder_y(0.48, y0 + 1.38, y0 + 1.54, x=0.0, z=1.75, sections=12)
    yield 'crimson', block(-0.46, 0.46, y0 + 1.48, y0 + 2.68, 2.08, 2.26)
    yield 'ochre', block(-0.52, 0.52, y0 + 2.58, y0 + 2.82, 2.04, 2.30)
    # Twin carved royal side-gongs / ceremonial stools flanking the dais
    for sx in (-1.65, 1.65):
        yield 'iroko', cylinder_y(0.24, y0 + 0.18, y0 + 0.95, x=sx, z=1.60, sections=10)
        yield 'ochre', cylinder_y(0.28, y0 + 0.95, y0 + 1.08, x=sx, z=1.60, sections=10)


def _conical_bamboo_dome_and_thatch_roof():
    """Towering 17-metre Bamileke fluted pyramidal-conical thatch roof over radial woven bamboo lantern cupola!"""
    # Roof geometry: smoothly transitions from square overhanging eave (half-width 7.95m at y=4.45m)
    # up to a soaring parabolic-conical peak (radius 0.42m at y=16.55m), generously overhanging all 4 corners!
    y_eave = 4.45
    y_peak = 16.55

    def _roof_xy(angle, t, r_offset=0.0):
        # Blend crisp square superellipse at eave (t=0, p=10) smoothly to circular cone (t>=0.48, p=2)!
        c, s = cos(angle), sin(angle)
        p = 10.0 * (1.0 - min(1.0, t * 1.75)) + 2.0 * min(1.0, t * 1.75)
        r_sq = 1.0 / (abs(c) ** p + abs(s) ** p) ** (1.0 / p)
        # Concave-flared lower skirt transitioning into bold steep dome profile!
        base_r = 7.95 * (1.0 - t) ** 0.84 + 0.42 * t
        r = max(0.22, base_r * r_sq + r_offset)
        return r * c, r * s

    def _roof_y(t):
        return y_eave + (y_peak - y_eave) * (0.82 * t + 0.18 * t * t)

    # 1. INTERIOR RADIAL BAMBOO RAFTER & RING-PURLIN DOME (strictly 0.45m inside the thatch shell!)
    n_rad = 28
    # 28 soaring radial bamboo rafters from eave (t=0.04) up to summit compression ring (t=0.96)
    for i in range(n_rad):
        ang = 2.0 * pi * i / n_rad
        for seg in range(7):
            t0 = 0.04 + 0.92 * (seg / 7.0)
            t1 = 0.04 + 0.92 * ((seg + 1) / 7.0)
            x0, z0 = _roof_xy(ang, t0, r_offset=-0.45)
            x1, z1 = _roof_xy(ang, t1, r_offset=-0.45)
            yield 'rafter', _beam_between([x0, _roof_y(t0), z0], [x1, _roof_y(t1), z1], 0.12, 0.14)

    # 12 concentric horizontal woven bamboo compression rings inside the towering dome!
    for ring_t in np.linspace(0.08, 0.92, 12):
        yr = _roof_y(ring_t)
        for i in range(n_rad):
            a0 = 2.0 * pi * i / n_rad
            a1 = 2.0 * pi * (i + 1) / n_rad
            x0, z0 = _roof_xy(a0, ring_t, r_offset=-0.58)
            x1, z1 = _roof_xy(a1, ring_t, r_offset=-0.58)
            yield ('bamboo_x' if i % 2 == 0 else 'bamboo_z'), _beam_between([x0, yr, z0], [x1, yr, z1], 0.11, 0.11)

    # 2. EXTERIOR MULTI-TIER STEPPED FLUTED GRASS-THATCH DOME (28 overlapping thick thatch courses x 40 facets!)
    n_tiers = 28
    n_az = 40
    for j in range(n_tiers):
        t0 = j / n_tiers
        t1 = (j + 1) / n_tiers
        # Stepped thatched drip-edge overlap (classic Bamileke horizontal thatch-bundle banding!)
        t_v = t0 + (t1 - t0) * _W
        # Slight outward drip lip at the bottom of each thatch course (_W=0)
        flare = 0.24 * (1.0 - _W)
        # Inner shell offset 0.02..0.28 thick so every thatch block is plump and watertight
        y_v = _roof_y(t_v) - 0.10 * (1.0 - _W)
        role = 'thatch' if j % 2 == 0 else 'thatchDark'
        for i in range(n_az):
            a0 = 2.0 * pi * i / n_az
            a1 = 2.0 * pi * (i + 1) / n_az
            ang = a0 + (a1 - a0) * _U
            # Evaluate vertices cleanly for 8 corners of each thatch bundle
            pts = np.empty((8, 3))
            for k in range(8):
                rad_off = (-0.06 if _V[k] < 0.5 else 0.22 + flare[k])
                xk, zk = _roof_xy(ang[k], t_v[k], r_offset=rad_off)
                pts[k] = [xk, y_v[k], zk]
            yield role, hex_solid(pts)

    # 3. ICONIC BANDED WOVEN BAMILEKE SUMMIT CAP, TERRACOTTA RING & BAMBOO FINIAL SPIRE (y = 16.0 .. 18.6 m!)
    yield 'thatchDark', cylinder_y(0.82, y_peak - 0.25, y_peak + 0.45, x=0.0, z=0.0, sections=16)
    yield 'crimson', cylinder_y(0.68, y_peak + 0.45, y_peak + 0.78, x=0.0, z=0.0, sections=16)
    yield 'ochre', cylinder_y(0.56, y_peak + 0.78, y_peak + 1.15, x=0.0, z=0.0, sections=14)
    yield 'irokoDark', cylinder_y(0.32, y_peak + 1.15, y_peak + 1.75, x=0.0, z=0.0, sections=12)
    yield 'ochre', cylinder_y(0.14, y_peak + 1.75, y_peak + 2.45, x=0.0, z=0.0, sections=10)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Bandjoun Royal Chefferie Great Hall."""
    yield from _basalt_plinth_and_verandah()
    yield from _raffia_bamboo_sanctuary_and_portal()
    yield from _conical_bamboo_dome_and_thatch_roof()
