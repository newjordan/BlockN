"""Forbidden City Corner Watchtower (Jiao Lou, Beijing, 1420).

Legendary 9-beam, 18-column, 72-ridge Ming/Qing imperial timber pavilion
perched atop a battered grey-brick & granite corner bastion in Y-up metres:
- Battered corner city-wall bastion (chengtai) with moat, stone quay,
  marble xumizuo terrace, crenellated parapet, and white marble balustrades
- Exact 18 crimson lacquered columns on marble lotus plinths & 9 primary
  lifted-beam (tailiang) girders with stepped guazhu king-posts & zaojing coffer
- Triple-tiered interlocking Qing dougong bracket clusters (ludou, huagong,
  ang lever, shuatou, sheng bearing blocks) with true cross-lap notches
- Triple-eaved imperial yellow glazed tile (liuliwa) roofs culminating in
  criss-crossing Greek-cross xieshan gables, chiwen dragon ridge finials,
  zoushou hip-ridge beasts, and gilded copper baoding lotus finial.
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

BASTION_TOP = 9.6
PODIUM_TOP = 10.6
LOWER_EAVE_Y = 15.0
MID_EAVE_Y = 17.4
UPPER_EAVE_Y = 20.0


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def column_positions():
    """Exact 18 structural crimson columns of the Jiao Lou pavilion:
    4 inner full-height core columns + 8 cross-arm corners + 4 veranda corners + 2 inner stair posts.
    """
    pts = []
    # 4 grand inner core columns (jinzhu) rising through both stories
    for sx in (-1, 1):
        for sz in (-1, 1):
            pts.append((sx * 2.8, sz * 2.8, UPPER_EAVE_Y - 0.55, 0.30, 'core'))
    # 8 projecting cross-arm (baosha) eave columns
    for sx in (-1, 1):
        for sz in (-1, 1):
            pts.append((sx * 6.4, sz * 2.8, MID_EAVE_Y - 0.55, 0.25, 'arm'))
            pts.append((sx * 2.8, sz * 6.4, MID_EAVE_Y - 0.55, 0.25, 'arm'))
    # 4 outer corner veranda columns carrying the wraparound lower cloister eaves
    for sx in (-1, 1):
        for sz in (-1, 1):
            pts.append((sx * 6.4, sz * 6.4, LOWER_EAVE_Y - 0.55, 0.24, 'veranda'))
    # 2 inner mezzanine/stairway frame columns along the Z centerline
    for sz in (-1, 1):
        pts.append((0.0, sz * 1.4, LOWER_EAVE_Y + 0.1, 0.22, 'inner'))
    return pts


def dougong_cluster(scale=1.0):
    """Authentic interlocking 5-piece Qing dougong bracket cluster (local origin at base of ludou).

    Local frame: +Z projects outward toward the eave, X runs parallel to the wall face, Y is up.
    Pieces with true interlocking cross-lap notches:
    1. ludou   — large capital bearing block notched on top to seat crossed arms
    2. nigong  — transverse lower bracket arm (along X), notched at center to lock huagong
    3. huagong — projecting radial cantilevered arm (along Z), notched on top & bottom
    4. ang     — raking cantilevered lever arm projecting past huagong with bevelled beak
    5. shuatou — upper transverse carrying beam with twin sheng bearing blocks
    """
    s = scale
    # 1. Ludou (cap block with upper cross-rebate seat along X)
    ludou_prof = [
        (-0.24 * s, 0.0), (0.24 * s, 0.0), (0.28 * s, 0.22 * s),
        (0.11 * s, 0.22 * s), (0.11 * s, 0.12 * s), (-0.11 * s, 0.12 * s),
        (-0.11 * s, 0.22 * s), (-0.28 * s, 0.22 * s),
    ]
    ludou = extrude_profile(ludou_prof, 0.48 * s)
    yield 'dou', ludou

    # 2. Nigong (transverse bow-shaped arm along X, bottom tenon drops into ludou, top notch receives huagong)
    nigong_prof = [
        (-0.78 * s, 0.26 * s), (-0.64 * s, 0.16 * s), (-0.11 * s, 0.16 * s),
        (-0.11 * s, 0.12 * s), (0.11 * s, 0.12 * s), (0.11 * s, 0.16 * s),
        (0.64 * s, 0.16 * s), (0.78 * s, 0.26 * s), (0.78 * s, 0.38 * s),
        (0.11 * s, 0.38 * s), (0.11 * s, 0.28 * s), (-0.11 * s, 0.28 * s),
        (-0.11 * s, 0.38 * s), (-0.78 * s, 0.38 * s),
    ]
    nigong = extrude_profile(nigong_prof, 0.22 * s)
    yield 'gong', nigong

    # 3. Huagong (radial cantilevered arm along Z, mating nigong at y=0.28..0.38, notched on top at y=0.46)
    hua_prof = [
        (-0.62 * s, 0.28 * s), (0.72 * s, 0.28 * s), (0.86 * s, 0.38 * s),
        (0.86 * s, 0.54 * s), (0.11 * s, 0.54 * s), (0.11 * s, 0.44 * s),
        (-0.11 * s, 0.44 * s), (-0.11 * s, 0.54 * s), (-0.62 * s, 0.54 * s),
    ]
    huagong = extrude_profile(hua_prof, 0.22 * s)
    # Rotate from XY plane (depth Z) to YZ plane (length along +Z, thickness along X)
    x, y, z = huagong.vertices.T
    huagong.vertices = np.column_stack((-z, y, x))
    yield 'qiao', huagong

    # 4. Ang (raking lever arm with sharp imperial beak projecting outward along +Z)
    ang_prof = [
        (-0.74 * s, 0.54 * s), (0.98 * s, 0.40 * s), (1.28 * s, 0.42 * s),
        (1.06 * s, 0.64 * s), (0.11 * s, 0.72 * s), (-0.74 * s, 0.74 * s),
    ]
    ang = extrude_profile(ang_prof, 0.20 * s)
    x, y, z = ang.vertices.T
    ang.vertices = np.column_stack((-z, y, x))
    yield 'ang', ang

    # 5. Shuatou (upper transverse carrying gong along X, seated at y=0.44..0.72) + outer sheng cap blocks
    shua_prof = [
        (-0.96 * s, 0.56 * s), (-0.82 * s, 0.46 * s), (-0.11 * s, 0.46 * s),
        (-0.11 * s, 0.44 * s), (0.11 * s, 0.44 * s), (0.11 * s, 0.46 * s),
        (0.82 * s, 0.46 * s), (0.96 * s, 0.56 * s), (0.96 * s, 0.70 * s),
        (-0.96 * s, 0.70 * s),
    ]
    shuatou = extrude_profile(shua_prof, 0.22 * s)
    yield 'shuatou', shuatou

    # Twin outer sheng bearing blocks on nigong tips & shuatou tips
    for sx in (-0.64 * s, 0.64 * s):
        yield 'sheng', block(sx - 0.11 * s, sx + 0.11 * s, 0.38 * s, 0.48 * s, -0.12 * s, 0.12 * s)
    for sx in (-0.82 * s, 0.82 * s):
        yield 'sheng', block(sx - 0.11 * s, sx + 0.11 * s, 0.70 * s, 0.82 * s, -0.12 * s, 0.12 * s)
    # Forward projecting sheng on huagong nose
    yield 'sheng', block(-0.12 * s, 0.12 * s, 0.54 * s, 0.66 * s, 0.62 * s, 0.86 * s)


def _bastion_and_terrace():
    """Battered Forbidden City corner bastion (chengtai), moat, parapet & marble xumizuo podium."""
    # Moat water & stone quay rim
    yield 'moat', block(-26.0, 26.0, -1.6, -1.1, -26.0, 26.0)
    yield 'granite', block(-14.2, 14.2, -1.15, 0.0, -14.2, 14.2)

    # Battered masonry corner bastion (y = 0 .. 9.6) built in stepped/sloped courses
    n_courses = 16
    for j in range(n_courses):
        t0 = j / n_courses
        t1 = (j + 1) / n_courses
        y0 = BASTION_TOP * t0
        y1 = BASTION_TOP * t1
        # Battered wall tapers from half-width 11.4m at base to 9.8m at parapet base
        w0 = 11.4 - 1.6 * t0
        w1 = 11.4 - 1.6 * t1
        role = 'granite' if j < 2 else ('brick' if j % 2 else 'brickDark')
        # Tapered frustum course
        w = w0 + (w1 - w0) * _V
        yield role, hex_solid(np.column_stack((
            (2.0 * _U - 1.0) * w,
            y0 + (y1 - y0) * _V,
            (2.0 * _W - 1.0) * w,
        )))

    # Two flanking city-wall stubs along +X and +Z (identifying this as a true CORNER bastion)
    for axis_rot in (0.0, -pi / 2):
        wall = hex_solid(np.column_stack((
            9.6 + 8.5 * _U,
            BASTION_TOP * _V,
            (2.0 * _W - 1.0) * (5.2 - 0.8 * _V),
        )))
        yield 'brick', rot_y(wall, axis_rot)
        # Parapet along wall top
        for side in (-1, 1):
            yield 'brickDark', rot_y(block(9.8, 18.0, BASTION_TOP, BASTION_TOP + 1.05, side * 4.2 - 0.25, side * 4.2 + 0.25), axis_rot)

    # Crenellated brick parapet (duokou) + white marble coping & drainage gargoyles (chishou)
    pw = 9.75
    for face_idx in range(4):
        ang = face_idx * pi / 2
        # Continuous parapet base wall
        yield 'brickDark', rot_y(block(-pw, pw, BASTION_TOP, BASTION_TOP + 0.65, -pw, -pw + 0.45), ang)
        # Merlons (battlements) with white stone coping
        for i in range(-5, 6):
            cx = i * 1.68
            if abs(cx) < pw - 0.5:
                yield 'brick', rot_y(block(cx - 0.56, cx + 0.56, BASTION_TOP + 0.65, BASTION_TOP + 1.25, -pw, -pw + 0.45), ang)
                yield 'marble', rot_y(block(cx - 0.60, cx + 0.60, BASTION_TOP + 1.25, BASTION_TOP + 1.38, -pw - 0.04, -pw + 0.49), ang)
        # White marble drainage spouts (chishou) projecting at bastion cornice
        for cx in (-6.5, 0.0, 6.5):
            yield 'marble', rot_y(block(cx - 0.16, cx + 0.16, BASTION_TOP - 0.42, BASTION_TOP - 0.14, -pw - 1.15, -pw + 0.2), ang)

    # Raised white-marble two-tier xumizuo podium terrace (y = 9.6 .. 10.6)
    yield 'marble', block(-8.0, 8.0, BASTION_TOP, BASTION_TOP + 0.50, -8.0, 8.0)
    yield 'marbleLight', block(-7.4, 7.4, BASTION_TOP + 0.50, PODIUM_TOP, -7.4, 7.4)
    # Carved white marble balustrade (lanban & wangzhu lotus posts) around terrace
    for face_idx in range(4):
        ang = face_idx * pi / 2
        for i in range(-6, 7):
            x = i * 1.22
            if face_idx == 0 and abs(i) <= 1:
                continue  # Front ceremonial stair opening
            yield 'marble', rot_y(block(x - 0.10, x + 0.10, PODIUM_TOP, PODIUM_TOP + 1.05, -7.35, -7.15), ang)
            yield 'marbleLight', rot_y(block(x - 0.14, x + 0.14, PODIUM_TOP + 1.05, PODIUM_TOP + 1.22, -7.39, -7.11), ang)
        # Horizontal balustrade rails (skipping front stair gap on face 0)
        for lo, hi in ((-7.3, -1.3), (1.3, 7.3)) if face_idx == 0 else ((-7.3, 7.3),):
            yield 'marbleLight', rot_y(block(lo, hi, PODIUM_TOP + 0.18, PODIUM_TOP + 0.72, -7.30, -7.20), ang)
            yield 'marble', rot_y(block(lo, hi, PODIUM_TOP + 0.80, PODIUM_TOP + 0.94, -7.33, -7.17), ang)
    # Front marble entrance steps descending from podium to bastion deck
    for s in range(5):
        z = -7.4 - s * 0.34
        yield 'marble', block(-1.45, 1.45, BASTION_TOP, BASTION_TOP + 0.20 * (5 - s), z - 0.34, z)


def _timber_frame_and_interior():
    """18 crimson lacquered columns, 9 primary lifted-beam girders, lattice walls, stair & zaojing."""
    # 1. Exact 18 structural columns + marble lotus drum plinths (zhuchu)
    for x, z, top_y, rad, kind in column_positions():
        yield 'marble', cylinder_y(rad * 1.42, PODIUM_TOP, PODIUM_TOP + 0.28, x=x, z=z, sections=14)
        yield 'column', cylinder_y(rad, PODIUM_TOP + 0.28, top_y, x=x, z=z, sections=16)
        # Decorative gilded collar band beneath architrave
        yield 'gold', cylinder_y(rad * 1.08, top_y - 0.36, top_y - 0.16, x=x, z=z, sections=16)

    # 2. Exact 9 primary structural beams (tailiang lifted-beam system)
    # Beams 1-4: 4 lower cross-arm main tie-girders at y = 14.3 .. 14.8
    for face_idx in range(4):
        ang = face_idx * pi / 2
        yield 'beam', rot_y(block(-3.0, 3.0, LOWER_EAVE_Y - 0.72, LOWER_EAVE_Y - 0.24, -6.65, -6.15), ang)
    # Beams 5-6: 2 grand lower central cross tie-beams (daliang) spanning the core along X and Z
    yield 'beam', block(-6.5, 6.5, LOWER_EAVE_Y - 0.55, LOWER_EAVE_Y + 0.05, -0.26, 0.26)
    yield 'beam', block(-0.26, 0.26, LOWER_EAVE_Y - 0.55, LOWER_EAVE_Y + 0.05, -6.5, 6.5)
    # Beams 7-8: 2 upper lifted-beams (erliang) across the upper pavilion core at y = 19.2
    yield 'beam', block(-3.2, 3.2, UPPER_EAVE_Y - 0.85, UPPER_EAVE_Y - 0.35, -2.98, -2.62)
    yield 'beam', block(-3.2, 3.2, UPPER_EAVE_Y - 0.85, UPPER_EAVE_Y - 0.35, 2.62, 2.98)
    # Beam 9: crowning central ridge-king tie beam (sanliang) at y = 21.8 carrying central spire king-post
    yield 'beam', block(-2.4, 2.4, 21.65, 22.10, -0.22, 0.22)

    # Secondary architrave friezes (fang — blue/green hexicaohui painted lintels) & perimeter plates
    for face_idx in range(4):
        ang = face_idx * pi / 2
        # Outer square veranda eave lintels
        yield 'frieze', rot_y(block(-6.6, 6.6, LOWER_EAVE_Y - 1.05, LOWER_EAVE_Y - 0.55, -6.56, -6.24), ang)
        yield 'green', rot_y(block(-6.6, 6.6, LOWER_EAVE_Y - 0.55, LOWER_EAVE_Y - 0.30, -6.58, -6.22), ang)
        # Middle baosha eave lintels (on the 4 projecting cross arms)
        yield 'frieze', rot_y(block(-3.0, 3.0, MID_EAVE_Y - 1.00, MID_EAVE_Y - 0.55, -6.56, -6.24), ang)
        yield 'frieze', rot_y(block(-6.56, -2.8, MID_EAVE_Y - 1.00, MID_EAVE_Y - 0.55, -2.96, -2.64), ang)
        yield 'frieze', rot_y(block(2.8, 6.56, MID_EAVE_Y - 1.00, MID_EAVE_Y - 0.55, -2.96, -2.64), ang)
        # Upper core pavilion lintels
        yield 'frieze', rot_y(block(-3.0, 3.0, UPPER_EAVE_Y - 1.15, UPPER_EAVE_Y - 0.65, -2.96, -2.64), ang)
        yield 'green', rot_y(block(-3.0, 3.0, UPPER_EAVE_Y - 0.65, UPPER_EAVE_Y - 0.42, -2.98, -2.62), ang)

    # Carved crimson lattice doors & palace screens (geshan) enclosing the ground-floor cross chamber
    for face_idx in range(4):
        ang = face_idx * pi / 2
        # Solid crimson wainscoting & vertical lattice mullions on the 4 cross-arm faces
        for bay in (-1, 0, 1):
            bx0, bx1 = bay * 1.95 - 0.92, bay * 1.95 + 0.92
            if face_idx == 0 and bay == 0:
                # Open imperial entry archway on south/front face
                continue
            # Lower dado panel
            yield 'screen', rot_y(block(bx0, bx1, PODIUM_TOP, PODIUM_TOP + 1.15, -6.38, -6.28), ang)
            # Lattice mullions & transoms
            for m_i in range(5):
                mx = bx0 + m_i * (bx1 - bx0) / 4.0
                yield 'screen', rot_y(block(mx - 0.04, mx + 0.04, PODIUM_TOP + 1.15, LOWER_EAVE_Y - 1.05, -6.38, -6.28), ang)
            for t_i in range(4):
                ty = PODIUM_TOP + 1.35 + t_i * 0.62
                yield 'screen', rot_y(block(bx0, bx1, ty, ty + 0.06, -6.37, -6.29), ang)
            # Translucent palace window paper backing
            yield 'paper', rot_y(block(bx0 + 0.04, bx1 - 0.04, PODIUM_TOP + 1.18, LOWER_EAVE_Y - 1.08, -6.34, -6.32), ang)

        # Upper clerestory crimson lattice panels around the central pavilion core
        for bay in (-1, 0, 1):
            bx0, bx1 = bay * 1.75 - 0.82, bay * 1.75 + 0.82
            yield 'screen', rot_y(block(bx0, bx1, MID_EAVE_Y + 0.25, MID_EAVE_Y + 0.90, -2.86, -2.74), ang)
            for m_i in range(4):
                mx = bx0 + m_i * (bx1 - bx0) / 3.0
                yield 'screen', rot_y(block(mx - 0.035, mx + 0.035, MID_EAVE_Y + 0.90, UPPER_EAVE_Y - 1.15, -2.86, -2.74), ang)
            yield 'paper', rot_y(block(bx0 + 0.03, bx1 - 0.03, MID_EAVE_Y + 0.92, UPPER_EAVE_Y - 1.18, -2.82, -2.78), ang)

    # Stepped tailiang king-posts (guazhu), camel-hump braces (tuofeng), mezzanine deck & stair
    for sx in (-1.6, 1.6):
        yield 'column', block(sx - 0.16, sx + 0.16, UPPER_EAVE_Y - 0.35, 21.65, -0.16, 0.16)
        yield 'gold', block(sx - 0.26, sx + 0.26, UPPER_EAVE_Y - 0.38, UPPER_EAVE_Y - 0.16, -0.22, 0.22)
    # Central axial king-post carrying the gilded baoding finial
    yield 'column', block(-0.18, 0.18, 22.10, 24.45, -0.18, 0.18)

    # Interior mezzanine floor deck around the central stairwell (y = 14.9 .. 15.1)
    for sx in (-1, 1):
        lo, hi = sorted((sx * 2.8, sx * 6.2))
        yield 'board', block(lo, hi, LOWER_EAVE_Y - 0.12, LOWER_EAVE_Y + 0.06, -2.7, 2.7)
        yield 'board', block(-2.8, 2.8, LOWER_EAVE_Y - 0.12, LOWER_EAVE_Y + 0.06, lo, hi)
    # Timber interior stair flight with twin inclined oak stringers ascending to mezzanine
    for k in range(12):
        y_st = PODIUM_TOP + (k + 1) * (LOWER_EAVE_Y - PODIUM_TOP) / 12.0
        z_st = -2.2 + k * 0.36
        yield 'board', block(1.32, 2.52, y_st - 0.14, y_st, z_st, z_st + 0.34)
    for sx in (1.28, 2.56):
        stringer = hex_solid(np.column_stack((
            sx - 0.06 + 0.12 * _U,
            PODIUM_TOP + (LOWER_EAVE_Y - PODIUM_TOP) * _W - 0.24 + 0.30 * _V,
            -2.25 + 4.45 * _W,
        )))
        yield 'stringer', stringer
        # Stair handrail parallel above stringer
        rail = hex_solid(np.column_stack((
            sx - 0.04 + 0.08 * _U,
            PODIUM_TOP + 0.85 + (LOWER_EAVE_Y - PODIUM_TOP) * _W + 0.08 * _V,
            -2.25 + 4.45 * _W,
        )))
        yield 'stringer', rail
        for k in (0, 5, 11):
            y_p = PODIUM_TOP + (k + 1) * (LOWER_EAVE_Y - PODIUM_TOP) / 12.0
            z_p = -2.2 + k * 0.36
            yield 'stringer', block(sx - 0.04, sx + 0.04, y_p - 0.12, y_p + 0.88, z_p, z_p + 0.08)

    # Ornate recessed octagonal gilded dragon coffered ceiling (zaojing) in central chamber
    for tier in range(5):
        r_in = 2.4 - tier * 0.40
        r_out = 2.6 - tier * 0.40
        y_c = 18.65 + tier * 0.32
        for k in range(8):
            a0 = k * pi / 4
            a1 = (k + 1) * pi / 4
            ang = a0 + (a1 - a0) * _U
            rho = r_in + (r_out - r_in) * _W
            role = 'gold' if tier % 2 == 0 else 'green'
            yield role, hex_solid(np.column_stack((rho * np.cos(ang), y_c + 0.28 * _V, rho * np.sin(ang))))
    yield 'gold', cylinder_y(0.55, 20.15, 20.42, sections=16)


def _dougong_bands():
    """Place dense triple-tiered Qing dougong bracket clusters along all three eave levels."""
    # Tier 1: Lower square wraparound eaves (y = LOWER_EAVE_Y - 0.35 = 14.65), 7 brackets per face
    for face_idx in range(4):
        ang = face_idx * pi / 2
        for i in range(-3, 4):
            x = i * 1.95
            for role, m in dougong_cluster(scale=0.88):
                # Rotate so +Z projection points outward toward -Z local (rotate 180 deg)
                m = rot_y(m, pi)
                m.apply_translation([x, LOWER_EAVE_Y - 0.42, -6.40])
                yield role, rot_y(m, ang)

    # Tier 2: Middle baosha cross-arm eaves (y = MID_EAVE_Y - 0.45 = 16.95)
    for face_idx in range(4):
        ang = face_idx * pi / 2
        for x in (-2.4, -0.8, 0.8, 2.4):
            for role, m in dougong_cluster(scale=0.80):
                m = rot_y(m, pi)
                m.apply_translation([x, MID_EAVE_Y - 0.45, -6.40])
                yield role, rot_y(m, ang)

    # Tier 3: Upper crowning cross-pavilion eaves (y = UPPER_EAVE_Y - 0.45 = 19.55)
    for face_idx in range(4):
        ang = face_idx * pi / 2
        for x in (-2.2, 0.0, 2.2):
            for role, m in dougong_cluster(scale=0.78):
                m = rot_y(m, pi)
                m.apply_translation([x, UPPER_EAVE_Y - 0.45, -2.80])
                yield role, rot_y(m, ang)


def _curved_skirt_roof(half_outer, half_inner, y_eave, rise, n_u=28, n_r=7, flare=0.82):
    """Four-sided imperial yellow glazed tile (liuliwa) hip skirt with upturned corners & rafters."""
    for face_idx in range(4):
        ang = face_idx * pi / 2
        for j in range(n_r):
            t0 = j / n_r
            t1 = (j + 1) / n_r
            t = t0 + (t1 - t0) * _W
            z_d = half_outer - (half_outer - half_inner) * t
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                x = u * z_d
                # Concave imperial Chinese roof curve + upturned corner eaves (qiaojiao)
                y = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                role = 'yellow' if (i + j) % 2 else 'yellowDeep'
                yield role, rot_y(hex_solid(np.column_stack((x, y + 0.14 * _V, -z_d))), ang)
                # Glazed round ridge tile roll (tongwa) on every second column
                if i % 2 == 0:
                    ur = 2.0 * (i + 0.30 + 0.40 * _U) / n_u - 1.0
                    xr = ur * z_d
                    yr = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * (ur ** 6) * ((1.0 - t) ** 2)
                    yield 'roll', rot_y(hex_solid(np.column_stack((xr, yr + 0.14 + 0.09 * _V, -z_d))), ang)
                    # Exposed timber eave rafter (chuanzi) beneath the tile deck
                    yield 'rafter', rot_y(hex_solid(np.column_stack((xr, yr - 0.18 + 0.18 * _V, -z_d))), ang)
                if j == 0:
                    # Green-gold glazed eave drip fascia (dishui)
                    yield 'green', rot_y(hex_solid(np.column_stack((x, y - 0.16 + 0.14 * _V, -z_d - 0.05))), ang)

        # Sweeping corner hip ridge (chuiji) + procession of roof beasts (zoushou)
        for k in range(10):
            t = (k + _W) / 10.0
            d = half_outer - (half_outer - half_inner) * t
            y = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * ((1.0 - t) ** 2)
            ridge_m = hex_solid(np.column_stack((
                d - 0.16 + 0.32 * _U,
                y + 0.16 + 0.24 * _V,
                -d - 0.16 + 0.32 * _W,
            )))
            yield 'ridge', rot_y(ridge_m, ang)
            if k in (1, 2, 3, 4, 5):
                # Imperial mythical roof beast (zoushou) perched along hip ridge
                dm = half_outer - (half_outer - half_inner) * (k + 0.5) / 10.0
                ym = y_eave + rise * (0.42 * ((k + 0.5) / 10.0) + 0.58 * ((k + 0.5) / 10.0) ** 2) + flare * ((1.0 - (k + 0.5) / 10.0) ** 2)
                beast = block(dm - 0.10, dm + 0.10, ym + 0.38, ym + 0.72, -dm - 0.10, -dm + 0.10)
                yield 'gold', rot_y(beast, ang)


def _xieshan_cross_wing(face_idx, z_inner, z_outer, half_w, y_eave, rise, flare=0.65, n_z=10, n_x=10):
    """One arm of an intersecting xieshan (hip-and-gable) yellow glazed roof pointing along -Z."""
    ang = face_idx * pi / 2
    # Two pitched concave roof slopes (+/- X) meeting at ridge y = y_eave + rise along X=0
    for s in (-1, 1):
        for j in range(n_x):
            t0 = j / n_x
            t1 = (j + 1) / n_x
            t = t0 + (t1 - t0) * _U  # 0 at outer eave x=s*half_w, 1 at ridge x=0
            x_val = s * half_w * (1.0 - t)
            for k in range(n_z):
                v0 = k / n_z
                v1 = (k + 1) / n_z
                v = v0 + (v1 - v0) * _W  # 0 at z_inner, 1 at z_outer
                z_val = -(z_inner + (z_outer - z_inner) * v)
                # Classic curved xieshan roof pitch with dramatic upward gable corner sweep
                y_val = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * (v ** 5) * ((1.0 - t) ** 2)
                role = 'yellow' if (j + k) % 2 else 'yellowDeep'
                yield role, rot_y(hex_solid(np.column_stack((x_val, y_val + 0.14 * _V, z_val))), ang)
                if k % 2 == 0:
                    yield 'roll', rot_y(hex_solid(np.column_stack((x_val, y_val + 0.14 + 0.08 * _V, z_val))), ang)
                if j == 0:
                    yield 'green', rot_y(hex_solid(np.column_stack((x_val, y_val - 0.14 + 0.12 * _V, z_val))), ang)

        # Sweeping carved gable bargeboard (bofengban) & ridge trim along outer gable edge z = -z_outer
        for j in range(n_x):
            t = (j + _U) / n_x
            x_val = s * half_w * (1.0 - t)
            y_val = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * ((1.0 - t) ** 2)
            yield 'ridge', rot_y(hex_solid(np.column_stack((
                x_val, y_val + 0.14 + 0.24 * _V, -(z_outer - 0.14) - 0.26 * _W
            ))), ang)
            # Decorative crimson carved gable board (shanhua) filling the upper triangle
            if j >= 2:
                y_base = y_eave + rise * 0.20
                yield 'screen', rot_y(hex_solid(np.column_stack((
                    x_val, y_base + (y_val - y_base + 0.08) * _V, -(z_outer - 0.34) - 0.12 * _W
                ))), ang)

        # Hanging carved gilded gable pendant (xuanyu) at the gable peak
        if s == 1:
            yield 'gold', rot_y(block(-0.18, 0.18, y_eave + rise - 1.05, y_eave + rise + 0.05, -z_outer - 0.08, -z_outer + 0.14), ang)

    # Main axial ridge beam (zhengji) running from z_inner to z_outer
    yield 'ridge', rot_y(block(-0.20, 0.20, y_eave + rise + 0.12, y_eave + rise + 0.56, -z_outer - 0.10, -z_inner), ang)
    # Sculpted imperial dragon-tail ridge finial (chiwen) at outer gable peak
    yield 'gold', rot_y(block(-0.22, 0.22, y_eave + rise + 0.56, y_eave + rise + 1.32, -z_outer - 0.18, -z_outer + 0.36), ang)
    yield 'ridge', rot_y(block(-0.16, 0.16, y_eave + rise + 1.05, y_eave + rise + 1.52, -z_outer - 0.04, -z_outer + 0.24), ang)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Forbidden City Jiao Lou."""
    # 1. Battered corner bastion, moat, city-wall wings, parapet & marble xumizuo terrace
    yield from _bastion_and_terrace()

    # 2. 18 crimson lacquered columns, 9 primary lifted-beam girders, lattice screens & zaojing
    yield from _timber_frame_and_interior()

    # 3. Triple-tiered Qing dougong bracket clusters
    yield from _dougong_bands()

    # 4. Tier 1: Lower square wraparound imperial yellow cloister eaves (y = 15.1 .. 17.0)
    yield from _curved_skirt_roof(half_outer=8.45, half_inner=5.75, y_eave=15.05, rise=1.95, n_u=26, n_r=6, flare=0.88)

    # 5. Tier 2: Middle criss-crossing 4-way baosha xieshan gable roofs (y = 17.4 .. 20.5)
    for face_idx in range(4):
        yield from _xieshan_cross_wing(
            face_idx, z_inner=2.4, z_outer=7.95, half_w=3.85,
            y_eave=17.45, rise=2.65, flare=0.68, n_z=10, n_x=8,
        )

    # 6. Tier 3: Upper crowning cross-ridge (shiziji) imperial pavilion roof (y = 20.0 .. 24.4)
    # Lower hip collar around the upper pavilion core
    yield from _curved_skirt_roof(half_outer=4.55, half_inner=2.65, y_eave=20.05, rise=1.45, n_u=16, n_r=4, flare=0.64)
    # Four intersecting upper xieshan cross gables meeting at the central peak
    for face_idx in range(4):
        yield from _xieshan_cross_wing(
            face_idx, z_inner=0.0, z_outer=4.75, half_w=3.25,
            y_eave=21.15, rise=2.95, flare=0.62, n_z=8, n_x=8,
        )

    # 7. Crowning gilded copper lotus & pearl finial (baoding) at the cross-ridge intersection
    apex = 24.55
    for idx, (rad, h) in enumerate((
        (0.68, 0.34), (0.52, 0.30), (0.64, 0.34), (0.42, 0.32),
        (0.50, 0.36), (0.30, 0.32), (0.14, 0.45), (0.06, 0.55),
    )):
        y0 = apex + sum(hh for _, hh in (
            (0.68, 0.34), (0.52, 0.30), (0.64, 0.34), (0.42, 0.32),
            (0.50, 0.36), (0.30, 0.32), (0.14, 0.45), (0.06, 0.55),
        )[:idx])
        yield 'gold', cylinder_y(rad, y0, y0 + h, sections=16)
