"""Pisa Cathedral Complex (Piazza dei Miracoli, 1063-1372) — Leaning Tower, Double-Dome Baptistery & Striped Duomo.

Iconic Pisan Romanesque marble triad standing on the lush green Field of Miracles:
  - **Leaning Tower of Pisa (*Campanile*)**: authentic 4.0-degree rigid-body
    tilt from its foundation, blind-arcaded ground drum, **six stacked open
    circular colonnade galleries** (180 freestanding Carrara marble columns),
    and Tommaso Pisano's counter-tilted recessed belfry chamber with bronze bells.
  - **Round Double-Dome Pisa Baptistery (*Battistero di San Giovanni*)**:
    colossal circular marble drum with lower blind arcade, upper Gothic
    gableted pinnacle gallery, internal 12-pier acoustic ring, and Pisa's
    famous **truncated conical inner brick dome** piercing a **two-tone
    terracotta-and-lead hemispherical outer dome**.
  - **Pisa Duomo (*Santa Maria Assunta*)**: striped Carrara-and-Prato marble
    basilica with its signature **four-tier open colonnaded loggia West Facade**,
    terracotta roofs, and oval Pisan crossing cupola.
"""
from math import cos, pi, radians, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    pinnacle,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary layout on Piazza dei Miracoli (metres, Y-up; aligned along X-Z diagonal / axis)
# Baptistery (West, z=-30), Duomo (Center, z=0), Leaning Tower (SE, x=+22, z=+16)
Y_LAWN = 0.6
BAP_X, BAP_Z = 0.0, -34.0
BAP_R = 12.8
TOWER_X, TOWER_Z = 20.5, 14.5
TOWER_TILT_DEG = 4.0
TOWER_R = 5.4


def _tilt_mesh_x(parts, angle_deg, pivot_x, pivot_y, pivot_z):
    """Rigid-body tilt (role, mesh) stream around Z-axis (leaning toward +X) around pivot."""
    a = radians(angle_deg)
    ca, sa = cos(a), sin(a)
    # Tilt +Y toward +X: x' = x*cos(a) + y*sin(a), y' = -x*sin(a) + y*cos(a)
    pivot = np.array([pivot_x, pivot_y, pivot_z], dtype=float)
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    for role, m in parts:
        m.vertices = (m.vertices - pivot) @ rot + pivot
        yield role, m


def _striped_ring(r0, r1, y0, y1, cx, cz, n_seg=20, course_h=0.95):
    y = y0
    idx = 0
    while y < y1 - 1e-4:
        yn = min(y + course_h, y1)
        role = "marble_white" if idx % 3 != 0 else "floor_dark"
        for k in range(n_seg):
            a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
            yield role, regular_ring_block(r0, r1, y, yn, a0, a1, cx=cx, cz=cz)
        y = yn
        idx += 1


def _leaning_tower_of_pisa():
    """Leaning Campanile tilted by 4.0 degrees with 6 open colonnade galleries (180 columns) & counter-tilted belfry!"""
    cx, cz = TOWER_X, TOWER_Z

    def _tower_upright():
        # Slightly sunken foundation cylinder so the 4-degree tilt never exposes an air gap on the uphill side!
        yield "travertine", frustum(TOWER_R + 0.6, TOWER_R + 0.3, Y_LAWN - 1.2, Y_LAWN + 0.4, cx, cz, sections=24)
        # 1. Ground Blind-Arcade Drum (y = 0.4..10.4 m) with 15 engaged marble columns & striped core
        y_g0, y_g1 = Y_LAWN + 0.2, 10.4
        yield "marble_white", cylinder(TOWER_R - 0.15, y_g0, y_g1, cx, cz, sections=24)
        for k in range(15):
            a = k * tau / 15.0
            ca, sa = cos(a), sin(a)
            yield "marble_white", cylinder(0.24, y_g0 + 0.4, y_g1 - 1.2, cx + (TOWER_R + 0.1) * ca, cz + (TOWER_R + 0.1) * sa, sections=8)
            yield "carving", frustum(0.26, 0.36, y_g1 - 1.3, y_g1 - 0.8, cx + (TOWER_R + 0.1) * ca, cz + (TOWER_R + 0.1) * sa, sections=8)
        # Heavy moulded cornice above ground drum
        yield "marble_white", frustum(TOWER_R + 0.55, TOWER_R + 0.62, y_g1 - 0.4, y_g1 + 0.5, cx, cz, sections=24)

        # 2. SIX STACKED OPEN COLONNADE GALLERIES (y = 10.4..44.0 m, 6 x 5.6 m, 30 columns each = 180 columns!)
        r_core = TOWER_R - 1.25
        r_col = TOWER_R + 0.15
        for lvl in range(6):
            ya = 10.4 + lvl * 5.6
            yb = ya + 5.6
            # Recessed inner cylindrical stair-core drum (with dark Pisan marble band!)
            yield "marble_white", cylinder(r_core, ya, yb - 0.5, cx, cz, sections=20)
            yield "floor_dark", cylinder(r_core + 0.04, ya + 2.2, ya + 2.75, cx, cz, sections=20)
            # 30 Freestanding Carrara Marble Gallery Columns + Arch Ring around the entire circumference!
            n_c = 30
            for k in range(n_c):
                a = k * tau / n_c
                ca, sa = cos(a), sin(a)
                yield "marble_white", cylinder(0.15, ya + 0.45, yb - 1.15, cx + r_col * ca, cz + r_col * sa, sections=6)
                yield "carving", frustum(0.17, 0.25, yb - 1.25, yb - 0.85, cx + r_col * ca, cz + r_col * sa, sections=6)
            # Continuous carved gallery arcade spandrel ring & overhanging cornice walkway!
            for k in range(20):
                a0, a1 = k * tau / 20.0, (k + 1) * tau / 20.0
                yield "marble_white", regular_ring_block(r_core - 0.1, r_col + 0.35, yb - 0.85, yb + 0.15, a0, a1, cx=cx, cz=cz)
                yield "carving", regular_ring_block(r_col + 0.10, r_col + 0.45, yb - 0.15, yb + 0.35, a0, a1, cx=cx, cz=cz)

        # 3. TOMMASO PISANO'S COUNTER-TILTED RECESSED BELFRY CHAMBER (y = 44.0..53.2 m, tilted BACK -1.4 deg!)
        def _belfry():
            y_b0, y_b1 = 44.0, 53.2
            r_b = TOWER_R - 1.05
            # 12 arched bell openings around the narrower recessed belfry drum + 4 visible bronze bells!
            for k in range(12):
                a0, a1 = k * tau / 12.0, (k + 1) * tau / 12.0
                yield "marble_white", regular_ring_block(r_b - 0.75, r_b + 0.15, y_b0, y_b1, a0, a0 + 0.16, cx=cx, cz=cz)
                yield "marble_white", regular_ring_block(r_b - 0.75, r_b + 0.15, y_b0, y_b0 + 1.4, a0 + 0.16, a1, cx=cx, cz=cz)
                yield "marble_white", regular_ring_block(r_b - 0.75, r_b + 0.15, y_b1 - 1.4, y_b1, a0 + 0.16, a1, cx=cx, cz=cz)
                # Hanging bronze cathedral bells visible through the open belfry arches!
                if k % 3 == 0:
                    am = 0.5 * (a0 + a1)
                    yield "bronze", frustum(0.55, 0.25, y_b0 + 2.6, y_b0 + 4.4, cx + (r_b - 0.85) * cos(am), cz + (r_b - 0.85) * sin(am), sections=8)
            yield "marble_white", frustum(r_b + 0.45, r_b + 0.55, y_b1 - 0.3, y_b1 + 0.55, cx, cz, sections=20)
            yield "carving", frustum(r_b + 0.25, r_b + 0.25, y_b1 + 0.55, y_b1 + 1.45, cx, cz, sections=20)

        yield from _tilt_mesh_x(_belfry(), -1.4, cx, 44.0, cz)

    yield from _tilt_mesh_x(_tower_upright(), TOWER_TILT_DEG, cx, Y_LAWN, cz)


def _round_double_dome_baptistery():
    """Colossal Round Pisa Baptistery with Gothic pinnacle gallery, inner conical brick dome & two-tone outer dome!"""
    cx, cz = BAP_X, BAP_Z
    r_out = BAP_R
    r_in = BAP_R - 1.6
    r_pier = 6.8  # Internal circular ring of 12 marble piers carrying the famous acoustic brick cone!
    y_fl = Y_LAWN + 0.4
    y_st1 = 12.2
    y_st2 = 22.8
    y_attic = 29.8
    y_dome_top = 48.2

    # Stepped circular plinth & inlaid marble floor
    yield "travertine", frustum(r_out + 1.8, r_out + 1.4, Y_LAWN - 0.2, y_fl, cx, cz, sections=24)
    yield "marble_white", frustum(r_out, r_out, y_fl, y_fl + 0.15, cx, cz, sections=24)
    # Central octagonal carved baptismal font (Guido Bigarelli, 1246)
    yield "marble_white", frustum(2.6, 2.8, y_fl + 0.15, y_fl + 1.45, cx, cz, sections=8, phase=pi / 8.0)
    yield "marble_pink", frustum(2.1, 2.1, y_fl + 1.0, y_fl + 1.35, cx, cz, sections=8, phase=pi / 8.0)

    # 1. Internal 12-Pier Classical Granite/Marble Ring carrying the Inner Acoustic Brick Cone!
    for k in range(12):
        a = k * tau / 12.0
        px, pz = cx + r_pier * cos(a), cz + r_pier * sin(a)
        yield "granite" if k % 3 != 0 else "marble_white", cylinder(0.55, y_fl + 0.15, y_st1 - 0.6, px, pz, sections=10)
        yield "carving", frustum(0.60, 0.85, y_st1 - 0.7, y_st1 + 0.1, px, pz, sections=8)
        # Upper gallery pier (y = 12.2..22.8)
        yield "marble_white", cylinder(0.45, y_st1 + 0.1, y_st2 - 0.4, px, pz, sections=8)
    for k in range(20):
        a0, a1 = k * tau / 20.0, (k + 1) * tau / 20.0
        yield "marble_white", regular_ring_block(r_pier - 0.4, r_in + 0.2, y_st1, y_st1 + 0.65, a0, a1, cx=cx, cz=cz)
        yield "marble_white", regular_ring_block(r_pier - 0.5, r_pier + 0.5, y_st2 - 0.6, y_st2 + 0.6, a0, a1, cx=cx, cz=cz)

    # 2. Exterior Circular Marble Drum: Lower Romanesque Blind Arcade + Upper Pisan Gothic Gableted Pinnacle Gallery!
    yield from _striped_ring(r_in, r_out, y_fl, y_st1, cx, cz, n_seg=20, course_h=1.25)
    yield from _striped_ring(r_in, r_out - 0.2, y_st1, y_st2, cx, cz, n_seg=20, course_h=1.25)
    yield from _striped_ring(r_in, r_out - 0.5, y_st2, y_attic, cx, cz, n_seg=20, course_h=1.15)
    n_arc = 20
    for k in range(n_arc):
        a = k * tau / n_arc
        am = a + pi / n_arc
        ca, sa = cos(a), sin(a)
        cm, sm = cos(am), sin(am)
        # Ground blind-arcade engaged shaft
        yield "marble_white", cylinder(0.24, y_fl + 0.4, y_st1 - 1.2, cx + (r_out + 0.15) * ca, cz + (r_out + 0.15) * sa, sections=8)
        # Upper Gothic gallery slender column + iconic Pisano triangular gablet & soaring pinnacle!
        yield "marble_white", cylinder(0.18, y_st1 + 0.5, y_st2 - 1.4, cx + (r_out + 0.35) * ca, cz + (r_out + 0.35) * sa, sections=8)
        yield from pinnacle(cx + (r_out + 0.25) * ca, cz + (r_out + 0.25) * sa, y_st2 - 0.2, shaft_h=1.4, spire_h=3.4, width=0.68, role_stone="marble_white", role_trim="carving")
        # Attic Gothic gablet & lancet window
        yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(r_out - 0.65, r_out - 0.35, y_st2 + 1.8, y_attic - 1.8, a + 0.08, a + tau / n_arc - 0.08, cx=cx, cz=cz)
        yield "marble_white", frustum(0.58, 0.10, y_attic - 0.2, y_attic + 2.8, cx + (r_out - 0.2) * cm, cz + (r_out - 0.2) * sm, sections=4)

    # 3. PISA BAPTISTERY'S FAMOUS DOUBLE-SHELL ACOUSTIC DOME!
    #    - INNER TRUNCATED CONICAL RED-BRICK PYRAMID DOME (y = 22.8..48.2 m, R = 6.8 -> 2.1 m!) emerging right through the outer dome!
    #    - OUTER HEMISPHERICAL TWO-TONE DOME (Terracotta on West half z < cz, Grey Lead on East half z >= cz — authentic Pisa!)
    n_seg = 24
    # Inner steep conical acoustic brick dome
    for k in range(n_seg):
        a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(10):
            t0, t1 = ir / 10.0, (ir + 1) / 10.0
            r0 = r_pier * (1.0 - t0) + 2.0 * t0
            r1 = r_pier * (1.0 - t1) + 2.0 * t1
            y0 = y_st2 + t0 * (y_dome_top - y_st2)
            y1 = y_st2 + t1 * (y_dome_top - y_st2)
            role = "brick" if (ir + k) % 2 == 0 else "brick_header"
            yield role, hexa(
                (cx + r0 * c0, y0, cz + r0 * s0), (cx + (r0 + 0.52) * c0, y0, cz + (r0 + 0.52) * s0),
                (cx + r1 * c0, y1, cz + r1 * s0), (cx + (r1 + 0.52) * c0, y1, cz + (r1 + 0.52) * s0),
                (cx + r0 * c1, y0, cz + r0 * s1), (cx + (r0 + 0.52) * c1, y0, cz + (r0 + 0.52) * s1),
                (cx + r1 * c1, y1, cz + r1 * s1), (cx + (r1 + 0.52) * c1, y1, cz + (r1 + 0.52) * s1),
            )
    # Outer two-tone hemispherical dome (y = 29.8..42.4 m, merging into the emerging inner brick cone at r ~ 3.4 m!)
    for k in range(n_seg):
        a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
        am = 0.5 * (a0 + a1)
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        # Signature Pisa two-tone roof: warm terracotta on sea-facing half, grey lead on cathedral-facing half!
        dome_role = "terracotta" if sin(am) < 0.0 else "lead"
        for ir in range(8):
            t0, t1 = ir / 8.0, (ir + 1) / 8.0
            r0 = 3.4 + (r_out - 0.5 - 3.4) * cos(0.5 * pi * t0)
            r1 = 3.4 + (r_out - 0.5 - 3.4) * cos(0.5 * pi * t1)
            y0 = y_attic + (42.6 - y_attic) * sin(0.5 * pi * t0)
            y1 = y_attic + (42.6 - y_attic) * sin(0.5 * pi * t1)
            yield dome_role, hexa(
                (cx + (r0 - 0.35) * c0, y0, cz + (r0 - 0.35) * s0), (cx + r0 * c0, y0, cz + r0 * s0),
                (cx + (r1 - 0.35) * c0, y1, cz + (r1 - 0.35) * s0), (cx + r1 * c0, y1, cz + r1 * s0),
                (cx + (r0 - 0.35) * c1, y0, cz + (r0 - 0.35) * s1), (cx + r0 * c1, y0, cz + r0 * s1),
                (cx + (r1 - 0.35) * c1, y1, cz + (r1 - 0.35) * s1), (cx + r1 * c1, y1, cz + r1 * s1),
            )
    # Crowning small cupola cap & gilded St. John the Baptist statue atop the emerging inner cone (y = 48.2..53.5 m!)
    yield "lead", frustum(2.45, 0.45, y_dome_top - 0.2, y_dome_top + 2.8, cx, cz, sections=16)
    yield "gold", cylinder(0.26, y_dome_top + 2.7, y_dome_top + 5.2, cx, cz, sections=8)


def _pisan_romanesque_duomo():
    """Pisa Cathedral (Duomo di Santa Maria Assunta) with 4-tier open loggia West Facade & oval crossing dome!"""
    zf = -12.0
    ze = 14.0
    hw_n = 5.4
    hw_a = 10.6
    y_fl = Y_LAWN + 0.4
    y_aisle = 12.6
    y_eave = 20.6
    y_ridge = 25.4

    # Striped Pisan Romanesque Basilica Nave & Side Aisles
    yield "travertine", block(-hw_a - 1.2, hw_a + 1.2, Y_LAWN - 0.1, y_fl, zf - 2.0, ze + 4.5)
    # 4-Tier Open-Loggia Pisan Romanesque West Facade (z = zf = -12.0)!
    # Ground storey: 7 blind arches & 3 bronze portals
    yield "marble_white", block(-hw_a, hw_a, y_fl, 8.8, zf - 0.6, zf + 0.6)
    for y_st in (2.8, 5.2, 7.6):
        yield "floor_dark", block(-hw_a - 0.05, hw_a + 0.05, y_st, y_st + 0.42, zf - 0.65, zf + 0.62)
    for px, pw in ((-6.8, 2.2), (0.0, 3.2), (6.8, 2.2)):
        yield "bronze", block(px - pw * 0.5, px + pw * 0.5, y_fl, 5.4, zf - 0.72, zf + 0.4)
    # FOUR STACKED OPEN COLONNADED PISAN LOGGIA GALLERIES stepping inward to the triangular gable!
    loggia_tiers = [
        (8.8, 13.4, hw_a + 0.1, 15),
        (13.4, 17.6, hw_a - 0.2, 15),
        (17.6, 21.4, hw_n + 0.4, 9),
        (21.4, 24.8, hw_n - 0.6, 7),
    ]
    for ya, yb, hw_l, n_cols in loggia_tiers:
        # Dark recessed shadow backing wall behind the open marble loggia!
        yield "marble_white", block(-hw_l + 0.3, hw_l - 0.3, ya, yb, zf + 0.1, zf + 0.85)
        yield "floor_dark", block(-hw_l + 0.3, hw_l - 0.3, ya + 1.6, ya + 2.1, zf + 0.05, zf + 0.2)
        # Open freestanding Pisan marble colonnette screen across the entire width!
        for k in range(n_cols):
            cx_l = -hw_l + 0.5 + k * ((2.0 * hw_l - 1.0) / (n_cols - 1))
            yield "marble_white", cylinder(0.16, ya + 0.25, yb - 0.65, cx_l, zf - 0.65, sections=6)
        yield "marble_white", block(-hw_l - 0.15, hw_l + 0.15, yb - 0.65, yb + 0.12, zf - 0.85, zf + 0.85)
    # Stepped triangular pediment gable atop 4th loggia + Madonna statue!
    yield "marble_white", hexa(
        (-hw_n, 24.8, zf - 0.75), (hw_n, 24.8, zf - 0.75),
        (-0.3, 28.4, zf - 0.75), (0.3, 28.4, zf - 0.75),
        (-hw_n, 24.8, zf + 0.65), (hw_n, 24.8, zf + 0.65),
        (-0.3, 28.4, zf + 0.65), (0.3, 28.4, zf + 0.65),
    )
    yield "gold", cylinder(0.24, 28.3, 30.2, 0.0, zf - 0.1, sections=6)

    # Basilica Nave, Side Aisles, Striped Walls, Terracotta Roofs & Elliptical Pisan Crossing Dome (z = +6.0)!
    for sx in (-1.0, 1.0):
        # Striped clerestory & aisle flank walls
        for iy in range(10):
            role = "marble_white" if iy % 3 != 0 else "floor_dark"
            ya, yb = y_fl + iy * 1.2, min(y_fl + (iy + 1) * 1.2, y_aisle)
            yield role, block(sx * hw_a - 0.4, sx * hw_a + 0.4, ya, yb, zf + 0.6, ze)
        for iy in range(7):
            role = "marble_white" if iy % 3 != 0 else "floor_dark"
            ya, yb = y_aisle + iy * 1.15, min(y_aisle + (iy + 1) * 1.15, y_eave)
            yield role, block(sx * hw_n - 0.4, sx * hw_n + 0.4, ya, yb, zf + 0.6, ze)
        # Lean-to aisle terracotta roof & pitched nave terracotta roof
        yield "terracotta", hexa(
            (sx * hw_n, y_aisle + 2.2, zf + 0.6), (sx * (hw_a + 0.4), y_aisle, zf + 0.6),
            (sx * hw_n, y_aisle + 2.5, zf + 0.6), (sx * (hw_a + 0.4), y_aisle + 0.3, zf + 0.6),
            (sx * hw_n, y_aisle + 2.2, ze), (sx * (hw_a + 0.4), y_aisle, ze),
            (sx * hw_n, y_aisle + 2.5, ze), (sx * (hw_a + 0.4), y_aisle + 0.3, ze),
        )
        yield "terracotta", hexa(
            (sx * (hw_n + 0.4), y_eave, zf + 0.6), (0.0, y_ridge, zf + 0.6),
            (sx * (hw_n + 0.4), y_eave + 0.3, zf + 0.6), (0.0, y_ridge + 0.3, zf + 0.6),
            (sx * (hw_n + 0.4), y_eave, ze), (0.0, y_ridge, ze),
            (sx * (hw_n + 0.4), y_eave + 0.3, ze), (0.0, y_ridge + 0.3, ze),
        )
        # Projecting Transept Arms at z = 6.0 (striped Pisan marble matching the nave!)
        txa, txb = min(sx * hw_a, sx * 15.2), max(sx * hw_a, sx * 15.2)
        for iy in range(14):
            role = "marble_white" if iy % 3 != 0 else "floor_dark"
            ya, yb = y_fl + iy * 1.32, min(y_fl + (iy + 1) * 1.32, y_eave - 1.2)
            if yb > ya + 0.05:
                yield role, block(txa, txb, ya, yb, 2.0, 10.0)
        yield "terracotta", block(min(sx * hw_a, sx * 15.4), max(sx * hw_a, sx * 15.4), y_eave - 1.2, y_eave + 0.6, 1.8, 10.2)

    # Semicircular East Apse at z = ze = +14.0 & Elliptical Pisan Crossing Dome at (0, +6.0)!
    yield "marble_white", frustum(5.4, 5.2, y_fl, y_eave - 2.0, 0.0, ze, sections=12)
    yield "terracotta", frustum(5.6, 0.4, y_eave - 2.0, y_eave + 1.8, 0.0, ze, sections=12)
    # Elliptical Pisan Crossing Drum & Ribbed Lead Oval Cupola (y = 22.0..37.5 m)!
    cz_d = 6.0
    yield "marble_white", frustum(5.2, 5.0, 21.8, 26.8, 0.0, cz_d, sections=16)
    for k in range(16):
        a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(5):
            t0, t1 = ir / 5.0, (ir + 1) / 5.0
            rx0, rz0 = max(0.3, 4.9 * cos(0.5 * pi * t0)), max(0.4, 6.2 * cos(0.5 * pi * t0))
            rx1, rz1 = max(0.15, 4.9 * cos(0.5 * pi * t1)), max(0.2, 6.2 * cos(0.5 * pi * t1))
            y0, y1 = 26.8 + 8.6 * sin(0.5 * pi * t0), 26.8 + 8.6 * sin(0.5 * pi * t1)
            yield "lead", hexa(
                ((rx0 - 0.3) * c0, y0, cz_d + (rz0 - 0.3) * s0), (rx0 * c0, y0, cz_d + rz0 * s0),
                ((rx1 - 0.3) * c0, y1, cz_d + (rz1 - 0.3) * s0), (rx1 * c0, y1, cz_d + rz1 * s0),
                ((rx0 - 0.3) * c1, y0, cz_d + (rz0 - 0.3) * s1), (rx0 * c1, y0, cz_d + rz0 * s1),
                ((rx1 - 0.3) * c1, y1, cz_d + (rz1 - 0.3) * s1), (rx1 * c1, y1, cz_d + rz1 * s1),
            )
    yield "gold", frustum(0.85, 0.15, 35.2, 38.2, 0.0, cz_d, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Piazza dei Miracoli, Pisa."""
    # Lush green Meadow of Miracles (*Prato dei Miracoli*) plinth beneath all 3 monuments!
    yield "foliage", block(-21.0, 31.0, 0.0, Y_LAWN, -51.0, 26.0)
    # White marble diagonal walkways linking Baptistery, Duomo & Leaning Tower
    yield "marble_white", block(-3.0, 3.0, Y_LAWN, Y_LAWN + 0.08, -22.0, -12.0)
    yield from _pisan_romanesque_duomo()
    yield from _round_double_dome_baptistery()
    yield from _leaning_tower_of_pisa()
