"""Leaning Campanile of Pisa (Torre Pendente, Pisan Romanesque Tuscany, 1173-1372 CE).

Y-up, metres. Centered on the sunken Catino marble basin (0, 0).
Leans authentically 4.0 degrees toward +X (~4.0 m overhang at crown) with subtle
upper-story banana-curve compensation. Features the 15-arch blind Pisan lozenge
ground story, 6 superimposed open 30-column Romanesque marble loggia galleries
(180 open marble columns & arches), hollow central well with continuous helical
stone staircase embedded inside the core drum, and recessed 8th-story bell chamber
housing 7 bronze cathedral bells.
"""
from math import cos, pi, radians, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    ring_wedge,
)

TILT_DEG = 4.0
R_BASE_OUT = 7.75
R_CORE_OUT = 6.25
R_CORE_IN = 3.65
GROUND_H = 10.8
LOGGIA_H = 6.05
N_LOGGIAS = 6
BELL_Y0 = GROUND_H + N_LOGGIAS * LOGGIA_H  # 47.1 m
TOWER_TOP_Y = 56.6


def _apply_pisa_lean(parts):
    """Apply Pisa's authentic 4.0-degree tilt toward +X with slight upper-bell-chamber compensation."""
    th = radians(TILT_DEG)
    ct, st = cos(th), sin(th)
    # Rotation around Z axis leaning +Y toward +X: (x', y') = (x*ct + y*st, -x*st + y*ct)
    # Apply subtle banana-curve compensation above y = 38 m just like real Pisa Campanile!
    for role, mesh in parts:
        m = mesh.copy()
        v = m.vertices
        x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2].copy()
        # Smoothly reduce lean angle by 0.8 deg on the top bell chamber (y > 46 m)
        extra_comp = np.maximum(0.0, y - 46.0) * radians(-0.9)
        xn = x * ct + y * st + extra_comp
        yn = -x * st + y * ct
        m.vertices = np.column_stack((xn, yn, z))
        yield role, m


def _curved_gallery_arch(r_in, r_out, y_spring, y_crown, a0, a1, n_v=5, role='marble_bright'):
    """True radial stone voussoir arch curving cleanly around a cylindrical Pisan loggia bay."""
    am = 0.5 * (a0 + a1)
    ha = 0.5 * (a1 - a0)
    rise = y_crown - y_spring
    thick = 0.44
    for i in range(n_v):
        t0 = pi * i / n_v
        t1 = pi * (i + 1) / n_v
        t = t0 + (t1 - t0) * _V
        ang = np.clip(am - ha * np.cos(t) * (1.0 + 0.14 * _U), a0 - 0.002, a1 + 0.002)
        y = y_spring + rise * np.sin(t) + thick * np.sin(t) * _U + 0.14 * (1.0 - np.sin(t)) * _U
        r = r_in + (r_out - r_in) * _W
        yield role, hex_solid(np.column_stack((r * np.cos(ang), y, r * np.sin(ang))))


def _piazza_and_catino_basin():
    """Green Piazza dei Miracoli marble-bordered lawn & sunken circular stone Catino basin around the leaning foot."""
    # Broad lush Tuscan grass lawn & marble walkway perimeter (un-tilted ground plane y = 0!)
    yield 'lawn', block(-24.0, 26.0, -2.2, -0.35, -24.0, 24.0)
    # Circular marble paving ring surrounding the excavated Catino subsidence basin
    for i in range(48):
        a0, a1 = i * tau / 48, (i + 1) * tau / 48
        yield 'marble', ring_wedge(10.8, 16.5, -0.40, 0.05, a0, a1)
        # Retaining stone rim of the sunken Catino pit (r = 10.4..10.9, y = -1.6..0.45)
        yield 'marble_grey', ring_wedge(10.35, 10.95, -1.65, 0.48, a0, a1)
    # Sunken Catino drainage floor beneath the tilted tower foot
    yield 'pavement', cylinder_y(10.45, -2.15, -1.55, 0.0, 0.0, sections=48)


def vertical_campanile_tower():
    """Complete 8-story Pisan Romanesque marble tower in canonical vertical coordinates before tilting."""
    # Deep cylindrical foundation ring extending cleanly below Catino floor (y = -2.2..0.0)
    for i in range(30):
        a0, a1 = i * tau / 30, (i + 1) * tau / 30
        yield 'marble_grey', ring_wedge(R_CORE_IN, R_BASE_OUT + 0.65, -2.2, 0.0, a0, a1)

    # 1. STORY 1: GROUND BLIND-ARCADE DRUM (y = 0.0..10.8 m, 15 monumental blind arches & Pisan lozenges!)
    n_g = 15
    dg = tau / n_g
    for i in range(n_g):
        a0, a1 = i * dg, (i + 1) * dg
        am = 0.5 * (a0 + a1)
        # Core thick cylindrical drum (R_CORE_IN..R_BASE_OUT - 0.55) in alternating white & pale-grey marble bands!
        for c in range(6):
            ya = c * (GROUND_H / 6)
            yb = (c + 1) * (GROUND_H / 6)
            # Leave West entrance doorway open at i == 7 (angle ~ pi) on lower 3 courses
            if i == 7 and c < 3:
                continue
            role = 'marble_grey' if c in (1, 4) else 'marble'
            yield role, ring_wedge(R_CORE_IN, R_BASE_OUT - 0.45, ya, yb, a0, a1)

        # Engaged ground-story classical marble half-column + Corinthian capital on every bay line!
        px, pz = (R_BASE_OUT - 0.18) * cos(a0), (R_BASE_OUT - 0.18) * sin(a0)
        yield 'marble_bright', cylinder_y(0.46, 0.0, 0.65, px, pz, sections=10)
        yield 'marble_bright', cylinder_y(0.36, 0.65, 7.65, px, pz, sections=12, r_top=0.32)
        yield 'carving', cylinder_y(0.34, 7.65, 8.35, px, pz, sections=10, r_top=0.48)

        # Blind semicircular marble arch voussoirs + recessed dark-grey Pisan lozenge diamond inlay!
        yield from _curved_gallery_arch(R_BASE_OUT - 0.50, R_BASE_OUT + 0.08, 8.35, 9.85, a0 + 0.04, a1 - 0.04, n_v=5)
        if i != 7:
            # Iconic Pisan recessed geometric lozenge plaque centered inside each ground blind arch!
            yield 'lozenge', ring_wedge(R_BASE_OUT - 0.48, R_BASE_OUT - 0.25, 4.4, 7.2, am - 0.08, am + 0.08)
            yield 'marble_bright', ring_wedge(R_BASE_OUT - 0.28, R_BASE_OUT - 0.12, 5.2, 6.4, am - 0.05, am + 0.05)

        # Projecting ground-story gallery walkway floor deck & molded cornice (y = 10.1..10.8)
        yield 'marble_bright', ring_wedge(R_CORE_IN, R_BASE_OUT + 0.45, GROUND_H - 0.72, GROUND_H, a0, a1)

    # 2. STORIES 2 TO 7: SIX SUPERIMPOSED OPEN 30-COLUMN ROMANESQUE MARBLE LOGGIA GALLERIES!
    n_col = 30
    dc = tau / n_col
    for st in range(N_LOGGIAS):
        y0 = GROUND_H + st * LOGGIA_H
        y1 = y0 + LOGGIA_H
        r_outer_ring = R_BASE_OUT - 0.06 * st  # subtle classical entasis taper upward!
        r_col = r_outer_ring - 0.35
        r_drum = R_CORE_OUT - 0.04 * st

        for i in range(n_col):
            a0, a1 = i * dc, (i + 1) * dc
            # Recessed striped white-and-grey Pisan marble cylindrical core wall (R_CORE_IN..r_drum)
            for sub in range(3):
                ya = y0 + sub * ((LOGGIA_H - 0.65) / 3)
                yb = y0 + (sub + 1) * ((LOGGIA_H - 0.65) / 3)
                role = 'marble_grey' if sub == 1 else 'marble'
                yield role, ring_wedge(R_CORE_IN, r_drum, ya, yb, a0, a1)

            # Open-air slender white-marble loggia column + base + carved Romanesque capital!
            px, pz = r_col * cos(a0), r_col * sin(a0)
            yield 'marble_bright', cylinder_y(0.28, y0, y0 + 0.35, px, pz, sections=10)
            yield 'marble_bright', cylinder_y(0.21, y0 + 0.35, y0 + 3.95, px, pz, sections=10, r_top=0.19)
            yield 'carving', cylinder_y(0.20, y0 + 3.95, y0 + 4.35, px, pz, sections=10, r_top=0.30)

            # Open semicircular marble Romanesque gallery arch voussoirs spanning between adjacent columns!
            yield from _curved_gallery_arch(r_col - 0.22, r_col + 0.24, y0 + 4.35, y1 - 0.65,
                                            a0 + 0.015, a1 - 0.015, n_v=5, role='marble_bright')

            # Continuous molded gallery floor slab & projecting cornice ring capping the story!
            yield 'marble_bright', ring_wedge(R_CORE_IN, r_outer_ring + 0.28, y1 - 0.65, y1, a0, a1)
            yield 'marble_grey', ring_wedge(r_outer_ring + 0.16, r_outer_ring + 0.34, y1 - 0.45, y1 - 0.18, a0, a1)

    # 3. CONTINUOUS HELICAL STONE SPIRAL STAIRCASE climbing all 7 stories inside the hollow core well (y = 0..47.1 m)!
    # 120 dressed cantilevered stone spiral steps winding 4 complete 360-degree turns around the inner cylindrical well!
    n_steps = 120
    for s in range(n_steps):
        ya = 0.4 + s * ((BELL_Y0 - 0.8) / n_steps)
        yb = ya + 0.36
        a0 = s * (4.0 * tau / n_steps)
        a1 = a0 + (4.0 * tau / n_steps) * 1.15
        yield 'stair', ring_wedge(R_CORE_IN - 0.95, R_CORE_IN + 0.15, ya, yb, a0, a1)

    # 4. STORY 8: RECESSED OCTAGONAL/CYLINDRICAL BELL CHAMBER (y = 47.1..56.6 m) WITH 7 BRONZE CATHEDRAL BELLS!
    r_bell = 5.45
    y_b0 = BELL_Y0
    y_b1 = TOWER_TOP_Y
    # Protective carved stone terrace balustrade ringing the wide 7th-story rim outside the recessed bell chamber!
    for i in range(30):
        a0, a1 = i * dc, (i + 1) * dc
        yield 'marble_bright', ring_wedge(R_BASE_OUT - 0.65, R_BASE_OUT - 0.35, y_b0, y_b0 + 1.15, a0 + 0.03, a1 - 0.03)
    # 12 tall semicircular open belfry arches framing the 7 hanging bronze bells!
    n_b = 12
    db = tau / n_b
    for i in range(n_b):
        a0, a1 = i * db, (i + 1) * db
        am = 0.5 * (a0 + a1)
        # Solid molded belfry pier + engaged double-colonnette
        yield 'marble_bright', ring_wedge(r_bell - 1.15, r_bell + 0.12, y_b0, y_b0 + 6.4, a0, a0 + 0.24 * db)
        yield 'marble_bright', ring_wedge(r_bell - 1.15, r_bell + 0.12, y_b0, y_b0 + 6.4, a1 - 0.24 * db, a1)
        # Open belfry sill + tall semicircular arch voussoirs + crowning cornice & balustrade!
        yield 'marble', ring_wedge(r_bell - 1.1, r_bell + 0.08, y_b0, y_b0 + 1.4, a0 + 0.22 * db, a1 - 0.22 * db)
        yield from _curved_gallery_arch(r_bell - 1.12, r_bell + 0.12, y_b0 + 6.4, y_b1 - 1.2,
                                        a0 + 0.22 * db, a1 - 0.22 * db, n_v=5)
        yield 'marble_bright', ring_wedge(r_bell - 1.2, r_bell + 0.55, y_b1 - 1.2, y_b1 - 0.45, a0, a1)
        yield 'marble_bright', ring_wedge(r_bell - 0.15, r_bell + 0.25, y_b1 - 0.45, y_b1 + 0.55, a0 + 0.04, a1 - 0.04)

    # 7 HANGING BRONZE CATHEDRAL BELLS (L'Assunta, Il Crocifisso, San Ranieri, Dal Pozzo, Pasquereccia, Terza, Vespruccio)!
    for k in range(7):
        ang = k * (tau / 7) + 0.2
        bx, bz = (r_bell - 0.65) * cos(ang), (r_bell - 0.65) * sin(ang)
        r_b = 0.58 if k == 0 else (0.46 if k < 4 else 0.36)
        yield 'bronze', cylinder_y(r_b * 1.15, y_b0 + 3.2, y_b0 + 3.85, bx, bz, sections=12, r_top=r_b * 0.72)
        yield 'bronze', cylinder_y(r_b * 0.72, y_b0 + 3.85, y_b0 + 4.65, bx, bz, sections=12, r_top=r_b * 0.42)
        yield 'bronze', cylinder_y(0.14, y_b0 + 4.65, y_b0 + 5.65, bx, bz, sections=8)  # bell headstock yoke


def members():
    """Yield watertight (role, Trimesh) Carrara marble & bronze members of the Leaning Tower of Pisa."""
    yield from _piazza_and_catino_basin()
    yield from _apply_pisa_lean(vertical_campanile_tower())
