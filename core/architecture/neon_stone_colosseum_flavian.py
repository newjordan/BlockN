"""Flavian Amphitheatre — The Roman Colosseum (Rome, 72-80 CE).

Y-up, metres. Centered on the elliptical arena (0, 0) with major axis along X
and minor axis along Z. Features 48 radial elliptical travertine bays across
four superimposed classical orders (Tuscan, Ionic, Corinthian, and pilastered
velarium-corbel Attic), concentric radial-vaulted brick ambulatories, three tiers
of stepped marble cavea seating with crowning colonnade porticus, and the
subterranean brick Hypogeum arena labyrinth exposed in cutaway.
"""
from math import atan2, cos, pi, sin, sqrt, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
)

N_BAYS = 48
A_OUT = 68.0
B_OUT = 54.0
A_ARENA = 30.0
B_ARENA = 18.5
STORY_YS = (0.0, 8.6, 17.2, 25.8, 36.2)
HYPOGEUM_Y0 = -5.2


def _ell_pt(a, b, t):
    """Point on ellipse (a cos t, b sin t)."""
    return a * cos(t), b * sin(t)


def _ell_wedge(a_in, b_in, a_out, b_out, y0, y1, t0, t1, *, drop=0.0):
    """Watertight curved elliptical annular masonry block spanning parameter angle [t0, t1]."""
    a = a_in + (a_out - a_in) * _U
    b = b_in + (b_out - b_in) * _U
    t = t0 + (t1 - t0) * _W
    y = y0 + (y1 - y0) * _V + drop * _U
    return hex_solid(np.column_stack((a * np.cos(t), y, b * np.sin(t))))


def _elliptical_arch(a_in, b_in, a_out, b_out, y_spring, y_crown, t0, t1, n_v=7, role='travertine_light'):
    """True radial stone voussoir arch curving cleanly along an elliptical facade bay [t0, t1]."""
    tm = 0.5 * (t0 + t1)
    ht = 0.5 * (t1 - t0)
    rise = y_crown - y_spring
    thick = 0.92
    for i in range(n_v):
        ang0 = pi * i / n_v
        ang1 = pi * (i + 1) / n_v
        ang = ang0 + (ang1 - ang0) * _V
        # Local arch curve mapped smoothly onto elliptical parameter t in [t0, t1]
        r_f = 1.0 + 0.34 * _U  # radial voussoir thickness factor
        dt = -ht * np.cos(ang) * (1.0 + 0.14 * _U)
        # Clamp extrados neatly to bay edges so voussoirs interlock cleanly with piers!
        t_cur = np.clip(tm + dt, t0 - 0.002, t1 + 0.002)
        y_cur = y_spring + rise * np.sin(ang) + thick * np.sin(ang) * _U + 0.25 * (1.0 - np.sin(ang)) * _U
        a = a_in + (a_out - a_in) * _W
        b = b_in + (b_out - b_in) * _W
        yield role, hex_solid(np.column_stack((a * np.cos(t_cur), y_cur, b * np.sin(t_cur))))


def _outer_four_story_facade():
    """Four-story travertine elliptical facade (Tuscan -> Ionic -> Corinthian -> Attic with velarium corbels)."""
    dt = tau / N_BAYS
    wall_t = 3.2  # outer travertine facade ring thickness

    # Stepped elliptical travertine plaza podium (y = -1.6..0.0)
    for i in range(N_BAYS):
        t0, t1 = i * dt, (i + 1) * dt
        yield 'podium', _ell_wedge(A_ARENA - 1.0, B_ARENA - 1.0, A_OUT + 4.5, B_OUT + 4.5, -1.6, -0.5, t0, t1)
        yield 'travertine', _ell_wedge(A_OUT - 3.5, B_OUT - 3.5, A_OUT + 2.8, B_OUT + 2.8, -0.5, 0.0, t0, t1)

    for i in range(N_BAYS):
        t0, t1 = i * dt, (i + 1) * dt
        # Pier occupies 32% of each bay (16% on each edge), leaving 68% wide open elliptical arch!
        p_frac = 0.16
        ta, tb = t0 + p_frac * dt, t1 - p_frac * dt
        tm = 0.5 * (t0 + t1)

        # STORIES 1, 2, 3: Open Semicircular Travertine Arcades + Engaged Classical Half-Columns!
        for st in range(3):
            y0, y1 = STORY_YS[st], STORY_YS[st + 1]
            y_sp = y0 + 4.45
            y_cr = y1 - 1.55
            # Left & right travertine pier faces
            yield 'travertine', _ell_wedge(A_OUT - wall_t, B_OUT - wall_t, A_OUT, B_OUT, y0, y1 - 1.05, t0, ta)
            yield 'travertine', _ell_wedge(A_OUT - wall_t, B_OUT - wall_t, A_OUT, B_OUT, y0, y1 - 1.05, tb, t1)
            # Engaged classical half-column on outer face of each pier (Tuscan -> Ionic -> Corinthian)
            px, pz = _ell_pt(A_OUT + 0.18, B_OUT + 0.18, t0)
            col_r = 0.62 - st * 0.04
            yield 'travertine_light', cylinder_y(col_r, y0 + 0.35, y1 - 1.35, px, pz, sections=10, r_top=col_r * 0.90)
            yield 'cornice', cylinder_y(col_r * 1.18, y1 - 1.35, y1 - 0.95, px, pz, sections=10)
            # Lower parapet balustrade on Stories 2 and 3
            if st >= 1:
                yield 'travertine_warm', _ell_wedge(A_OUT - 1.2, B_OUT - 1.2, A_OUT - 0.25, B_OUT - 0.25, y0, y0 + 1.25, ta, tb)
            # True radial travertine arch voussoirs spanning the open elliptical bay!
            yield from _elliptical_arch(A_OUT - wall_t, B_OUT - wall_t, A_OUT, B_OUT, y_sp, y_cr, ta, tb, n_v=7)
            # Continuous projecting entablature cornice ringing each story!
            yield 'cornice', _ell_wedge(A_OUT - wall_t - 0.2, B_OUT - wall_t - 0.2, A_OUT + 0.95, B_OUT + 0.95,
                                        y1 - 1.05, y1, t0, t1)

        # STORY 4: Pilastered Travertine Attic Wall (y = 25.8..36.2) with alternating windows, shields & velarium corbels!
        y_a0, y_a1 = STORY_YS[3], STORY_YS[4]
        if i % 2 == 0:
            # Windowed attic bay (rectangular window opening centered at y = 28.2..31.4)
            yield 'travertine', _ell_wedge(A_OUT - 2.4, B_OUT - 2.4, A_OUT, B_OUT, y_a0, 28.2, t0, t1)
            yield 'travertine', _ell_wedge(A_OUT - 2.4, B_OUT - 2.4, A_OUT, B_OUT, 28.2, 31.4, t0, t0 + 0.30 * dt)
            yield 'travertine', _ell_wedge(A_OUT - 2.4, B_OUT - 2.4, A_OUT, B_OUT, 28.2, 31.4, t1 - 0.30 * dt, t1)
            yield 'travertine', _ell_wedge(A_OUT - 2.4, B_OUT - 2.4, A_OUT, B_OUT, 31.4, y_a1 - 1.2, t0, t1)
        else:
            # Solid attic bay with flat vertical bronze shield plaque (clipeus) flush on attic face
            yield 'travertine_warm', _ell_wedge(A_OUT - 2.4, B_OUT - 2.4, A_OUT, B_OUT, y_a0, y_a1 - 1.2, t0, t1)
            yield 'bronze', _ell_wedge(A_OUT - 0.05, B_OUT - 0.05, A_OUT + 0.28, B_OUT + 0.28,
                                       29.0, 31.2, tm - 0.14 * dt, tm + 0.14 * dt)
        # Flat Corinthian attic pilaster on pier line
        yield 'travertine_light', _ell_wedge(A_OUT - 0.2, B_OUT - 0.2, A_OUT + 0.45, B_OUT + 0.45,
                                             y_a0, y_a1 - 1.2, t0 - 0.06 * dt, t0 + 0.06 * dt)
        # Crowning travertine attic cornice & 3 projecting VELARIUM MAST CORBEL BRACKETS per bay!
        yield 'cornice', _ell_wedge(A_OUT - 2.6, B_OUT - 2.6, A_OUT + 1.25, B_OUT + 1.25, y_a1 - 1.2, y_a1, t0, t1)
        for f_m in (0.25, 0.75):
            tm_b = t0 + f_m * dt
            yield 'travertine_light', _ell_wedge(A_OUT, B_OUT, A_OUT + 0.95, B_OUT + 0.95,
                                                 y_a1 - 2.6, y_a1 - 1.85, tm_b - 0.03 * dt, tm_b + 0.03 * dt)
            # Slender wooden velarium awning mast pole socketed through the cornice!
            mx, mz = _ell_pt(A_OUT + 0.55, B_OUT + 0.55, tm_b)
            yield 'mast', cylinder_y(0.14, y_a1 - 1.85, y_a1 + 3.2, mx, mz, sections=6, r_top=0.10)


def _radial_vaults_and_cavea_seating():
    """Concentric brick/tufa ambulatories, 48 radial walls, stepped marble cavea seating & upper porticus colonnade."""
    dt = tau / N_BAYS

    # 1. Concentric Inner Elliptical Arcade Rings & 48 Radial Vault-Carrying Walls supporting the Cavea!
    for i in range(N_BAYS):
        t0, t1 = i * dt, (i + 1) * dt
        # Radial brick-and-tufa masonry substructure walls stepping cleanly UNDERNEATH the sloping marble cavea!
        # Inner ring stays below ima cavea (y<=4.0), mid ring below media cavea (y<=11.0), outer below summa (y<=19.5)
        yield 'brick_dark', _ell_wedge(A_ARENA + 2.2, B_ARENA + 2.2, A_ARENA + 12.0, B_ARENA + 12.0,
                                       0.0, 4.0, t0 - 0.05 * dt, t0 + 0.05 * dt)
        yield 'brick', _ell_wedge(A_ARENA + 12.0, B_ARENA + 12.0, A_ARENA + 22.0, B_ARENA + 22.0,
                                  0.0, 11.2, t0 - 0.05 * dt, t0 + 0.05 * dt)
        yield 'brick', _ell_wedge(A_ARENA + 22.0, B_ARENA + 22.0, A_OUT - 3.6, B_OUT - 3.6,
                                  0.0, 20.5, t0 - 0.05 * dt, t0 + 0.05 * dt)
        # Inner ambulatory vaulted floor slabs at Story 2 (y=8.4) and Story 3 (y=17.0)
        yield 'brick', _ell_wedge(A_OUT - 12.5, B_OUT - 12.5, A_OUT - 3.0, B_OUT - 3.0, 8.1, 8.75, t0, t1)
        yield 'brick', _ell_wedge(A_OUT - 10.5, B_OUT - 10.5, A_OUT - 3.0, B_OUT - 3.0, 16.7, 17.35, t0, t1)

        # 2. High Marble Arena Podium Wall ringing the elliptical arena (y = 0.0..4.2 m)
        yield 'marble', _ell_wedge(A_ARENA, B_ARENA, A_ARENA + 2.4, B_ARENA + 2.4, 0.0, 4.2, t0, t1)
        yield 'marble_bright', _ell_wedge(A_ARENA - 0.2, B_ARENA - 0.2, A_ARENA + 2.6, B_ARENA + 2.6, 4.0, 4.45, t0, t1)

        # 3. THREE TIERS OF STEPPED MARBLE CAVEA SEATING (Ima, Media, Summa Cavea: 15 stepped seating rings!)
        n_steps = 15
        for s in range(n_steps):
            f0 = s / float(n_steps)
            f1 = (s + 1) / float(n_steps)
            # Radial span from arena podium (A_ARENA + 2.4) out to upper porticus (A_OUT - 7.5)
            sa0 = (A_ARENA + 2.4) + f0 * (A_OUT - 9.8 - A_ARENA)
            sb0 = (B_ARENA + 2.4) + f0 * (B_OUT - 9.8 - B_ARENA)
            sa1 = (A_ARENA + 2.4) + f1 * (A_OUT - 9.8 - A_ARENA)
            sb1 = (B_ARENA + 2.4) + f1 * (B_OUT - 9.8 - B_ARENA)
            # Authentic steep Roman seating slope with 2 praecinctio circulation aisles (at s=5 and s=10)!
            ya = 4.4 + s * 1.48 + (0.65 if s >= 5 else 0.0) + (0.65 if s >= 10 else 0.0)
            yb = ya + 1.48
            role = 'marble_bright' if s in (0, 5, 10) else ('marble' if s % 2 == 0 else 'travertine_light')
            # Leave narrow radial vomitoria staircase slots every 4th bay
            yield role, _ell_wedge(sa0, sb0, sa1 + 0.35, sb1 + 0.35, ya - 0.9, yb, t0, t1)

        # 4. Crowning Upper Colonnade Gallery (Porticus in Summa Cavea, y = 27.8..34.8 m) ringing the top rim!
        px, pz = _ell_pt(A_OUT - 7.6, B_OUT - 7.6, t0)
        yield 'marble_bright', cylinder_y(0.38, 27.6, 33.4, px, pz, sections=10)
        # Sloping timber/marble porticus roof deck connecting top colonnade to outer Attic wall!
        yield 'travertine_warm', _ell_wedge(A_OUT - 8.2, B_OUT - 8.2, A_OUT - 2.2, B_OUT - 2.2,
                                            33.4, 34.4, t0, t1, drop=0.85)


def subterranean_hypogeum():
    """Exposed subterranean brick Hypogeum arena labyrinth (y = -5.2..0.0 m) + half-covered arena floor!"""
    # Deep brick floor of the Hypogeum underground chamber across entire elliptical arena
    dt = tau / 32
    for i in range(32):
        t0, t1 = i * dt, (i + 1) * dt
        yield 'brick_dark', _ell_wedge(0.4, 0.4, A_ARENA + 0.6, B_ARENA + 0.6, HYPOGEUM_Y0 - 0.6, HYPOGEUM_Y0, t0, t1)
        # Outer elliptical Hypogeum perimeter wall lining beneath the marble arena podium
        yield 'brick', _ell_wedge(A_ARENA - 1.2, B_ARENA - 1.2, A_ARENA + 0.6, B_ARENA + 0.6, HYPOGEUM_Y0, 0.0, t0, t1)

    # Three concentric elliptical brick Hypogeum corridor walls (for gladiator & wild-beast stage lifts!)
    for scale in (0.82, 0.62, 0.42):
        a_h, b_h = A_ARENA * scale, B_ARENA * scale
        for i in range(24):
            # Leave axial central corridor openings at East/West (+X/-X) & North/South (+Z/-Z)
            if i in (0, 6, 12, 18):
                continue
            t0, t1 = i * (tau / 24), (i + 1) * (tau / 24)
            yield 'brick' if i % 2 == 0 else 'brick_dark', _ell_wedge(
                a_h - 0.75, b_h - 0.75, a_h, b_h, HYPOGEUM_Y0, -0.35, t0, t1
            )

    # Central axial brick service corridor walls running along X (z = ±2.6 m) with trapdoor chambers!
    for sz in (-1, 1):
        za, zb = (2.4, 3.2) if sz > 0 else (-3.2, -2.4)
        for ix in range(8):
            xa = -22.0 + ix * 5.5
            yield 'brick', block(xa, xa + 4.4, HYPOGEUM_Y0, -0.35, za, zb)
            # Transverse brick lift-shaft partitions
            yield 'brick_dark', block(xa + 2.0, xa + 2.6, HYPOGEUM_Y0, -0.5, sz * 3.2 if sz > 0 else -10.5,
                                      10.5 if sz > 0 else -3.2)

    # Half-reconstructed timber-and-sand Arena Floor covering the West half (x < -2.0) while leaving East half OPEN
    # to showcase the legendary subterranean Hypogeum labyrinth just like modern Rome!
    for i in range(16):
        t0 = 0.5 * pi + i * (pi / 16)
        t1 = 0.5 * pi + (i + 1) * (pi / 16)
        yield 'arena_sand', _ell_wedge(0.4, 0.4, A_ARENA + 0.1, B_ARENA + 0.1, -0.38, 0.05, t0, t1)


def members():
    """Yield watertight (role, Trimesh) travertine, brick & marble members of the Roman Colosseum."""
    yield from _outer_four_story_facade()
    yield from _radial_vaults_and_cavea_seating()
    yield from subterranean_hypogeum()
