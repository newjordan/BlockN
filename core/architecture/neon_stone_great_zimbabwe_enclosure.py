"""Great Zimbabwe Conical Tower & Elliptical Dry-Stone Great Enclosure (Shona Kingdom, c. 1250-1450 CE).

Y-up, metres. Centered on the elliptical Great Enclosure (Imba Huru).
Features the mortarless coursed battered granite outer wall (11 m tall, tapering
from 4.8 m at base to 2.2 m at crown) adorned with Great Zimbabwe's iconic
double-chevron frieze and upright granite monoliths, the soaring narrow Parallel
Passage, the 10.5 m battered dry-stone Conical Tower with upper dentelle course,
curvilinear inner court walls, royal daga hut platforms, and soapstone Zimbabwe
Bird monolith pillars.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    ring_wedge,
)

A_OUT = 38.0
B_OUT = 31.0
WALL_H = 10.8
CONICAL_CX = 17.5
CONICAL_CZ = 9.8
CONICAL_H = 10.6


def _ell_block(a_in, b_in, a_out, b_out, y0, y1, t0, t1, *, batter_in=0.0, batter_out=0.0):
    """Watertight battered dry-laid granite elliptical wall block."""
    a_i = a_in + batter_in * _V
    b_i = b_in + batter_in * _V
    a_o = a_out - batter_out * _V
    b_o = b_out - batter_out * _V
    a = a_i + (a_o - a_i) * _U
    b = b_i + (b_o - b_i) * _U
    t = t0 + (t1 - t0) * _W
    y = y0 + (y1 - y0) * _V
    return hex_solid(np.column_stack((a * np.cos(t), y, b * np.sin(t))))


def _outer_great_enclosure_wall():
    """Colossal 10.8 m mortarless battered elliptical granite wall with chevron frieze, monoliths & rounded gates."""
    # Savanna earth & granite bedrock terrace beneath the Great Enclosure
    yield 'savanna', cylinder_y(46.0, -1.2, 0.0, 0.0, 0.0, sections=48)

    n_seg = 96
    dt = tau / n_seg
    n_courses = 18
    dy = WALL_H / n_courses

    # Three authentic rounded dry-stone entrance gaps (North-West at -0.72*pi, North at -0.45*pi, West at pi)
    gate_angles = (-0.72 * pi, -0.42 * pi, 0.96 * pi)

    for c in range(n_courses):
        ya = c * dy
        yb = ya + dy
        f0, f1 = c / n_courses, (c + 1) / n_courses
        # Wall tapers gracefully from 4.6 m thick at base to 2.2 m at crown!
        # Subtle organic Shona height swell: tallest along Southeast arc (angle in [0.05*pi, 0.55*pi])!
        stagger = 0.5 * dt if (c % 2 == 1) else 0.0
        for i in range(n_seg):
            t0 = i * dt + stagger
            t1 = t0 + dt
            tm = 0.5 * (t0 + t1)
            # Check entrance gateways (open down to ground on all courses!)
            if any(abs((tm - ga + pi) % tau - pi) < 0.048 for ga in gate_angles):
                continue
            # Authentic Shona wall height contour: 10.8 m on SE chevron arc, 8.6 m on NW arc!
            se_boost = 0.5 * (1.0 + cos(tm - 0.28 * pi))
            max_c = int(14 + 4 * se_boost)
            if c >= max_c:
                continue

            th_b0 = 4.5 - 2.3 * f0
            th_b1 = 4.5 - 2.3 * f1
            a_o0, b_o0 = A_OUT - 1.15 * f0, B_OUT - 1.15 * f0
            a_i0, b_i0 = a_o0 - th_b0, b_o0 - th_b0
            bat_o = 1.15 * (f1 - f0)
            bat_i = 1.15 * (f1 - f0)

            # Iconic Great Zimbabwe DOUBLE CHEVRON FRIEZE on the top two courses of the Southeast arc!
            is_se_chevron = (0.02 * pi <= (tm % tau) <= 0.62 * pi) and (c in (max_c - 2, max_c - 1))
            if is_se_chevron:
                role = 'chevron_light' if (i + c) % 2 == 0 else 'granite_dark'
                # Projecting zigzag chevron relief stone on outer face!
                yield 'granite', _ell_block(a_i0, b_i0, a_o0 - 0.25, b_o0 - 0.25, ya, yb, t0, t1,
                                            batter_in=bat_i, batter_out=bat_o)
                # Diagonal pitched chevron stone protruding proud of outer wall face!
                y_pitch = (ya + dy * _W) if (i % 2 == 0) else (yb - dy * _W)
                a_ch = (a_o0 - 0.28) + 0.42 * _U
                b_ch = (b_o0 - 0.28) + 0.42 * _U
                t_ch = t0 + (t1 - t0) * _W
                yield role, hex_solid(np.column_stack((
                    a_ch * np.cos(t_ch), y_pitch + 0.34 * _V, b_ch * np.sin(t_ch)
                )))
            else:
                role = ('granite_lichen' if (c * 7 + i * 3) % 7 == 0 else
                        ('granite_light' if (c + i) % 3 == 0 else 'granite'))
                yield role, _ell_block(a_i0, b_i0, a_o0, b_o0, ya, yb, t0, t1,
                                       batter_in=bat_i, batter_out=bat_o)

            # Upright standing carved granite monoliths (stelae) & cylindrical stone turrets crowning the SE crest!
            if c == max_c - 1 and (0.04 * pi <= (tm % tau) <= 0.60 * pi) and i % 3 == 0:
                mx, mz = (a_o0 - 1.1) * cos(tm), (b_o0 - 1.1) * sin(tm)
                if i % 6 == 0:
                    yield 'monolith', cylinder_y(0.62, yb, yb + 1.45, mx, mz, sections=10, r_top=0.48)
                else:
                    yield 'monolith', block(mx - 0.22, mx + 0.22, yb, yb + 2.35, mz - 0.14, mz + 0.14)


def conical_tower_and_parallel_passage():
    """The iconic 10.6 m solid battered dry-stone Conical Tower, twin small tower & soaring narrow Parallel Passage!"""
    # 1. NARROW PARALLEL PASSAGE INNER WALL hugging ~1.5 m inside the Outer Wall from North Gate (-0.42*pi)
    # all the way around to the Sacred Conical Tower Enclosure (+0.32*pi)!
    n_pseg = 36
    t_start, t_end = -0.38 * pi, 0.30 * pi
    dt = (t_end - t_start) / n_pseg
    n_pc = 15
    dy_p = 9.6 / n_pc
    # Outer wall inner edge sits at ~(A_OUT - 4.5, B_OUT - 4.5) = (33.5, 26.5);
    # leave crisp ~1.8 m narrow ritual canyon passage -> parallel inner wall outer face at (31.5, 24.5)!
    for c in range(n_pc):
        ya = c * dy_p
        yb = ya + dy_p
        f0, f1 = c / n_pc, (c + 1) / n_pc
        stagger = 0.5 * dt if (c % 2 == 1) else 0.0
        for i in range(n_pseg):
            t0 = max(t_start, t_start + i * dt + stagger)
            t1 = min(t_end, t0 + dt)
            if t1 - t0 < 0.015:
                continue
            a_o0, b_o0 = 31.4 - 0.85 * f0, 24.4 - 0.85 * f0
            a_i0, b_i0 = a_o0 - (2.8 - 1.2 * f0), b_o0 - (2.8 - 1.2 * f0)
            role = 'granite_warm' if (c + i) % 3 == 0 else 'granite'
            yield role, _ell_block(a_i0, b_i0, a_o0, b_o0, ya, yb, t0, t1,
                                   batter_in=0.6 * (f1 - f0), batter_out=0.85 * (f1 - f0))

    # Coursed granite flagstones paving the narrow Parallel Passage floor!
    for i in range(n_pseg):
        t0 = t_start + i * dt
        t1 = t0 + dt
        yield 'granite_light' if i % 2 == 0 else 'granite_warm', _ell_block(
            31.4, 24.4, 33.5, 26.5, 0.0, 0.18, t0, t1
        )

    # 2. ICONIC 10.6-METRE BATTERED DRY-STONE CONICAL TOWER (x = +17.5, z = +9.8)!
    # Built from 24 tightly coursed concentric rings of dry-laid granite blocks tapering from R=3.05 to R=1.60!
    cx, cz = CONICAL_CX, CONICAL_CZ
    n_tc = 24
    n_taz = 24
    dh_t = CONICAL_H / n_tc
    da_t = tau / n_taz
    for c in range(n_tc):
        ya = c * dh_t
        yb = ya + dh_t
        f0, f1 = c / n_tc, (c + 1) / n_tc
        # Smoothly battered Shona conical profile (subtle entasis curve!)
        r0 = 3.05 - 1.48 * (f0 ** 1.08)
        r1 = 3.05 - 1.48 * (f1 ** 1.08)
        stagger = 0.5 * da_t if (c % 2 == 1) else 0.0
        is_dentelle = (c in (n_tc - 3, n_tc - 2))  # Authentic upper dentelle decorative stone band!
        for i in range(n_taz):
            a0 = i * da_t + stagger
            a1 = a0 + da_t
            role = ('chevron_light' if (is_dentelle and i % 2 == 0) else
                    ('granite_light' if (c + i) % 3 == 0 else ('granite_lichen' if (c * 5 + i) % 9 == 0 else 'granite')))
            r_shift = r1 - r0 + (0.14 if (is_dentelle and i % 2 == 0) else 0.0)
            yield role, ring_wedge(max(0.25, r0 - 1.25), r0, ya, yb, a0, a1, cx=cx, cz=cz, r_top_shift=r_shift)
    # Solid paved granite cap closing the conical tower crown
    yield 'granite_light', cylinder_y(1.52, CONICAL_H - 0.4, CONICAL_H, cx, cz, sections=24)

    # 3. Companion Smaller Conical Turret beside the Great Conical Tower (x = +11.6, z = +14.8, h = 5.6 m)
    tx, tz = 11.6, 14.8
    for c in range(12):
        ya = c * (5.6 / 12)
        yb = ya + (5.6 / 12)
        r0 = 1.48 - 0.50 * (c / 12)
        r1 = 1.48 - 0.50 * ((c + 1) / 12)
        stagger = 0.5 * (tau / 10) if c % 2 == 1 else 0.0
        for k in range(10):
            a0 = k * (tau / 10) + stagger
            a1 = a0 + (tau / 10)
            role = 'granite_warm' if (c + k) % 2 == 0 else 'granite'
            yield role, ring_wedge(0.25, r0, ya, yb, a0, a1, cx=tx, cz=tz, r_top_shift=r1 - r0)
    yield 'granite_light', cylinder_y(0.95, 5.4, 5.6, tx, tz, sections=14)

    # 4. Ceremonial Stepped Granite Platform & Soapstone ZIMBABWE BIRD Monolith Shrine right beside the Conical Tower!
    px, pz = 12.2, 5.2
    for step in range(3):
        r_p = 4.2 - step * 0.65
        yield 'granite_light' if step == 2 else 'granite', cylinder_y(r_p, step * 0.65, (step + 1) * 0.65, px, pz, sections=16)
    # Two iconic upright carved Soapstone Zimbabwe Bird Monolith Stelae standing atop the Sacred Platform!
    for dx_b, dz_b in ((-1.1, 0.4), (1.0, -0.5)):
        bx, bz = px + dx_b, pz + dz_b
        yield 'soapstone', block(bx - 0.22, bx + 0.22, 1.95, 4.15, bz - 0.16, bz + 0.16)
        # Sculpted Zimbabwe Bird perched atop the soapstone monolith pillar!
        yield 'soapstone_light', block(bx - 0.24, bx + 0.24, 4.15, 4.95, bz - 0.22, bz + 0.26)
        yield 'soapstone_light', block(bx - 0.14, bx + 0.14, 4.85, 5.25, bz - 0.34, bz + 0.14)


def _inner_enclosures_and_daga_huts():
    """Curvilinear dry-stone interior screening walls, stepped circular royal daga hut plinths & granite boulders."""
    # Curved interior screening wall separating Sacred Conical Tower Enclosure from West Royal Court!
    # Sweeps gracefully from (x=2.0, z=22.0) to (x=6.0, z=-18.0) with a rounded doorway opening at z = +1.0!
    n_w = 30
    for i in range(n_w):
        f0, f1 = i / n_w, (i + 1) / n_w
        if 0.42 < 0.5 * (f0 + f1) < 0.54:
            continue  # rounded dry-stone interior gateway!
        z0 = -19.0 + f0 * 41.0
        z1 = -19.0 + f1 * 41.0
        x0 = 4.0 + 3.2 * sin(pi * f0)
        x1 = 4.0 + 3.2 * sin(pi * f1)
        for c in range(9):
            ya = c * 0.56
            yb = ya + 0.56
            w_t = 1.6 - 0.45 * (c / 9)
            xc = x0 + (x1 - x0) * _W
            zc = z0 + (z1 - z0) * _W
            yield 'granite' if (c + i) % 2 == 0 else 'granite_warm', hex_solid(np.column_stack((
                (xc - 0.5 * w_t) + w_t * _U, ya + (yb - ya) * _V, zc
            )))

    # Secondary curved inner dry-stone kraal partition arc in the West Royal Court (centered at -12, -2)
    for i in range(24):
        a0 = 0.25 * pi + i * (1.15 * pi / 24)
        a1 = 0.25 * pi + (i + 1) * (1.15 * pi / 24)
        if 9 <= i <= 11:
            continue
        for c in range(8):
            ya = c * 0.50
            yield 'granite_warm' if (c + i) % 2 == 0 else 'granite', ring_wedge(
                10.2, 11.4 - 0.25 * (c / 8), ya, ya + 0.50, a0, a1, cx=-12.0, cz=-2.0
            )

    # Five Circular Raised Royal Daga (Earthen-Plaster) Hut Foundations & Stepped Thresholds inside the Royal Court!
    huts = [(-13.5, -3.5, 4.6), (-18.5, 8.5, 3.8), (-6.5, 12.5, 3.5), (-19.5, -13.5, 3.4), (-4.5, -14.0, 3.6)]
    for hx, hz, hr in huts:
        yield 'daga_dark', cylinder_y(hr + 0.45, 0.0, 0.45, hx, hz, sections=18)
        yield 'daga', cylinder_y(hr, 0.45, 0.85, hx, hz, sections=18)
        # Low circular ruined earthen-plaster hut wall curb + central raised hearth ring!
        for k in range(14):
            if k == 0:
                continue  # doorway gap
            a0, a1 = k * tau / 14, (k + 1) * tau / 14
            yield 'daga', ring_wedge(hr - 0.42, hr, 0.85, 2.05, a0, a1, cx=hx, cz=hz)
        yield 'daga_dark', cylinder_y(0.75, 0.85, 1.15, hx, hz, sections=10)


def members():
    """Yield watertight (role, Trimesh) dry-laid granite, soapstone & daga members of Great Zimbabwe."""
    yield from _outer_great_enclosure_wall()
    yield from conical_tower_and_parallel_passage()
    yield from _inner_enclosures_and_daga_huts()
