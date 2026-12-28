"""Machu Picchu Inca Polygonal-Ashlar Sacred Precinct & Curved Temple of the Sun (Torreon, Peru, c. 1450 CE).

Y-up, metres. Stepped Andean granite agricultural terraces (andenes) climb a high
granite mountain spur with a cascading stone liturgical water-channel stairway,
crowned by the curved dry-laid Torreon (Temple of the Sun) atop the hollowed Royal Tomb
granite boulder, the Temple of the Three Windows, the Principal Temple, and the
stepped granite Intihuatana solar-gnomon sacred pyramid.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    ring_wedge,
    rotate_y,
)

TORREON_CX = 10.5
TORREON_CZ = -4.5
TORREON_BASE_Y = 10.2
TORREON_R = 4.6
INTI_CX = -11.5
INTI_CZ = -9.5
INTI_TOP_Y = 22.8


def _coursed_battered_wall(x0, x1, z0, z1, y0, y1, *, batter=0.22, n_courses=6, n_cols=8,
                           openings=(), role='granite'):
    """Inca seismic battered dry-laid granite ashlar wall with optional trapezoidal windows/doorways.

    openings: sequence of (u_center, half_w_bot, half_w_top, y_sill, y_head) in [0, 1] along wall length.
    """
    is_x = (x1 - x0) >= (z1 - z0)
    length = (x1 - x0) if is_x else (z1 - z0)
    thick = (z1 - z0) if is_x else (x1 - x0)
    dy = (y1 - y0) / n_courses
    for c in range(n_courses):
        ya = y0 + c * dy
        yb = ya + dy
        ym = 0.5 * (ya + yb)
        f0 = c / n_courses
        f1 = (c + 1) / n_courses
        # Authentic Inca running-bond stagger & seismic inward batter!
        bat0 = batter * f0
        bat1 = batter * f1
        stagger = 0.5 / n_cols if (c % 2 == 1) else 0.0
        for i in range(n_cols + (1 if c % 2 == 1 else 0)):
            u0 = max(0.0, (i - (0.5 if c % 2 == 1 else 0.0)) / n_cols)
            u1 = min(1.0, u0 + 1.0 / n_cols)
            if u1 - u0 < 0.02:
                continue
            um = 0.5 * (u0 + u1)
            # Check trapezoidal window/doorway openings (wider at sill, narrower at lintel!)
            skip = False
            for oc, hwb, hwt, ys, yh in openings:
                if ys <= ym <= yh:
                    frac = (ym - ys) / max(1e-6, yh - ys)
                    hw = hwb + (hwt - hwb) * frac
                    if abs((um - oc) * length) < hw:
                        skip = True
                        break
            if skip:
                continue
            b_cur = bat0 + (bat1 - bat0) * _V
            r_use = role if (c + i) % 3 != 0 else 'granite_light'
            if is_x:
                xa, xb = x0 + u0 * length, x0 + u1 * length
                za = z0 + b_cur
                zb = z1 - b_cur
                yield r_use, hex_solid(np.column_stack((xa + (xb - xa) * _U, ya + (yb - ya) * _V, za + (zb - za) * _W)))
            else:
                za, zb = z0 + u0 * length, z0 + u1 * length
                xa = x0 + b_cur
                xb = x1 - b_cur
                yield r_use, hex_solid(np.column_stack((xa + (xb - xa) * _U, ya + (yb - ya) * _V, za + (zb - za) * _W)))

    # Monolithic granite lintels crowning each trapezoidal opening!
    for oc, hwb, hwt, ys, yh in openings:
        lw = hwt + 0.55
        if is_x:
            cx = x0 + oc * length
            yield 'granite_light', block(cx - lw, cx + lw, yh, yh + 0.42, z0 + batter * 0.6, z1 - batter * 0.6)
        else:
            cz = z0 + oc * length
            yield 'granite_light', block(x0 + batter * 0.6, x1 - batter * 0.6, yh, yh + 0.42, cz - lw, cz + lw)


def torreon_and_royal_tomb():
    """Curved dry-laid ashlar Temple of the Sun (Torreon) resting atop the hollowed Royal Tomb granite boulder!"""
    cx, cz = TORREON_CX, TORREON_CZ
    y_cave0 = 6.0
    y_base = TORREON_BASE_Y  # 10.2 m
    r_out = TORREON_R        # 4.6 m
    r_in = 3.65

    # 1. Living Sculpted Granite Bedrock Outcrop housing the hollowed ROYAL TOMB (Tumba Real) cave underneath!
    # Cave opens toward -Z / -X so interior & section show the 3-stepped Chakana altar & trapezoidal wall niches!
    yield 'bedrock_dark', block(cx - 5.8, cx + 5.8, y_cave0 - 1.2, y_cave0, cz - 5.6, cz + 5.6)
    # Massive overhanging natural granite boulder roof & back walls enclosing the Royal Tomb cave (y = 6.0..10.2)
    yield 'bedrock', block(cx + 1.8, cx + 6.0, y_cave0, y_base, cz - 4.8, cz + 5.8)
    yield 'bedrock', block(cx - 5.6, cx + 5.8, y_cave0, y_base, cz + 1.8, cz + 5.8)
    yield 'bedrock_light', block(cx - 5.4, cx + 5.8, y_base - 1.15, y_base, cz - 5.2, cz + 5.6)
    # Carved 3-stepped Inca Chakana granite altar pedestal inside the Royal Tomb cave!
    for s in range(3):
        yield 'granite_light', block(cx - 1.2 + s * 0.35, cx + 1.8, y_cave0 + s * 0.48, y_cave0 + (s + 1) * 0.48,
                                     cz - 1.4 + s * 0.25, cz + 1.6)
    # Recessed dark Inca trapezoidal niches lined with fine imperial ashlar inside the Royal Tomb!
    for nz in (-0.8, 0.6):
        yield 'granite_light', block(cx + 1.45, cx + 1.85, y_cave0 + 0.6, y_cave0 + 2.4, cz + nz - 0.45, cz + nz + 0.45)
        yield 'niche_dark', block(cx + 1.40, cx + 1.58, y_cave0 + 0.9, y_cave0 + 2.1, cz + nz - 0.28, cz + nz + 0.28)

    # 2. CURVED DRY-LAID IMPERIAL ASHLAR TORREON (TEMPLE OF THE SUN, y = 10.2..15.6 m)!
    # Semicircular curved wall sweeping 210 degrees around the East/South/North sides, closed by a straight angled
    # imperial Inca rear wall on the West side (D-shaped horseshoe plan!), pierced by 2 trapezoidal solstice windows!
    n_courses = 12
    n_az = 32
    dy = 5.4 / n_courses
    a_start, a_end = -0.58 * pi, 0.58 * pi  # sweeps cleanly from -Z through +X to +Z!
    da = (a_end - a_start) / n_az

    for c in range(n_courses):
        ya = y_base + c * dy
        yb = ya + dy
        ym = 0.5 * (ya + yb)
        bat = 0.28 * (c / n_courses)
        r0 = r_in + 0.10 * (c / n_courses)
        r1 = r_out - bat
        stagger = 0.5 * da if (c % 2 == 1) else 0.0
        for i in range(n_az):
            a0 = max(a_start, a_start + i * da + stagger)
            a1 = min(a_end, a0 + da)
            if a1 - a0 < 0.03:
                continue
            am = 0.5 * (a0 + a1)
            # Two iconic TRAPEZOIDAL SOLSTICE WINDOWS at -0.22*pi (June solstice) & +0.20*pi (December solstice)!
            in_win = False
            if y_base + 1.45 <= ym <= y_base + 3.75:
                frac = (ym - (y_base + 1.45)) / 2.30
                aw = 0.175 - 0.045 * frac
                for w_ang in (-0.22 * pi, 0.20 * pi):
                    if abs(am - w_ang) < aw:
                        in_win = True
                        break
            if in_win:
                continue
            role = 'granite_light' if (c + i) % 3 == 0 else ('granite' if (c + i) % 3 == 1 else 'granite_warm')
            yield role, ring_wedge(r0, r1, ya, yb, a0, a1, cx=cx, cz=cz)

    # Monolithic curved granite lintels & projecting solstice sill pegs on both solstice windows!
    for w_ang in (-0.22 * pi, 0.20 * pi):
        yield 'granite_light', ring_wedge(r_in + 0.04, r_out - 0.15, y_base + 3.72, y_base + 4.18,
                                          w_ang - 0.22, w_ang + 0.22, cx=cx, cz=cz)
        for da_peg in (-0.18, 0.18):
            ang = w_ang + da_peg
            px, pz = cx + (r_out + 0.14) * cos(ang), cz + (r_out + 0.14) * sin(ang)
            yield 'granite_light', block(px - 0.14, px + 0.14, y_base + 1.42, y_base + 1.70, pz - 0.14, pz + 0.14)

    # Straight Imperial Inca back chord wall closing the West side of the D-shaped Torreon (leaving doorway open!)
    x_chord = cx + r_out * cos(a_start)  # ~ cx - 1.14
    yield from _coursed_battered_wall(
        x_chord - 0.95, x_chord, cz - r_out * sin(a_end), cz + r_out * sin(a_end),
        y_base, y_base + 5.4, batter=0.18, n_courses=9, n_cols=6,
        openings=((0.5, 0.85, 0.65, y_base, y_base + 2.85),),
        role='granite'
    )
    # Sculpted natural granite solar altar stone emerging inside the center of the Torreon floor!
    yield 'bedrock_light', block(cx - 0.4, cx + 2.2, y_base, y_base + 1.25, cz - 1.35, cz + 1.35)
    yield 'granite_light', block(cx + 0.1, cx + 1.6, y_base + 1.25, y_base + 1.68, cz - 0.75, cz + 0.75)


def _sacred_plaza_and_intihuatana():
    """Temple of the Three Windows, Principal Temple, Priest's House & stepped granite Intihuatana solar pyramid!"""
    # 1. Sacred Plaza upper terrace deck (x = -22..+6, z = +2..+20, y = 11.2..12.0 m)
    y_plaza = 12.0
    yield 'turf', block(-21.5, 5.5, 11.4, y_plaza, 2.5, 19.5)

    # TEMPLE OF THE THREE WINDOWS (along East side of Sacred Plaza x = +2.6..+4.2, z = +4.5..+15.5)
    # Pierced by THREE iconic monumental Inca trapezoidal windows!
    yield from _coursed_battered_wall(
        2.8, 4.1, 4.5, 15.5, y_plaza, y_plaza + 4.4, batter=0.22, n_courses=6, n_cols=11,
        openings=(
            (0.24, 0.95, 0.72, y_plaza + 1.2, y_plaza + 3.45),
            (0.50, 0.95, 0.72, y_plaza + 1.2, y_plaza + 3.45),
            (0.76, 0.95, 0.72, y_plaza + 1.2, y_plaza + 3.45),
        ),
        role='granite_light'
    )
    # Flanking side cheek walls & carved monolithic stone pillar centered in front of the Three Windows
    yield from _coursed_battered_wall(-1.2, 3.0, 4.5, 5.5, y_plaza, y_plaza + 4.2, batter=0.18, n_courses=6, n_cols=4)
    yield from _coursed_battered_wall(-1.2, 3.0, 14.5, 15.5, y_plaza, y_plaza + 4.2, batter=0.18, n_courses=6, n_cols=4)
    yield 'granite_light', block(-1.1, -0.35, y_plaza, y_plaza + 3.8, 9.6, 10.4)

    # PRINCIPAL TEMPLE (along North side of Sacred Plaza z = +16.8..+18.2, x = -15.5..-3.5)
    yield from _coursed_battered_wall(-15.5, -3.5, 16.8, 18.1, y_plaza, y_plaza + 4.6, batter=0.22, n_courses=7, n_cols=10)
    yield from _coursed_battered_wall(-15.5, -14.3, 11.2, 17.0, y_plaza, y_plaza + 4.4, batter=0.18, n_courses=6, n_cols=5)
    yield from _coursed_battered_wall(-4.7, -3.5, 11.2, 17.0, y_plaza, y_plaza + 4.4, batter=0.18, n_courses=6, n_cols=5)
    # Monolithic carved stone altar block against back wall of Principal Temple
    yield 'granite_light', block(-11.4, -7.6, y_plaza, y_plaza + 1.45, 15.4, 16.8)

    # INCA PRIEST'S HOUSE with steep triangular stone gable walls (mojinetes) on West side of Sacred Plaza!
    yield from _coursed_battered_wall(-20.2, -19.2, 5.5, 13.5, y_plaza, y_plaza + 3.6, batter=0.16, n_courses=5, n_cols=6)
    yield from _coursed_battered_wall(-15.8, -14.8, 5.5, 13.5, y_plaza, y_plaza + 3.6, batter=0.16, n_courses=5, n_cols=6,
                                      openings=((0.5, 0.72, 0.56, y_plaza, y_plaza + 2.4),))
    # Steep triangular Inca stone gable ends (mojinetes) at z = 5.5 and z = 13.5!
    for gz in (5.5, 12.7):
        yield from _coursed_battered_wall(-20.2, -14.8, gz, gz + 0.8, y_plaza, y_plaza + 3.6, batter=0.14, n_courses=5, n_cols=4)
        for s in range(5):
            w = 2.65 - s * 0.48
            ya = y_plaza + 3.6 + s * 0.52
            yield 'granite' if s % 2 == 0 else 'granite_light', block(-17.5 - w, -17.5 + w, ya, ya + 0.52, gz + 0.08, gz + 0.72)

    # 2. STEPPED GRANITE INTIHUATANA SOLAR-GNOMON PYRAMID (highest sacred peak at x = -11.5, z = -9.5)!
    ix, iz = INTI_CX, INTI_CZ
    y_i0 = 12.0
    # Four concentric stepped battered granite retaining terrace levels rising from y = 12.0 to y = 20.8 m!
    for tier in range(4):
        ya = y_i0 + tier * 2.2
        yb = ya + 2.2
        rx = 10.6 - tier * 1.65
        rz = 8.4 - tier * 1.35
        yield 'turf' if tier < 3 else 'granite_light', block(ix - rx + 0.5, ix + rx - 0.5, yb - 0.4, yb, iz - rz + 0.5, iz + rz - 0.5)
        yield from _coursed_battered_wall(ix - rx, ix + rx, iz - rz, iz - rz + 0.9, ya, yb, batter=0.20, n_courses=3, n_cols=8)
        yield from _coursed_battered_wall(ix - rx, ix + rx, iz + rz - 0.9, iz + rz, ya, yb, batter=0.20, n_courses=3, n_cols=8)
        yield from _coursed_battered_wall(ix - rx, ix - rx + 0.9, iz - rz + 0.8, iz + rz - 0.8, ya, yb, batter=0.20, n_courses=3, n_cols=6)
        yield from _coursed_battered_wall(ix + rx - 0.9, ix + rx, iz - rz + 0.8, iz + rz - 0.8, ya, yb, batter=0.20, n_courses=3, n_cols=6)

    # Steep rock-cut Inca stone stairway ascending the East (+X) side of the Intihuatana pyramid!
    for s in range(18):
        ya = y_i0 + s * (8.8 / 18)
        xa = ix + 11.4 - s * (6.2 / 18)
        yield 'granite_light', block(xa - 0.45, xa + 0.25, ya, ya + 0.52, iz - 1.35, iz + 1.35)

    # ICONIC CARVED MONOLITHIC GRANITE INTIHUATANA ("Hitching Post of the Sun") at the very crown (y = 20.8..23.2 m)!
    yc = 20.8
    yield 'bedrock_light', block(ix - 2.6, ix + 2.6, yc, yc + 0.55, iz - 2.1, iz + 2.1)
    yield 'granite_light', block(ix - 1.85, ix + 1.85, yc + 0.55, yc + 1.25, iz - 1.45, iz + 1.45)
    yield 'granite', block(ix - 1.15, ix + 1.15, yc + 1.25, yc + 1.72, iz - 0.95, iz + 0.95)
    # Tilted four-cornered prismatic granite astronomical solar gnomon post pointing to the cardinal axes!
    g_tilt = 0.22 * _V
    yield 'granite_light', hex_solid(np.column_stack((
        (ix - 0.32) + 0.64 * _U + g_tilt,
        (yc + 1.72) + 1.38 * _V,
        (iz - 0.28) + 0.56 * _W,
    )))


def _andean_terraces_and_water_cascade():
    """Six sweeping stepped granite Andean agricultural terraces (andenes) & cascading liturgical water stairway!"""
    # Dramatic stepped Andean mountain spur stepping upward from South-East (-Z, +X) toward the Intihuatana peak!
    # 6 broad granite-faced terraces rising from y = 0.0 to y = 12.0 m
    terrace_specs = [
        (-30.0, 30.0, -28.0, 26.0, 0.0, 2.0),
        (-28.0, 27.0, -24.5, 25.0, 2.0, 4.0),
        (-26.0, 24.0, -21.0, 24.0, 4.0, 6.0),
        (-24.5, 20.5, -17.5, 23.0, 6.0, 8.0),
        (-23.5, 16.5, -14.0, 22.0, 8.0, 10.0),
        (-22.5, 6.8, -11.5, 21.0, 10.0, 12.0),
    ]
    for idx, (x0, x1, z0, z1, ya, yb) in enumerate(terrace_specs):
        # Lush green Andean highland earth fill + dark granite substructure behind terrace walls
        yield 'bedrock_dark', block(x0 + 0.7, x1 - 0.7, ya, yb - 0.35, z0 + 0.7, z1 - 0.7)
        yield 'turf', block(x0 + 0.65, x1 - 0.65, yb - 0.35, yb, z0 + 0.65, z1 - 0.65)
        # Battered coursed granite retaining walls framing the front (-Z), East (+X), and West (-X) mountain slopes!
        yield from _coursed_battered_wall(x0, x1, z0, z0 + 0.85, ya, yb, batter=0.20, n_courses=4, n_cols=24, role='granite')
        yield from _coursed_battered_wall(x1 - 0.85, x1, z0 + 0.8, z1, ya, yb, batter=0.20, n_courses=4, n_cols=18, role='granite')
        yield from _coursed_battered_wall(x0, x0 + 0.85, z0 + 0.8, z1, ya, yb, batter=0.20, n_courses=4, n_cols=18, role='granite')
        yield from _coursed_battered_wall(x0, x1, z1 - 0.85, z1, ya, yb, batter=0.20, n_courses=4, n_cols=20, role='granite')

        # Projecting Inca cantilevered stone foothold steps (sarunas) jutting out of the front retaining wall!
        for k in range(4):
            sx = -18.0 + idx * 1.4 + k * 0.55
            yield 'granite_light', block(sx - 0.28, sx + 0.28, ya + 0.35 + k * 0.42, ya + 0.55 + k * 0.42, z0 - 0.45, z0 + 0.2)

    # CASCADING INCA LITURGICAL WATER FOUNTAIN STAIRWAY running down the central ridge (x = +1.5..+4.2, z = -28..-8)!
    for k in range(6):
        ya = k * 2.0
        za = -28.0 + k * 3.4
        zb = za + 3.4
        # Stone steps flanking the sacred carved granite water channel
        for s in range(4):
            yield 'granite_light', block(0.2, 2.2, ya + s * 0.5, ya + (s + 1) * 0.5, za + s * 0.85, za + (s + 1) * 0.85 + 0.15)
        # Carved stone fountain basin & shimmering Andean spring water channel!
        yield 'granite', block(2.2, 3.8, ya, ya + 2.0, za, zb)
        yield 'water', block(2.55, 3.45, ya + 1.85, ya + 2.10, za + 0.15, zb - 0.15)


def members():
    """Yield watertight (role, Trimesh) dry-laid granite & terrace members of Machu Picchu."""
    yield from _andean_terraces_and_water_cascade()
    yield from torreon_and_royal_tomb()
    yield from _sacred_plaza_and_intihuatana()
