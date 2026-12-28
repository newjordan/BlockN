"""Stonehenge Megalithic Sarsen Circle & Great Trilithon Horseshoe (Salisbury Plain, c. 2500 BCE).

Y-up, metres. Centered on the Altar Stone with the Midsummer Solstice Avenue oriented
along +X (Northeast). Features the chalk-bank and ditch Neolithic henge earthwork with
the Heel Stone and Station Stones, the 30-upright outer Sarsen Circle locked together by
30 curved interlocking lintel stones with carved mortise-and-tenon tenon bosses, the
42-stone Preseli Bluestone Circle, the five graded colossal Sarsen Trilithons rising
symmetrically to the 7.6 m Great Trilithon, and the inner 19-stone Bluestone Horseshoe
framing the Old Red Sandstone Altar Stone.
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

R_SARSEN = 15.2
R_BLUESTONE = 11.4
R_TRILITHON = 6.9
SARSEN_H = 4.25
LINTEL_H = 0.85


def _weathered_megalith(cx, cz, y0, h, w_tan, th_rad, ang, *,
                        n_courses=10, n_w=1, role_a='sarsen', role_b='sarsen_lichen',
                        role_c=None, tenons=True, taper=0.14):
    """Yield watertight multi-strata weathered megalithic standing stone with subtle organic taper & top stone tenons!"""
    # Local radial unit vector n = (cos ang, sin ang), tangent t = (-sin ang, cos ang)
    ca, sa = cos(ang), sin(ang)
    rc = role_a if role_c is None else role_c
    for c in range(n_courses):
        f0, f1 = c / n_courses, (c + 1) / n_courses
        ya = y0 + f0 * h
        yb = y0 + f1 * h
        # Authentic subtle Stonehenge entasis + slight inward taper toward top lintel seat!
        sc0 = 1.0 + 0.04 * sin(pi * f0) - taper * (f0 ** 1.2)
        sc1 = 1.0 + 0.04 * sin(pi * f1) - taper * (f1 ** 1.2)
        jit = 1.0 + 0.025 * sin(c * 2.1 + ang * 3.0)
        w0, w1 = 0.5 * w_tan * sc0 * jit, 0.5 * w_tan * sc1 * jit
        d0, d1 = 0.5 * th_rad * sc0, 0.5 * th_rad * sc1
        for iw in range(n_w):
            u0, u1 = -1.0 + 2.0 * iw / n_w, -1.0 + 2.0 * (iw + 1) / n_w
            w = (w0 + (w1 - w0) * _V) * (u0 + (u1 - u0) * _U)
            d = (d0 + (d1 - d0) * _V) * (-1.0 + 2.0 * _W)
            y = ya + (yb - ya) * _V
            x = cx + d * ca - w * sa
            z = cz + d * sa + w * ca
            role = role_b if (c * 5 + iw * 3 + int(ang * 7)) % 4 == 0 else (role_a if (c + iw) % 2 == 0 else rc)
            yield role, hex_solid(np.column_stack((x, y, z)))

    # Authentic Neolithic Carved Circular Stone TENON BOSSES protruding from top of every Sarsen upright!
    if tenons:
        for s_off in (-0.26 * w_tan, 0.26 * w_tan):
            tx = cx - s_off * sa
            tz = cz + s_off * ca
            yield 'tenon_stone', cylinder_y(0.16, y0 + h - 0.02, y0 + h + 0.24, tx, tz, sections=8, r_top=0.12)


def _henge_earthwork_and_avenue():
    """Salisbury Plain Neolithic circular chalk bank, outer ditch, 56 Aubrey Holes, Solstice Avenue & Heel Stone!"""
    # Salisbury Plain chalk-downland meadow plinth + dedicated inner circle turf discs for closeup framing!
    yield 'meadow_dark', cylinder_y(44.0, -1.4, -0.35, 0.0, 0.0, sections=48)
    yield 'meadow', cylinder_y(31.5, -0.35, -0.04, 0.0, 0.0, sections=48)
    yield 'inner_turf', cylinder_y(17.5, -0.18, 0.0, 0.0, 0.0, sections=36)
    yield 'detail_turf', cylinder_y(10.2, -0.14, 0.01, 0.0, 0.0, sections=32)

    # Concentric Neolithic Circular Earthwork Bank (R=31.5..36.2, h=1.35 m) & Outer Ditch (R=36.2..40.5)!
    n_seg = 96
    da = tau / n_seg
    for k in range(n_seg):
        a0 = k * da
        a1 = a0 + da
        am = 0.5 * (a0 + a1)
        in_ave = abs((am + pi) % tau - pi) < 0.085 * pi
        if not in_ave:
            yield 'chalk_bank' if k % 2 == 0 else 'meadow', ring_wedge(31.5, 36.4, -0.35, 0.45, a0, a1)
            yield 'chalk_light' if k % 3 == 0 else 'chalk_bank', ring_wedge(32.3, 35.6, 0.45, 0.95, a0, a1)
            yield 'chalk_light' if k % 2 == 0 else 'chalk_bank', ring_wedge(33.1, 34.8, 0.95, 1.38, a0, a1)
        else:
            yield 'meadow', ring_wedge(31.5, 42.5, -0.35, 0.0, a0, a1)
    # All 56 Historic Neolithic AUBREY HOLES ringing just inside the chalk henge bank (R = 29.8 m)!
    for k in range(56):
        am = k * (tau / 56.0)
        yield 'chalk_light', cylinder_y(0.48, -0.05, 0.06, 29.8 * cos(am), 29.8 * sin(am), sections=8)

    # Iconic HEEL STONE (`Friar's Heel`) standing along the Northeast Midsummer Solstice Sightline (x = +38.5, z = 0)!
    yield from _weathered_megalith(38.5, 0.0, 0.0, 4.85, 2.35, 1.75, 0.0, n_courses=14, n_w=2,
                                   role_a='sarsen_warm', role_b='sarsen_lichen', role_c='sarsen', tenons=False, taper=0.22)
    # Four Station Stones framing the exact solstice/lunar rectangle just inside the henge bank!
    for sx, sz in ((22.0, -18.5), (-22.0, 18.5), (18.5, 22.0), (-18.5, -22.0)):
        yield from _weathered_megalith(sx, sz, 0.0, 2.35, 1.15, 0.85, 0.4, n_courses=8,
                                       role_a='sarsen', role_b='sarsen_lichen', role_c='sarsen_warm', tenons=False)


def outer_sarsen_circle_and_lintels():
    """30 towering Sarsen uprights locked by 30 continuous curved interlocking stone lintels with tenon joinery!"""
    n_up = 30
    da = tau / n_up
    for i in range(n_up):
        ang = i * da
        cx, cz = R_SARSEN * cos(ang), R_SARSEN * sin(ang)
        # 30 finely dressed outer Sarsen uprights (2.05 m wide x 1.10 m thick x 4.25 m tall, with twin top tenons!)
        yield from _weathered_megalith(cx, cz, 0.0, SARSEN_H, 2.02, 1.12, ang, n_courses=16, n_w=2,
                                       role_a='sarsen', role_b='sarsen_lichen', role_c='sarsen_warm', tenons=True, taper=0.10)

        # Curved Horizontal Interlocking Sarsen Lintel (2 weathered courses x 6 curved segments per lintel!)
        a_l0 = ang + 0.012
        a_l1 = (i + 1) * da - 0.012
        for lc in range(2):
            ly0 = SARSEN_H + 0.02 + lc * (0.5 * LINTEL_H)
            ly1 = ly0 + 0.5 * LINTEL_H
            for sub in range(6):
                sa0 = a_l0 + sub * (a_l1 - a_l0) / 6.0
                sa1 = a_l0 + (sub + 1) * (a_l1 - a_l0) / 6.0
                role = 'lintel_light' if (i + lc + sub) % 3 == 0 else ('sarsen_warm' if (i + sub) % 2 == 0 else 'sarsen_lichen')
                yield role, ring_wedge(R_SARSEN - 0.56, R_SARSEN + 0.56, ly0, ly1, sa0, sa1)

    # Inner Circle of 42 Preseli Welsh Bluestones (R = 11.4 m, slender blue-grey dolerite monoliths, h = 2.0..2.4 m)!
    n_blue = 42
    da_b = tau / n_blue
    for i in range(n_blue):
        ang = i * da_b + 0.04
        bx, bz = R_BLUESTONE * cos(ang), R_BLUESTONE * sin(ang)
        h_b = 2.05 + 0.35 * ((i * 7) % 3) / 2.0
        yield from _weathered_megalith(bx, bz, 0.0, h_b, 0.88, 0.62, ang, n_courses=12,
                                       role_a='bluestone', role_b='bluestone_dark', tenons=False, taper=0.18)


def great_trilithon_horseshoe():
    """Five colossal graded Sarsen Trilithons (6.0 -> 7.6 m tall), 19-stone Bluestone Horseshoe & Altar Stone!"""
    trilithons = [
        (0.42 * pi, 6.0, 2.15, 1.35),   # South-East front pair
        (0.70 * pi, 6.6, 2.30, 1.45),   # South-West flank pair
        (1.00 * pi, 7.6, 2.55, 1.65),   # GREAT CENTRAL TRILITHON (tallest, directly on Solstice Axis!)
        (1.30 * pi, 6.6, 2.30, 1.45),   # North-West flank pair
        (1.58 * pi, 6.0, 2.15, 1.35),   # North-East front pair
    ]
    for ang_c, h_up, w_up, th_up in trilithons:
        d_ang = 0.205
        for side in (-1, 1):
            a_u = ang_c + side * d_ang
            ux, uz = R_TRILITHON * cos(a_u), R_TRILITHON * sin(a_u)
            yield from _weathered_megalith(ux, uz, 0.0, h_up, w_up, th_up, ang_c, n_courses=20, n_w=2,
                                           role_a='sarsen', role_b='sarsen_lichen', role_c='sarsen_warm', tenons=True, taper=0.14)
        # Colossal horizontal Trilithon Capstone Lintel (2 weathered courses x 10 curved segments!)
        a_l0 = ang_c - 0.36
        a_l1 = ang_c + 0.36
        for lc in range(2):
            ly0 = h_up + 0.02 + lc * 0.60
            ly1 = ly0 + 0.60
            for sub in range(10):
                sa0 = a_l0 + sub * (a_l1 - a_l0) / 10.0
                sa1 = a_l0 + (sub + 1) * (a_l1 - a_l0) / 10.0
                role = 'lintel_light' if (lc + sub) % 2 == 0 else 'sarsen_warm'
                yield role, ring_wedge(R_TRILITHON - 0.55 * th_up, R_TRILITHON + 0.58 * th_up, ly0, ly1, sa0, sa1)

    # Inner Preseli Bluestone Horseshoe (19 neatly dressed tall dolerite monoliths echoing the Trilithon U-plan at R = 4.6 m)!
    n_bh = 19
    for i in range(n_bh):
        ang = 0.34 * pi + i * (1.32 * pi / (n_bh - 1))
        bx, bz = 4.65 * cos(ang), 4.65 * sin(ang)
        h_b = 2.15 + 0.65 * sin(pi * (i / (n_bh - 1)))
        yield from _weathered_megalith(bx, bz, 0.0, h_b, 0.72, 0.55, ang, n_courses=12,
                                       role_a='bluestone', role_b='bluestone_dark', tenons=False, taper=0.15)

    # The Famous Recumbent Welsh Old Red Sandstone ALTAR STONE lying on the Solstice Axis right in front of Great Trilithon!
    for k in range(5):
        za = -2.45 + k * (4.90 / 5.0)
        yield 'altar_sandstone' if k % 2 == 0 else 'sarsen_warm', block(-4.4, -3.35, -0.05, 0.52, za, za + 0.94)


def members():
    """Yield watertight (role, Trimesh) Sarsen, Preseli bluestone & chalk-bank members of Stonehenge."""
    yield from _henge_earthwork_and_avenue()
    yield from outer_sarsen_circle_and_lintels()
    yield from great_trilithon_horseshoe()
