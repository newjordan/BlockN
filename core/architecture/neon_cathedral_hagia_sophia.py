"""Hagia Sophia (Constantinople, 537) — Colossal 40-Window Ribbed Pendentive Dome, Twin Half-Domes & Exedrae.

Anthemius of Tralles and Isidore of Miletus' cosmic Byzantine structural marvel:
  - Colossal 31 m-span central **40-ribbed pendentive dome** floating on a
    luminous continuous halo of **40 arched base windows** ("suspended from
    heaven by a golden chain") with golden mosaic interior ribs and lead-clad
    exterior shell.
  - Four giant curved spherical-triangle **pendentives** uniting the square
    central bay to the circular dome ring, carried on four colossal ashlar
    crossing piers and stepped exterior North/South buttress towers.
  - Cascading longitudinal thrust hierarchy: **two giant Great Semi-Domes**
    (East & West) opening into **four semicircular Exedrae semi-domes**, the
    eastern sanctuary apse, and the western vaulted double narthex.
  - Two-storey **Imperial Marble Colonnades** of Thessalian verde-antico
    green marble and Egyptian red porphyry with gilded basket capitals,
    multi-windowed North/South tympanum walls, and Opus Sectile marble floor.
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; central dome centered at (0,0), longitudinal nave along Z)
R_DOME = 15.2        # 30.4 m diameter central dome!
HALF_SQ = 15.2       # Square central crossing half-span
AISLE_X = 25.5       # Outer aisle/buttress wall half-width (51 m wide!)
Y_FLOOR = 1.0
Y_GAL = 12.2
Y_ARCH_SPR = 21.8
Y_PEND_TOP = 36.8
Y_WIN_TOP = 41.2
Y_DOME_TOP = 54.4
Y_SEMI_SPR = 25.5
Y_SEMI_TOP = 39.2


def _crossing_piers_pendentives_and_40window_dome():
    """Four colossal piers, 4 great arches, spherical pendentives, and the iconic 40-window ribbed dome!"""
    # Broad podium plinth & Imperial Proconnesian + Verde Antico marble nave pavement
    yield "plinth", block(-AISLE_X - 4.5, AISLE_X + 4.5, 0.0, Y_FLOOR, -42.0, 42.0)
    for ix in range(14):
        for iz in range(18):
            xa, xb = -24.5 + ix * 3.5, -21.0 + ix * 3.5
            za, zb = -36.0 + iz * 4.0, -32.0 + iz * 4.0
            role = "marble_white" if (ix + iz) % 2 == 0 else "marble_green" if (ix % 4 == 0) else "travertine"
            yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)
    # Famous Imperial Omphalion (Coronation marble porphyry circle on the SE floor!)
    yield "marble_pink", frustum(3.2, 3.2, Y_FLOOR + 0.10, Y_FLOOR + 0.18, 6.5, 4.0, sections=16)
    yield "gold", frustum(1.4, 1.4, Y_FLOOR + 0.14, Y_FLOOR + 0.20, 6.5, 4.0, sections=12)

    # 4 Colossal Crossing Piers at (±15.2, ±15.2) + Massive External North/South Buttress Towers!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            px, pz = sx * (HALF_SQ + 0.6), sz * (HALF_SQ + 0.6)
            yield "travertine", block(px - 2.6, px + 2.6, Y_FLOOR, Y_ARCH_SPR + 1.2, pz - 2.6, pz + 2.6)
            yield "marble_pink", block(px - 2.75, px + 2.75, Y_GAL - 0.5, Y_GAL + 0.6, pz - 2.75, pz + 2.75)
            yield "gold", block(px - 2.75, px + 2.75, Y_ARCH_SPR - 0.4, Y_ARCH_SPR + 0.8, pz - 2.75, pz + 2.75)
            # Massive stepped exterior North/South buttress piers counteracting lateral dome thrust!
            bx0 = sx * (HALF_SQ + 3.0)
            bx1 = sx * (AISLE_X + 2.4)
            xa, xb = min(bx0, bx1), max(bx0, bx1)
            yield "brick_header", block(xa, xb, Y_FLOOR, 24.5, pz - 2.4, pz + 2.4)
            yield "brick_header", block(min(bx0, sx * (AISLE_X + 0.4)), max(bx0, sx * (AISLE_X + 0.4)), 24.5, 36.2, pz - 2.1, pz + 2.1)
            # Sloped lead buttress weather-cap
            yield "lead", block(min(bx0, sx * (AISLE_X + 0.6)), max(bx0, sx * (AISLE_X + 0.6)), 36.2, 37.0, pz - 2.2, pz + 2.2)

    # 4 Colossal Semicircular Crossing Arches (rising from y = 21.8 to 37.0 m!)
    for k in range(4):
        ang = k * 0.5 * pi
        def _great_arch():
            pts = [(HALF_SQ * cos(pi * j / 16.0), Y_ARCH_SPR + (Y_PEND_TOP - Y_ARCH_SPR) * sin(pi * j / 16.0), HALF_SQ) for j in range(17)]
            yield from rib_chain(pts, 2.2, 1.85, "gold", ref_normal=(0, 0, 1))
        yield from rot_y(_great_arch(), ang)

    # 4 Giant Curved Spherical-Triangle Pendentives bridging the 4 crossing corners to the circular dome ring!
    for corner in range(4):
        a_mid = corner * 0.5 * pi + 0.25 * pi
        a0, a1 = a_mid - 0.19 * pi, a_mid + 0.19 * pi
        # Build curved pendentive masonry courses narrowing downward to the pier corner
        for ir in range(6):
            t0, t1 = ir / 6.0, (ir + 1) / 6.0
            # At t=0 (y=22.5): narrow tip at pier corner r=20.2; at t=1 (y=36.8): wide circular dome ring r=15.2!
            y0 = Y_ARCH_SPR + 0.8 + t0 * (Y_PEND_TOP - Y_ARCH_SPR - 0.8)
            y1 = Y_ARCH_SPR + 0.8 + t1 * (Y_PEND_TOP - Y_ARCH_SPR - 0.8)
            r0 = (HALF_SQ * sqrt(2.0) - 1.2) * (1.0 - t0) + R_DOME * t0
            r1 = (HALF_SQ * sqrt(2.0) - 1.2) * (1.0 - t1) + R_DOME * t1
            da0 = 0.04 + 0.18 * pi * t0
            da1 = 0.04 + 0.18 * pi * t1
            for sgn in (-1.0, 1.0):
                aa0, ab0 = (a_mid, a_mid + da0) if sgn > 0 else (a_mid - da0, a_mid)
                aa1, ab1 = (a_mid, a_mid + da1) if sgn > 0 else (a_mid - da1, a_mid)
                yield "gold" if ir % 2 == 0 else "travertine", hexa(
                    (r0 * cos(aa0), y0, r0 * sin(aa0)), ((r0 + 1.1) * cos(aa0), y0, (r0 + 1.1) * sin(aa0)),
                    (r1 * cos(aa1), y1, r1 * sin(aa1)), ((r1 + 1.1) * cos(aa1), y1, (r1 + 1.1) * sin(aa1)),
                    (r0 * cos(ab0), y0, r0 * sin(ab0)), ((r0 + 1.1) * cos(ab0), y0, (r0 + 1.1) * sin(ab0)),
                    (r1 * cos(ab1), y1, r1 * sin(ab1)), ((r1 + 1.1) * cos(ab1), y1, (r1 + 1.1) * sin(ab1)),
                )

    # =========================================================================
    # THE FAMOUS 40-WINDOW HALO RING & 40-RIBBED GOLDEN MOSAIC PENDENTIVE DOME!
    # =========================================================================
    n_win = 40
    # Circular dome base cornice ring
    for k in range(n_win):
        a0, a1 = k * tau / n_win, (k + 1) * tau / n_win
        am = 0.5 * (a0 + a1)
        ca, sa = cos(a0), sin(a0)
        # Base gallery cornice & 40 closely-spaced exterior buttress piers separating the 40 windows!
        yield "travertine", regular_ring_block(R_DOME - 0.5, R_DOME + 1.85, Y_PEND_TOP - 0.6, Y_PEND_TOP + 0.65, a0, a1)
        # Window pier between each pair of the 40 arched base windows
        yield "brick_header", regular_ring_block(R_DOME, R_DOME + 1.95, Y_PEND_TOP + 0.55, Y_WIN_TOP + 0.5, a0 - 0.032, a0 + 0.032)
        # Luminous arched window glazing (40 windows ringing the entire dome base!)
        yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(
            R_DOME + 0.35, R_DOME + 0.60, Y_PEND_TOP + 0.65, Y_WIN_TOP - 0.15, a0 + 0.032, a1 - 0.032
        )
        # Upper window head ring
        yield "brick_header", regular_ring_block(R_DOME - 0.05, R_DOME + 1.35, Y_WIN_TOP - 0.15, Y_WIN_TOP + 0.65, a0, a1)

        # 40 CURVED GOLDEN MOSAIC INTERIOR RIBS + LEAD-CLAD EXTERIOR DOME GORES!
        n_r = 9
        rib_in = []
        for ir in range(n_r):
            t0, t1 = ir / n_r, (ir + 1) / n_r
            # Shallow monumental Byzantine spherical dome profile from r=R_DOME at Y_WIN_TOP to crown at Y_DOME_TOP!
            r0 = max(0.35, R_DOME * cos(0.5 * pi * t0))
            r1 = max(0.18, R_DOME * cos(0.5 * pi * t1))
            y0 = Y_WIN_TOP + (Y_DOME_TOP - Y_WIN_TOP) * sin(0.5 * pi * t0)
            y1 = Y_WIN_TOP + (Y_DOME_TOP - Y_WIN_TOP) * sin(0.5 * pi * t1)
            rib_in.append((r0 * ca, y0 - 0.14, r0 * sa))
            c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
            # Inner golden mosaic ribbed dome shell
            yield "gold" if (ir < n_r - 1) else "paint_blue", hexa(
                (r0 * c0, y0, r0 * s0), ((r0 + 0.42) * c0, y0, (r0 + 0.42) * s0),
                (r1 * c0, y1, r1 * s0), ((r1 + 0.42) * c0, y1, (r1 + 0.42) * s0),
                (r0 * c1, y0, r0 * s1), ((r0 + 0.42) * c1, y0, (r0 + 0.42) * s1),
                (r1 * c1, y1, r1 * s1), ((r1 + 0.42) * c1, y1, (r1 + 0.42) * s1),
            )
            # Outer protective Byzantine lead-sheathed dome cladding!
            yield "lead", hexa(
                ((r0 + 0.44) * c0, y0 + 0.12, (r0 + 0.44) * s0), ((r0 + 0.80) * c0, y0 + 0.12, (r0 + 0.80) * s0),
                ((r1 + 0.44) * c0, y1 + 0.12, (r1 + 0.44) * s0), ((r1 + 0.80) * c0, y1 + 0.12, (r1 + 0.80) * s0),
                ((r0 + 0.44) * c1, y0 + 0.12, (r0 + 0.44) * s1), ((r0 + 0.80) * c1, y0 + 0.12, (r0 + 0.80) * s1),
                ((r1 + 0.44) * c1, y1 + 0.12, (r1 + 0.44) * s1), ((r1 + 0.80) * c1, y1 + 0.12, (r1 + 0.80) * s1),
            )
        rib_in.append((0.18 * ca, Y_DOME_TOP - 0.14, 0.18 * sa))
        # ALL 40 sculpted golden mosaic interior ribs + exterior lead standing-seam ribs!
        yield from rib_chain(rib_in, 0.24, 0.26, "gold")
        if k % 2 == 0:
            rib_ext = [
                ((max(0.25, R_DOME * cos(0.5 * pi * t)) + 0.88) * ca, Y_WIN_TOP + 0.12 + (Y_DOME_TOP - Y_WIN_TOP) * sin(0.5 * pi * t), (max(0.25, R_DOME * cos(0.5 * pi * t)) + 0.88) * sa)
                for t in np.linspace(0.0, 1.0, 10)
            ]
            yield from rib_chain(rib_ext, 0.22, 0.22, "travertine")

    # Central Golden Pantocrator Medallion & Crowning Imperial Byzantine Cross (y = 54.4..58.8 m)
    yield "gold", frustum(2.2, 2.0, Y_DOME_TOP - 0.3, Y_DOME_TOP + 0.35, 0.0, 0.0, sections=16)
    yield "gold", cylinder(0.14, Y_DOME_TOP + 0.3, Y_DOME_TOP + 4.2, 0.0, 0.0, sections=8)
    yield "gold", block(-1.15, 1.15, Y_DOME_TOP + 2.4, Y_DOME_TOP + 2.68, -0.12, 0.12)


def _twin_great_half_domes_and_exedrae():
    """East (+Z) & West (-Z) cascading Great Semi-Domes, four Exedrae semi-domes, East Apse & West Narthex!"""
    for sz in (-1.0, 1.0):
        # Great Semi-Dome centered at (0, sz * HALF_SQ) spanning radius R_DOME outward along ±Z!
        cz_sd = sz * HALF_SQ
        n_s = 12
        # Semicircle outward along +Z (ang in [0, pi]) or -Z (ang in [pi, 2*pi])
        angs = np.linspace(0.0, pi, n_s + 1) if sz > 0 else np.linspace(pi, tau, n_s + 1)
        for k in range(n_s):
            a0, a1 = angs[k], angs[k + 1]
            c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
            # Supporting lower brick drum apron wall tying the Great Semi-Dome base solidly into the Exedrae, Apse & Narthex!
            yield "brick_header", regular_ring_block(R_DOME - 0.1, R_DOME + 1.1, 21.4, Y_SEMI_SPR + 0.1, a0, a1, cx=0.0, cz=cz_sd)
            # Base ring pierced by 5 glowing Byzantine clerestory windows!
            yield "brick_header", regular_ring_block(R_DOME - 0.2, R_DOME + 1.2, Y_SEMI_SPR - 0.5, Y_SEMI_SPR + 2.4, a0, a0 + 0.06, cx=0.0, cz=cz_sd)
            if k in (1, 3, 5, 6, 8, 10):
                yield "glass_gold", regular_ring_block(R_DOME + 0.2, R_DOME + 0.45, Y_SEMI_SPR + 0.2, Y_SEMI_SPR + 2.2, a0 + 0.06, a1 - 0.02, cx=0.0, cz=cz_sd)
            else:
                yield "brick_header", regular_ring_block(R_DOME - 0.1, R_DOME + 1.1, Y_SEMI_SPR, Y_SEMI_SPR + 2.4, a0 + 0.06, a1, cx=0.0, cz=cz_sd)
            # Cascading Great Semi-Dome shell (Golden mosaic inner + Lead-clad outer!)
            for ir in range(6):
                t0, t1 = ir / 6.0, (ir + 1) / 6.0
                r0 = max(0.4, R_DOME * cos(0.5 * pi * t0))
                r1 = max(0.2, R_DOME * cos(0.5 * pi * t1))
                y0 = Y_SEMI_SPR + 2.3 + (Y_SEMI_TOP - Y_SEMI_SPR - 2.3) * sin(0.5 * pi * t0)
                y1 = Y_SEMI_SPR + 2.3 + (Y_SEMI_TOP - Y_SEMI_SPR - 2.3) * sin(0.5 * pi * t1)
                yield "gold", hexa(
                    (r0 * c0, y0, cz_sd + r0 * s0), ((r0 + 0.45) * c0, y0, cz_sd + (r0 + 0.45) * s0),
                    (r1 * c0, y1, cz_sd + r1 * s0), ((r1 + 0.45) * c0, y1, cz_sd + (r1 + 0.45) * s0),
                    (r0 * c1, y0, cz_sd + r0 * s1), ((r0 + 0.45) * c1, y0, cz_sd + (r0 + 0.45) * s1),
                    (r1 * c1, y1, cz_sd + r1 * s1), ((r1 + 0.45) * c1, y1, cz_sd + (r1 + 0.45) * s1),
                )
                yield "lead", hexa(
                    ((r0 + 0.48) * c0, y0 + 0.12, cz_sd + (r0 + 0.48) * s0), ((r0 + 0.85) * c0, y0 + 0.12, cz_sd + (r0 + 0.85) * s0),
                    ((r1 + 0.48) * c0, y1 + 0.12, cz_sd + (r1 + 0.48) * s0), ((r1 + 0.85) * c0, y1 + 0.12, cz_sd + (r1 + 0.85) * s0),
                    ((r0 + 0.48) * c1, y0 + 0.12, cz_sd + (r0 + 0.48) * s1), ((r0 + 0.85) * c1, y0 + 0.12, cz_sd + (r0 + 0.85) * s1),
                    ((r1 + 0.48) * c1, y1 + 0.12, cz_sd + (r1 + 0.48) * s1), ((r1 + 0.85) * c1, y1 + 0.12, cz_sd + (r1 + 0.85) * s1),
                )

        # TWO DIAGONAL SEMICIRCULAR EXEDRAE SEMI-DOMES cascading off each Great Semi-Dome (4 Exedrae total!)
        for sx in (-1.0, 1.0):
            # Exedra center at diagonal angle ±45 deg from semi-dome center!
            ex_x = sx * 10.6
            ex_z = cz_sd + sz * 10.6
            r_ex = 5.6
            y_ex0, y_ex1 = 19.6, 25.8
            a_center = np.arctan2(sz, sx)
            ex_angs = np.linspace(a_center - 0.55 * pi, a_center + 0.55 * pi, 7)
            # Two tiers of Egyptian Red Porphyry Imperial Columns curving inside every Exedra!
            for tier_y0, tier_y1, n_c, col_r in ((Y_FLOOR + 0.12, Y_GAL - 0.4, 2, 0.52), (Y_GAL + 0.4, Y_EX := y_ex0 - 0.6, 5, 0.34)):
                for kc in range(n_c):
                    ac = a_center - 0.32 * pi + (kc + 0.5) * (0.64 * pi / n_c)
                    yield "marble_pink", cylinder(col_r, tier_y0, tier_y1, ex_x + (r_ex - 0.3) * cos(ac), ex_z + (r_ex - 0.3) * sin(ac), sections=10)
                    yield "gold", frustum(col_r * 1.05, col_r * 1.42, tier_y1 - 0.5, tier_y1 + 0.1, ex_x + (r_ex - 0.3) * cos(ac), ex_z + (r_ex - 0.3) * sin(ac), sections=8)
            # Cascading Exedra Semi-Dome (gold inside, lead outside!)
            for k in range(6):
                a0, a1 = ex_angs[k], ex_angs[k + 1]
                c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
                for ir in range(4):
                    t0, t1 = ir / 4.0, (ir + 1) / 4.0
                    r0, r1 = max(0.3, r_ex * cos(0.5 * pi * t0)), max(0.15, r_ex * cos(0.5 * pi * t1))
                    y0, y1 = y_ex0 + (y_ex1 - y_ex0) * sin(0.5 * pi * t0), y_ex0 + (y_ex1 - y_ex0) * sin(0.5 * pi * t1)
                    yield "gold", hexa(
                        (ex_x + r0 * c0, y0, ex_z + r0 * s0), (ex_x + (r0 + 0.35) * c0, y0, ex_z + (r0 + 0.35) * s0),
                        (ex_x + r1 * c0, y1, ex_z + r1 * s0), (ex_x + (r1 + 0.35) * c0, y1, ex_z + (r1 + 0.35) * s0),
                        (ex_x + r0 * c1, y0, ex_z + r0 * s1), (ex_x + (r0 + 0.35) * c1, y0, ex_z + (r0 + 0.35) * s1),
                        (ex_x + r1 * c1, y1, ex_z + r1 * s1), (ex_x + (r1 + 0.35) * c1, y1, ex_z + (r1 + 0.35) * s1),
                    )
                    yield "lead", hexa(
                        (ex_x + (r0 + 0.38) * c0, y0 + 0.12, ex_z + (r0 + 0.38) * s0), (ex_x + (r0 + 0.70) * c0, y0 + 0.12, ex_z + (r0 + 0.70) * s0),
                        (ex_x + (r1 + 0.38) * c0, y1 + 0.12, ex_z + (r1 + 0.38) * s0), (ex_x + (r1 + 0.70) * c0, y1 + 0.12, ex_z + (r1 + 0.70) * s0),
                        (ex_x + (r0 + 0.38) * c1, y0 + 0.12, ex_z + (r0 + 0.38) * s1), (ex_x + (r0 + 0.70) * c1, y0 + 0.12, ex_z + (r0 + 0.70) * s1),
                        (ex_x + (r1 + 0.38) * c1, y1 + 0.12, ex_z + (r1 + 0.38) * s1), (ex_x + (r1 + 0.70) * c1, y1 + 0.12, ex_z + (r1 + 0.70) * s1),
                    )

    # Projecting Eastern Sanctuary Apse (+Z at z = +30.4) with Golden Mosaic Conch & High Altar!
    za_c = HALF_SQ + R_DOME
    r_ap = 6.2
    for k in range(6):
        a0, a1 = k * pi / 6.0, (k + 1) * pi / 6.0
        yield "brick_header", regular_ring_block(r_ap - 0.6, r_ap + 0.5, Y_FLOOR, 18.8, a0, a1, cx=0.0, cz=za_c)
        if k in (1, 2, 3, 4):
            yield "glass_gold", regular_ring_block(r_ap - 0.1, r_ap + 0.6, 8.5, 16.5, a0 + 0.12, a1 - 0.12, cx=0.0, cz=za_c)
        yield "lead", hexa(
            (0.3 * cos(a0), 24.4, za_c + 0.3 * sin(a0)), ((r_ap + 0.6) * cos(a0), 18.8, za_c + (r_ap + 0.6) * sin(a0)),
            (0.3 * cos(a0), 24.8, za_c + 0.3 * sin(a0)), ((r_ap + 0.6) * cos(a0), 19.2, za_c + (r_ap + 0.6) * sin(a0)),
            (0.3 * cos(a1), 24.4, za_c + 0.3 * sin(a1)), ((r_ap + 0.6) * cos(a1), 18.8, za_c + (r_ap + 0.6) * sin(a1)),
            (0.3 * cos(a1), 24.8, za_c + 0.3 * sin(a1)), ((r_ap + 0.6) * cos(a1), 19.2, za_c + (r_ap + 0.6) * sin(a1)),
        )
    # Golden Imperial Altar in the Eastern Apse
    yield "gold", block(-2.4, 2.4, Y_FLOOR + 0.12, Y_FLOOR + 1.85, za_c - 1.5, za_c + 1.5)


def _imperial_colonnades_tympana_and_narthex():
    """Two-storey Thessalian verde-antico colonnades, multi-windowed North/South tympana, outer walls & double Narthex."""
    for sx in (-1.0, 1.0):
        # 1. TWO-STOREY IMPERIAL VERDE-ANTICO MARBLE COLONNADES lining North & South sides of the central nave!
        # Ground arcade: 4 giant Thessalian verde-antico green marble columns at x = ±HALF_SQ!
        for zc in (-9.2, -3.1, 3.1, 9.2):
            yield "marble_green", cylinder(0.62, Y_FLOOR + 0.4, Y_GAL - 1.1, sx * HALF_SQ, zc, sections=12)
            yield "gold", frustum(0.66, 0.96, Y_GAL - 1.15, Y_GAL - 0.25, sx * HALF_SQ, zc, sections=8)
        # Gallery arcade deck & 6 upper verde-antico gallery columns (y = 12.4..21.4)!
        yield "marble_white", block(min(sx * HALF_SQ, sx * AISLE_X), max(sx * HALF_SQ, sx * AISLE_X), Y_GAL - 0.3, Y_GAL + 0.4, -30.5, 30.5)
        yield "marble_pink", block(sx * HALF_SQ - 0.35, sx * HALF_SQ + 0.35, Y_GAL + 0.4, Y_GAL + 1.45, -12.6, 12.6)
        for zc in np.linspace(-10.2, 10.2, 6):
            yield "marble_green", cylinder(0.42, Y_GAL + 0.4, Y_ARCH_SPR - 0.9, sx * HALF_SQ, zc, sections=10)
            yield "gold", frustum(0.45, 0.68, Y_ARCH_SPR - 0.95, Y_ARCH_SPR - 0.15, sx * HALF_SQ, zc, sections=8)

        # 2. ICONIC MULTI-WINDOWED BYZANTINE TYMPANUM CURTAIN WALL filling North & South great crossing arches!
        # 3 tiers of arched windows flooding the nave with light (y = 21.8..36.2 m!)
        for row_y, n_tw, w_h in ((22.4, 7, 4.6), (27.6, 5, 4.4), (32.4, 3, 3.4)):
            span_row = 2.0 * HALF_SQ * sqrt(max(0.05, 1.0 - ((row_y + w_h * 0.5 - Y_ARCH_SPR) / (Y_PEND_TOP - Y_ARCH_SPR)) ** 2))
            step_z = span_row / n_tw
            for kt in range(n_tw):
                zt = -0.5 * span_row + (kt + 0.5) * step_z
                yield "brick_header", block(sx * HALF_SQ - 0.55, sx * HALF_SQ + 0.55, row_y, row_y + w_h, zt - 0.5 * step_z, zt - 0.5 * step_z + 0.55)
                yield "glass_gold" if (kt + int(row_y)) % 2 == 0 else "glass_blue", block(
                    sx * HALF_SQ - 0.18, sx * HALF_SQ + 0.18, row_y + 0.2, row_y + w_h - 0.2, zt - 0.5 * step_z + 0.55, zt + 0.5 * step_z - 0.15
                )
            yield "brick_header", block(sx * HALF_SQ - 0.62, sx * HALF_SQ + 0.62, row_y + w_h - 0.2, row_y + w_h + 0.6, -0.5 * span_row, 0.5 * span_row)

        # 3. Outer Side-Aisle Byzantine Brick/Plaster Walls & Lead Aisle Roofs
        ox = sx * AISLE_X
        yield "brick_header", block(ox - 0.85, ox + 0.85, Y_FLOOR, 21.8, -32.0, 31.5)
        for wz in np.linspace(-26.0, 26.0, 10):
            yield "glass_gold", block(ox - 0.95, ox + 0.95, 5.2, 10.5, wz - 1.1, wz + 1.1)
            yield "glass_blue", block(ox - 0.95, ox + 0.95, 14.5, 19.5, wz - 1.1, wz + 1.1)
        yield "lead", block(min(sx * HALF_SQ, ox + sx * 0.6), max(sx * HALF_SQ, ox + sx * 0.6), 21.8, 22.8, -32.0, 31.5)

    # 4. East End Wall & Monumental Western Double Narthex Atrium Porch (z = -31..-39 m)
    yield "brick_header", block(-AISLE_X - 0.5, AISLE_X + 0.5, Y_FLOOR, 21.8, 30.8, 32.0)
    # Western Double Narthex with 5 Imperial Entrance Portals & Lead Vaulted Terrace
    yield "brick_header", block(-AISLE_X - 0.5, AISLE_X + 0.5, Y_FLOOR, 18.5, -39.2, -31.2)
    yield "lead", block(-AISLE_X - 0.6, AISLE_X + 0.6, 18.5, 19.6, -39.4, -31.0)
    for px in (-16.0, -8.0, 0.0, 8.0, 16.0):
        yield "bronze", block(px - 1.8, px + 1.8, Y_FLOOR, 6.2, -39.45, -39.0)
        yield "marble_white", block(px - 2.3, px + 2.3, 6.2, 7.2, -39.6, -38.9)
        yield "glass_gold", block(px - 1.5, px + 1.5, 10.2, 16.0, -39.4, -39.0)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Hagia Sophia."""
    yield from _crossing_piers_pendentives_and_40window_dome()
    yield from _twin_great_half_domes_and_exedrae()
    yield from _imperial_colonnades_tympana_and_narthex()
