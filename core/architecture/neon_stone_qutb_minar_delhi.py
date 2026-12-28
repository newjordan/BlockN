"""Qutb Minar Victory Tower, Quwwat-ul-Islam Arched Screen & Alai Darwaza (Delhi, 1192-1311 CE).

Y-up, metres. Centered on the 72.5 m tapering five-story Indo-Islamic Victory Minaret
(x = 0, z = 0) built in red Agra sandstone and white Makrana marble. Features authentic
alternating semicircular and angular star fluting across the lower three storeys, four
projecting muqarnas-corbelled balconies, a hollow shaft housing an internal helical stone
staircase, the five-arch Quwwat-ul-Islam sanctuary screen framing the Gupta Iron Pillar
of Delhi, and the red-sandstone & white-marble domed Alai Darwaza gateway pavilion.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    pointed_voussoir_arch,
    ring_wedge,
)

MINAR_H = 72.5


def qutb_minar_tower():
    """The iconic 72.5 m five-story fluted red-sandstone & white-marble Victory Minaret with internal spiral stairs!"""
    # Red sandstone plinth terrace beneath the Minar & Courtyard
    yield 'plaza', block(-34.0, 44.0, -1.2, 0.0, -34.0, 34.0)
    # 24-lobed star-fluted octagonal sandstone plinth base
    yield 'sandstone_dark', cylinder_y(7.8, 0.0, 1.4, 0.0, 0.0, sections=24, r_top=7.4)

    # Five Authentic Tapering Storeys: (y0, y1, r_bot, r_top, n_rings, flute_mode, role_a, role_b)
    storeys = [
        (1.4, 29.0, 7.15, 5.20, 28, 'alt', 'sandstone_red', 'sandstone_warm'),      # Story 1: alternating round/angular flutes
        (29.0, 44.5, 4.95, 3.85, 18, 'round', 'sandstone_red', 'sandstone_light'),  # Story 2: semicircular flutes
        (44.5, 56.5, 3.65, 2.85, 16, 'star', 'sandstone_warm', 'sandstone_red'),    # Story 3: sharp angular star flutes!
        (56.5, 65.0, 2.65, 2.15, 12, 'smooth', 'marble_white', 'sandstone_red'),    # Story 4: Firoz Shah white marble!
        (65.0, 72.5, 1.98, 1.48, 10, 'smooth', 'marble_white', 'sandstone_light'),  # Story 5: marble & sandstone lantern crown!
    ]
    n_fl = 30
    da = tau / n_fl
    stair_idx = 0

    for st_i, (y0, y1, rb, rt, n_r, mode, ra, rb_role) in enumerate(storeys):
        dh = (y1 - y0) / n_r
        for ir in range(n_r):
            f0, f1 = ir / n_r, (ir + 1) / n_r
            ya = y0 + f0 * (y1 - y0)
            yb = y0 + f1 * (y1 - y0)
            r0 = rb + (rt - rb) * f0
            r1 = rb + (rt - rb) * f1
            ri0 = max(0.55, r0 - 1.15)
            ri1 = max(0.55, r1 - 1.15)
            is_inscrip = (st_i < 3) and (ir in (n_r // 3, (2 * n_r) // 3))
            for k in range(n_fl):
                a0 = k * da
                a1 = (k + 1) * da
                # Modulate outer radius per flute for crisp Indo-Islamic fluted/star silhouette!
                if mode == 'alt':
                    boost = 0.34 if (k % 2 == 0) else 0.16
                elif mode == 'round':
                    boost = 0.28 if (k % 2 == 0) else 0.08
                elif mode == 'star':
                    boost = 0.36 if (k % 2 == 0) else 0.02
                else:
                    boost = 0.0
                if is_inscrip:
                    role = 'inscrip_band'
                elif st_i == 3:
                    role = 'marble_white' if (ir % 3 != 0) else 'sandstone_red'
                elif st_i == 4:
                    role = 'marble_white' if (ir + k) % 2 == 0 else 'sandstone_light'
                else:
                    role = ra if (k % 2 == 0) else rb_role
                yield role, dome_course_block(0.0, 0.0, 0.0, ri0, ya, r0 + boost, ya,
                                              ri1, yb, r1 + boost, yb, a0, a1)

            # Internal Helical Stone Spiral Staircase winding 379 steps up the hollow shaft!
            ang_st = stair_idx * 0.44
            yield 'marble_cream', ring_wedge(0.42, max(0.65, ri0 - 0.05), ya, ya + 0.36, ang_st, ang_st + 0.52)
            stair_idx += 1

        # Projecting Muqarnas-Corbelled Stone Balcony Ring crowning Stories 1..4 (and finial cap on Story 5)!
        if st_i < 4:
            for c_b, (r_ex, h_b, r_role) in enumerate(((0.45, 0.55, 'sandstone_dark'),
                                                       (0.95, 0.65, 'inscrip_band'),
                                                       (1.25, 0.60, 'marble_white'))):
                yb0 = y1 - 1.2 + c_b * 0.58
                for k in range(16):
                    a0, a1 = k * (tau / 16.0), (k + 1) * (tau / 16.0)
                    yield r_role, ring_wedge(rt - 0.35, rt + r_ex, yb0, yb0 + h_b, a0, a1)
            # Carved marble balcony balustrade parapet
            for k in range(16):
                a0, a1 = k * (tau / 16.0), (k + 1) * (tau / 16.0)
                if k % 2 == 0:
                    yield 'marble_white', ring_wedge(rt + 0.85, rt + 1.20, y1 + 0.55, y1 + 1.45, a0 + 0.03, a1 - 0.03)
        else:
            # Crowning balustrade & gilded finial atop Story 5 (y = 72.5 m)
            yield 'marble_white', cylinder_y(rt + 0.35, y1 - 0.35, y1 + 0.45, 0.0, 0.0, sections=16)
            yield 'gold_finial', cylinder_y(0.32, y1 + 0.45, y1 + 2.45, 0.0, 0.0, sections=10, r_top=0.06)

    # Central hollow spiral-stair cylindrical stone newel post
    yield 'sandstone_dark', cylinder_y(0.45, 0.0, MINAR_H - 1.5, 0.0, 0.0, sections=10)


def _quwwat_mosque_iron_pillar_and_alai_darwaza():
    """Quwwat-ul-Islam 5-arch red-sandstone screen, Gupta Iron Pillar of Delhi & inlaid marble Alai Darwaza!"""
    # 1. QUWWAT-UL-ISLAM MONUMENTAL 5-ARCH SANCTUARY SCREEN (`MAQSURA`, located West at x = -18.5, z in [-20..+20])!
    # Five dramatic Indo-Islamic corbelled pointed arches rising around a soaring 16.5 m central screen arch!
    sx = -18.5
    arch_specs = [
        (0.0, 3.6, 11.2, 16.5),      # Great Central Sanctuary Arch
        (-8.6, 2.2, 7.6, 11.8),      # North Inner Arch
        (8.6, 2.2, 7.6, 11.8),       # South Inner Arch
        (-15.4, 1.8, 6.2, 9.6),      # North Outer Arch
        (15.4, 1.8, 6.2, 9.6),       # South Outer Arch
    ]
    # Vertical screen piers between the 5 arches
    pier_zs = (-19.2, -12.0, -5.0, 5.0, 12.0, 19.2)
    for i, pz in enumerate(pier_zs):
        ph = 16.5 if i in (2, 3) else (11.8 if i in (1, 4) else 9.6)
        for c in range(int(ph / 1.6)):
            ya = c * 1.6
            yield 'sandstone_red' if (i + c) % 2 == 0 else 'sandstone_warm', block(
                sx - 1.45, sx + 1.45, ya, min(ph, ya + 1.6), pz - 1.35, pz + 1.35
            )
    for az, hs, y_spr, y_top in arch_specs:
        for v_i, (_, m) in enumerate(pointed_voussoir_arch(sx, y_spr - 2.6, az, hs, 3.4, 0.85, 2.75, 5, axis='x')):
            yield 'inscrip_band' if v_i % 2 == 0 else 'sandstone_red', m
        # Carved sandstone spandrel & calligraphic parapet crowning each screen arch
        yield 'sandstone_warm', block(sx - 1.35, sx + 1.35, y_spr + 1.4, y_top - 0.8, az - hs - 0.6, az + hs + 0.6)
        yield 'inscrip_band', block(sx - 1.45, sx + 1.45, y_top - 0.8, y_top, az - hs - 0.7, az + hs + 0.7)

    # Cloistered Courtyard Colonnades framing the Quwwat-ul-Islam Courtyard (x in [-16..+8], z = +-22.5)!
    for side_z in (-1, 1):
        cz = side_z * 22.5
        for k in range(7):
            px = -16.0 + k * 4.0
            yield 'sandstone_warm', block(px - 0.42, px + 0.42, 0.0, 4.6, cz - 0.42, cz + 0.42)
            yield 'sandstone_light', block(px - 0.65, px + 0.65, 4.6, 5.1, cz - 0.65, cz + 0.65)
        yield 'sandstone_red', block(-17.0, 9.2, 5.1, 5.85, cz - 2.2, cz + 2.2)

    # 2. LEGENDARY RUSTLESS 4TH-CENTURY GUPTA `IRON PILLAR OF DELHI` standing on the courtyard axis (x = -9.5, z = 0)!
    yield 'marble_cream', cylinder_y(1.25, 0.0, 0.45, -9.5, 0.0, sections=12)
    yield 'iron_pillar', cylinder_y(0.24, 0.45, 6.85, -9.5, 0.0, sections=12, r_top=0.17)
    yield 'iron_pillar', cylinder_y(0.32, 6.85, 7.55, -9.5, 0.0, sections=12, r_top=0.22)  # Gupta bell capital!

    # 3. THE JEWEL-BOX `ALAI DARWAZA` GATEWAY PAVILION (1311 CE, located Southeast at x = +22.0, z = +10.0)!
    # Red Agra sandstone cube richly inlaid with white Makrana marble geometric bands, 4 horseshoe arches & flat white dome!
    ax, az = 22.5, 10.5
    yield 'sandstone_dark', block(ax - 9.2, ax + 9.2, 0.0, 1.45, az - 9.2, az + 9.2)  # sculpted plinth
    # 4 corner massive red-sandstone & white-marble inlaid corner piers framing 4 axial pointed horseshoe portals!
    for sx_c in (-1, 1):
        for sz_c in (-1, 1):
            px0, px1 = (ax + 3.2, ax + 8.4) if sx_c > 0 else (ax - 8.4, ax - 3.2)
            pz0, pz1 = (az + 3.2, az + 8.4) if sz_c > 0 else (az - 8.4, az - 3.2)
            for c in range(7):
                ya = 1.45 + c * 1.45
                role = 'marble_white' if c in (1, 4, 6) else 'sandstone_red'
                yield role, block(px0, px1, ya, ya + 1.45, pz0, pz1)
    # 4 Axial Pointed Horseshoe Gateway Arches on N, S, E, W faces of Alai Darwaza!
    for sz_a in (-1, 1):
        for v_i, (_, m) in enumerate(pointed_voussoir_arch(ax, 6.8, az + sz_a * 7.2, 3.1, 3.2, 0.72, 2.2, 5, axis='z')):
            yield 'marble_white' if v_i % 2 == 0 else 'sandstone_red', m
    for sx_a in (-1, 1):
        for v_i, (_, m) in enumerate(pointed_voussoir_arch(ax + sx_a * 7.2, 6.8, az, 3.1, 3.2, 0.72, 2.2, 5, axis='x')):
            yield 'marble_white' if v_i % 2 == 0 else 'sandstone_red', m
    # Continuous inlaid white-marble & red-sandstone attic parapet crowning the cube (y = 11.6..13.2 m)
    yield 'marble_white', block(ax - 8.6, ax + 8.6, 11.6, 12.4, az - 8.6, az + 8.6)
    yield 'sandstone_red', block(ax - 8.7, ax + 8.7, 12.4, 13.1, az - 8.7, az + 8.7)
    # Shallow Hemispherical White Makrana Marble Dome & Golden Kalasha Finial crowning Alai Darwaza!
    n_dr = 9
    for ir in range(n_dr):
        p0 = (ir / n_dr) * (0.45 * pi)
        p1 = ((ir + 1) / n_dr) * (0.45 * pi)
        r0_o, y0_o = 6.2 * cos(p0), 4.6 * sin(p0)
        r1_o, y1_o = 6.2 * cos(p1), 4.6 * sin(p1)
        for k in range(18):
            a0, a1 = k * (tau / 18.0), (k + 1) * (tau / 18.0)
            yield 'marble_white' if (ir + k) % 2 == 0 else 'marble_cream', dome_course_block(
                ax, 13.0, az, max(0.2, r0_o - 0.55), y0_o, r0_o, y0_o, max(0.2, r1_o - 0.55), y1_o, r1_o, y1_o, a0, a1
            )
    yield 'gold_finial', cylinder_y(0.45, 17.5, 19.8, ax, az, sections=10, r_top=0.06)


def members():
    """Yield watertight (role, Trimesh) Agra sandstone, Makrana marble & iron members of Qutb Minar Complex."""
    yield from qutb_minar_tower()
    yield from _quwwat_mosque_iron_pillar_and_alai_darwaza()
