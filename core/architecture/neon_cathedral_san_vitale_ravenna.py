"""Basilica of San Vitale, Ravenna (526-547) — Byzantine Double-Octagon, Seven Billowing Exedrae & Justinian Mosaic Presbytery.

Emperor Justinian's western Byzantine jewel (UNESCO World Heritage) and the direct ancestor of Charlemagne's Palatine Chapel:
  - **Concentric Double-Octagon Terracotta Basilica**: an outer two-storey
    octagonal brick envelope (`35 m` wide) with projecting exterior brick
    buttresses enclosing a soaring inner octagonal dome drum (`y = 0.8..30 m`).
  - **Seven Undulating Two-Storey Semicircular Columnar Exedrae**: instead of
    flat walls between the 8 massive inner piers, seven curved triple-arched
    marble exedrae billow gracefully outward into the ambulatory on BOTH
    ground and gallery levels, carried on Proconnesian marble columns with
    carved Byzantine basket capitals!
  - **Luminous Gold & Emerald-Green Imperial Presbytery (`Justinian & Theodora
    Mosaics`)**: vaulted eastern sanctuary bay terminating in a semicircular
    golden mosaic apse flanked by twin cylindrical *prothesis/diaconicon* towers.
  - **Hollow-Terracotta-Tube Octagonal Dome**: Ravenna's ingenious lightweight
    vault rising over an 8-windowed octagonal clerestory drum.
  - **Skewed Bi-Apsidal Brick Narthex (`Ardica`)** set at San Vitale's
    celebrated oblique angle on the west, flanked by cylindrical stair turrets!
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    rib_chain,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up; Double-Octagon centered at (0, y, 0), Presbytery projecting East +Z, Skewed Narthex West -Z)
Y_FLOOR = 0.8
R_IN = 8.4          # Inner 8-pier octagon radius
R_OUT = 17.2        # Outer 8-sided ambulatory wall radius
Y_GAL = 9.4         # Upper Matroneum gallery floor height
Y_DRUM0 = 17.6      # Octagonal clerestory drum base
Y_DOME0 = 23.2      # Lightweight octagonal dome springer
Y_DOME1 = 28.8      # Dome crown
Y_ROOF1 = 34.8      # Outer octagonal terracotta roof apex (cleanly encloses the curved inner mosaic dome!)


def _round_arch_local(span, y_spr, z_pos, n=8):
    r = 0.5 * span
    return [(-r * cos(pi * k / n), y_spr + r * sin(pi * k / n), z_pos) for k in range(n + 1)]


def _double_octagon_and_seven_exedrae():
    """Concentric double-octagon brick basilica, 7 billowing two-storey columnar exedrae, mosaic drum & lightweight dome!"""
    # Terraced Ravenna stone plaza & radial Byzantine opus-sectile marble floor!
    yield "plinth", frustum(R_OUT + 3.6, R_OUT + 3.2, 0.0, Y_FLOOR, 0.0, 0.0, sections=8, phase=pi / 8.0)
    yield "floor_light", frustum(R_OUT - 0.2, R_OUT - 0.2, Y_FLOOR, Y_FLOOR + 0.14, 0.0, 0.0, sections=8, phase=pi / 8.0)
    # Central concentric opus-sectile marble floor rings in green, pink & white marble!
    for k in range(8):
        a0 = k * tau / 8.0 + pi / 8.0
        a1 = (k + 1) * tau / 8.0 + pi / 8.0
        for r_a, r_b, role in ((1.4, 4.4, "marble_green" if k % 2 == 0 else "marble_pink"), (4.6, R_IN - 0.8, "floor_dark" if k % 2 == 0 else "marble_white")):
            yield role, hexa(
                (r_a * cos(a0), Y_FLOOR + 0.14, r_a * sin(a0)), (r_b * cos(a0), Y_FLOOR + 0.14, r_b * sin(a0)),
                (r_a * cos(a1), Y_FLOOR + 0.14, r_a * sin(a1)), (r_b * cos(a1), Y_FLOOR + 0.14, r_b * sin(a1)),
                (r_a * cos(a0), Y_FLOOR + 0.19, r_a * sin(a0)), (r_b * cos(a0), Y_FLOOR + 0.19, r_b * sin(a0)),
                (r_a * cos(a1), Y_FLOOR + 0.19, r_a * sin(a1)), (r_b * cos(a1), Y_FLOOR + 0.19, r_b * sin(a1)),
            )

    # 8 MASSIVE MARBLE-REVETTED INNER OCTAGON PIERS + 8 EXTERIOR BRICK CORNER BUTTRESSES!
    for k in range(8):
        a0 = k * tau / 8.0 + pi / 8.0
        a1 = (k + 1) * tau / 8.0 + pi / 8.0
        am = 0.5 * (a0 + a1)
        px, pz = R_IN * cos(a0), R_IN * sin(a0)
        # Trapezoidal/faceted inner marble-clad pier (`y = 0.8..17.8 m`)!
        yield "marble_white", frustum(1.05, 0.98, Y_FLOOR + 0.14, Y_GAL, px, pz, sections=8)
        yield "travertine", frustum(0.98, 0.92, Y_GAL, Y_DRUM0, px, pz, sections=8)
        yield "gold", frustum(1.05, 1.15, Y_GAL - 0.38, Y_GAL + 0.12, px, pz, sections=8)
        yield "gold", frustum(1.02, 1.18, Y_DRUM0 - 0.45, Y_DRUM0 + 0.12, px, pz, sections=8)

        # Heavy exterior Ravenna terracotta-brick corner buttress (`r = R_OUT + 0.6`)!
        bx, bz = (R_OUT + 0.45) * cos(a0), (R_OUT + 0.45) * sin(a0)
        yield "brick_header", frustum(1.15, 0.95, Y_FLOOR, 17.6, bx, bz, sections=6)
        # Transverse masonry flying arch bracing outer buttress to inner octagon drum across the gallery!
        yield from strut((px, 16.4, pz), (bx, 15.6, bz), 0.72, 1.25, "brick_header")

        # Each of the 8 Faces: East face (`sin(am) > 0.9`) opens into the Justinian Presbytery; the other 7 hold **BILLOWING TWO-STOREY EXEDRAE**!
        w_in = 2.0 * R_IN * sin(pi / 8.0)   # ~6.43 m
        rf_in = R_IN * cos(pi / 8.0)        # ~7.76 m
        w_out = 2.0 * R_OUT * sin(pi / 8.0)
        rf_out = R_OUT * cos(pi / 8.0)
        is_east = (sin(am) > 0.9)

        def _oct_exedra_face():
            # Giant framing Byzantine triumphal arch rising to y = 17.6 m!
            pts_fr = _round_arch_local(w_in - 1.2, 14.4, rf_in, n=10)
            yield from rib_chain(pts_fr, 0.78, 0.92, "gold" if is_east else "marble_white", ref_normal=(0, 0, 1))
            if not is_east:
                # **BILLOWING TWO-STOREY SEMICIRCULAR COLUMNAR EXEDRA** bulging outward by `r_ex = 2.35 m` into the ambulatory!
                r_ex = 2.35
                # Two paired Proconnesian marble columns on the semicircular curve at angles ±pi/6 (3 triple arches per level!)
                for y_lo, y_hi in ((Y_FLOOR + 0.14, Y_GAL), (Y_GAL, 15.4)):
                    # Curved exedra gallery floor/cornice rim (`6` segments along semicircle)
                    for js in range(6):
                        b0 = -0.5 * pi + js * (pi / 6.0)
                        b1 = -0.5 * pi + (js + 1) * (pi / 6.0)
                        p0 = (r_ex * sin(b0), y_hi - 0.35, rf_in + r_ex * cos(b0))
                        p1 = (r_ex * sin(b1), y_hi - 0.35, rf_in + r_ex * cos(b1))
                        yield from strut(p0, p1, 0.45, 0.42, "marble_white")
                    # Twin curving Proconnesian marble columns + Byzantine gilded basket capitals + carved marble parapet!
                    for ang_c in (-pi / 6.0, pi / 6.0):
                        cx_e = r_ex * sin(ang_c)
                        cz_e = rf_in + r_ex * cos(ang_c)
                        r_col = "marble_green" if y_lo < 5.0 else "marble_pink"
                        yield r_col, cylinder(0.24, y_lo + 0.15, y_hi - 1.65, cx_e, cz_e, sections=10)
                        yield "gold", frustum(0.24, 0.38, y_hi - 1.70, y_hi - 1.15, cx_e, cz_e, sections=8)
                    # Curved triple Byzantine semicircular arches along the billowing exedra semicircle!
                    for b_a, b_b in ((-0.5 * pi, -pi / 6.0), (-pi / 6.0, pi / 6.0), (pi / 6.0, 0.5 * pi)):
                        pts_ea = [
                            (r_ex * sin(b_a + t * (b_b - b_a)), y_hi - 1.2 + 0.85 * sin(pi * t), rf_in + r_ex * cos(b_a + t * (b_b - b_a)))
                            for t in np.linspace(0.0, 1.0, 6)
                        ]
                        yield from rib_chain(pts_ea, 0.24, 0.32, "gold" if y_lo > 5.0 else "marble_white")
                    # Carved Proconnesian marble gallery parapet screen (`plutei`) wrapping the upper exedra!
                    if y_lo > 5.0:
                        for jb in range(8):
                            b_p = -0.45 * pi + jb * (0.90 * pi / 7.0)
                            yield "marble_white", cylinder(0.07, y_lo + 0.1, y_lo + 1.25, (r_ex - 0.15) * sin(b_p), rf_in + (r_ex - 0.15) * cos(b_p), sections=6)
                # Glowing Golden-Emerald Half-Dome Exedra Conch + radial mosaic ribs (`y = 14.8..16.8 m`)!
                for js in range(6):
                    b0 = -0.5 * pi + js * (pi / 6.0)
                    b1 = -0.5 * pi + (js + 1) * (pi / 6.0)
                    yield "gold" if js % 2 == 0 else "glass_emerald", hexa(
                        (r_ex * sin(b0), 15.2, rf_in + r_ex * cos(b0)), (r_ex * sin(b1), 15.2, rf_in + r_ex * cos(b1)),
                        (r_ex * sin(b0), 15.45, rf_in + r_ex * cos(b0)), (r_ex * sin(b1), 15.45, rf_in + r_ex * cos(b1)),
                        (0.2 * sin(b0), 17.0, rf_in + 0.2), (0.2 * sin(b1), 17.0, rf_in + 0.2),
                        (0.2 * sin(b0), 17.25, rf_in + 0.2), (0.2 * sin(b1), 17.25, rf_in + 0.2),
                    )
                    yield from strut((r_ex * sin(b0), 15.1, rf_in + r_ex * cos(b0)), (0.0, 16.95, rf_in + 0.1), 0.12, 0.14, "gold")
            # **OCTAGONAL CLERESTORY DRUM (`y = 17.6..23.6 m`)**: warm Roman terracotta brick outside, golden mosaic inside, triple round-arched windows!
            yield "terracotta", block(-0.5 * w_in, 0.5 * w_in, Y_DRUM0, Y_DRUM0 + 1.2, rf_in - 0.45, rf_in + 0.55)
            yield "terracotta", block(-0.5 * w_in, 0.5 * w_in, Y_DOME0 - 0.8, Y_DOME0 + 0.4, rf_in - 0.45, rf_in + 0.55)
            yield "terracotta", block(-0.5 * w_in, -0.30 * w_in, Y_DRUM0, Y_DOME0 + 0.4, rf_in - 0.45, rf_in + 0.55)
            yield "terracotta", block(0.30 * w_in, 0.5 * w_in, Y_DRUM0, Y_DOME0 + 0.4, rf_in - 0.45, rf_in + 0.55)
            # Triple Byzantine drum window mullions + luminous amber alabaster glazing (`glass_gold`)!
            for xm_w in (-0.10 * w_in, 0.10 * w_in):
                yield "marble_white", cylinder(0.11, Y_DRUM0 + 1.1, Y_DOME0 - 0.8, xm_w, rf_in + 0.05, sections=6)
            yield "glass_gold", block(-0.29 * w_in, 0.29 * w_in, Y_DRUM0 + 1.1, Y_DOME0 - 0.8, rf_in - 0.12, rf_in + 0.12)
            # Exterior Ravenna brick sawtooth cornice dentils along the clerestory drum eave!
            for kd in range(7):
                xd = -0.44 * w_in + kd * (0.88 * w_in / 6.0)
                yield "brick_header", block(xd - 0.16, xd + 0.16, Y_DOME0 + 0.15, Y_DOME0 + 0.52, rf_in + 0.35, rf_in + 0.72)
            # Outer Octagonal Ambulatory Brick Wall (except where East Presbytery projects!)
            if not is_east:
                for kd in range(11):
                    xd = -0.46 * w_out + kd * (0.92 * w_out / 10.0)
                    yield "brick_header", block(xd - 0.22, xd + 0.22, 17.2, 17.65, rf_out + 0.25, rf_out + 0.68)
                yield "terracotta", block(-0.5 * w_out, 0.5 * w_out, Y_FLOOR, 3.6, rf_out - 0.55, rf_out + 0.45)
                yield "terracotta", block(-0.5 * w_out, 0.5 * w_out, 8.2, 11.4, rf_out - 0.55, rf_out + 0.45)
                yield "terracotta", block(-0.5 * w_out, 0.5 * w_out, 15.6, 17.6, rf_out - 0.55, rf_out + 0.45)
                for xp_w in (-0.42 * w_out, -0.14 * w_out, 0.14 * w_out, 0.42 * w_out):
                    yield "brick_header", block(xp_w - 0.42, xp_w + 0.42, 3.5, 17.6, rf_out - 0.55, rf_out + 0.52)
                for xw_c in (-0.28 * w_out, 0.0, 0.28 * w_out):
                    yield "glass_gold", block(xw_c - 0.72, xw_c + 0.72, 3.6, 8.2, rf_out - 0.12, rf_out + 0.12)
                    yield "glass_blue", block(xw_c - 0.72, xw_c + 0.72, 11.4, 15.6, rf_out - 0.12, rf_out + 0.12)

        for role, m in rot_y(_oct_exedra_face(), am - 0.5 * pi):
            yield role, m

        # Two-storey Ambulatory Floor Slab & Low-Pitched Terracotta Ambulatory Roof (`y = 19.8 -> 17.2 m`)!
        if not is_east:
            r_a, r_b = R_IN + 0.6, R_OUT - 0.1
            yield "travertine", hexa(
                (r_a * cos(a0), Y_GAL - 0.35, r_a * sin(a0)), (r_b * cos(a0), Y_GAL - 0.35, r_b * sin(a0)),
                (r_a * cos(a1), Y_GAL - 0.35, r_a * sin(a1)), (r_b * cos(a1), Y_GAL - 0.35, r_b * sin(a1)),
                (r_a * cos(a0), Y_GAL, r_a * sin(a0)), (r_b * cos(a0), Y_GAL, r_b * sin(a0)),
                (r_a * cos(a1), Y_GAL, r_a * sin(a1)), (r_b * cos(a1), Y_GAL, r_b * sin(a1)),
            )
            yield "terracotta", hexa(
                ((R_IN + 0.3) * cos(a0), 20.2, (R_IN + 0.3) * sin(a0)), ((R_OUT + 0.8) * cos(a0), 17.3, (R_OUT + 0.8) * sin(a0)),
                ((R_IN + 0.3) * cos(a1), 20.2, (R_IN + 0.3) * sin(a1)), ((R_OUT + 0.8) * cos(a1), 17.3, (R_OUT + 0.8) * sin(a1)),
                ((R_IN + 0.3) * cos(a0), 20.5, (R_IN + 0.3) * sin(a0)), ((R_OUT + 0.8) * cos(a0), 17.6, (R_OUT + 0.8) * sin(a0)),
                ((R_IN + 0.3) * cos(a1), 20.5, (R_IN + 0.3) * sin(a1)), ((R_OUT + 0.8) * cos(a1), 17.6, (R_OUT + 0.8) * sin(a1)),
            )

        # **LIGHTWEIGHT HOLLOW-TERRACOTTA-TUBE OCTAGONAL DOME (`y = 23.2..29.2 m`)** + Low Terracotta Octagonal Roof (`y = 23.8..31.8 m`)!
        # Radial gilded dome corner rib accentuating all 8 facets of Ravenna's hollow-tube cupola
        pts_dr = [
            ((R_IN - 0.12) * cos(0.5 * pi * t) * cos(a0), Y_DOME0 + (Y_DOME1 - Y_DOME0) * sin(0.5 * pi * t), (R_IN - 0.12) * cos(0.5 * pi * t) * sin(a0))
            for t in np.linspace(0.0, 1.0, 7)
        ]
        yield from rib_chain(pts_dr, 0.22, 0.26, "gold")
        for jc in range(5):
            t0, t1 = jc / 5.0, (jc + 1) / 5.0
            r0d, r1d = R_IN * cos(0.5 * pi * t0), max(0.32, R_IN * cos(0.5 * pi * t1))
            y0d = Y_DOME0 + (Y_DOME1 - Y_DOME0) * sin(0.5 * pi * t0)
            y1d = Y_DOME0 + (Y_DOME1 - Y_DOME0) * sin(0.5 * pi * t1)
            role_d = "gold" if jc % 2 == 0 else "glass_emerald"
            yield role_d, hexa(
                (r0d * cos(a0), y0d, r0d * sin(a0)), (r0d * cos(a1), y0d, r0d * sin(a1)),
                (r0d * cos(a0), y0d + 0.24, r0d * sin(a0)), (r0d * cos(a1), y0d + 0.24, r0d * sin(a1)),
                (r1d * cos(a0), y1d, r1d * sin(a0)), (r1d * cos(a1), y1d, r1d * sin(a1)),
                (r1d * cos(a0), y1d + 0.24, r1d * sin(a0)), (r1d * cos(a1), y1d + 0.24, r1d * sin(a1)),
            )
            r0r, r1r = (R_IN + 0.9) * (1.0 - t0), max(0.25, (R_IN + 0.9) * (1.0 - t1))
            y0r, y1r = 23.8 + t0 * (Y_ROOF1 - 23.8), 23.8 + t1 * (Y_ROOF1 - 23.8)
            yield "terracotta", hexa(
                (r0r * cos(a0), y0r, r0r * sin(a0)), (r0r * cos(a1), y0r, r0r * sin(a1)),
                (r0r * cos(a0), y0r + 0.26, r0r * sin(a0)), (r0r * cos(a1), y0r + 0.26, r0r * sin(a1)),
                (r1r * cos(a0), y1r, r1r * sin(a0)), (r1r * cos(a1), y1r, r1r * sin(a1)),
                (r1r * cos(a0), y1r + 0.26, r1r * sin(a0)), (r1r * cos(a1), y1r + 0.26, r1r * sin(a1)),
            )
    # Byzantine Bronze Cross finial crowning the Octagonal Terracotta Roof (`34.5 m`)!
    yield "gold", cylinder(0.11, Y_ROOF1 - 0.1, Y_ROOF1 + 3.0, 0.0, 0.0, sections=6)
    yield "gold", block(-0.85, 0.85, Y_ROOF1 + 1.85, Y_ROOF1 + 2.12, -0.12, 0.12)


def _justinian_mosaic_presbytery_and_skewed_narthex():
    """Luminous Gold & Emerald Justinian Mosaic Presbytery + Flanking Round Towers + Skewed Bi-Apsidal Brick Narthex!"""
    # 1. LUMINOUS **IMPERIAL PRESBYTERY SANCTUARY** (`z = +7.8..+18.5`) & SEMICIRCULAR APSE (`z > 18.5`)!
    hp = 4.6
    zp0, zp1 = 7.8, 17.5
    yield "plinth", block(-12.5, 12.5, 0.0, Y_FLOOR, zp0, 24.5)
    yield "floor_light", block(-hp, hp, Y_FLOOR, Y_FLOOR + 0.28, zp0, zp1 + 4.5)
    # Outer terracotta presbytery side walls + inner **EMERALD-GREEN & GOLD JUSTINIAN/THEODORA MOSAIC LINING**!
    for sx in (-1.0, 1.0):
        ox = sx * (hp + 0.65)
        yield "terracotta", block(ox - 0.55, ox + 0.55, Y_FLOOR, 18.2, zp0, zp1)
        # Inner emerald & gold imperial mosaic panels (Emperor Justinian on left, Empress Theodora on right!) + marble columns!
        xm0, xm1 = sorted((sx * hp, sx * (hp + 0.18)))
        for kz in range(4):
            z_p0 = zp0 + 0.5 + kz * ((zp1 - zp0 - 1.0) / 4.0)
            z_p1 = zp0 + 0.5 + (kz + 1) * ((zp1 - zp0 - 1.0) / 4.0)
            yield "gold" if kz % 2 == 0 else "paint_blue", block(xm0, xm1, 2.5, 8.8, z_p0, z_p1)
            yield "glass_emerald" if kz % 2 == 0 else "gold", block(xm0, xm1, 8.8, 15.8, z_p0, z_p1)
            yield "marble_white", cylinder(0.20, Y_FLOOR + 0.28, 8.6, sx * (hp - 0.25), z_p0, sections=8)
        # Flanking round Roman brick *Prothesis & Diaconicon* turrets (`x = ±7.8, z = 17.2`)!
        yield "terracotta", cylinder(2.65, Y_FLOOR, 12.2, sx * 7.8, 16.8, sections=12)
        yield "brick_header", frustum(2.85, 0.25, 12.1, 14.8, sx * 7.8, 16.8, sections=12)
    # Vaulted Golden-Emerald Mosaic Presbytery Groin Vault Ribs (famous Agnus Dei wreath vault!) & Pitched Terracotta Roof!
    yield "gold", block(-hp, hp, 17.5, 18.0, zp0, zp1)
    for sx_v in (-1.0, 1.0):
        pts_pv = [
            (sx_v * hp * (1.0 - t), 14.2 + 3.2 * sin(0.5 * pi * t), zp0 + t * (zp1 - zp0))
            for t in np.linspace(0.0, 1.0, 7)
        ]
        yield from rib_chain(pts_pv, 0.28, 0.32, "gold")
        pts_pv2 = [
            (sx_v * hp * (1.0 - t), 14.2 + 3.2 * sin(0.5 * pi * t), zp1 - t * (zp1 - zp0))
            for t in np.linspace(0.0, 1.0, 7)
        ]
        yield from rib_chain(pts_pv2, 0.28, 0.32, "glass_emerald")
    for sx in (-1.0, 1.0):
        yield "terracotta", hexa(
            (sx * (hp + 1.2), 18.2, zp0), (0.0, 22.4, zp0), (sx * (hp + 1.2), 18.5, zp0), (0.0, 22.7, zp0),
            (sx * (hp + 1.2), 18.2, zp1), (0.0, 22.4, zp1), (sx * (hp + 1.2), 18.5, zp1), (0.0, 22.7, zp1),
        )
    # Semicircular Golden-Mosaic Imperial Apse (`z = 17.5..22.1`) with triple arched windows & marble high altar!
    n_ap = 8
    for k in range(n_ap):
        a0, a1 = k * pi / n_ap, (k + 1) * pi / n_ap
        am = 0.5 * (a0 + a1)
        yield "terracotta", hexa(
            ((hp - 0.1) * cos(a0), Y_FLOOR, zp1 + (hp - 0.1) * sin(a0)), ((hp - 0.1) * cos(a1), Y_FLOOR, zp1 + (hp - 0.1) * sin(a1)),
            ((hp + 0.7) * cos(a0), Y_FLOOR, zp1 + (hp + 0.7) * sin(a0)), ((hp + 0.7) * cos(a1), Y_FLOOR, zp1 + (hp + 0.7) * sin(a1)),
            ((hp - 0.1) * cos(a0), 17.2, zp1 + (hp - 0.1) * sin(a0)), ((hp - 0.1) * cos(a1), 17.2, zp1 + (hp - 0.1) * sin(a1)),
            ((hp + 0.7) * cos(a0), 17.2, zp1 + (hp + 0.7) * sin(a0)), ((hp + 0.7) * cos(a1), 17.2, zp1 + (hp + 0.7) * sin(a1)),
        )
        # Golden mosaic apse conch & terracotta semi-cone roof
        yield "gold" if k % 2 == 0 else "paint_blue", hexa(
            ((hp - 0.15) * cos(a0), 14.2, zp1 + (hp - 0.15) * sin(a0)), ((hp - 0.15) * cos(a1), 14.2, zp1 + (hp - 0.15) * sin(a1)),
            ((hp - 0.15) * cos(a0), 14.45, zp1 + (hp - 0.15) * sin(a0)), ((hp - 0.15) * cos(a1), 14.45, zp1 + (hp - 0.15) * sin(a1)),
            (0.2 * cos(a0), 17.5, zp1 + 0.2 * sin(a0)), (0.2 * cos(a1), 17.5, zp1 + 0.2 * sin(a1)),
            (0.2 * cos(a0), 17.75, zp1 + 0.2 * sin(a0)), (0.2 * cos(a1), 17.75, zp1 + 0.2 * sin(a1)),
        )
        yield "terracotta", hexa(
            ((hp + 0.9) * cos(a0), 17.2, zp1 + (hp + 0.9) * sin(a0)), ((hp + 0.9) * cos(a1), 17.2, zp1 + (hp + 0.9) * sin(a1)),
            ((hp + 0.9) * cos(a0), 17.45, zp1 + (hp + 0.9) * sin(a0)), ((hp + 0.9) * cos(a1), 17.45, zp1 + (hp + 0.9) * sin(a1)),
            (0.2 * cos(a0), 20.8, zp1 + 0.2 * sin(a0)), (0.2 * cos(a1), 20.8, zp1 + 0.2 * sin(a1)),
            (0.2 * cos(a0), 21.05, zp1 + 0.2 * sin(a0)), (0.2 * cos(a1), 21.05, zp1 + 0.2 * sin(a1)),
        )
        if k in (2, 4, 5):
            yield "glass_gold", frustum(0.55, 0.55, 8.2, 13.6, (hp + 0.72) * cos(am), zp1 + (hp + 0.72) * sin(am), sections=6)
    # Translucent Alabaster & Gold Byzantine High Altar in the Presbytery!
    yield "marble_white", block(-1.8, 1.8, Y_FLOOR + 0.28, Y_FLOOR + 1.55, zp1 - 1.2, zp1 + 1.0)
    yield "gold", block(-1.6, 1.6, Y_FLOOR + 1.52, Y_FLOOR + 1.72, zp1 - 1.0, zp1 + 0.8)

    # 2. **SAN VITALE'S FAMOUS SKEWED BI-APSIDAL NARTHEX (`ARDICA`)** rotated obliquely at `22 degrees` on the West (`z ~ -18.5`)!
    def _ardica():
        yield "plinth", block(-12.5, 12.5, 0.0, Y_FLOOR, -3.5, 3.5)
        yield "terracotta", block(-10.5, 10.5, Y_FLOOR, 10.8, -2.8, 2.8)
        yield "terracotta", frustum(11.0, 9.2, 10.7, 12.8, 0.0, 0.0, sections=4, phase=pi / 4.0)
        # Twin semicircular end apses on the bi-apsidal narthex + 3 entrance arches!
        for sx in (-1.0, 1.0):
            yield "terracotta", cylinder(2.75, Y_FLOOR, 10.5, sx * 10.5, 0.0, sections=12)
            yield "brick_header", frustum(2.95, 0.25, 10.4, 12.4, sx * 10.5, 0.0, sections=12)
        for px in (-4.2, 0.0, 4.2):
            yield "oak", block(px - 1.15, px + 1.15, Y_FLOOR, 5.8, -2.95, -2.55)
    for role, m in rot_y(_ardica(), 0.36):
        m.vertices[:, 0] -= 5.8
        m.vertices[:, 2] -= 18.2
        yield role, m
    # Twin Cylindrical Ravenna Brick Stair Turrets flanking the West Narthex (`y = 0.8..19.5 m`)!
    for tx, tz in ((-14.8, -12.6), (3.8, -19.2)):
        yield "terracotta", cylinder(2.35, Y_FLOOR, 18.2, tx, tz, sections=12)
        yield "brick_header", frustum(2.55, 0.22, 18.1, 21.4, tx, tz, sections=12)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Basilica of San Vitale, Ravenna."""
    yield from _double_octagon_and_seven_exedrae()
    yield from _justinian_mosaic_presbytery_and_skewed_narthex()
