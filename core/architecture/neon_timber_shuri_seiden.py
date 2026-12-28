"""Okinawa Ryukyu Kingdom Shuri Castle Seiden Royal Timber Palace (UNESCO, Naha) — Vermilion-and-Gold Masterwork.

Monumental 3-story vermilion-lacquered Ryukyu royal timber throne hall (30 m x 18 m x 17 m) in Y-up metres:
- Elevated curved Ryukyuan coral-limestone gusuku terrace plinth (Una courtyard) with grand twin-stair
  ceremonial entrance flanked by carved stone dragon-pillars (ryuchu)
- Iconic double-tiered vermilion cypress palace facade with sweeping central gold-trimmed karahafu
  undulating gable portico, gilded cloud-scroll friezes & golden-dragon balcony balustrades
- Authentic Okinawan red-terracotta-and-white-mortar tubular tile roofs (akagawara) with upturned corner
  eaves, golden dragon-head ridge finials (ryuto) & triple-stepped Ryukyu bracket clusters
- Soaring crimson-and-gold double-height royal Usasu throne hall inside with elevated golden canopy!
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=10):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.18, h=0.18):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def ryukyu_vermilion_bracket_joint():
    """Precision Ryukyu Shuri Seiden vermilion column, through-tie, stepped golden-trimmed bracket & flying rafter!

    Strictly disjoint interlocking solids:
    - Turned vermilion-lacquered cypress palace column (column, y=0.0..2.06) with top tenon (y=1.78..2.06)
    - Gold-trimmed large bearing block (masu, y=1.78..2.12) notched cleanly over column tenon!
    - Stepped Ryukyu double-tier bracket arm (hijiki, x=[-0.92, 0.92], y=[2.12, 2.38]) carrying twin upper
      bearing pads (koma, y=[2.38, 2.54])!
    - Heavy crimson eaves beam (keta, x=[-1.40, 1.40], y=[2.54, 2.86]) seated squarely atop bracket pads!
    - Sweeping Okinawan typhoon-braced flying eave rafter (taruki) & golden dragon-scroll tail strut (tail)!
    """
    # 1. Turned vermilion cypress column with top rectangular tenon (y=1.78..2.06)!
    yield 'column', cylinder_y(0.20, 0.00, 1.78, x=0.0, z=0.0, sections=14)
    yield 'column', block(-0.08, 0.08, 1.78, 2.06, -0.08, 0.08)

    # 2. Bearing block (masu, y=1.78..2.12) mortised cleanly over column tenon!
    ms_prof = [
        (-0.22, 1.78), (-0.08, 1.78), (-0.08, 2.06), (0.08, 2.06),
        (0.08, 1.78), (0.22, 1.78), (0.28, 2.02), (0.28, 2.12),
        (-0.28, 2.12), (-0.28, 2.02),
    ]
    yield 'masu', extrude_profile(ms_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.26])
        yield 'masu', block(-0.26, 0.26, 1.78, 2.12, z0, z1)

    # 3. Winged Ryukyu carved bracket arm (hijiki, y=2.12..2.38) + 3 upper bearing blocks (koma, y=2.38..2.54)!
    hj_prof = [
        (-0.62, 2.12), (0.62, 2.12), (0.92, 2.24), (0.92, 2.38),
        (-0.92, 2.38), (-0.92, 2.24),
    ]
    yield 'hijiki', extrude_profile(hj_prof, 0.22)
    for kx in (-0.74, 0.0, 0.74):
        yield 'koma', block(kx - 0.11, kx + 0.11, 2.38, 2.54, -0.12, 0.12)

    # 4. Longitudinal vermilion eaves plate beam (keta, x=[-1.40, 1.40], y=[2.54, 2.86])!
    yield 'keta', block(-1.40, 1.40, 2.54, 2.86, -0.16, 0.16)

    # 5. Typhoon-braced sloped cypress eave rafter (taruki) seated cleanly atop keta along Z (y>=2.86)!
    tar_prof = [
        (-1.15, 3.45), (-0.16, 2.86), (0.16, 2.86), (1.28, 2.48),
        (1.36, 2.66), (-1.05, 3.64),
    ]
    tar = extrude_profile(tar_prof, 0.16)
    vx, vy, vz = tar.vertices.T
    tar.vertices = np.column_stack((-vz, vy, vx))
    yield 'taruki', tar


def _gusuku_plinth_vermilion_palace_and_usasu_throne():
    """Striped Una courtyard, coral-limestone gusuku plinth, dragon stairs, 2-story vermilion palace & Usasu throne!"""
    # Iconic Red-and-White Striped Una Royal Ceremonial Courtyard Paving (38 m x 30 m)!
    yield 'ground', block(-20.0, 20.0, -0.35, 0.0, -17.5, 13.5)
    for ix, sx in enumerate(np.linspace(-18.0, 18.0, 15)):
        yield ('unaRed' if ix % 2 == 0 else 'unaWhite'), block(sx - 1.15, sx + 1.15, -0.04, 0.04, -16.8, -8.5)

    # 1. ELEVATED RYUKYUAN CORAL-LIMESTONE GUSUKU TERRACE PLINTH (28.5 m x 17.5 m, y = 0.0 .. 2.25 m!)
    hw, hd = 13.8, 8.2
    y0 = 2.25
    yield 'limestone', block(-hw - 0.65, hw + 0.65, 0.0, y0, -hd - 0.65, hd + 0.65)
    yield 'limestoneLight', block(-hw - 0.80, hw + 0.80, y0 - 0.25, y0 + 0.08, -hd - 0.80, hd + 0.80)
    # Stone parapet rail along front terrace & Iconic Carved Dragon-Pillar (Ryuchu) Grand Entrance Staircase!
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 4.2, sx * (hw + 0.55)])
        yield 'limestoneLight', block(x0, x1, y0, y0 + 0.95, -hd - 0.72, -hd - 0.42)
    # Central imperial dragon-ramp & flanking twin stone staircases (z = -12.2 .. -8.6)!
    for k in range(7):
        yk0, yk1 = k * (y0 / 7.0), (k + 1) * (y0 / 7.0)
        zk = -12.1 + k * 0.48
        yield ('limestoneLight' if k % 2 == 0 else 'limestone'), block(-4.1, 4.1, yk0, yk1, zk, -hd - 0.60)
    # Four sculpted coral-stone Great Dragon Pillars (O-Ryuchu) guarding the royal staircase!
    for dx in (-4.15, -1.55, 1.55, 4.15):
        yield 'limestoneLight', block(dx - 0.36, dx + 0.36, 0.0, y0 + 1.25, -12.2, -11.4)
        yield 'gold', cylinder_y(0.32, y0 + 1.25, y0 + 2.45, x=dx, z=-11.8, sections=8)
        yield 'limestoneLight', _beam_between([dx, 0.95, -11.8], [dx, y0 + 0.95, -hd - 0.6], 0.45, 0.65)

    # 2. TWO-STORY VERMILION-AND-GOLD SEIDEN PALACE HALL (Story 1: y=2.25..7.45, Story 2: y=7.45..12.15)!
    y1 = 7.45
    y2 = 12.15
    yield 'floor', block(-hw, hw, y0, y0 + 0.20, -hd, hd)
    col_xs = np.linspace(-12.6, 12.6, 9)
    col_zs = (-hd + 0.4, -3.6, 3.6, hd - 0.4)
    # Story 1 vermilion colonnade, gilded frieze panels & wooden louvered panels!
    for cx in col_xs:
        for cz in col_zs:
            yield 'limestoneLight', cylinder_y(0.34, y0 + 0.20, y0 + 0.45, x=cx, z=cz, sections=10)
            yield 'column', cylinder_y(0.25, y0 + 0.45, y1, x=cx, z=cz, sections=10)
            # Ryukyu stepped bracket cluster under lower eave!
            yield 'masu', block(cx - 0.30, cx + 0.30, y1, y1 + 0.24, cz - 0.30, cz + 0.30)
            yield 'hijiki', block(cx - 0.68, cx + 0.68, y1 + 0.24, y1 + 0.48, cz - 0.22, cz + 0.22)
    # Longitudinal vermilion-and-gold fascia & front gilded cloud-scroll lintels
    for cz in col_zs:
        yield 'keta', block(-hw, hw, y1 - 0.25, y1 + 0.16, cz - 0.20, cz + 0.20)
        yield 'gold', block(-hw, hw, y1 - 0.48, y1 - 0.25, cz - 0.22, cz + 0.22)
    # Vermilion rear/side enclosure walls & dark lattice palace bay shutters on Story 1!
    yield 'vermilionDark', block(-hw, hw, y0 + 0.20, y1 - 0.45, hd - 0.45, hd - 0.20)
    for sx in (-1, 1):
        yield 'vermilionDark', block(sx * (hw - 0.45) - 0.14, sx * (hw - 0.45) + 0.14, y0 + 0.20, y1 - 0.45, -hd + 0.4, hd - 0.4)
    for i in range(len(col_xs) - 1):
        xa, xb = col_xs[i] + 0.25, col_xs[i + 1] - 0.25
        if 3 <= i <= 4:
            continue  # Wide open royal central portal into the Usasu Throne Hall!
        yield 'vermilionDark', block(xa, xb, y0 + 0.20, y1 - 1.35, -hd + 0.30, -hd + 0.48)
        yield 'gold', block(xa + 0.15, xb - 0.15, y1 - 1.35, y1 - 0.48, -hd + 0.26, -hd + 0.50)

    # Story 2 Upper Imperial Gallery (stepped gently inward: hw2=11.4, hd2=6.4, y=7.45..12.15)!
    # Split mezzanine wings around x = +/- 4.2 to leave the central royal Usasu throne atrium double-height!
    hw2, hd2 = 11.4, 6.4
    yield 'floor', block(-hw2, -4.2, y1 + 0.25, y1 + 0.48, -hd2, hd2)
    yield 'floor', block( 4.2,  hw2, y1 + 0.25, y1 + 0.48, -hd2, hd2)
    yield 'floor', block(-4.2,  4.2, y1 + 0.25, y1 + 0.48, -hd2, -0.5)
    # Open mezzanine gallery opening over the double-height central Usasu throne chamber!
    col2_xs = np.linspace(-10.8, 10.8, 7)
    for cx in col2_xs:
        for sz in (-1, 1):
            cz = sz * hd2
            yield 'column', cylinder_y(0.22, y1 + 0.48, y2, x=cx, z=cz, sections=10)
            yield 'masu', block(cx - 0.28, cx + 0.28, y2, y2 + 0.24, cz - 0.28, cz + 0.28)
            yield 'hijiki', block(cx - 0.65, cx + 0.65, y2 + 0.24, y2 + 0.46, cz - 0.20, cz + 0.20)
            yield 'hijiki', block(cx - 0.20, cx + 0.20, y2 + 0.24, y2 + 0.46, cz - 0.72, cz + 0.72)
        # Heavy interior roof tie-beams spanning across the upper gallery!
        yield 'keta', block(cx - 0.16, cx + 0.16, y2 + 0.46, y2 + 0.85, -hd2, hd2)
        yield 'column', block(cx - 0.14, cx + 0.14, y2 + 0.85, 16.5, -0.14, 0.14)
    # Story 2 vermilion-and-gold enclosing walls & gilded front royal viewing balcony!
    yield 'vermilionDark', block(-hw2, hw2, y1 + 0.48, y2 - 0.35, hd2 - 0.16, hd2 + 0.14)
    for sx in (-1, 1):
        yield 'vermilionDark', block(sx * hw2 - 0.16, sx * hw2 + 0.16, y1 + 0.48, y2 - 0.35, -hd2, hd2)
        yield 'gold', block(sx * hw2 - 0.20, sx * hw2 + 0.20, y2 - 0.55, y2 - 0.25, -hd2, hd2)
    yield 'vermilion', block(-hw2, hw2, y1 + 0.48, y2 - 0.35, -hd2 - 0.10, -hd2 + 0.14)
    yield 'gold', block(-hw2 - 0.15, hw2 + 0.15, y2 - 0.55, y2 - 0.22, -hd2 - 0.16, -hd2 + 0.16)
    # Central Story 2 Golden Imperial Dragon Plaque (Chuzan Seido) & Flanking Windows!
    yield 'gold', block(-2.6, 2.6, y1 + 2.4, y2 - 0.6, -hd2 - 0.24, -hd2 - 0.08)
    for wx in (-7.2, -3.6, 3.6, 7.2):
        yield 'gold', block(wx - 0.95, wx + 0.95, y1 + 1.45, y2 - 1.15, -hd2 - 0.18, -hd2 - 0.06)

    # 3. GLORIOUS INTERIOR CRIMSON-AND-GOLD RYUKYU ROYAL THRONE HALL (USASU)!
    yield 'vermilion', block(-4.2, 4.2, y0 + 0.20, y0 + 1.25, 0.45, 5.25)
    yield 'gold', block(-3.6, 3.6, y0 + 1.25, y0 + 1.65, 0.85, 4.85)
    # Four gilded dragon throne canopy columns + towering crimson-and-gold tiered royal baldachin!
    for tx in (-2.4, 2.4):
        for tz in (1.45, 4.25):
            yield 'gold', cylinder_y(0.18, y0 + 1.65, y0 + 5.65, x=tx, z=tz, sections=10)
    # Carved Royal Ryukyu King's Chair (Usasu) & Golden Folding Screen!
    yield 'vermilionDark', block(-1.15, 1.15, y0 + 1.65, y0 + 3.45, 2.45, 3.45)
    yield 'gold', block(-1.25, 1.25, y0 + 2.95, y0 + 3.85, 3.35, 3.58)
    yield 'gold', block(-2.85, 2.85, y0 + 5.45, y0 + 6.15, 1.25, 4.55)
    yield 'vermilion', block(-2.45, 2.45, y0 + 6.15, y0 + 6.75, 1.55, 4.25)


def _akagawara_red_tile_roofs_and_karahafu():
    """Okinawan red-terracotta-and-white-mortar tubular tile roofs (akagawara), golden karahafu & dragon finials!"""
    # 1. LOWER STORY SWEEPING OKINAWAN RED-TILE SKIRT ROOF (y = 7.35 .. 9.15 m, all 4 sides!)
    hw1_out, hd1_out = 16.4, 10.6
    hw1_in, hd1_in = 11.2, 6.2
    y_e1, y_t1 = 7.25, 9.25
    for along_x, d0, d1, s0, s1, n_u in (
        (True,  -hd1_out, -hd1_in, hw1_out, hw1_in, 24),
        (True,   hd1_out,  hd1_in, hw1_out, hw1_in, 24),
        (False, -hw1_out, -hw1_in, hd1_out, hd1_in, 16),
        (False,  hw1_out,  hw1_in, hd1_out, hd1_in, 16),
    ):
        for j in range(5):
            t = (j + _W) / 5.0
            dv = d0 + (d1 - d0) * t
            hs = s0 + (s1 - s0) * t
            yv = y_e1 + (y_t1 - y_e1) * (0.45 * t + 0.55 * t * t) + 0.22 * ((1.0 - t) ** 2.4) + 0.16 * _V
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                # Authentic Okinawan Akagawara stripes: red terracotta tiles alternating with crisp white lime mortar!
                role = 'akagawara' if i % 2 == 0 else 'akagawaraDark'
                if along_x:
                    yield role, hex_solid(np.column_stack((u * hs, yv, dv)))
                else:
                    yield role, hex_solid(np.column_stack((dv, yv, u * hs)))

    # 2. ICONIC CENTRAL UNDULATING KARAHAFU ROYAL ENTRANCE GABLE CANOPY (x = -4.8..4.8, z = -11.4..-7.2, y = 7.4..10.6 m!)
    for i in range(12):
        u0 = 2.0 * (i / 12.0) - 1.0
        u1 = 2.0 * ((i + 1) / 12.0) - 1.0
        u_v = u0 + (u1 - u0) * _U
        # Classic S-curved cusped Karahafu profile anchored deeply back into the lower skirt roof!
        y_k = 7.75 + 2.45 * (np.cos(u_v * pi * 0.5) ** 1.65)
        xv = 4.95 * u_v
        zv = -11.45 + 5.65 * _W
        yield ('akagawara' if i % 2 == 0 else 'akagawaraDark'), hex_solid(np.column_stack((xv, y_k + 0.18 * _V, zv)))
        # Gleaming golden front Karahafu verge scroll & tympanum medallion!
        yield 'gold', hex_solid(np.column_stack((xv, y_k - 0.14 + 0.26 * _V, -11.55 + 0.18 * _W)))
    # Carved crimson-and-gold tympanum fill inside the sweeping Karahafu arch!
    for k in range(5):
        f0, f1 = k / 5.0, (k + 1) / 5.0
        ya, yb = 7.65 + 2.15 * f0, 7.65 + 2.15 * f1
        hw_k = max(0.35, 3.65 * (1.0 - f0 ** 1.3))
        yield ('vermilion' if k % 2 == 0 else 'gold'), block(-hw_k, hw_k, ya, yb, -11.35, -11.10)

    # 3. GRAND UPPER DOUBLE-EAVED IRIMOYA AKAGAWARA RED-TILE SUMMIT ROOF (y = 12.2 .. 17.5 m) & GOLDEN DRAGON FINIALS!
    hw2_out, hd2_out = 14.4, 8.95
    hw2_gable = 8.65
    y_e2, y_r2 = 12.15, 17.35
    # Front (-Z) & Rear (+Z) sweeping red-tile slopes (10 courses x 24 bays x 2 sides!)
    for sz in (-1, 1):
        for j in range(10):
            t = (j + _W) / 10.0
            zv = sz * (hd2_out * (1.0 - t) + 0.18 * t)
            yv = y_e2 + (y_r2 - y_e2) * (0.44 * t + 0.56 * t * t) + 0.25 * ((1.0 - t) ** 2.4) + 0.18 * _V
            hip_f = np.minimum(1.0, t / 0.45)
            hw_t = hw2_out * (1.0 - hip_f) + hw2_gable * hip_f
            for i in range(24):
                u = 2.0 * (i + _U) / 24.0 - 1.0
                yield ('akagawara' if i % 2 == 0 else 'akagawaraDark'), hex_solid(np.column_stack((u * hw_t, yv, zv)))
    # Left (-X) & Right (+X) lower hip skirts + Crimson-and-Gold Upper Irimoya End Gables!
    for sx in (-1, 1):
        for j in range(5):
            t = 0.45 * (j + _W) / 5.0
            frac = t / 0.45
            xv = sx * (hw2_out * (1.0 - frac) + hw2_gable * frac)
            yv = y_e2 + (y_r2 - y_e2) * (0.44 * t + 0.56 * t * t) + 0.25 * ((1.0 - t) ** 2.4) + 0.18 * _V
            hd_t = hd2_out * (1.0 - t) + 0.18 * t
            for i in range(10):
                u = 2.0 * (i + _U) / 10.0 - 1.0
                yield ('akagawara' if i % 2 == 0 else 'akagawaraDark'), hex_solid(np.column_stack((xv, yv, u * hd_t)))
        # Vermilion-and-gold triangular irimoya end-gable infill!
        gx = sx * (hw2_gable - 0.16)
        for k in range(5):
            f0, f1 = 0.45 + 0.55 * (k / 5.0), 0.45 + 0.55 * ((k + 1) / 5.0)
            ya = y_e2 + (y_r2 - y_e2) * (0.44 * f0 + 0.56 * f0 * f0)
            yb = y_e2 + (y_r2 - y_e2) * (0.44 * f1 + 0.56 * f1 * f1)
            hz_g = max(0.24, hd2_out * (1.0 - f1))
            yield ('vermilion' if k % 2 == 0 else 'gold'), block(gx - 0.16, gx + 0.16, ya, yb, -hz_g, hz_g)

    # White-Mortar & Red-Tile Imperial Main Ridge + Twin Gleaming Golden Dragon-Head Finials (Ryuto) + Central Pearl!
    yield 'unaWhite', block(-hw2_gable - 0.35, hw2_gable + 0.35, y_r2 + 0.12, y_r2 + 0.85, -0.44, 0.44)
    yield 'akagawaraDark', block(-hw2_gable - 0.40, hw2_gable + 0.40, y_r2 + 0.78, y_r2 + 1.05, -0.48, 0.48)
    for sx in (-1, 1):
        yield 'gold', block(sx * (hw2_gable - 0.15) - 0.45, sx * (hw2_gable - 0.15) + 0.45, y_r2 + 0.95, y_r2 + 2.35, -0.30, 0.30)
        yield 'gold', block(sx * (hw2_gable + 0.25) - 0.26, sx * (hw2_gable + 0.25) + 0.26, y_r2 + 1.55, y_r2 + 2.75, -0.24, 0.24)
    # Central Sacred Flaming Golden Pearl (Kaen Hoju) crowning the palace ridge center!
    yield 'gold', cylinder_y(0.45, y_r2 + 1.05, y_r2 + 2.15, x=0.0, z=0.0, sections=10)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Okinawa Shuri Castle Seiden Palace."""
    yield from _gusuku_plinth_vermilion_palace_and_usasu_throne()
    yield from _akagawara_red_tile_roofs_and_karahafu()
