"""The Parthenon of Athens Octastyle Doric Marble Temple (Acropolis, 447-432 BCE).

Y-up, metres. Longitudinal temple axis along X (West Opisthodomos -X to East
Pronaos & Athena Parthenos sanctuary +X). Features the exact canonical 8 x 17
octastyle peripteral fluted Doric colonnade (46 outer + 12 prostyle columns),
3-stepped Pentelic marble crepidoma, complete Doric frieze of triglyphs and
metopes, sculpted pediments, marble-tiled roof, two-tier interior U-colonnade,
colossal chryselephantine Athena Parthenos statue, and 4-Ionic-column treasury.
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

STYLOBATE_Y = 1.8
STYLOBATE_HX = 34.75   # 69.5 m long
STYLOBATE_HZ = 15.45   # 30.9 m wide
COL_H = 10.43
ENT_Y0 = STYLOBATE_Y + COL_H  # 12.23 m
CORNICE_Y = 15.45
PEDIMENT_PEAK_Y = 19.65
N_FRONT_COLS = 8
N_FLANK_COLS = 17


def doric_column(x, z, y0, h, r_bot, *, flutes=20, shaft_role='marble'):
    """Classical 20-flute Greek Doric column (no base, tapered fluted shaft, echinus & square abacus)."""
    r_top = r_bot * 0.78
    cap_h = r_bot * 0.92
    y_neck = y0 + h - cap_h
    # Core shaft cleanly recessed inside the 20 projecting Doric flute arrises (zero z-fighting!)
    yield shaft_role, cylinder_y(r_bot * 0.87, y0, y_neck, x, z, sections=20, r_top=r_top * 0.87)
    for k in range(flutes):
        a0 = k * tau / flutes
        a1 = a0 + 0.45 * (tau / flutes)
        yield 'marble_bright', ring_wedge(
            r_bot * 0.89, r_bot * 1.00, y0 + 0.02, y_neck - 0.02, a0, a1,
            cx=x, cz=z, r_top_shift=-(r_bot - r_top) * 0.96
        )
    # Hypotrachelion necking rings + flaring curved echinus cushion + square abacus block
    y_ech1 = y0 + h - cap_h * 0.44
    yield 'marble_bright', cylinder_y(r_top * 0.96, y_neck, y_ech1, x, z, sections=16, r_top=r_bot * 1.12)
    ab = r_bot * 1.14
    yield 'marble_bright', block(x - ab, x + ab, y_ech1, y0 + h, z - ab, z + ab)


def _acropolis_and_crepidoma():
    """Rough-hewn Acropolis limestone shelf and 3-stepped Pentelic marble crepidoma stylobate."""
    # Stepped Acropolis limestone bedrock platform beneath the temple (y = -2.6..0.0)
    yield 'bedrock_dark', block(-42.0, 42.0, -2.6, -1.2, -23.0, 23.0)
    yield 'bedrock', block(-39.5, 39.5, -1.2, 0.0, -20.2, 20.2)

    # Three-stepped Pentelic marble Crepidoma (euthynteria + 2 steps + stylobate deck, y = 0.0..1.8)
    for step in range(3):
        pad = (2 - step) * 0.72
        ya = step * 0.60
        yb = ya + 0.60
        role = 'marble_warm' if step < 2 else 'marble_bright'
        yield role, block(-STYLOBATE_HX - pad, STYLOBATE_HX + pad, ya, yb,
                          -STYLOBATE_HZ - pad, STYLOBATE_HZ + pad)
    # Dressed Pentelic marble stylobate paving slab grid across the peristyle walkway
    pxs = np.linspace(-STYLOBATE_HX + 0.5, STYLOBATE_HX - 0.5, 19)
    pzs = np.linspace(-STYLOBATE_HZ + 0.5, STYLOBATE_HZ - 0.5, 11)
    for ix in range(len(pxs) - 1):
        for iz in range(len(pzs) - 1):
            xm = 0.5 * (pxs[ix] + pxs[ix + 1])
            zm = 0.5 * (pzs[iz] + pzs[iz + 1])
            if abs(xm) < 25.0 and abs(zm) < 9.4:
                continue  # covered by raised cella podium
            yield 'marble_bright' if (ix + iz) % 2 == 0 else 'marble', block(
                float(pxs[ix]) + 0.03, float(pxs[ix + 1]) - 0.03,
                STYLOBATE_Y, STYLOBATE_Y + 0.06,
                float(pzs[iz]) + 0.03, float(pzs[iz + 1]) - 0.03,
            )
    # Intermediate marble steps centered on East (+X) and West (-X) approaches
    for sx in (-1, 1):
        for s in range(6):
            ya = s * 0.30
            x0, x1 = (STYLOBATE_HX + 1.4 - s * 0.25, STYLOBATE_HX + 2.2 - s * 0.25) if sx > 0 else (
                -STYLOBATE_HX - 2.2 + s * 0.25, -STYLOBATE_HX - 1.4 + s * 0.25
            )
            yield 'marble_bright', block(x0, x1, ya, ya + 0.30, -3.4, 3.4)


def _octastyle_peristyle_and_entablature():
    """Exact 8 x 17 octastyle peripteral Doric colonnade (46 columns), triglyph-metope frieze & sculpted pediments."""
    x_col = STYLOBATE_HX - 1.35  # 33.40 m
    z_col = STYLOBATE_HZ - 1.35  # 14.10 m
    xs = np.linspace(-x_col, x_col, N_FLANK_COLS)
    zs = np.linspace(-z_col, z_col, N_FRONT_COLS)

    # 1. Exact 46 Outer Peripteral 20-Flute Doric Columns (17 North + 17 South + 6 inner East + 6 inner West)
    for cx in xs:
        yield from doric_column(float(cx), -z_col, STYLOBATE_Y, COL_H, 0.94, flutes=20)
        yield from doric_column(float(cx), z_col, STYLOBATE_Y, COL_H, 0.94, flutes=20)
    for cz in zs[1:-1]:
        yield from doric_column(-x_col, float(cz), STYLOBATE_Y, COL_H, 0.94, flutes=20)
        yield from doric_column(x_col, float(cz), STYLOBATE_Y, COL_H, 0.94, flutes=20)

    # 2. Continuous Doric Entablature: Architrave (y=12.23..13.55), Triglyph-Metope Frieze (13.55..14.88), Cornice (14.88..15.52)
    y_arch1 = ENT_Y0 + 1.32
    y_frieze1 = y_arch1 + 1.32
    y_corn1 = CORNICE_Y + 0.12

    # Four-sided continuous marble architrave + taenia molding + cornice ring
    for sz in (-1, 1):
        za, zb = (z_col - 0.88, z_col + 0.88) if sz > 0 else (-z_col - 0.88, -z_col + 0.88)
        yield 'marble', block(-x_col - 0.92, x_col + 0.92, ENT_Y0, y_arch1, za, zb)
        yield 'marble_bright', block(-x_col - 1.05, x_col + 1.05, y_arch1 - 0.16, y_arch1, za - 0.14, zb + 0.14)
        yield 'marble_warm', block(-x_col - 0.85, x_col + 0.85, y_arch1, y_frieze1, za + 0.05, zb - 0.05)
        yield 'marble_bright', block(-x_col - 1.35, x_col + 1.35, y_frieze1, y_corn1, za - 0.55, zb + 0.55)
    for sx in (-1, 1):
        xa, xb = (x_col - 0.88, x_col + 0.88) if sx > 0 else (-x_col - 0.88, -x_col + 0.88)
        yield 'marble', block(xa, xb, ENT_Y0, y_arch1, -z_col + 0.88, z_col - 0.88)
        yield 'marble_bright', block(xa - 0.14, xb + 0.14, y_arch1 - 0.16, y_arch1, -z_col + 0.88, z_col - 0.88)
        yield 'marble_warm', block(xa + 0.05, xb - 0.05, y_arch1, y_frieze1, -z_col + 0.88, z_col - 0.88)
        yield 'marble_bright', block(xa - 0.55, xb + 0.55, y_frieze1, y_corn1, -z_col - 1.35, z_col + 1.35)

    # AUTHENTIC DORIC FRIEZE: 33 Triglyphs + 33 Mutule soffit blocks along each flank, 15 along East/West!
    tx_flank = np.linspace(-x_col, x_col, 33)
    for sz in (-1, 1):
        z_face = sz * (z_col + 0.88)
        za, zb = (z_face - 0.05, z_face + 0.22) if sz > 0 else (z_face - 0.22, z_face + 0.05)
        ma_mut, mb_mut = (z_face + 0.05, z_face + 0.50) if sz > 0 else (z_face - 0.50, z_face - 0.05)
        for tx in tx_flank:
            x = float(tx)
            for dx_g in (-0.26, 0.0, 0.26):
                yield 'triglyph', block(x + dx_g - 0.09, x + dx_g + 0.09, y_arch1, y_frieze1, za, zb)
            # Projecting Doric mutule soffit block under the geison cornice
            yield 'marble_bright', block(x - 0.36, x + 0.36, y_frieze1 - 0.14, y_frieze1 + 0.02, ma_mut, mb_mut)
        for k in range(len(tx_flank) - 1):
            mx = 0.5 * float(tx_flank[k] + tx_flank[k + 1])
            ma, mb = (z_face - 0.02, z_face + 0.12) if sz > 0 else (z_face - 0.12, z_face + 0.02)
            yield 'metope', block(mx - 0.45, mx + 0.45, y_arch1 + 0.16, y_frieze1 - 0.14, ma, mb)

    tz_front = np.linspace(-z_col, z_col, 15)
    for sx in (-1, 1):
        x_face = sx * (x_col + 0.88)
        xa, xb = (x_face - 0.05, x_face + 0.22) if sx > 0 else (x_face - 0.22, x_face + 0.05)
        ma_mut, mb_mut = (x_face + 0.05, x_face + 0.50) if sx > 0 else (x_face - 0.50, x_face - 0.05)
        for tz in tz_front:
            z = float(tz)
            for dz_g in (-0.26, 0.0, 0.26):
                yield 'triglyph', block(xa, xb, y_arch1, y_frieze1, z + dz_g - 0.09, z + dz_g + 0.09)
            yield 'marble_bright', block(ma_mut, mb_mut, y_frieze1 - 0.14, y_frieze1 + 0.02, z - 0.36, z + 0.36)
        for k in range(len(tz_front) - 1):
            mz = 0.5 * float(tz_front[k] + tz_front[k + 1])
            ma, mb = (x_face - 0.02, x_face + 0.12) if sx > 0 else (x_face - 0.12, x_face + 0.02)
            yield 'metope', block(ma, mb, y_arch1 + 0.16, y_frieze1 - 0.14, mz - 0.45, mz + 0.45)

    # 3. Sculpted Classical East & West Pediments (y = 15.57..19.65) & Ribbed Pentelic Marble Roof!
    # Raking triangular pediment wings on both East (+X) and West (-X) fronts!
    half_ped = z_col + 1.45  # 15.55 m
    n_pseg = 12
    dz_p = half_ped / n_pseg
    for sx in (-1, 1):
        x_back = sx * (x_col + 0.2)
        x_front = sx * (x_col + 1.38)
        xa_t, xb_t = min(x_back, x_back + sx * 0.45), max(x_back, x_back + sx * 0.45)
        xa_c, xb_c = min(x_back, x_front), max(x_back, x_front)
        for side in (-1, 1):
            for i in range(n_pseg):
                if side > 0:
                    za, zb = i * dz_p, (i + 1) * dz_p
                    f0, f1 = 1.0 - i / n_pseg, 1.0 - (i + 1) / n_pseg
                else:
                    za, zb = -(i + 1) * dz_p, -i * dz_p
                    f0, f1 = 1.0 - (i + 1) / n_pseg, 1.0 - i / n_pseg
                ya = y_corn1 + (PEDIMENT_PEAK_Y - y_corn1) * f0
                yb = y_corn1 + (PEDIMENT_PEAK_Y - y_corn1) * f1
                yt = ya + (yb - ya) * _W
                # Recessed marble tympanum triangle
                yield 'marble_warm', hex_solid(np.column_stack((
                    xa_t + (xb_t - xa_t) * _U,
                    y_corn1 + np.maximum(0.08, yt - y_corn1) * _V,
                    za + (zb - za) * _W,
                )))
                # Projecting raking marble pediment geison cornice
                yield 'marble_bright', hex_solid(np.column_stack((
                    xa_c + (xb_c - xa_c) * _U,
                    yt + 0.56 * _V,
                    za + (zb - za) * _W,
                )))
        # Sculpted Pediment Marble Statues standing inside the recessed pediment shelf (Birth of Athena / Contest)!
        for kz, h_fig in [(-9.5, 1.25), (-6.2, 2.05), (-3.0, 2.85), (0.0, 3.35), (3.0, 2.85), (6.2, 2.05), (9.5, 1.25)]:
            xf = sx * (x_col + 0.78)
            yield 'sculpture', block(xf - 0.34, xf + 0.34, y_corn1, y_corn1 + h_fig, kz - 0.52, kz + 0.52)
        # Crown floral apex acroterion & corner acroteria
        xf_ac = sx * (x_col + 0.95)
        yield 'sculpture', block(xf_ac - 0.35, xf_ac + 0.35, PEDIMENT_PEAK_Y + 0.45, PEDIMENT_PEAK_Y + 1.85, -0.75, 0.75)

    # Ribbed Pentelic Marble-Tile Gable Roof spanning cleanly between East & West pediments (x = -33.6..+33.6)!
    n_roof_bays = 24
    rx_edges = np.linspace(-x_col - 0.35, x_col + 0.35, n_roof_bays + 1)
    for k in range(n_roof_bays):
        xa, xb = float(rx_edges[k]), float(rx_edges[k + 1])
        for side in (-1, 1):
            za, zb = (0.0, half_ped) if side > 0 else (-half_ped, 0.0)
            y_sl = (PEDIMENT_PEAK_Y - (PEDIMENT_PEAK_Y - y_corn1) * _W) if side > 0 else (
                y_corn1 + (PEDIMENT_PEAK_Y - y_corn1) * _W
            )
            # Marble pan-tile deck
            yield 'roof_tile', hex_solid(np.column_stack((xa + (xb - xa) * _U, y_sl + 0.34 * _V, za + (zb - za) * _W)))
            # Projecting raised marble cover-tile rib (imbrex) at every joint!
            yield 'roof_rib', hex_solid(np.column_stack((xa + 0.24 * _U, y_sl + 0.32 + 0.20 * _V, za + (zb - za) * _W)))
    yield 'roof_rib', block(-x_col - 0.45, x_col + 0.45, PEDIMENT_PEAK_Y + 0.28, PEDIMENT_PEAK_Y + 0.68, -0.35, 0.35)


def _cella_athena_and_treasury():
    """Dual-chamber Pentelic marble Cella: East Naos with 2-tier U-colonnade & gold Athena Parthenos + West Ionic Treasury."""
    y0 = STYLOBATE_Y  # 1.8
    # Cella sits on a raised 2-step inner podium (x = -25.2..+25.2, z = -9.6..+9.6)
    cx0, cx1 = -25.2, 25.2
    cz = 9.6
    y_fl = y0 + 0.52  # 2.32
    y_wall_top = ENT_Y0 + 1.25  # 13.48

    yield 'marble_bright', block(cx0, cx1, y0, y_fl, -cz, cz)

    # 1. East Pronaos & West Opisthodomos Prostyle Hexastyle Doric Porches (6 columns each = 12 inner columns!)
    p_zs = np.linspace(-8.2, 8.2, 6)
    for cz_p in p_zs:
        yield from doric_column(24.4, float(cz_p), y_fl, COL_H - 0.52, 0.78, flutes=16)
        yield from doric_column(-24.4, float(cz_p), y_fl, COL_H - 0.52, 0.78, flutes=16)

    # 2. Solid Dressed-Marble Cella Enclosure Walls (x = -20.2..+20.2, z = ±9.4)
    # Partition wall at x = -7.6 divides East Naos (Athena sanctuary) from West Parthenon Treasury!
    wall_t = 1.15
    for sz in (-1, 1):
        za, zb = (cz - wall_t, cz) if sz > 0 else (-cz, -cz + wall_t)
        # Coursed ashlar cella flank walls (8 horizontal marble courses x 8 ashlar blocks + Panathenaic frieze!)
        for c in range(8):
            ya = y_fl + c * ((y_wall_top - y_fl) / 8)
            yb = y_fl + (c + 1) * ((y_wall_top - y_fl) / 8)
            for ix in range(8):
                xa = -20.2 + ix * (40.4 / 8)
                xb = xa + (40.4 / 8)
                yield 'marble' if (c + ix) % 2 == 0 else 'marble_warm', block(xa, xb, ya, yb, za, zb)
        # Continuous Panathenaic carved relief frieze crowning the outer cella wall!
        fz0, fz1 = (cz, cz + 0.14) if sz > 0 else (-cz - 0.14, -cz)
        for ix in range(16):
            xa = -20.0 + ix * 2.5
            yield 'sculpture', block(xa + 0.06, xa + 2.44, y_wall_top - 1.15, y_wall_top - 0.15, fz0, fz1)
    # Partition wall between Naos and Treasury (x = -8.2..-7.0)
    yield 'marble', block(-8.2, -7.0, y_fl, y_wall_top, -cz + wall_t, cz - wall_t)
    # East Naos & West Treasury doorway end walls (leaving wide 5.0 m bronze temple portals open!)
    for ex in (-20.2, 19.05):
        yield 'marble', block(ex, ex + wall_t, y_fl, y_wall_top, -cz + wall_t, -2.5)
        yield 'marble', block(ex, ex + wall_t, y_fl, y_wall_top, 2.5, cz - wall_t)
        yield 'marble_bright', block(ex, ex + wall_t, y_fl + 7.6, y_wall_top, -2.6, 2.6)

    # 3. EAST NAOS SANCTUARY: Two-Tier U-Shaped Interior Doric Colonnade + Colossal Gold & Ivory ATHENA PARTHENOS!
    # Lower tier (y = 2.32..8.2) + architrave (8.2..8.85) + Upper tier (8.85..13.2) wrapping North, South, & West of Athena!
    col_xs_naos = np.linspace(-4.2, 16.2, 8)
    for cx_n in col_xs_naos:
        for sz in (-1, 1):
            yield from doric_column(float(cx_n), sz * 5.2, y_fl, 5.85, 0.44, flutes=16)
            yield from doric_column(float(cx_n), sz * 5.2, y_fl + 6.45, 4.4, 0.32, flutes=16)
    # West cross-return of U-colonnade behind Athena (x = -4.2, z = -2.6, 0, +2.6)
    for cz_n in (-2.6, 0.0, 2.6):
        yield from doric_column(-4.2, cz_n, y_fl, 5.85, 0.44, flutes=16)
        yield from doric_column(-4.2, cz_n, y_fl + 6.45, 4.4, 0.32, flutes=16)
    # Continuous U-shaped interior marble architrave separating lower & upper colonnade tiers
    for sz in (-1, 1):
        yield 'marble_bright', block(-4.7, 16.8, y_fl + 5.85, y_fl + 6.45, sz * 5.2 - 0.52, sz * 5.2 + 0.52)
    yield 'marble_bright', block(-4.7, -3.7, y_fl + 5.85, y_fl + 6.45, -5.7, 5.7)

    # Shallow obsidian-marble oil reflecting pool in front of Athena (x = 4.5..13.5, z = -3.4..+3.4)
    yield 'pool_dark', block(4.5, 13.5, y_fl, y_fl + 0.14, -3.4, 3.4)

    # COLOSSAL 11.5-METRE CHRYSELEPHANTINE (GOLD & IVORY) STATUE OF ATHENA PARTHENOS at (x = 1.6, z = 0.0)!
    ax = 1.6
    # Sculpted dark-marble & relief pedestal (y = 2.32..3.85)
    yield 'marble_warm', block(ax - 2.1, ax + 2.1, y_fl, y_fl + 1.55, -2.6, 2.6)
    yield 'gold', block(ax - 2.15, ax + 2.15, y_fl + 0.4, y_fl + 1.25, -2.65, 2.65)
    # Draped golden peplos skirt & torso (y = 3.85..10.4)
    yield 'gold', cylinder_y(1.25, y_fl + 1.55, y_fl + 6.4, ax, 0.0, sections=14, r_top=0.95)
    yield 'gold', cylinder_y(1.10, y_fl + 6.4, y_fl + 8.3, ax, 0.0, sections=12, r_top=0.82)
    # Ivory face, neck & arms + Triple-Crested Golden Attic Helmet (y = 10.6..13.4)!
    yield 'ivory', cylinder_y(0.55, y_fl + 8.3, y_fl + 9.55, ax, 0.0, sections=12, r_top=0.52)
    yield 'gold', cylinder_y(0.62, y_fl + 9.45, y_fl + 10.45, ax, 0.0, sections=12, r_top=0.35)
    yield 'gold', block(ax - 0.55, ax + 0.55, y_fl + 10.35, y_fl + 11.15, -0.18, 0.18)  # helmet crest
    # Outstretched right arm holding golden Winged Nike & left hand resting on great circular golden shield!
    yield 'ivory', block(ax + 0.6, ax + 2.4, y_fl + 7.2, y_fl + 7.7, -1.35, -0.85)
    yield 'gold', cylinder_y(0.28, y_fl + 7.7, y_fl + 9.1, ax + 2.2, -1.1, sections=10, r_top=0.14)  # Nike!
    yield 'gold', cylinder_y(1.65, y_fl + 1.55, y_fl + 5.2, ax + 0.2, 1.85, sections=16, r_top=1.65)  # Aegis shield!

    # 4. WEST PARTHENON TREASURY ROOM: Four Towering Slender Ionic Marble Columns (x = -14.2 ± 2.4, z = ±3.2)!
    for sx in (-1, 1):
        for sz in (-1, 1):
            tx, tz = -14.1 + sx * 2.6, sz * 3.1
            yield 'marble_bright', cylinder_y(0.68, y_fl, y_fl + 0.45, tx, tz, sections=12)
            yield 'marble', cylinder_y(0.48, y_fl + 0.45, y_wall_top - 0.85, tx, tz, sections=16, r_top=0.42)
            # Ionic volute scroll capital
            yield 'marble_bright', block(tx - 0.68, tx + 0.68, y_wall_top - 0.85, y_wall_top - 0.35, tz - 0.48, tz + 0.48)
            yield 'marble_bright', cylinder_y(0.28, y_wall_top - 0.85, y_wall_top - 0.35, tx - 0.55, tz, sections=10)
            yield 'marble_bright', cylinder_y(0.28, y_wall_top - 0.85, y_wall_top - 0.35, tx + 0.55, tz, sections=10)


def members():
    """Yield watertight (role, Trimesh) Pentelic marble & gold members of the Parthenon."""
    yield from _acropolis_and_crepidoma()
    yield from _octastyle_peristyle_and_entablature()
    yield from _cella_athena_and_treasury()
