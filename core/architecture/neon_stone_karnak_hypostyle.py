"""Great Hypostyle Hall of Karnak (Thebes, New Kingdom Egypt, c. 1290 BCE).

Y-up, metres. Longitudinal processional axis along X (West Second Pylon & twin
pink-granite obelisks at -X marching east toward Third Pylon at +X). Features
12 colossal 21 m central-nave open-papyrus-capital columns, iconic stone-grille
clerestory windows lighting the central nave above the side roofs, 84 flanking
14.5 m closed-papyrus-bud columns (96 columns total) built in coursed stone drums,
monolithic architraves, and battered sandstone pylons with cavetto cornices.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
)

NAVE_COL_H = 21.0
SIDE_COL_H = 14.2
CLERESTORY_Y0 = 15.2
CLERESTORY_Y1 = 20.6
N_NAVE_COLS = 12   # 2 rows x 6 colossal open-papyrus columns
N_SIDE_COLS = 84   # 2 wings x 6 rows x 7 columns of closed-papyrus-bud columns


def open_papyrus_column(x, z, y0=0.0, h=NAVE_COL_H, r=1.55):
    """Colossal 21 m Karnak central-nave column built from stacked drums with flaring open-papyrus bell capital."""
    # Broad rounded Egyptian cushion base (y = 0..1.25 m)
    yield 'sandstone_dark', cylinder_y(r * 1.44, y0, y0 + 0.55, x, z, sections=16, r_top=r * 1.38)
    yield 'sandstone', cylinder_y(r * 1.38, y0 + 0.55, y0 + 1.25, x, z, sections=16, r_top=r * 1.06)
    # Stacked circular sandstone shaft drums (18 authentic Egyptian masonry drum courses!)
    y_cap0 = y0 + h - 4.8
    n_d = 18
    dy = (y_cap0 - (y0 + 1.25)) / n_d
    for d in range(n_d):
        ya = y0 + 1.25 + d * dy
        yb = ya + dy
        role = 'sandstone' if d % 2 == 0 else 'sandstone_warm'
        yield role, cylinder_y(r, ya, yb, x, z, sections=16)
    # 5-band necking collar
    yield 'carving', cylinder_y(r * 1.06, y_cap0 - 0.35, y_cap0 + 0.25, x, z, sections=16)
    # Vast flaring Open-Papyrus Bell Capital (campaniform curve expanding out to r = 2.95 m!)
    y_bell1 = y0 + h - 1.35
    bell_steps = [(1.0, 1.15), (1.15, 1.42), (1.42, 1.82), (1.82, 1.94)]
    bh = (y_bell1 - (y_cap0 + 0.25)) / len(bell_steps)
    for k, (f0, f1) in enumerate(bell_steps):
        ya = y_cap0 + 0.25 + k * bh
        role = 'papyrus_capital' if k % 2 == 0 else 'carving'
        yield role, cylinder_y(r * f0, ya, ya + bh, x, z, sections=18, r_top=r * f1)
    # Massive square stone abacus block transferring monolithic architrave weight cleanly into the shaft core!
    ab = r * 1.04
    yield 'sandstone_light', block(x - ab, x + ab, y_bell1, y0 + h, z - ab, z + ab)


def closed_papyrus_column(x, z, y0=0.0, h=SIDE_COL_H, r=1.08):
    """14.2 m Karnak side-aisle drum column crowned by a swollen closed-papyrus-bud capital."""
    yield 'sandstone_dark', cylinder_y(r * 1.36, y0, y0 + 0.85, x, z, sections=14, r_top=r * 1.08)
    y_cap0 = y0 + h - 3.35
    n_d = 14
    dy = (y_cap0 - (y0 + 0.85)) / n_d
    for d in range(n_d):
        ya = y0 + 0.85 + d * dy
        yb = ya + dy
        yield 'sandstone' if d % 2 == 0 else 'sandstone_warm', cylinder_y(r, ya, yb, x, z, sections=12)
    # Closed-papyrus-bud capital: swells outward then tapers inward smoothly to the abacus!
    yield 'papyrus_capital', cylinder_y(r * 1.02, y_cap0, y_cap0 + 1.15, x, z, sections=14, r_top=r * 1.34)
    yield 'carving', cylinder_y(r * 1.34, y_cap0 + 1.15, y0 + h - 0.85, x, z, sections=14, r_top=r * 0.96)
    ab = r * 0.98
    yield 'sandstone_light', block(x - ab, x + ab, y0 + h - 0.85, y0 + h, z - ab, z + ab)


def _battered_pylon_tower(x0, x1, z0, z1, y0, y1, *, flag_niches=False):
    """Monumental battered Egyptian sandstone pylon tower with torus edge rolls & cavetto cornice."""
    n_c = 18
    dy = (y1 - 2.2 - y0) / n_c
    bx_max, bz_max = 1.65, 1.45
    for c in range(n_c):
        ya = y0 + c * dy
        yb = ya + dy
        f0, f1 = c / n_c, (c + 1) / n_c
        x_lo = (x0 + bx_max * f0) + bx_max * (f1 - f0) * _V
        x_hi = (x1 - bx_max * f0) - bx_max * (f1 - f0) * _V
        z_lo = (z0 + bz_max * f0) + bz_max * (f1 - f0) * _V
        z_hi = (z1 - bz_max * f0) - bz_max * (f1 - f0) * _V
        n_sub = 8
        for s in range(n_sub):
            u0, u1 = s / n_sub, (s + 1) / n_sub
            za = z_lo + u0 * (z_hi - z_lo)
            zb = z_lo + u1 * (z_hi - z_lo)
            role = 'pylon' if (c + s) % 2 == 0 else 'sandstone_warm'
            yield role, hex_solid(np.column_stack((x_lo + (x_hi - x_lo) * _U, ya + (yb - ya) * _V, za + (zb - za) * _W)))
        if flag_niches and c in (1, 4, 8):
            # Projecting stone flagstaff clamp brackets on West face
            xm = x0 + bx_max * f0
            for fz in (0.28, 0.72):
                zc = z0 + fz * (z1 - z0)
                yield 'sandstone_dark', block(xm - 0.45, xm + 0.2, ya, yb, zc - 0.55, zc + 0.55)

    # Raised torus collar & deeply overhanging curved Egyptian Cavetto Cornice (top 2.2 m)!
    y_tor = y1 - 2.2
    xt0, xt1 = x0 + bx_max, x1 - bx_max
    zt0, zt1 = z0 + bz_max, z1 - bz_max
    yield 'sandstone_light', block(xt0 - 0.25, xt1 + 0.25, y_tor, y_tor + 0.55, zt0 - 0.25, zt1 + 0.25)
    for s in range(4):
        f0, f1 = s / 4.0, (s + 1) / 4.0
        ya = y_tor + 0.55 + f0 * 1.65
        yb = y_tor + 0.55 + f1 * 1.65
        ov0 = 1.25 * (f0 ** 1.6)
        ov1 = 1.25 * (f1 ** 1.6)
        ov = ov0 + (ov1 - ov0) * _V
        yield 'sandstone_light' if s % 2 == 0 else 'carving', hex_solid(np.column_stack((
            (xt0 - ov) + ((xt1 + ov) - (xt0 - ov)) * _U,
            ya + (yb - ya) * _V,
            (zt0 - ov) + ((zt1 + ov) - (zt0 - ov)) * _W,
        )))


def _obelisk(cx, cz, y0=0.0, h=25.5):
    """Monolithic carved pink Aswan granite Egyptian obelisk crowned by a golden electrum pyramidion."""
    # Stepped granite pedestal
    yield 'sandstone_dark', block(cx - 2.0, cx + 2.0, y0, y0 + 1.2, cz - 2.0, cz + 2.0)
    yield 'granite_pink', block(cx - 1.55, cx + 1.55, y0 + 1.2, y0 + 2.8, cz - 1.55, cz + 1.55)
    # Tapering monolithic square obelisk shaft (y = 2.8 .. h - 2.6)
    y_s0 = y0 + 2.8
    y_s1 = y0 + h - 2.6
    w0, w1 = 1.05, 0.65
    w = w0 + (w1 - w0) * _V
    yield 'granite_pink', hex_solid(np.column_stack((
        cx + (-w + 2.0 * w * _U),
        y_s0 + (y_s1 - y_s0) * _V,
        cz + (-w + 2.0 * w * _W),
    )))
    # Gleaming golden electrum pyramidion cap tapering to a sharp solar point!
    wp = w1 + (0.06 - w1) * _V
    yield 'gold', hex_solid(np.column_stack((
        cx + (-wp + 2.0 * wp * _U),
        y_s1 + (y0 + h - y_s1) * _V,
        cz + (-wp + 2.0 * wp * _W),
    )))


def _hypostyle_forest_and_clerestory():
    """96 monumental drum columns (12 open-papyrus nave + 84 closed-papyrus wing), stone clerestory grilles & roof slabs!"""
    # Broad stepped sandstone temple pavement & coursed stone floor grid across the hypostyle court
    yield 'plinth', block(-46.0, 34.0, -1.4, -0.35, -39.0, 39.0)
    pxs = np.linspace(-44.0, 32.0, 21)
    pzs = np.linspace(-37.0, 37.0, 19)
    for ix in range(len(pxs) - 1):
        for iz in range(len(pzs) - 1):
            yield 'pavement' if (ix + iz) % 2 == 0 else 'sandstone_light', block(
                float(pxs[ix]), float(pxs[ix + 1]), -0.35, 0.0, float(pzs[iz]), float(pzs[iz + 1])
            )

    # 1. CENTRAL PROCESSIONAL NAVE: 12 Colossal 21 m Open-Papyrus Columns (2 rows x 6 at z = ±5.2 m)
    nave_xs = np.linspace(-23.5, 16.5, 6)  # 8.0 m spacing along X!
    for nx in nave_xs:
        for sz in (-1, 1):
            yield from open_papyrus_column(float(nx), sz * 5.2, 0.0, NAVE_COL_H, r=1.52)

    # Colossal monolithic longitudinal sandstone architrave beams spanning atop the 12 open-papyrus columns!
    for sz in (-1, 1):
        zc = sz * 5.2
        for k in range(len(nave_xs) - 1):
            xa, xb = float(nave_xs[k]), float(nave_xs[k + 1])
            yield 'architrave', block(xa - 0.8, xb + 0.8, NAVE_COL_H, NAVE_COL_H + 1.85, zc - 1.35, zc + 1.35)
        # End architraves tying cleanly into West Second Pylon & East Third Pylon
        yield 'architrave', block(-31.0, float(nave_xs[0]) + 0.8, NAVE_COL_H, NAVE_COL_H + 1.85, zc - 1.35, zc + 1.35)
        yield 'architrave', block(float(nave_xs[-1]) - 0.8, 24.5, NAVE_COL_H, NAVE_COL_H + 1.85, zc - 1.35, zc + 1.35)

    # Massive Monolithic Nave Roof Slabs spanning across z = -6.8..+6.8 at y = 22.85..24.15 m!
    for k in range(18):
        xa = -30.5 + k * (54.5 / 18)
        xb = xa + (54.5 / 18)
        yield 'roof_slab' if k % 2 == 0 else 'sandstone_light', block(xa + 0.05, xb - 0.05, NAVE_COL_H + 1.85, NAVE_COL_H + 3.05, -6.8, 6.8)

    # 2. FLANKING DENSE FOREST OF 84 CLOSED-PAPYRUS-BUD COLUMNS (North & South wings: 6 rows x 7 columns each!)
    side_xs = np.linspace(-25.5, 19.5, 7)    # 7.5 m pitch along X
    wing_zs = np.linspace(11.4, 31.4, 6)     # 4.0 m pitch across Z -> dense Egyptian stone forest!
    for sz in (-1, 1):
        for sx_val in side_xs:
            for wz in wing_zs:
                yield from closed_papyrus_column(float(sx_val), sz * float(wz), 0.0, SIDE_COL_H, r=1.02)

        # Longitudinal & transverse monolithic sandstone architraves atop the 84 wing columns!
        for wz in wing_zs:
            zc = sz * float(wz)
            yield 'architrave', block(-30.5, 24.5, SIDE_COL_H, SIDE_COL_H + 1.25, zc - 0.88, zc + 0.88)
        # Wing monolithic roof deck slabs (y = 15.45..16.35 m) leaving central clerestory rising 8 m higher!
        for k in range(14):
            xa = -30.5 + k * (55.0 / 14)
            xb = xa + (55.0 / 14)
            za, zb = (10.5, 34.5) if sz > 0 else (-34.5, -10.5)
            yield 'roof_slab', block(xa + 0.05, xb - 0.05, SIDE_COL_H + 1.25, SIDE_COL_H + 2.15, za, zb)

        # 3. ICONIC KARNAK STONE CLERESTORY GRILLE WINDOWS along z = ±11.2 (y = 15.4..21.2 m)!
        # Pierced vertical stone mullion grilles letting desert sun shafts pour into the central nave!
        zc_cl = sz * 11.2
        # Square upper clerestory piers aligned with the 7 side-column rows
        for sx_val in side_xs:
            yield 'sandstone_light', block(float(sx_val) - 0.72, float(sx_val) + 0.72, SIDE_COL_H + 1.25, NAVE_COL_H + 0.6, zc_cl - 0.65, zc_cl + 0.65)
        # Stone clerestory window-grille vertical louver mullions spanning between every pier!
        for k in range(len(side_xs) - 1):
            xa, xb = float(side_xs[k]) + 0.72, float(side_xs[k + 1]) - 0.72
            # Horizontal top/bottom stone window sill & lintel
            yield 'sandstone_light', block(xa, xb, CLERESTORY_Y0, CLERESTORY_Y0 + 0.55, zc_cl - 0.42, zc_cl + 0.42)
            yield 'sandstone_light', block(xa, xb, CLERESTORY_Y1, NAVE_COL_H + 1.85, zc_cl - 0.55, zc_cl + 0.55)
            # 6 vertical stone louver grille slats per clerestory bay (creating iconic Karnak light slits!)
            n_slats = 6
            for sl in range(n_slats):
                sl_x = xa + (sl + 0.5) * ((xb - xa) / n_slats)
                yield 'clerestory_grille', block(sl_x - 0.16, sl_x + 0.16, CLERESTORY_Y0 + 0.55, CLERESTORY_Y1, zc_cl - 0.24, zc_cl + 0.24)
        # High bridge roof slabs spanning from clerestory wall (z=±11.2) across to nave architrave (z=±5.2)!
        za_b, zb_b = (5.8, 11.8) if sz > 0 else (-11.8, -5.8)
        for k in range(12):
            xa = -30.5 + k * (55.0 / 12)
            xb = xa + (55.0 / 12)
            yield 'roof_slab', block(xa + 0.05, xb - 0.05, NAVE_COL_H + 1.85, NAVE_COL_H + 2.85, za_b, zb_b)


def _pylons_obelisks_and_enclosure():
    """Monumental West Second Pylon, twin pink-granite obelisks, East Third Pylon & North/South enclosure walls."""
    # West Second Pylon flanking the grand processional entrance portal (z = -4.2..+4.2 open!)
    yield from _battered_pylon_tower(-38.0, -30.5, -36.5, -4.4, 0.0, 27.5, flag_niches=True)
    yield from _battered_pylon_tower(-38.0, -30.5, 4.4, 36.5, 0.0, 27.5, flag_niches=True)
    # Monumental West portal lintel & cavetto bridge over the processional doorway (y = 14.5..19.5)
    yield 'sandstone_light', block(-37.2, -31.0, 14.8, 18.8, -5.0, 5.0)
    yield 'gold', cylinder_y(0.65, 16.0, 16.8, -37.2, 0.0, sections=12)  # winged sun-disc over Karnak portal

    # Twin Towering 25.5 m Pink Aswan Granite Obelisks standing proudly before the Second Pylon!
    yield from _obelisk(-41.8, -8.8, 0.0, 25.5)
    yield from _obelisk(-41.8, 8.8, 0.0, 25.5)

    # East Third Pylon enclosing the eastern end of the Great Hypostyle Hall (x = +24.2..+30.8)
    yield from _battered_pylon_tower(24.2, 30.8, -36.5, -4.4, 0.0, 25.5, flag_niches=False)
    yield from _battered_pylon_tower(24.2, 30.8, 4.4, 36.5, 0.0, 25.5, flag_niches=False)
    yield 'sandstone_light', block(24.6, 30.4, 14.8, 18.4, -5.0, 5.0)

    # North & South Battered Sandstone Enclosure Walls with Egyptian Cavetto Cornices (z = ±35.2)
    for sz in (-1, 1):
        za, zb = (34.4, 36.4) if sz > 0 else (-36.4, -34.4)
        for c in range(8):
            ya = c * 2.05
            yield 'pylon' if c % 2 == 0 else 'sandstone_warm', block(-31.0, 24.8, ya, ya + 2.05, za, zb)
        yield 'sandstone_light', block(-31.2, 25.0, 16.4, 17.5, za - 0.35, zb + 0.35)


def members():
    """Yield watertight (role, Trimesh) sandstone & granite members of Karnak Great Hypostyle Hall."""
    yield from _hypostyle_forest_and_clerestory()
    yield from _pylons_obelisks_and_enclosure()
