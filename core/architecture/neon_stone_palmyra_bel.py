"""Temple of Bel & Monumental Tetrapylon at Palmyra (Syrian Desert Oasis, 32-200 CE).

Y-up, metres. Centered on the pseudo-dipteral Temple of Bel cella (32 CE) atop its
stepped golden-limestone podium. Features the signature Palmyrene Greco-Oriental fusion:
a 38-column fluted Corinthian peristyle crowned by stepped Mesopotamian horned merlon
battlements, the unique off-axis monumental West portal doorway, dual opposing North and
South inner Thalamos shrines inside the vaulted cella, and the iconic 16-column four-pier
Palmyrene Tetrapylon standing on the ceremonial approach axis.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    voussoir_arch,
)

POD_Y = 3.6
COL_H = 15.6
ENT_Y = POD_Y + COL_H  # 19.2 m
XS_PER = np.linspace(-13.5, 13.5, 8)
ZS_PER = np.linspace(-25.2, 25.2, 15)


def _palmyrene_corinthian_col(cx, cz, y0, h, r_bot, *, fluted=True, role_shaft='palmyra_gold'):
    """Watertight Palmyrene fluted Corinthian column with statue console bracket & gilded bronze-style capital."""
    yield 'palmyra_light', block(cx - 1.35 * r_bot, cx + 1.35 * r_bot, y0, y0 + 0.42, cz - 1.35 * r_bot, cz + 1.35 * r_bot)
    yield 'palmyra_warm', cylinder_y(1.22 * r_bot, y0 + 0.42, y0 + 0.80, cx, cz, sections=10, r_top=1.05 * r_bot)
    h_sh = h - 2.35
    r_top = 0.85 * r_bot
    cs = 0.88 if fluted else 1.0
    for d in range(4):
        f0, f1 = d / 4.0, (d + 1) / 4.0
        ra = cs * (r_bot + (r_top - r_bot) * f0)
        rb = cs * (r_bot + (r_top - r_bot) * f1)
        r_drum = role_shaft if (role_shaft == 'granite_pink' or d % 2 == 0) else 'palmyra_light'
        yield r_drum, cylinder_y(
            ra, y0 + 0.80 + f0 * h_sh, y0 + 0.80 + f1 * h_sh, cx, cz, sections=10, r_top=rb
        )
    if fluted:
        n_fl = 24
        da = tau / n_fl
        for k in range(n_fl):
            a0 = k * da + 0.20 * da
            a1 = k * da + 0.80 * da
            r = (0.89 * r_bot + (0.89 * r_top - 0.89 * r_bot) * _V) + (0.11 * r_bot + (0.11 * r_top - 0.11 * r_bot) * _V) * _U
            y = (y0 + 0.85) + (h_sh - 0.10) * _V
            a = a0 + (a1 - a0) * _W
            r_fl = role_shaft if (role_shaft == 'granite_pink' or k % 2 == 0) else 'palmyra_light'
            yield r_fl, hex_solid(np.column_stack((cx + r * np.cos(a), y, cz + r * np.sin(a))))
    # Iconic Palmyrene mid-shaft honorific STATUE CONSOLE BRACKET projecting from the column!
    yc_b = y0 + 0.62 * h
    yield 'palmyra_light', block(cx - 0.32, cx + 0.32, yc_b, yc_b + 0.55, cz - 1.35 * r_bot, cz + 1.35 * r_bot)
    # Flared Corinthian capital
    yc = y0 + 0.80 + h_sh
    yield 'palmyra_warm', cylinder_y(r_top, yc, yc + 1.15, cx, cz, sections=10, r_top=1.22 * r_bot)
    yield 'palmyra_light', block(cx - 1.28 * r_bot, cx + 1.28 * r_bot, yc + 1.15, y0 + h, cz - 1.28 * r_bot, cz + 1.28 * r_bot)


def _merlon(cx, cz, y0, *, along='x'):
    """Stepped Mesopotamian-Palmyrene 3-tier horned battlement merlon crowning the Temple of Bel roof."""
    for st, (hw, ya, yb) in enumerate(((0.58, 0.0, 0.42), (0.38, 0.42, 0.78), (0.18, 0.78, 1.15))):
        role = 'palmyra_light' if st % 2 == 0 else 'palmyra_warm'
        if along == 'x':
            yield role, block(cx - hw, cx + hw, y0 + ya, y0 + yb, cz - 0.24, cz + 0.24)
        else:
            yield role, block(cx - 0.24, cx + 0.24, y0 + ya, y0 + yb, cz - hw, cz + hw)


def temple_of_bel_sanctuary():
    """Stepped podium, 42-column Corinthian peristyle, horned merlons, West portal & twin inner Thalamos shrines!"""
    # Sunlit Palmyra desert temenos courtyard
    yield 'desert', block(-54.0, 32.0, -1.2, 0.0, -38.0, 38.0)

    # 1. STEPPED PALMYRENE PODIUM & WESTERN CEREMONIAL APPROACH RAMP (x in [-15.2..+15.2], z in [-26.8..+26.8])!
    for s in range(4):
        ya = s * (POD_Y / 4.0)
        yb = ya + (POD_Y / 4.0)
        ex = 15.2 - s * 0.35
        ez = 26.8 - s * 0.35
        yield 'palmyra_warm' if s % 2 == 0 else 'palmyra_light', block(-ex, ex, ya, yb, -ez, ez)
    # Iconic Off-Axis Western Ceremonial Stairway leading directly to the unique West side portal (z = +2.5)!
    for s in range(10):
        sy = (s + 1) * (POD_Y / 10.0)
        sx0 = -15.2 - (9 - s) * 0.58
        yield 'palmyra_light' if s % 2 == 0 else 'palmyra_gold', block(sx0 - 0.62, sx0, 0.0, sy, -3.2, 7.6)

    # 2. PSEUDO-DIPTERAL 8 x 15 FLUTED CORINTHIAN PERISTYLE (42 columns) & ENTABLATURE WITH STEPPED MERLONS!
    for ix, px in enumerate(XS_PER):
        for iz, pz in enumerate(ZS_PER):
            if ix in (0, len(XS_PER) - 1) or iz in (0, len(ZS_PER) - 1):
                # Iconic wide West entrance intercolumniation aligned with the West portal!
                if ix == 0 and iz in (7, 8):
                    continue
                yield from _palmyrene_corinthian_col(float(px), float(pz), POD_Y, COL_H, 0.78, fluted=True)

    # Continuous Corinthian Entablature & Stepped Mesopotamian Merlon Parapet crowning the peristyle!
    for side_x in (-1, 1):
        ex = side_x * 13.5
        for iz in range(len(ZS_PER) - 1):
            z0, z1 = float(ZS_PER[iz]), float(ZS_PER[iz + 1])
            yield 'palmyra_light', block(ex - 0.95, ex + 0.95, ENT_Y, ENT_Y + 2.35, z0, z1)
            yield from _merlon(ex + side_x * 0.72, 0.5 * (z0 + z1), ENT_Y + 2.35, along='z')
    for side_z in (-1, 1):
        ez = side_z * 25.2
        for ix in range(len(XS_PER) - 1):
            x0, x1 = float(XS_PER[ix]), float(XS_PER[ix + 1])
            yield 'palmyra_light', block(x0, x1, ENT_Y, ENT_Y + 2.35, ez - 0.95, ez + 0.95)
            yield from _merlon(0.5 * (x0 + x1), ez + side_z * 0.72, ENT_Y + 2.35, along='x')

    # 3. UNIQUE PALMYRA CELLA WITH OFF-AXIS MONUMENTAL WEST PORTAL, WINDOWS & DUAL OPPOSING THALAMOS SHRINES!
    # Cella walls: x in [-7.2..+7.2], z in [-18.2..+18.2], y in [POD_Y..ENT_Y + 0.4]
    n_wc = 14
    dy_w = (COL_H + 0.4) / n_wc
    for side_x in (-1, 1):
        xa, xb = (6.0, 7.2) if side_x > 0 else (-7.2, -6.0)
        for c in range(n_wc):
            ya = POD_Y + c * dy_w
            yb = ya + dy_w
            for k in range(16):
                za = -18.0 + k * (36.0 / 16.0)
                zb = za + (36.0 / 16.0) - 0.03
                zm = 0.5 * (za + zb)
                # Open off-axis monumental West portal at z in [-0.5..+5.5], c < 10!
                if side_x < 0 and c < 10 and (-0.5 <= zm <= 5.5):
                    continue
                # High rectangular Roman-Syrian clerestory windows on c in (9, 10)
                if c in (9, 10) and k in (3, 6, 11, 13):
                    continue
                role = 'palmyra_gold' if (c + k) % 3 == 0 else ('palmyra_light' if (c + k) % 2 == 0 else 'palmyra_warm')
                yield role, block(xa, xb, ya, yb, za, zb)
    # Monumental Carved West Portal Frame projecting at x = -7.6, z in [-0.8..+5.8]
    yield 'palmyra_light', block(-8.0, -5.8, POD_Y, POD_Y + 11.4, -1.2, -0.3)
    yield 'palmyra_light', block(-8.0, -5.8, POD_Y, POD_Y + 11.4, 5.1, 6.0)
    yield 'palmyra_light', block(-8.2, -5.7, POD_Y + 11.4, POD_Y + 13.0, -1.5, 6.3)
    # North & South Cella End Walls with engaged Ionic pilasters
    for side_z in (-1, 1):
        za, zb = (17.0, 18.2) if side_z > 0 else (-18.2, -17.0)
        for c in range(n_wc):
            ya = POD_Y + c * dy_w
            for k in range(5):
                xa = -6.0 + k * 2.4
                yield 'palmyra_warm' if (c + k) % 2 == 0 else 'palmyra_gold', block(xa, xa + 2.37, ya, ya + dy_w, za, zb)
    # Flat Stepped Cella Stone Roof Slab crowned by horned merlons!
    yield 'cella_roof', block(-7.4, 7.4, ENT_Y + 0.4, ENT_Y + 1.4, -18.4, 18.4)
    for pz in np.linspace(-16.5, 16.5, 11):
        yield from _merlon(-7.1, float(pz), ENT_Y + 1.4, along='z')
        yield from _merlon(7.1, float(pz), ENT_Y + 1.4, along='z')

    # DUAL OPPOSING SACRED `THALAMOS` ADYTON SHRINES inside the Cella (North for Bel/Yarhibol/Aglibol, South for Bel's Processional Cult!)
    for side_z in (-1, 1):
        tz = side_z * 13.8
        # Raised stone shrine podium + steps + monolithic carved zodiac cupola canopy!
        yield 'palmyra_light', block(-5.2, 5.2, POD_Y, POD_Y + 2.2, min(tz, side_z * 16.8), max(tz, side_z * 16.8))
        for st in range(4):
            sz_s = tz - side_z * (0.5 + st * 0.45)
            yield 'palmyra_light', block(-3.2, 3.2, POD_Y, POD_Y + 0.55 * (4 - st), sz_s - 0.25, sz_s + 0.25)
        for sx_c in (-3.4, 3.4):
            yield 'granite_pink', cylinder_y(0.42, POD_Y + 2.2, POD_Y + 10.6, sx_c, tz - side_z * 0.4, sections=10)
        for _, m in voussoir_arch(0.0, POD_Y + 9.2, tz - side_z * 0.4, 2.8, 3.6, 1.8, 9, axis='z'):
            yield 'palmyra_light', m
        yield 'palmyra_warm', block(-4.8, 4.8, POD_Y + 12.2, POD_Y + 13.4, min(tz - side_z * 1.4, side_z * 16.8), max(tz - side_z * 1.4, side_z * 16.8))


def monumental_tetrapylon():
    """Iconic 16-column Four-Pier Palmyrene Tetrapylon standing on the ceremonial Western Approach (x = -36, z = 0)!"""
    tx, tz = -36.0, 0.0
    # Stepped octagonal/square marble & limestone Tetrapylon platform
    yield 'palmyra_warm', block(tx - 11.2, tx + 11.2, 0.0, 0.85, tz - 11.2, tz + 11.2)
    yield 'palmyra_light', block(tx - 10.4, tx + 10.4, 0.85, 1.55, tz - 10.4, tz + 10.4)
    # Four Symmetrical Corner Piers, each carrying a cluster of 4 Pink Aswan Granite Corinthian Columns + stone canopy!
    for sx in (-1, 1):
        for sz in (-1, 1):
            px, pz = tx + sx * 5.8, tz + sz * 5.8
            yield 'palmyra_gold', block(px - 3.2, px + 3.2, 1.55, 3.45, pz - 3.2, pz + 3.2)
            yield 'palmyra_light', block(px - 3.4, px + 3.4, 3.45, 3.95, pz - 3.4, pz + 3.4)
            # 4 towering fluted pink-granite Corinthian columns per corner pier (16 columns total!)
            for dx in (-1.85, 1.85):
                for dz in (-1.85, 1.85):
                    yield from _palmyrene_corinthian_col(px + dx, pz + dz, 3.95, 10.6, 0.46,
                                                         fluted=True, role_shaft='granite_pink')
            # Ornate stone entablature canopy crowning each 4-column corner pavilion!
            yield 'palmyra_light', block(px - 3.3, px + 3.3, 14.55, 15.95, pz - 3.3, pz + 3.3)
            yield 'palmyra_warm', block(px - 3.5, px + 3.5, 15.95, 16.65, pz - 3.5, pz + 3.5)

    # Grand Colonnade of Palmyra flanking North & South of the Tetrapylon (12 fluted columns + continuous entablature!)
    for side_z in (-1, 1):
        for k in range(3):
            cz = side_z * (17.5 + k * 6.5)
            for sx_c in (-1, 1):
                cx = tx + sx_c * 6.2
                yield from _palmyrene_corinthian_col(cx, cz, 0.0, 11.2, 0.50, fluted=True, role_shaft='palmyra_gold')
            yield 'palmyra_light', block(tx - 7.0, tx - 5.4, 11.2, 12.6, min(cz - 3.2, cz + 3.2), max(cz - 3.2, cz + 3.2))
            yield 'palmyra_light', block(tx + 5.4, tx + 7.0, 11.2, 12.6, min(cz - 3.2, cz + 3.2), max(cz - 3.2, cz + 3.2))


def members():
    """Yield watertight (role, Trimesh) Palmyrene limestone & Aswan pink-granite members of Palmyra."""
    yield from temple_of_bel_sanctuary()
    yield from monumental_tetrapylon()
