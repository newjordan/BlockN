"""Persepolis Great Apadana Audience Hall & Relief Staircases (Achaemenid Persia, 515-485 BCE).

Y-up, metres. Centered on the 36-column Central Hypostyle Audience Hall atop the
elevated 4.8 m Kuh-e Rahmat limestone terrace (Takht-e Jamshid).
Features the double-return symmetrical ceremonial staircases with stepped Achaemenid
crenellated merlon parapets along the North and East terrace fronts, 72 soaring 19.5 m
Persian fluted columns (36 hall + 3x12 North/East/West porticos) with bell-shaped lotus
bases and iconic double addorsed Stone Bull-Protome capitals cradling the heavy cedar
roof beams, four monumental corner bastion towers, and the central Achaemenid royal throne dais.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
)

TERRACE_Y = 4.8
COL_H = 19.2
ROOF_Y = TERRACE_Y + COL_H  # 24.0 m


def _persian_bull_column(cx, cz, y0, h, *, r_shaft=0.72, bull_axis='x', detailed_flutes=False):
    """Yield watertight Achaemenid Persian column: square plinth, bell lotus base, shaft & double bull-protome capital!"""
    # Square plinth + carved campaniform (inverted bell) lotus base
    yield 'stone_dark', block(cx - 1.55 * r_shaft, cx + 1.55 * r_shaft, y0, y0 + 0.55, cz - 1.55 * r_shaft, cz + 1.55 * r_shaft)
    yield 'stone_light', cylinder_y(1.38 * r_shaft, y0 + 0.55, y0 + 1.45, cx, cz, sections=12, r_top=0.95 * r_shaft)
    # Slender Persian stone shaft (4 drums) tapering gracefully upward
    h_shaft = h - 4.15
    r_top = 0.84 * r_shaft
    core_s = 0.88 if detailed_flutes else 1.0
    for d in range(4):
        f0, f1 = d / 4.0, (d + 1) / 4.0
        ya = y0 + 1.45 + f0 * h_shaft
        yb = y0 + 1.45 + f1 * h_shaft
        ra = core_s * (r_shaft + (r_top - r_shaft) * f0)
        rb = core_s * (r_shaft + (r_top - r_shaft) * f1)
        yield 'stone_grey' if d % 2 == 0 else 'stone_light', cylinder_y(ra, ya, yb, cx, cz, sections=12, r_top=rb)
    if detailed_flutes:
        n_fl = 16
        da = tau / n_fl
        for k in range(n_fl):
            a0 = k * da + 0.20 * da
            a1 = k * da + 0.80 * da
            r = (0.89 * r_shaft + (0.89 * r_top - 0.89 * r_shaft) * _V) + (0.11 * r_shaft + (0.11 * r_top - 0.11 * r_shaft) * _V) * _U
            y = (y0 + 1.50) + (h_shaft - 0.10) * _V
            a = a0 + (a1 - a0) * _W
            yield 'stone_light' if k % 2 == 0 else 'stone_grey', hex_solid(np.column_stack((cx + r * np.cos(a), y, cz + r * np.sin(a))))

    # Composite Achaemenid Capital: floral palm-bell -> vertical volute drum -> DOUBLE ADDORSED BULL PROTOMES!
    yc = y0 + 1.45 + h_shaft
    yield 'stone_warm', cylinder_y(r_top, yc, yc + 0.85, cx, cz, sections=12, r_top=1.18 * r_shaft)  # floral palm bell
    yield 'stone_dark', block(cx - 0.82 * r_shaft, cx + 0.82 * r_shaft, yc + 0.85, yc + 1.65, cz - 0.82 * r_shaft, cz + 0.82 * r_shaft)  # volute neck
    # Twin Addorsed Sculpted Bull Protomes extending outward on both sides with a central beam saddle!
    yb0 = yc + 1.65
    yb1 = y0 + h
    if bull_axis == 'x':
        # Saddle base connecting twin bull forequarters
        yield 'bull_stone', block(cx - 2.15 * r_shaft, cx + 2.15 * r_shaft, yb0, yb0 + 0.52, cz - 0.68 * r_shaft, cz + 0.68 * r_shaft)
        # Left & right sculpted bull heads/necks rising proud on either side of the central cedar beam saddle!
        for sx in (-1, 1):
            bx = cx + sx * 1.55 * r_shaft
            yield 'bull_stone', block(bx - 0.58 * r_shaft, bx + 0.58 * r_shaft, yb0 + 0.52, yb1, cz - 0.58 * r_shaft, cz + 0.58 * r_shaft)
            yield 'stone_light', block(bx + sx * 0.45 * r_shaft - 0.25, bx + sx * 0.45 * r_shaft + 0.25,
                                       yb0 + 0.55, yb0 + 1.02, cz - 0.36 * r_shaft, cz + 0.36 * r_shaft)
    else:
        yield 'bull_stone', block(cx - 0.68 * r_shaft, cx + 0.68 * r_shaft, yb0, yb0 + 0.52, cz - 2.15 * r_shaft, cz + 2.15 * r_shaft)
        for sz in (-1, 1):
            bz = cz + sz * 1.55 * r_shaft
            yield 'bull_stone', block(cx - 0.58 * r_shaft, cx + 0.58 * r_shaft, yb0 + 0.52, yb1, bz - 0.58 * r_shaft, bz + 0.58 * r_shaft)
            yield 'stone_light', block(cx - 0.36 * r_shaft, cx + 0.36 * r_shaft, yb0 + 0.55, yb0 + 1.02,
                                       bz + sz * 0.45 * r_shaft - 0.25, bz + sz * 0.45 * r_shaft + 0.25)


def _stepped_merlon(cx, cz, y0, *, along='x'):
    """Signature 3-stepped horned Achaemenid Persepolis stone battlement merlon."""
    for step, (hw, y_a, y_b) in enumerate(((0.56, 0.0, 0.42), (0.38, 0.42, 0.78), (0.20, 0.78, 1.12))):
        role = 'stone_light' if step % 2 == 0 else 'stone_grey'
        if along == 'x':
            yield role, block(cx - hw, cx + hw, y0 + y_a, y0 + y_b, cz - 0.24, cz + 0.24)
        else:
            yield role, block(cx - 0.24, cx + 0.24, y0 + y_a, y0 + y_b, cz - hw, cz + hw)


def terrace_and_double_staircases():
    """Elevated 4.8 m Persepolis terrace podium, Tribute-Bearers relief staircases & horned Achaemenid parapets!"""
    # Marvdasht plain limestone ground plane
    yield 'plain', block(-56.0, 56.0, -1.2, 0.0, -56.0, 56.0)

    # Massive elevated Apadana terrace podium (x in [-41, +41], z in [-41, +41], y in [0..4.8])
    yield 'stone_dark', block(-41.2, 41.2, 0.0, 0.85, -41.2, 41.2)
    # Coursed dark-grey Kuh-e Rahmat limestone retaining walls on all 4 terrace flanks!
    for c in range(4):
        ya = 0.85 + c * 0.92
        yb = ya + 0.92
        for k in range(16):
            p0 = -41.0 + k * (82.0 / 16.0)
            p1 = p0 + (82.0 / 16.0) - 0.04
            role = 'stone_grey' if (c + k) % 2 == 0 else 'stone_dark'
            yield role, block(p0, p1, ya, yb, -41.0, -39.0)
            yield role, block(p0, p1, ya, yb, 39.0, 41.0)
            yield role, block(-41.0, -39.0, ya, yb, p0, p1)
            yield role, block(39.0, 41.0, ya, yb, p0, p1)
    # Interior terrace core & paved stone platform deck
    yield 'stone_dark', block(-39.0, 39.0, 0.85, TERRACE_Y - 0.35, -39.0, 39.0)
    yield 'stone_light', block(-41.4, 41.4, TERRACE_Y - 0.35, TERRACE_Y, -41.4, 41.4)

    # 1. ICONIC NORTH & EAST MIRROR-SYMMETRIC DOUBLE-RETURN RELIEF STAIRCASES!
    # Built on both the North face (z = -41..-46.5, facing -Z) AND East face (x = +41..+46.5, facing +X)!
    # Each has a projecting central Tribute-Bearers Relief Bastion + twin converging outer flights + stepped horned merlons!
    # NORTH GRAND STAIRCASE (along z = -41..-45.8, x in [-26..+26])
    # Central projecting sculpted relief bastion (Immortal Guards & Lion-Bull combat relief facade!)
    yield 'relief_stone', block(-11.5, 11.5, 0.0, TERRACE_Y, -45.6, -41.0)
    yield 'stone_light', block(-11.8, 11.8, TERRACE_Y - 0.35, TERRACE_Y + 0.20, -45.8, -41.0)
    # Stepped Achaemenid merlons crowning the central relief bastion parapet
    for mx in np.linspace(-10.5, 10.5, 11):
        yield from _stepped_merlon(float(mx), -45.5, TERRACE_Y + 0.20, along='x')
    # Twin opposing ceremonial flights ascending inward from x = +-25.5 up to central landing x = +-11.5!
    n_st = 16
    for side_x in (-1, 1):
        for s in range(n_st):
            sy = (s + 1) * (TERRACE_Y / n_st)
            xa = side_x * (25.5 - s * (14.0 / n_st))
            xb = side_x * (25.5 - (s + 1) * (14.0 / n_st))
            x0_s, x1_s = min(xa, xb), max(xa, xb)
            yield 'stone_light' if s % 2 == 0 else 'stone_grey', block(x0_s, x1_s, 0.0, sy, -45.4, -41.2)
            # Sculpted Tribute-Bearers relief spandrel & stepped merlon climbing the stair cheek parapet!
            if s % 2 == 0:
                yield from _stepped_merlon(0.5 * (x0_s + x1_s), -45.45, sy, along='x')

    # EAST GRAND STAIRCASE (famous best-preserved Persepolis Apadana Staircase along x = +41..+45.8, z in [-26..+26]!)
    yield 'relief_stone', block(41.0, 45.6, 0.0, TERRACE_Y, -11.5, 11.5)
    yield 'stone_light', block(41.0, 45.8, TERRACE_Y - 0.35, TERRACE_Y + 0.20, -11.8, 11.8)
    for mz in np.linspace(-10.5, 10.5, 11):
        yield from _stepped_merlon(45.5, float(mz), TERRACE_Y + 0.20, along='z')
    for side_z in (-1, 1):
        for s in range(n_st):
            sy = (s + 1) * (TERRACE_Y / n_st)
            za = side_z * (25.5 - s * (14.0 / n_st))
            zb = side_z * (25.5 - (s + 1) * (14.0 / n_st))
            z0_s, z1_s = min(za, zb), max(za, zb)
            yield 'stone_light' if s % 2 == 0 else 'stone_grey', block(41.2, 45.4, 0.0, sy, z0_s, z1_s)
            if s % 2 == 0:
                yield from _stepped_merlon(45.45, 0.5 * (z0_s + z1_s), sy, along='z')


def apadana_columns_and_hall():
    """72 colossal Persian Bull-Protome columns (36 inner hall + 3x12 porticos), 4 corner towers & cedar roof!"""
    # 1. CENTRAL 6 x 6 HYPOSTYLE AUDIENCE HALL (36 colossal 19.2 m fluted bull-capital columns!)
    hall_pts = np.linspace(-19.5, 19.5, 6)  # 7.8 m monumental Persian span!
    for ix, px in enumerate(hall_pts):
        for iz, pz in enumerate(hall_pts):
            yield from _persian_bull_column(float(px), float(pz), TERRACE_Y, COL_H,
                                            r_shaft=0.76, bull_axis='x', detailed_flutes=True)

    # 2. THREE DEEP 12-COLUMN PORTICOS (North 6x2, East 2x6, West 2x6 = 36 portico columns -> 72 TOTAL!)
    # North Portico (z = -31.0, -37.2; x = hall_pts)
    for px in hall_pts:
        for pz in (-31.0, -37.2):
            yield from _persian_bull_column(float(px), pz, TERRACE_Y, COL_H,
                                            r_shaft=0.74, bull_axis='z', detailed_flutes=True)
    # East Portico (x = +31.0, +37.2; z = hall_pts)
    for pz in hall_pts:
        for px in (31.0, 37.2):
            yield from _persian_bull_column(px, float(pz), TERRACE_Y, COL_H,
                                            r_shaft=0.74, bull_axis='x', detailed_flutes=True)
    # West Portico (x = -31.0, -37.2; z = hall_pts)
    for pz in hall_pts:
        for px in (-31.0, -37.2):
            yield from _persian_bull_column(px, float(pz), TERRACE_Y, COL_H,
                                            r_shaft=0.74, bull_axis='x', detailed_flutes=True)

    # 3. FOUR MONUMENTAL CORNER BASTION TOWERS & THICK MUD-BRICK/STONE AUDIENCE HALL ENCLOSURE WALLS!
    # Corner towers at (+-34.0, +-34.0) framing the North, East & West open columned porticos!
    for sx in (-1, 1):
        for sz in (-1, 1):
            tx, tz = sx * 33.8, sz * 33.8
            for c in range(8):
                ya = TERRACE_Y + c * (COL_H / 8.0)
                yb = ya + (COL_H / 8.0)
                role = 'mudbrick_warm' if (c + (1 if sx > 0 else 0)) % 2 == 0 else 'mudbrick_dark'
                yield role, block(tx - 5.2, tx + 5.2, ya, yb, tz - 5.2, tz + 5.2)
            # Crown each corner bastion tower with stepped Achaemenid stone merlons!
            yield 'stone_light', block(tx - 5.4, tx + 5.4, ROOF_Y, ROOF_Y + 0.65, tz - 5.4, tz + 5.4)
            for k in (-3.6, -1.2, 1.2, 3.6):
                yield from _stepped_merlon(tx + k, tz + sz * 5.1, ROOF_Y + 0.65, along='x')
                yield from _stepped_merlon(tx + sx * 5.1, tz + k, ROOF_Y + 0.65, along='z')

    # Thick Hall Partition Walls separating Central Audience Hall from the 3 Porticos & South Service Rooms,
    # pierced by colossal sculpted Achaemenid Stone Doorways with Egyptian-style cavetto cornices!
    # South rear hall wall (z = +26.5) + North/East/West portal walls (z = -26.5, x = +-26.5)
    for side_z in (-1, 1):
        wz = side_z * 26.2
        for ix in range(5):
            xa = -26.5 + ix * 10.6
            xb = xa + 10.5
            xm = 0.5 * (xa + xb)
            # Open monumental central portal doorways on North wall (ix == 1, 3)
            is_door = (side_z < 0 and ix in (1, 3))
            for c in range(8):
                ya = TERRACE_Y + c * (COL_H / 8.0)
                yb = ya + (COL_H / 8.0)
                if is_door and c < 5:
                    continue
                role = 'mudbrick_warm' if (ix + c) % 2 == 0 else 'mudbrick_dark'
                yield role, block(xa, xb, ya, yb, wz - 1.35, wz + 1.35)
            if is_door:
                # Carved black-limestone Achaemenid door jambs & winged-sun cavetto lintel!
                yield 'stone_dark', block(xa - 0.4, xa + 0.9, TERRACE_Y, TERRACE_Y + 12.2, wz - 1.65, wz + 1.65)
                yield 'stone_dark', block(xb - 0.9, xb + 0.4, TERRACE_Y, TERRACE_Y + 12.2, wz - 1.65, wz + 1.65)
                yield 'stone_light', block(xa - 0.6, xb + 0.6, TERRACE_Y + 12.0, TERRACE_Y + 13.6, wz - 1.95, wz + 1.95)
    for side_x in (-1, 1):
        wx = side_x * 26.2
        for iz in range(5):
            za = -26.5 + iz * 10.6
            zb = za + 10.5
            is_door = (iz in (1, 3))
            for c in range(8):
                ya = TERRACE_Y + c * (COL_H / 8.0)
                yb = ya + (COL_H / 8.0)
                if is_door and c < 5:
                    continue
                role = 'mudbrick_warm' if (iz + c) % 2 == 0 else 'mudbrick_dark'
                yield role, block(wx - 1.35, wx + 1.35, ya, yb, za, zb)
            if is_door:
                yield 'stone_dark', block(wx - 1.65, wx + 1.65, TERRACE_Y, TERRACE_Y + 12.2, za - 0.4, za + 0.9)
                yield 'stone_dark', block(wx - 1.65, wx + 1.65, TERRACE_Y, TERRACE_Y + 12.2, zb - 0.9, zb + 0.4)
                yield 'stone_light', block(wx - 1.95, wx + 1.95, TERRACE_Y + 12.0, TERRACE_Y + 13.6, za - 0.6, zb + 0.6)

    # 4. HEAVY LEBANESE CEDAR ROOF BEAMS CRADLED DIRECTLY IN EVERY BULL-PROTOME SADDLE + COFFERED ROOF DECK!
    # Main longitudinal & transverse cedar architrave girders resting directly on ALL 72 bull-protome saddles!
    for px in list(hall_pts) + [-37.2, -31.0, 31.0, 37.2]:
        z_lo = -38.5 if abs(px) < 25.0 else -25.8
        yield 'cedar_beam', block(float(px) - 0.48, float(px) + 0.48, ROOF_Y - 0.65, ROOF_Y + 0.45, z_lo, 26.5)
    for pz in list(hall_pts) + [-37.2, -31.0]:
        x_lim = 38.5 if pz > -25.0 else 25.8
        yield 'cedar_beam', block(-x_lim, x_lim, ROOF_Y + 0.15, ROOF_Y + 0.95, float(pz) - 0.42, float(pz) + 0.42)
    # Coffered Achaemenid flat earthen-and-cedar roof deck + stepped horned roofline merlons!
    for ix in range(6):
        x0 = -26.0 + ix * (52.0 / 6.0)
        for iz in range(6):
            z0 = -26.0 + iz * (52.0 / 6.0)
            yield 'roof_deck', block(x0 + 0.04, x0 + (52.0 / 6.0) - 0.04, ROOF_Y + 0.95, ROOF_Y + 1.85,
                                     z0 + 0.04, z0 + (52.0 / 6.0) - 0.04)
    # Portico roof canopies + Achaemenid stepped crenellated cornice merlons crowning the porticos!
    yield 'roof_deck', block(-26.2, 26.2, ROOF_Y + 0.95, ROOF_Y + 1.75, -39.0, -26.2)
    yield 'roof_deck', block(26.2, 39.0, ROOF_Y + 0.95, ROOF_Y + 1.75, -26.2, 26.2)
    yield 'roof_deck', block(-39.0, -26.2, ROOF_Y + 0.95, ROOF_Y + 1.75, -26.2, 26.2)
    for m_off in np.linspace(-24.0, 24.0, 17):
        yield from _stepped_merlon(float(m_off), -38.6, ROOF_Y + 1.75, along='x')
        yield from _stepped_merlon(38.6, float(m_off), ROOF_Y + 1.75, along='z')
        yield from _stepped_merlon(-38.6, float(m_off), ROOF_Y + 1.75, along='z')

    # 5. ROYAL ACHAEMENID THRONE DAIS OF DARIUS I centered in the Audience Hall (x = 0, z = +12.0)!
    yield 'stone_dark', block(-4.8, 4.8, TERRACE_Y, TERRACE_Y + 0.65, 8.2, 16.2)
    yield 'stone_light', block(-3.8, 3.8, TERRACE_Y + 0.65, TERRACE_Y + 1.25, 9.2, 15.2)
    yield 'gold_accent', block(-1.6, 1.6, TERRACE_Y + 1.25, TERRACE_Y + 2.65, 11.2, 13.6)


def members():
    """Yield watertight (role, Trimesh) Kuh-e Rahmat limestone, relief & cedar members of Persepolis Apadana."""
    yield from terrace_and_double_staircases()
    yield from apadana_columns_and_hall()
