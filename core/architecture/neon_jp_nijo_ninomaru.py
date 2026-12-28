"""Nijō Castle Ninomaru Palace — Karamon Imperial Gate & Uguisu-bari Ōhiroma Hall (Kyoto, 1626 CE).

Features Tokugawa Ieyasu's sumptuous Momoyama-Edo palace complex in Kyoto:
the lavish four-pillar gilded `Karamon` ceremonial gate with sweeping front &
rear `karahafu` undulating gables, flanking white-plaster `Tsuijibei` palace
walls, the `Kurumayose` imperial carriage porch, the elevated split-level
`Ohiroma` Shogun audience hall (`Ichi-no-ma` upper dais & `Ni-no-ma` lower
chamber) lined with gilded Kano-school screens and coffered ceiling, and the
famous perimeter `Uguisu-bari` ("Nightingale Floor") anti-assassin corridor
with iron acoustic V-clamp chirp assemblies beneath the floorboards.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    karahafu_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Uguisu-bari ("Nightingale Floor") Anti-Assassin Iron Clamp & Joist Station
UGUISU_BARI_STATION = (2.60, 1.45, -1.05)

Y_FLOOR = 1.45
Y_EAVE = 5.25


def _uguisu_bari_chirp_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Nijō Castle Uguisu-bari ("Nightingale Floor") Acoustic Mechanism:
    granite soseki stone (sangi) + floor stilt (hashira) + heavy obiki sleeper girder (kanawa_a) +
    transverse neda floor joists (kanawa_b) + tapered alignment kusabi wedges + downward-driven
    forged-iron chirp nails (shachi_sen) engaging pivoting wrought-iron V-shaped acoustic clamps
    (hoop) beneath the joists + hinoki corridor floorboards (board)!
    """
    # 1. Granite pad & floor stilt post (yuka-zuka) supporting the obiki sleeper girder
    yield "sangi", block(sx - 0.24, sx + 0.24, 0.0, 0.26, sz - 0.24, sz + 0.24)
    yield "hashira", block(sx - 0.13, sx + 0.13, 0.24, sy - 0.44, sz - 0.13, sz + 0.13)

    # 2. Heavy longitudinal Obiki sleeper girder (kanawa_a) running X across the stilt head
    yield "kanawa_a", block(sx - 1.25, sx + 1.25, sy - 0.48, sy - 0.24, sz - 0.12, sz + 0.12)

    # 3. Three transverse Neda corridor joists (kanawa_b) notched atop the sleeper girder!
    for jx in (sx - 0.72, sx, sx + 0.72):
        yield "kanawa_b", block(jx - 0.075, jx + 0.075, sy - 0.28, sy - 0.06, sz - 0.92, sz + 0.92)

    # 4. Pair of tapered hardwood kusabi adjustment shims seating the central joist to the sleeper
    for side_z in (-1, 1):
        yield "kusabi", block(sx - 0.16, sx + 0.16, sy - 0.28, sy - 0.18, sz + side_z * 0.24 - 0.08, sz + side_z * 0.24 + 0.08)

    # 5. Four iconic Uguisu-bari forged-iron V-shaped acoustic friction clamps (hoop) & sliding nails (shachi_sen)!
    # Placed beneath the corridor floorboards at (jx, jz) pairs so footstep deflection slides the nail inside the iron V-clamp!
    for jx in (sx - 0.72, sx + 0.72):
        for jz in (sz - 0.48, sz + 0.48):
            # Pivoting wrought-iron U/V-clamp embracing the underside & sides of the neda joist!
            prof_clamp = [
                (jx - 0.12, sy - 0.10),
                (jx - 0.08, sy - 0.10),
                (jx - 0.08, sy - 0.34),
                (jx + 0.08, sy - 0.34),
                (jx + 0.08, sy - 0.10),
                (jx + 0.12, sy - 0.10),
                (jx + 0.12, sy - 0.42),
                (jx - 0.12, sy - 0.42),
            ]
            yield "hoop", extrude_xy(prof_clamp, jz - 0.055, jz + 0.055)
            # Downward-projecting gilded/iron chirp-nail (kagikugi, role shachi_sen) anchored to floorboard & piercing clamp!
            yield "shachi_sen", block(jx - 0.032, jx + 0.032, sy - 0.48, sy + 0.02, jz - 0.032, jz + 0.032)

    # 6. Five floating hinoki corridor floorboards (board) resting over the neda joists & chirp-nails
    for k in range(5):
        zb = sz - 0.88 + k * 0.36
        yield "board", block(sx - 1.18, sx + 1.18, sy - 0.06, sy + 0.02, zb, zb + 0.33)


def _courtyard_walls_and_karamon_gate():
    """Gravel Ninomaru carriage court, flanking white Tsuijibei palace walls & gilded Karamon gate."""
    # Raked pale gravel courtyard & granite flagstone imperial carriage walk
    for ix in range(-13, 14, 2):
        for iz in range(-12, 11, 2):
            yield "approach", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)
    # Central granite stone imperial carriage pathway leading from Karamon (-12) straight to Kurumayose (-3.5)
    for iz in range(-12, -3):
        yield "flagstone", block(-2.15, 2.15, -0.02, 0.06, iz + 0.04, iz + 0.96)

    # Flanking White-Plaster Palace Enclosure Walls (Tsuijibei) with 5 imperial gold stripes & tiled coping!
    z_gate = -8.65
    for side in (-1, 1):
        wx0, wx1 = (3.45, 12.65) if side > 0 else (-12.65, -3.45)
        yield "ishi", block(wx0, wx1, 0.0, 0.65, z_gate - 0.36, z_gate + 0.36)
        yield "plaster", block(wx0, wx1, 0.65, 3.05, z_gate - 0.24, z_gate + 0.24)
        # Decorative Edo horizontal dark-wood & gold trim stripes
        for sy_s in (1.25, 2.45):
            yield "sill", block(wx0, wx1, sy_s, sy_s + 0.12, z_gate - 0.28, z_gate + 0.28)
        # Tiled coping roof atop Tsuijibei wall
        for k in range(14):
            xa = wx0 + k * ((wx1 - wx0) / 14.0)
            xb = wx0 + (k + 1) * ((wx1 - wx0) / 14.0)
            yield "kawara", block(xa + 0.01, xb - 0.01, 3.02, 3.32, z_gate - 0.72, z_gate + 0.72)
        yield "ridge", block(wx0 - 0.1, wx1 + 0.1, 3.30, 3.55, z_gate - 0.20, z_gate + 0.20)

    # Lavish Gilded Four-Pillar Karamon Ceremonial Gate at (0, 0, -8.65)!
    y_geave = 4.45
    # Four main cedar pillars (shikyakumon: 2 inner main pillars + 4 flanking support pillars!)
    for px in (-2.55, 2.55):
        for pz in (z_gate - 1.45, z_gate, z_gate + 1.45):
            r = 0.24 if abs(pz - z_gate) < 0.1 else 0.18
            yield "sangi", cylinder_y(px, pz, 0.0, 0.28, r * 1.45, sections=12)
            yield "dark_wood", cylinder_y(px, pz, 0.26, y_geave, r, sections=14)
            # Lavish gilded bronze collar bands (kazari-kanagu) around base, middle & capital!
            yield "gold", cylinder_y(px, pz, 0.28, 0.62, r * 1.08, sections=14)
            yield "gold", cylinder_y(px, pz, y_geave - 0.45, y_geave - 0.12, r * 1.08, sections=14)
    # Ornate gilded head-beam (koryo) & sculpted crane/peony lintel frieze across portal!
    yield "dark_wood", block(-3.25, 3.25, y_geave - 0.72, y_geave - 0.22, z_gate - 0.22, z_gate + 0.22)
    yield "gold", block(-2.25, 2.25, y_geave - 0.66, y_geave - 0.28, z_gate - 0.26, z_gate + 0.26)
    # Heavy open portal doors studded with gold Tokugawa crests
    for side in (-1, 1):
        dx = side * 2.38
        yield "dark_wood", block(dx - 0.09, dx + 0.09, 0.10, y_geave - 0.75, z_gate + 0.06, z_gate + 1.65)
        yield "gold", block(dx - 0.12, dx + 0.12, 1.85, 2.35, z_gate + 0.55, z_gate + 1.15)
    # Sweeping Karamon roof with iconic undulating front & back Karahafu gables + golden crane finials!
    yield from sori_roof(
        a=4.35,
        b=3.25,
        run=2.25,
        rise=1.75,
        y=y_geave - 0.05,
        rows=7,
        corner_lift=0.58,
        tile_density=3.6,
        cx=0.0,
        cz=z_gate,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=2.25,
        half_z=1.25,
        y_base=y_geave + 1.65,
        rise=1.45,
        cx=0.0,
        cz=z_gate,
        steps=6,
        role_roof="brace",
        role_gable="gold",
        role_barge="gold",
        role_ridge="dark_wood",
        role_gegyo="gold",
        ridge_extend=0.45,
    )
    # Signature front & rear gilded undulating Karahafu gables crowning the Karamon gate!
    yield from karahafu_gable(
        cx=0.0,
        y=y_geave + 0.15,
        z=z_gate - 1.55,
        half_w=2.45,
        rise=1.75,
        depth=1.85,
        side=-1,
        role_cap="brace",
        role_barge="gold",
        role_gable="gold",
    )
    yield from karahafu_gable(
        cx=0.0,
        y=y_geave + 0.15,
        z=z_gate + 1.55,
        half_w=2.45,
        rise=1.75,
        depth=1.85,
        side=1,
        role_cap="brace",
        role_barge="gold",
        role_gable="gold",
    )


def _ohiro_palace_and_kurumayose():
    """Elevated Ninomaru Ohiroma Shogun Audience Hall with Uguisu-bari corridor, Kano gold screens & Kurumayose porch."""
    sx, sy, sz = UGUISU_BARI_STATION
    x0, x1 = -8.60, 8.60
    z0, z1 = -2.10, 7.60

    # 1. Explicit signature Uguisu-bari Nightingale Floor anti-assassin mechanism at (2.60, 1.45, -1.05)!
    yield from _uguisu_bari_chirp_joinery(sx, sy, sz)

    # 2. Under-floor stone footings, timber stilts & remaining perimeter Uguisu-bari corridor deck!
    pxs = (-8.4, -5.6, -2.8, 0.0, 2.6, 5.6, 8.4)
    pzs = (-2.0, 0.2, 2.6, 5.0, 7.5)
    for x in pxs:
        for z in pzs:
            if abs(x - sx) < 1.1 and abs(z - sz) < 1.1:
                continue
            yield "sangi", block(x - 0.22, x + 0.22, 0.0, 0.24, z - 0.22, z + 0.22)
            yield "stilt", block(x - 0.11, x + 0.11, 0.22, Y_FLOOR - 0.28, z - 0.11, z + 0.11)
    # Main under-floor sleeper girders (skipping the signature Uguisu-bari bay x in [1.35..3.85], z in [-2.0..0.0]!)
    for z in pzs:
        if z < -1.0:
            yield "keta", block(x0, sx - 1.25, Y_FLOOR - 0.36, Y_FLOOR - 0.12, z - 0.11, z + 0.11)
            yield "keta", block(sx + 1.25, x1, Y_FLOOR - 0.36, Y_FLOOR - 0.12, z - 0.11, z + 0.11)
        else:
            yield "keta", block(x0, x1, Y_FLOOR - 0.36, Y_FLOOR - 0.12, z - 0.11, z + 0.11)
    for x in pxs:
        z_start = 0.05 if abs(x - sx) < 1.1 else z0
        yield "keta", block(x - 0.11, x + 0.11, Y_FLOOR - 0.28, Y_FLOOR - 0.06, z_start, z1)

    # Uguisu-bari outer wooden perimeter gallery planks (excluding signature bay x in [1.4..3.8], z in [-2.0..-0.1]!)
    yield "board", block(x0, sx - 1.20, Y_FLOOR - 0.06, Y_FLOOR + 0.02, z0, -0.10)
    yield "board", block(sx + 1.20, x1, Y_FLOOR - 0.06, Y_FLOOR + 0.02, z0, -0.10)
    yield "board", block(x0, x1, Y_FLOOR - 0.06, Y_FLOOR + 0.02, -0.10, z1)

    # 3. Iconic Split-Level Shogun Audience Hall: Ni-no-ma (Lower Hall, east) & Ichi-no-ma (Raised Shogun Dais, west)!
    # Ni-no-ma lower reception tatami floor (x = -0.2 .. +7.0, z = 0.2 .. 6.4)
    for ix in range(4):
        for iz in range(4):
            tx0 = -0.15 + ix * 1.76
            tz0 = 0.25 + iz * 1.52
            yield "black", block(tx0, tx0 + 1.72, Y_FLOOR + 0.02, Y_FLOOR + 0.07, tz0, tz0 + 1.48)
            yield "tatami", block(tx0 + 0.05, tx0 + 1.67, Y_FLOOR + 0.03, Y_FLOOR + 0.08, tz0 + 0.05, tz0 + 1.43)

    # Ichi-no-ma Raised Shogun Dais (Jodan-no-ma, +0.38m higher! x = -7.2 .. -0.2, z = 0.2 .. 6.4)
    y_dais = Y_FLOOR + 0.38
    yield "dark_wood", block(-7.25, -0.18, Y_FLOOR + 0.02, y_dais, 0.20, 6.45)
    yield "gold", block(-0.24, -0.14, Y_FLOOR + 0.26, y_dais + 0.02, 0.20, 6.45)
    for ix in range(4):
        for iz in range(4):
            tx0 = -7.15 + ix * 1.72
            tz0 = 0.28 + iz * 1.52
            yield "black", block(tx0, tx0 + 1.68, y_dais, y_dais + 0.05, tz0, tz0 + 1.48)
            yield "tatami", block(tx0 + 0.05, tx0 + 1.63, y_dais + 0.01, y_dais + 0.06, tz0 + 0.05, tz0 + 1.43)

    # Sumptuous Kano-School Gold-Leaf Painted Screen Walls (Fusuma & Tokonoma Alcove) along rear of Ohiroma!
    z_back = 6.35
    for k in range(8):
        xa = -7.15 + k * (14.2 / 8.0)
        xb = -7.15 + (k + 1) * (14.2 / 8.0)
        yield "screen", block(xa + 0.04, xb - 0.04, Y_FLOOR + 0.42, Y_EAVE - 0.85, z_back - 0.06, z_back + 0.06)
        yield "dark_wood", block(xa - 0.04, xa + 0.04, Y_FLOOR + 0.40, Y_EAVE - 0.82, z_back - 0.09, z_back + 0.09)
    # Stylized Kano pine boughs on the golden Tokonoma backdrop of Ichi-no-ma!
    yield "brace", block(-5.2, -2.6, y_dais + 1.05, y_dais + 1.28, z_back - 0.10, z_back - 0.04)
    yield "moss", block(-5.6, -3.6, y_dais + 1.25, y_dais + 1.72, z_back - 0.11, z_back - 0.04)
    yield "moss", block(-3.8, -1.8, y_dais + 1.55, y_dais + 2.02, z_back - 0.11, z_back - 0.04)
    # Ornate gilded Chigaidana shelves & Tokugawa Shogun armrest cushion (kyosoku) on Ichi-no-ma!
    yield "dark_wood", block(-7.10, -5.85, y_dais + 1.10, y_dais + 1.20, 4.95, 6.25)
    yield "dark_wood", block(-6.45, -5.20, y_dais + 1.65, y_dais + 1.75, 4.95, 6.25)
    yield "vermilion", block(-4.25, -3.15, y_dais + 0.06, y_dais + 0.22, 3.85, 4.95)
    yield "gold", block(-4.28, -3.12, y_dais + 0.18, y_dais + 0.24, 3.82, 4.98)

    # 4. Palace Perimeter Columns, Shoji Veranda Screens, White Plaster Walls & Ornate Coffered Ceiling!
    for x in pxs:
        for z in (-2.0, 0.2, 7.5):
            yield "hashira", block(x - 0.13, x + 0.13, Y_FLOOR + 0.02, Y_EAVE, z - 0.13, z + 0.13)
    # Rear & side white plaster palace walls with dark cedar trim
    yield "plaster", block(x0 + 0.12, x1 - 0.12, Y_FLOOR + 0.06, Y_EAVE - 0.20, z1 - 0.18, z1 - 0.04)
    yield "plaster", block(x0 + 0.04, x0 + 0.18, Y_FLOOR + 0.06, Y_EAVE - 0.20, z0 + 0.12, z1 - 0.12)
    yield "plaster", block(x1 - 0.18, x1 - 0.04, Y_FLOOR + 0.06, Y_EAVE - 0.20, z0 + 0.12, z1 - 0.12)
    # Front veranda open eaves beams & translucent shoji sliding doors along z = 0.20 (center wide open!)
    for z in (-2.0, 0.2, 7.5):
        yield "keta", block(x0 - 0.2, x1 + 0.2, Y_EAVE - 0.30, Y_EAVE + 0.06, z - 0.15, z + 0.15)
    for x in pxs:
        yield "beam", block(x - 0.13, x + 0.13, Y_EAVE - 0.28, Y_EAVE + 0.04, z0, z1)
    # Front corridor shoji bays flanking the center
    for xa, xb in [(-8.3, -5.7), (-5.5, -2.9), (5.7, 8.3)]:
        yield "shoji", block(xa, xb, Y_FLOOR + 0.08, Y_EAVE - 0.85, 0.16, 0.24)
        for k in range(6):
            mx = xa + k * ((xb - xa) / 5.0)
            yield "renji", block(mx - 0.022, mx + 0.022, Y_FLOOR + 0.08, Y_EAVE - 0.85, 0.14, 0.26)
    # Ornate gilded coffered ceiling grid (orige-gotenjo) over the Ohiroma audience hall!
    for ix in range(-6, 7):
        cx_c = ix * 1.15
        yield "coffer", block(cx_c - 0.06, cx_c + 0.06, Y_EAVE - 0.32, Y_EAVE - 0.16, 0.25, 6.35)
    for iz in range(5):
        cz_c = 0.55 + iz * 1.38
        yield "coffer", block(-7.2, 7.2, Y_EAVE - 0.32, Y_EAVE - 0.16, cz_c - 0.06, cz_c + 0.06)

    # 5. Grand Sweeping Kurumayose Imperial Carriage Porch projecting at front-center (x = -3.2..+0.8, z = -4.6..-2.0)!
    kx0, kx1 = -3.15, 0.65
    kz0, kz1 = -4.55, -2.00
    kcx = 0.5 * (kx0 + kx1)
    yield "sangi", block(kx0 - 0.15, kx1 + 0.15, 0.0, 0.35, kz0 - 0.15, kz1)
    for s in range(5):
        sy0 = 0.35 + s * ((Y_FLOOR - 0.35) / 5.0)
        sy1 = 0.35 + (s + 1) * ((Y_FLOOR - 0.35) / 5.0)
        yield "tread", block(kx0 + 0.25, kx1 - 0.25, sy0, sy1, kz0 + 0.45 + s * 0.36, kz1)
    for px in (kx0 + 0.18, kx1 - 0.18):
        yield "hashira", block(px - 0.15, px + 0.15, 0.34, Y_EAVE - 0.35, kz0 + 0.10, kz0 + 0.40)
        yield "gold", block(px - 0.17, px + 0.17, Y_EAVE - 0.72, Y_EAVE - 0.42, kz0 + 0.08, kz0 + 0.42)
    # Dramatic gilded Karahafu carriage porch gable facing the Karamon gate!
    yield from karahafu_gable(
        cx=kcx,
        y=Y_EAVE - 0.45,
        z=kz0 + 0.25,
        half_w=2.45,
        rise=1.75,
        depth=2.85,
        side=-1,
        role_cap="kawara",
        role_barge="gold",
        role_gable="gold",
    )

    # 6. Monumental Sweeping Palace Irimoya Hongawara Tile Roof & Attic Trusses!
    for x in (-6.0, -3.0, 0.0, 3.0, 6.0):
        yield "truss", block(x - 0.14, x + 0.14, Y_EAVE + 0.04, Y_EAVE + 0.36, z0, z1)
        yield "king", block(x - 0.12, x + 0.12, Y_EAVE + 0.36, Y_EAVE + 3.95, 2.65, 2.89)
    yield "spine", block(-7.6, 7.6, Y_EAVE + 3.88, Y_EAVE + 4.22, 2.62, 2.92)
    yield from sori_roof(
        a=11.35,
        b=7.35,
        run=3.85,
        rise=2.35,
        y=Y_EAVE + 0.04,
        rows=9,
        corner_lift=0.65,
        tile_density=3.6,
        cx=0.0,
        cz=2.75,
    )
    yield from irimoya_upper_gable(
        half_x=7.55,
        half_z=3.55,
        y_base=Y_EAVE + 2.36,
        rise=2.65,
        cx=0.0,
        cz=2.75,
        steps=10,
        role_roof="kawara",
        role_gable="plaster",
        role_barge="barge",
        role_ridge="ridge",
        role_gegyo="gold",
        ridge_extend=0.85,
    )
    # Pair of gilded Tokugawa ridge end-crests atop the main Ohiroma ridge!
    y_top = Y_EAVE + 2.36 + 2.65 + 0.32
    for side in (-1, 1):
        yield "gold", block(side * 8.25 - 0.22, side * 8.25 + 0.22, y_top, y_top + 0.85, 2.45, 3.05)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Nijō Castle Ninomaru Palace & Karamon."""
    yield from _courtyard_walls_and_karamon_gate()
    yield from _ohiro_palace_and_kurumayose()
