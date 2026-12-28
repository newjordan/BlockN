"""Katsura Imperial Villa (Katsura Rikyū) — Ko-Shoin Moon-Viewing Platform & Gepparō (Kyoto, 1620s CE).

Features the iconic Sukiya-zukuri staggered flying-geese (`ganko`) imperial villa
raised on tall cypress floodplain stilts above mossy lawns and a mirror pond:
the cantilevered bamboo-slatted `Tsukimi-dai` moon-viewing deck jutting over
water, crisp Mondrian-like `shoji` / white plaster / dark cedar facades, interior
`tatami` reception rooms with `tokonoma` alcove and staggered `chigaidana`
shelves, `tobi-ishi` stepping-stone garden paths, stone lantern, and the lakeside
`Gepparo` (Moon-Wave Pavilion) with arched `funazoko-tenjo` boat-bottom rafters.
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
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Cantilevered Tsukimi-dai Moon-Viewing Outrigger + Floodplain Stilt Joint Station
TSUKIMI_DAI_STATION = (-2.40, 2.35, -3.10)

Y_FLOOR = 2.35
Y_EAVE = 5.45


def _tsukimi_dai_outrigger_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Katsura Sukiya Floodplain Stilt + Cantilevered Tsukimi-dai Outrigger:
    natural river-stone soseki pad (sangi) + tall slender cypress corner stilt (hashira) +
    penetrating lower tie-beam (nuki) + tapered kusabi wedge + cantilevered outrigger girder
    (kanawa_a) jutting over the pond + orthogonal perimeter fascia beam (kanawa_b) notched in a
    watari-ago saddle lap + locking vertical shachi-sen peg + joists + split-bamboo viewing slats!
    """
    # 1. Natural granite river-stone soseki pad & slender square corner stilt (yuka-bashira)
    yield "sangi", taper_cylinder_y(sx, sz, 0.0, 0.30, 0.30, 0.24, sections=10)
    yield "hashira", block(sx - 0.11, sx + 0.11, 0.28, sy - 0.14, sz - 0.11, sz + 0.11)

    # 2. Penetrating lower flood-stilt brace ties (nuki) & tapered kusabi locking wedges!
    yield "nuki", block(sx - 0.05, sx + 0.05, sy - 1.18, sy - 0.98, sz - 0.45, sz + 1.15)
    yield "kusabi", block(sx - 0.15, sx + 0.15, sy - 1.16, sy - 1.00, sz - 0.24, sz - 0.12)

    # 3. Cantilevered Tsukimi-dai main outrigger girder (kanawa_a) running Z from interior (+1.2) out over pond (-1.85)!
    yield "kanawa_a", block(sx - 0.10, sx + 0.10, sy - 0.30, sy - 0.06, sz - 1.85, sz + 1.18)

    # 4. Orthogonal perimeter fascia beam (kanawa_b) running X across the stilt head, notched over kanawa_a!
    yield "kanawa_b", block(sx - 0.55, sx + 1.45, sy - 0.22, sy - 0.02, sz - 0.11, sz + 0.11)

    # 5. Vertical hardwood locking peg (shachi_sen) piercing stilt head -> kanawa_a -> kanawa_b!
    yield "shachi_sen", block(sx - 0.045, sx + 0.045, sy - 0.46, sy + 0.12, sz - 0.045, sz + 0.045)

    # 6. Transverse floor joists (neda) seated atop the cantilevered outrigger beam
    for k in range(5):
        jz = sz - 1.62 + k * 0.44
        yield "joist", block(sx - 0.36, sx + 1.38, sy - 0.08, sy + 0.02, jz - 0.045, jz + 0.045)

    # 7. Split-bamboo Tsukimi-dai moon-viewing deck slats (spaced for crisp shadow & water drainage!)
    for k in range(10):
        bx = sx - 0.30 + k * 0.175
        yield "tread", block(bx - 0.065, bx + 0.065, sy + 0.02, sy + 0.075, sz - 1.76, sz + 0.15)


def _mirror_pond_moss_and_stepping_stones():
    """Tranquil Katsura reflection pond, mossy garden shore, nobedan & tobi-ishi stepping stones & yukimi lantern."""
    # Mirror pond filling the foreground (-Z) beneath the cantilevered Tsukimi-dai!
    yield "water", block(-11.5, 13.5, -0.30, 0.06, -9.8, -2.55)
    # Lush mossy villa earth & sculpted pond shoreline
    yield "moss", block(-11.5, 13.5, -0.18, 0.12, -2.55, 8.8)
    # East shoreline peninsula curving around the pond to carry the Gepparo pavilion!
    yield "moss", block(4.8, 13.5, -0.18, 0.14, -6.2, -2.50)
    # Rounded granite shoreline boulders framing the water's edge
    for bx, bz, rad in [
        (-8.2, -2.7, 0.58), (-5.8, -2.6, 0.52), (-3.9, -2.6, 0.45),
        (1.8, -2.7, 0.62), (4.6, -3.4, 0.65), (4.5, -5.2, 0.58),
        (6.4, -6.3, 0.52), (9.8, -6.3, 0.60),
    ]:
        yield "ishi", taper_cylinder_y(bx, bz, -0.10, 0.38, rad, rad * 0.72, sections=10)

    # Iconic Katsura Tobi-ishi (stepping stones) winding from under Ko-Shoin to Gepparo pavilion!
    stones = [
        (-5.6, -1.6), (-4.6, -1.3), (-3.5, -1.5), (-2.3, -1.4), (-1.1, -1.6),
        (0.2, -1.5), (1.4, -1.7), (2.6, -1.8), (3.8, -2.0), (5.0, -2.4),
        (6.1, -2.9), (7.1, -3.3), (8.2, -3.5),
    ]
    for idx, (tx, tz) in enumerate(stones):
        rx = 0.36 + (idx % 3) * 0.05
        rz = 0.28 + ((idx + 1) % 2) * 0.05
        yield "flagstone", block(tx - rx, tx + rx, 0.06, 0.22, tz - rz, tz + rz)

    # Famous wide-umbrella Yukimi-doro (snow-viewing stone lantern) beside the Tsukimi-dai water edge!
    lx, lz = 2.65, -4.45
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0)
        yield "sangi", block(lx + 0.28 * math.cos(ang) - 0.08, lx + 0.28 * math.cos(ang) + 0.08, -0.10, 0.65, lz + 0.28 * math.sin(ang) - 0.08, lz + 0.28 * math.sin(ang) + 0.08)
    yield "sangi", cylinder_y(lx, lz, 0.62, 0.80, 0.44, sections=6)
    yield "lantern", cylinder_y(lx, lz, 0.78, 1.18, 0.26, sections=6)
    yield "sangi", taper_cylinder_y(lx, lz, 1.16, 1.54, 0.78, 0.14, sections=6)
    yield "sangi", taper_cylinder_y(lx, lz, 1.52, 1.72, 0.12, 0.02, sections=8)

    # Sculpted Kyoto garden pines framing the west wing & Gepparo shore
    for px, pz, h in [(-9.4, -1.2, 3.8), (11.8, -5.0, 3.4)]:
        yield "brace", taper_cylinder_y(px, pz, 0.10, h * 0.65, 0.16, 0.09, sections=10)
        for dx, dz, ty, rad in [(0.0, 0.0, h * 0.58, 0.95), (-0.55, -0.35, h * 0.72, 0.78), (0.48, 0.25, h * 0.84, 0.70)]:
            yield "moss", taper_cylinder_y(px + dx, pz + dz, ty, ty + 0.36, rad, rad * 0.68, sections=12)


def _ko_shoin_and_chu_shoin():
    """Elevated stilt-raised Ko-Shoin (x=-4.2..+2.8, z=-3.1..+2.8) + staggered Chu-Shoin (x=-9.4..-3.8, z=0.4..+6.4)."""
    sx, sy, sz = TSUKIMI_DAI_STATION

    # 1. Explicit signature Tsukimi-dai outrigger & floodplain stilt joint at (-2.40, 2.35, -3.10)!
    yield from _tsukimi_dai_outrigger_joinery(sx, sy, sz)

    # 2. Tall cypress floodplain stilt forest (yuka-bashira) carrying Ko-Shoin & Chu-Shoin high above the earth!
    ko_xs = (-4.20, -2.40, -0.60, 1.20, 2.80)
    ko_zs = (-3.10, -1.15, 0.80, 2.75)
    for x in ko_xs:
        for z in ko_zs:
            if abs(x - sx) < 0.05 and abs(z - sz) < 0.05:
                continue
            yield "sangi", taper_cylinder_y(x, z, 0.0, 0.28, 0.26, 0.21, sections=10)
            yield "stilt", block(x - 0.10, x + 0.10, 0.26, Y_FLOOR - 0.18, z - 0.10, z + 0.10)
    # Cross-bracing floodplain nuki ties linking all Ko-Shoin stilts at y = 1.25m!
    for z in ko_zs:
        yield "nuki", block(-4.25, 2.85, Y_FLOOR - 1.18, Y_FLOOR - 0.98, z - 0.05, z + 0.05)
    for x in ko_xs:
        if abs(x - sx) < 0.05:
            yield "nuki", block(x - 0.05, x + 0.05, Y_FLOOR - 1.18, Y_FLOOR - 0.98, sz + 1.15, 2.80)
        else:
            yield "nuki", block(x - 0.05, x + 0.05, Y_FLOOR - 1.18, Y_FLOOR - 0.98, -3.15, 2.80)

    # 3. Remaining Tsukimi-dai Moon-Viewing Platform extending boldly over the pond (z = -5.0 .. -3.1, x = -2.7..+1.3)!
    for ox in (-0.60, 1.15):
        yield "keta", block(ox - 0.10, ox + 0.10, Y_FLOOR - 0.30, Y_FLOOR - 0.06, -4.95, 2.75)
    yield "keta", block(-0.95, 1.35, Y_FLOOR - 0.22, Y_FLOOR - 0.02, -3.21, -2.99)
    for k in range(5):
        jz = -4.72 + k * 0.44
        yield "joist", block(-1.02, 1.35, Y_FLOOR - 0.08, Y_FLOOR + 0.02, jz - 0.045, jz + 0.045)
    for k in range(13):
        bx = -0.95 + k * 0.175
        yield "tread", block(bx - 0.065, bx + 0.065, Y_FLOOR + 0.02, Y_FLOOR + 0.075, -4.86, -2.95)
    # Slender bamboo edge trim rails (without heavy posts — preserving Katsura's pure open moon horizon!)
    yield "sill", block(-2.72, 1.38, Y_FLOOR + 0.02, Y_FLOOR + 0.11, -4.94, -4.84)

    # 4. Ko-Shoin Floor Deck, Veranda (Engawa), Tatami Mats & Tokonoma Alcove!
    for x in (-4.20, 2.80):
        yield "keta", block(x - 0.10, x + 0.10, Y_FLOOR - 0.28, Y_FLOOR - 0.04, -3.15, 2.80)
    for z in (-1.15, 0.80, 2.75):
        yield "keta", block(-4.25, 2.85, Y_FLOOR - 0.28, Y_FLOOR - 0.04, z - 0.10, z + 0.10)
    yield "board", block(-4.20, 2.80, Y_FLOOR - 0.04, Y_FLOOR + 0.05, -3.10, 2.80)
    # Woven tatami mats inside Ko-Shoin main reception room (x = -3.4 .. +2.0, z = -1.8 .. +2.3)
    for ix in range(3):
        for iz in range(3):
            tx0 = -3.35 + ix * 1.78
            tz0 = -1.75 + iz * 1.32
            yield "black", block(tx0, tx0 + 1.74, Y_FLOOR + 0.04, Y_FLOOR + 0.085, tz0, tz0 + 1.28)
            yield "tatami", block(tx0 + 0.05, tx0 + 1.69, Y_FLOOR + 0.05, Y_FLOOR + 0.095, tz0 + 0.05, tz0 + 1.23)

    # Slender Sukiya square timber columns, crisp Mondrian shoji screens & white plaster panels!
    for x in ko_xs:
        for z in (-2.00, 2.75):
            yield "hashira", block(x - 0.085, x + 0.085, Y_FLOOR + 0.04, Y_EAVE, z - 0.085, z + 0.085)
    # Front veranda corner posts at z=-3.10
    for x in (-4.20, 2.80):
        yield "hashira", block(x - 0.085, x + 0.085, Y_FLOOR + 0.04, Y_EAVE, -3.185, -3.015)
    # Eaves lintels (nageshi & keta)
    for z in (-3.10, -2.00, 2.75):
        yield "keta", block(-4.35, 2.95, Y_EAVE - 0.22, Y_EAVE + 0.04, z - 0.10, z + 0.10)
    for x in (-4.20, 2.80):
        yield "keta", block(x - 0.10, x + 0.10, Y_EAVE - 0.22, Y_EAVE + 0.04, -3.25, 2.90)

    # Front Shoji sliding screen bays along z = -2.00 (center bay open wide onto Tsukimi-dai!)
    for i in range(4):
        xa, xb = ko_xs[i], ko_xs[i + 1]
        # Crisp white plaster transom above shoji (ranma)
        yield "plaster", block(xa + 0.08, xb - 0.08, Y_EAVE - 0.78, Y_EAVE - 0.22, -2.06, -1.94)
        yield "sill", block(xa + 0.04, xb - 0.04, Y_EAVE - 0.88, Y_EAVE - 0.76, -2.10, -1.90)
        if i in (0, 3):
            # Translucent shoji screen with fine geometric kumiko lattice grid!
            yield "shoji", block(xa + 0.10, xb - 0.10, Y_FLOOR + 0.08, Y_EAVE - 0.88, -2.03, -1.97)
            for k in range(5):
                mx = xa + 0.14 + k * ((xb - xa - 0.28) / 4.0)
                yield "renji", block(mx - 0.02, mx + 0.02, Y_FLOOR + 0.08, Y_EAVE - 0.88, -2.05, -1.95)
            for j in range(6):
                my = Y_FLOOR + 0.20 + j * ((Y_EAVE - 1.12 - Y_FLOOR) / 5.0)
                yield "renji", block(xa + 0.10, xb - 0.10, my - 0.018, my + 0.018, -2.05, -1.95)

    # Rear Ko-Shoin wall with white plaster, raised Tokonoma alcove & staggered Chigaidana shelves!
    yield "plaster", block(-4.15, 2.75, Y_FLOOR + 0.06, Y_EAVE - 0.22, 2.68, 2.82)
    yield "plaster", block(2.72, 2.86, Y_FLOOR + 0.06, Y_EAVE - 0.22, -1.95, 2.70)
    # Recessed Tokonoma display dais & golden hanging scroll (kakejiku) at rear center
    yield "dark_wood", block(-1.60, 0.40, Y_FLOOR + 0.06, Y_FLOOR + 0.24, 2.05, 2.68)
    yield "screen", block(-0.92, -0.28, Y_FLOOR + 0.95, Y_FLOOR + 2.15, 2.60, 2.67)
    # Iconic staggered asymmetrical Chigaidana shelves to the right of the Tokonoma!
    yield "dark_wood", block(0.55, 1.55, Y_FLOOR + 1.05, Y_FLOOR + 1.13, 2.12, 2.66)
    yield "dark_wood", block(1.15, 2.15, Y_FLOOR + 1.48, Y_FLOOR + 1.56, 2.12, 2.66)
    yield "dark_wood", block(1.32, 1.40, Y_FLOOR + 1.12, Y_FLOOR + 1.50, 2.16, 2.24)

    # Ko-Shoin slim wood-shingle (kokera-buki) curved irimoya roof & attic trusses
    for x in (-3.6, -1.8, 0.0, 1.8):
        yield "truss", block(x - 0.10, x + 0.10, Y_EAVE + 0.02, Y_EAVE + 0.28, -3.10, 2.75)
        yield "king", block(x - 0.09, x + 0.09, Y_EAVE + 0.28, Y_EAVE + 2.15, -0.25, -0.07)
    yield "spine", block(-4.4, 3.0, Y_EAVE + 2.10, Y_EAVE + 2.34, -0.26, -0.06)
    yield from sori_roof(
        a=4.65,
        b=4.15,
        run=2.25,
        rise=1.35,
        y=Y_EAVE + 0.04,
        rows=10,
        corner_lift=0.38,
        tile_density=4.8,
        cx=-0.70,
        cz=-0.16,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=2.45,
        half_z=1.90,
        y_base=Y_EAVE + 1.36,
        rise=1.35,
        cx=-0.70,
        cz=-0.16,
        steps=10,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="sill",
        ridge_extend=0.45,
    )

    # 5. Staggered Flying-Geese Chu-Shoin (Middle Shoin) Wing stepped back-west (x = -9.6..-3.8, z = 0.6..6.4)!
    cx0, cx1, cz0, cz1 = -9.60, -3.80, 0.60, 6.40
    y_cfl = Y_FLOOR - 0.35
    y_ceave = Y_EAVE - 0.25
    for x in (-9.5, -7.6, -5.7, -3.9):
        for z in (0.7, 3.5, 6.3):
            yield "sangi", taper_cylinder_y(x, z, 0.0, 0.24, 0.24, 0.19, sections=10)
            yield "stilt", block(x - 0.09, x + 0.09, 0.22, y_cfl, z - 0.09, z + 0.09)
            if x in (-9.5, -3.9) or z in (0.7, 6.3):
                yield "hashira", block(x - 0.08, x + 0.08, y_cfl, y_ceave, z - 0.08, z + 0.08)
    yield "board", block(cx0, cx1, y_cfl - 0.06, y_cfl + 0.04, cz0, cz1)
    # Crisp white plaster + dark timber + shoji front facade of Chu-Shoin
    yield "plaster", block(cx0 + 0.08, cx1 - 0.08, y_cfl + 0.04, y_ceave - 0.15, cz1 - 0.14, cz1 - 0.02)
    yield "plaster", block(cx0 + 0.02, cx0 + 0.14, y_cfl + 0.04, y_ceave - 0.15, cz0 + 0.08, cz1 - 0.08)
    yield "plaster", block(cx0 + 0.08, cx1 - 0.08, y_ceave - 0.78, y_ceave - 0.15, cz0 + 0.02, cz0 + 0.14)
    yield "shoji", block(cx0 + 0.25, cx1 - 0.25, y_cfl + 0.08, y_ceave - 0.78, cz0 + 0.05, cz0 + 0.11)
    for k in range(11):
        mx = cx0 + 0.30 + k * ((cx1 - cx0 - 0.60) / 10.0)
        yield "renji", block(mx - 0.02, mx + 0.02, y_cfl + 0.08, y_ceave - 0.78, cz0 + 0.03, cz0 + 0.13)
    yield from sori_roof(
        a=3.95,
        b=3.85,
        run=2.05,
        rise=1.25,
        y=y_ceave - 0.04,
        rows=9,
        corner_lift=0.34,
        tile_density=4.6,
        cx=0.5 * (cx0 + cx1),
        cz=0.5 * (cz0 + cz1),
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=1.95,
        half_z=1.80,
        y_base=y_ceave + 1.18,
        rise=1.20,
        cx=0.5 * (cx0 + cx1),
        cz=0.5 * (cz0 + cz1),
        steps=7,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="sill",
        ridge_extend=0.38,
    )


def _gepparo_moon_wave_pavilion():
    """Lakeside Gepparo (Moon-Wave Pavilion) on the east shore (x = 6.2..11.2, z = -5.4..-0.8)
    with open earthen floor, elevated tatami tea ledge & curved arched bamboo rafters!
    """
    gx0, gx1 = 6.20, 11.20
    gz0, gz1 = -5.35, -0.85
    cx_g, cz_g = 0.5 * (gx0 + gx1), 0.5 * (gz0 + gz1)
    y_geave = 3.25
    # Low stone perimeter threshold & earthen floor (doma) + raised tatami viewing dais
    yield "flagstone", block(gx0, gx1, 0.08, 0.24, gz0, gz1)
    yield "board", block(gx0 + 0.15, gx1 - 0.15, 0.24, 0.72, cz_g - 0.2, gz1 - 0.15)
    yield "tatami", block(gx0 + 0.28, gx1 - 0.28, 0.72, 0.80, cz_g - 0.08, gz1 - 0.28)
    # Natural slender bark-peeled sukiya posts framing open lakeside views
    for x in (gx0 + 0.14, cx_g, gx1 - 0.14):
        for z in (gz0 + 0.14, gz1 - 0.14):
            yield "hashira", cylinder_y(x, z, 0.22, y_geave, 0.085, sections=10)
    # Rear plaster wall with iconic circular moon window (maru-mado) & east shoji screen
    yield "plaster", block(gx0 + 0.12, gx1 - 0.12, 0.24, y_geave - 0.15, gz1 - 0.16, gz1 - 0.04)
    yield "plaster", block(gx1 - 0.16, gx1 - 0.04, 0.24, y_geave - 0.15, gz0 + 0.12, gz1 - 0.12)
    # Circular bamboo-lattice window accent on rear wall
    yield "shoji", block(cx_g - 0.52, cx_g + 0.52, 1.45, 2.45, gz1 - 0.19, gz1 - 0.12)
    for k in range(5):
        wx = cx_g - 0.42 + k * 0.21
        yield "renji", block(wx - 0.02, wx + 0.02, 1.45, 2.45, gz1 - 0.21, gz1 - 0.11)
    # Exposed curved boat-bottom ceiling ribs (funazoko-tenjo) spanning inside Gepparo!
    for k in range(7):
        rx = gx0 + 0.45 + k * ((gx1 - gx0 - 0.90) / 6.0)
        pts_top, pts_bot = [], []
        for j in range(9):
            u = -1.0 + 2.0 * j / 8.0
            rz = cz_g + u * 2.15
            ry = y_geave + 0.72 * (1.0 - u * u)
            pts_top.append((rz, ry + 0.08))
            pts_bot.append((rz, ry))
        yield "truss", extrude_zy(pts_top + list(reversed(pts_bot)), rx - 0.045, rx + 0.045)
    # Sweeping light wood-shingle irimoya roof over Gepparo
    yield from sori_roof(
        a=3.45,
        b=3.15,
        run=1.65,
        rise=1.12,
        y=y_geave - 0.04,
        rows=9,
        corner_lift=0.32,
        tile_density=4.6,
        cx=cx_g,
        cz=cz_g,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=1.80,
        half_z=1.50,
        y_base=y_geave + 1.05,
        rise=1.02,
        cx=cx_g,
        cz=cz_g,
        steps=6,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="sill",
        ridge_extend=0.34,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Katsura Imperial Villa."""
    yield from _mirror_pond_moss_and_stepping_stones()
    yield from _ko_shoin_and_chu_shoin()
    yield from _gepparo_moon_wave_pavilion()
