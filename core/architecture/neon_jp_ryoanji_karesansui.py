"""Ryōan-ji Hōjō & Karesansui — Zen Abbot's Hall & 15-Stone Dry Rock Garden (Kyoto, c. 1500 CE).

Features the UNESCO World Heritage Zen temple masterpiece in Kyoto:
the iconic 25x10-meter raked white-gravel `Karesansui` dry landscape garden
holding exactly 15 sculpted stones arranged in the legendary five-cluster
(`5 + 2 + 3 + 2 + 3`) mossy island composition, bounded by the low oil-clay
`Aburadobei` earthen wall with tiled coping, overlooked by the elevated
Muromachi `Hojo` Abbot's Hall with its deep hinoki `Engawa` viewing veranda,
luminous `shoji` screens, six black-bordered `tatami` chambers, Zen altar,
and graceful `kokera-buki` wood-shingle `irimoya` roof.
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

# Signature Hojo Engawa Viewing Veranda + Double-Grooved Shoji Track (Shikii) Joinery Station
ENGAWA_SHIKII_STATION = (-2.40, 1.25, 2.85)

Y_FLOOR = 1.25
Y_EAVE = 4.65


def _engawa_shikii_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Ryōan-ji Hojo Engawa Veranda + Grooved Shoji Track (Shikii) Joint:
    granite soseki pad (sangi) + floor stilt (hashira) + heavy longitudinal obiki beam (kanawa_a)
    + orthogonal cantilevered engawa joist-girder (kanawa_b) in a watari-ago saddle lap +
    tapered kusabi wedge + vertical hardwood shachi-sen peg + double-grooved sliding shoji track
    sill (ari_o) + kumiko-latticed sliding Shoji screen (shoji/renji) + hinoki engawa planks (board)!
    """
    # 1. Granite soseki foundation stone & square hinoki veranda stilt post
    yield "sangi", taper_cylinder_y(sx, sz, 0.0, 0.28, 0.26, 0.20, sections=10)
    yield "hashira", block(sx - 0.11, sx + 0.11, 0.26, sy - 0.22, sz - 0.11, sz + 0.11)

    # 2. Longitudinal front Obiki veranda girder (kanawa_a) running X across the stilt head
    yield "kanawa_a", block(sx - 1.35, sx + 1.35, sy - 0.36, sy - 0.12, sz - 0.11, sz + 0.11)

    # 3. Orthogonal cantilevered Engawa outrigger beam (kanawa_b) running Z across kanawa_a (watari-ago lap!)
    yield "kanawa_b", block(sx - 0.10, sx + 0.10, sy - 0.28, sy - 0.04, sz - 1.25, sz + 0.95)

    # 4. Tapered kusabi locking wedge & vertical shachi-sen peg locking stilt -> kanawa_a -> kanawa_b -> track sill!
    yield "kusabi", block(sx + 0.10, sx + 0.28, sy - 0.34, sy - 0.10, sz - 0.16, sz + 0.16)
    yield "shachi_sen", block(sx - 0.045, sx + 0.045, sy - 0.44, sy + 0.14, sz - 0.045, sz + 0.045)

    # 5. Sculpted double-grooved Shoji sliding track sill (Shikii, role ari_o) spanning X along the inner edge!
    prof_shikii = [
        (sz - 0.14, sy - 0.04),
        (sz - 0.14, sy + 0.10),
        (sz - 0.07, sy + 0.10),
        (sz - 0.07, sy + 0.03),
        (sz - 0.02, sy + 0.03),
        (sz - 0.02, sy + 0.10),
        (sz + 0.02, sy + 0.10),
        (sz + 0.02, sy + 0.03),
        (sz + 0.07, sy + 0.03),
        (sz + 0.07, sy + 0.10),
        (sz + 0.14, sy + 0.10),
        (sz + 0.14, sy - 0.04),
    ]
    yield "ari_o", extrude_zy(prof_shikii, sx - 1.32, sx + 1.32)

    # 6. Polished hinoki Engawa veranda planks projecting forward toward the 15-stone rock garden (-Z)!
    for k in range(4):
        zb = sz - 1.18 + k * 0.26
        yield "board", block(sx - 1.30, sx + 1.30, sy - 0.04, sy + 0.04, zb, zb + 0.24)

    # 7. Translucent Kumiko-latticed sliding Shoji screen panel riding directly inside the front Shikii groove!
    yield "shoji", block(sx - 0.95, sx + 0.95, sy + 0.04, sy + 1.55, sz - 0.065, sz - 0.025)
    # Perimeter cedar frame stiles/rails & crisp kumiko lattice bars
    yield "renji", block(sx - 0.98, sx - 0.90, sy + 0.04, sy + 1.58, sz - 0.07, sz - 0.02)
    yield "renji", block(sx + 0.90, sx + 0.98, sy + 0.04, sy + 1.58, sz - 0.07, sz - 0.02)
    yield "renji", block(sx - 0.98, sx + 0.98, sy + 0.04, sy + 0.28, sz - 0.07, sz - 0.02)
    yield "renji", block(sx - 0.98, sx + 0.98, sy + 1.50, sy + 1.58, sz - 0.07, sz - 0.02)
    for k in range(5):
        mx = sx - 0.64 + k * 0.32
        yield "renji", block(mx - 0.018, mx + 0.018, sy + 0.28, sy + 1.52, sz - 0.07, sz - 0.02)
    for j in range(4):
        my = sy + 0.56 + j * 0.28
        yield "renji", block(sx - 0.92, sx + 0.92, my - 0.016, my + 0.016, sz - 0.07, sz - 0.02)


def _karesansui_fifteen_stone_garden():
    """World-famous 25x10m Ryoan-ji Karesansui dry rock garden: raked gravel waves, 15 stones in 5 clusters & Aburadobei wall!"""
    # White raked Shirakawa gravel bed (x = -12.5 .. +12.5, z = -8.6 .. +1.5)
    yield "approach", block(-12.6, 12.6, -0.18, 0.02, -8.8, 1.8)
    # Crisp linear raked gravel furrows running East-West across the entire Zen garden!
    for k in range(34):
        rz = -8.35 + k * 0.295
        yield "white_lacquer", block(-12.2, 12.2, 0.02, 0.055, rz - 0.05, rz + 0.05)

    # Exact Historical 5-Cluster / 15-Stone Ryoan-ji Composition (5 + 2 + 3 + 2 + 3 = 15 stones on emerald moss pads)!
    # Oriented viewing South (-Z) from the Hojo veranda (East is -X on left when facing -Z, West is +X on right!)
    clusters = [
        # Cluster 1 (East, 5 stones: 1 tall triad peak + 4 satellites)
        ((-8.6, -2.6, 1.55, 1.15), [
            (-8.5, -2.5, 0.52, 1.05),
            (-9.3, -2.8, 0.34, 0.48),
            (-7.8, -2.4, 0.32, 0.44),
            (-8.8, -1.9, 0.28, 0.36),
            (-8.1, -3.1, 0.26, 0.34),
        ]),
        # Cluster 2 (East-Center, 2 stones)
        ((-3.8, -5.8, 1.10, 0.85), [
            (-3.6, -5.7, 0.46, 0.72),
            (-4.4, -6.0, 0.30, 0.38),
        ]),
        # Cluster 3 (Center, 3 stones)
        ((0.4, -3.2, 1.25, 0.90), [
            (0.4, -3.1, 0.42, 0.58),
            (-0.3, -3.4, 0.30, 0.36),
            (1.1, -3.0, 0.28, 0.34),
        ]),
        # Cluster 4 (West-Center, 2 stones)
        ((4.8, -5.6, 1.05, 0.82), [
            (4.7, -5.5, 0.38, 0.52),
            (5.4, -5.8, 0.32, 0.42),
        ]),
        # Cluster 5 (West, 3 stones)
        ((8.8, -3.4, 1.35, 0.95), [
            (8.6, -3.3, 0.48, 0.82),
            (9.5, -3.6, 0.34, 0.46),
            (8.1, -3.8, 0.26, 0.34),
        ]),
    ]
    for (mx, mz, mrx, mrz), rocks in clusters:
        # Sculpted velvety emerald moss island collar beneath each stone cluster
        yield "moss", taper_cylinder_y(mx, mz, 0.02, 0.14, max(mrx, mrz), max(mrx, mrz) * 0.82, sections=14)
        for rx, rz, rad, h in rocks:
            # Faceted natural Kyoto garden granite rock (ishi) rising organically out of the moss pad!
            yield "ishi", taper_cylinder_y(rx, rz, 0.06, 0.06 + h, rad, rad * 0.48, sections=7)

    # Low Weathered Oil-Clay Earthen Garden Wall (Aburadobei) enclosing South (-8.8), West (+12.5) & East (-12.5)!
    # South wall (z = -8.85, low height = 1.95m so borrowed scenery Kyoto trees rise dramatically behind it!)
    yield "sangi", block(-12.8, 12.8, 0.0, 0.36, -9.15, -8.55)
    yield "dais", block(-12.6, 12.6, 0.36, 1.88, -9.05, -8.65)
    # Narrow pitched tiled coping roof atop the oil-clay Aburadobei wall!
    for k in range(44):
        xa = -12.8 + k * (25.6 / 44.0)
        xb = -12.8 + (k + 1) * (25.6 / 44.0)
        yield "kawara", block(xa + 0.01, xb - 0.01, 1.86, 2.08, -9.42, -8.28)
    yield "ridge", block(-12.9, 12.9, 2.06, 2.24, -8.98, -8.72)

    # West & East Aburadobei wing walls rising cleanly from the south wall back to the Hojo eaves!
    for side in (-1, 1):
        wx = side * 12.65
        yield "sangi", block(wx - 0.30, wx + 0.30, 0.0, 0.36, -8.95, 2.85)
        yield "dais", block(wx - 0.20, wx + 0.20, 0.36, 1.95, -8.85, 2.75)
        for k in range(20):
            za = -8.95 + k * (11.8 / 20.0)
            zb = -8.95 + (k + 1) * (11.8 / 20.0)
            yield "kawara", block(wx - 0.56, wx + 0.56, 1.92, 2.14, za + 0.01, zb - 0.01)
        yield "ridge", block(wx - 0.14, wx + 0.14, 2.12, 2.28, -9.0, 2.90)

    # Borrowed Scenery (Shakkei) Kyoto Maple & Pine Grove rising peacefully behind the Aburadobei wall!
    for tx, tz, h in [(-9.8, -10.4, 4.4), (-3.5, -10.6, 5.2), (3.8, -10.5, 4.8), (10.2, -10.4, 4.2)]:
        yield "brace", taper_cylinder_y(tx, tz, -0.15, h * 0.62, 0.22, 0.11, sections=10)
        for dx, dz, ty, rad in [(0.0, 0.0, h * 0.58, 1.55), (-0.7, 0.2, h * 0.72, 1.25), (0.6, -0.2, h * 0.84, 1.05)]:
            yield "moss", taper_cylinder_y(tx + dx, tz + dz, ty, ty + 0.55, rad, rad * 0.60, sections=12)
    # Stone rain-gutter gravel drain (inubashiri) running directly beneath the Hojo eaves (z = 1.4 .. 2.4)!
    for ix in range(-12, 13, 2):
        yield "flagstone", block(ix - 0.96, ix + 0.96, -0.16, 0.04, 1.55, 11.45)


def _hojo_abbots_hall():
    """Elevated Muromachi Hojo Zen Abbot's Residence overlooking the 15-stone Karesansui rock garden!"""
    sx, sy, sz = ENGAWA_SHIKII_STATION
    x0, x1 = -11.60, 11.60
    z_eng = 1.65
    z_front = 2.85
    z_back = 10.65

    # 1. Explicit signature Hojo Engawa Veranda + Grooved Shoji Track (Shikii) Joint at (-2.40, 1.25, 2.85)!
    yield from _engawa_shikii_joinery(sx, sy, sz)

    # 2. Under-floor granite pads, cypress stilts, sleeper girders & deep hinoki Engawa viewing veranda!
    pxs = (-11.2, -8.4, -5.6, -2.4, 0.4, 3.2, 6.0, 8.8, 11.2)
    pzs = (2.85, 5.45, 8.05, 10.55)
    for x in pxs:
        for z in pzs:
            if abs(x - sx) < 0.05 and abs(z - sz) < 0.05:
                continue
            yield "sangi", taper_cylinder_y(x, z, 0.0, 0.26, 0.24, 0.18, sections=10)
            yield "stilt", block(x - 0.10, x + 0.10, 0.24, Y_FLOOR - 0.24, z - 0.10, z + 0.10)
    # Sleepers & floor framing (leaving clean gap for signature Engawa joinery x in [-3.75..-1.05], z in [1.6..3.8]!)
    for z in pzs:
        if abs(z - sz) < 0.05:
            yield "keta", block(x0, sx - 1.35, Y_FLOOR - 0.36, Y_FLOOR - 0.12, z - 0.11, z + 0.11)
            yield "keta", block(sx + 1.35, x1, Y_FLOOR - 0.36, Y_FLOOR - 0.12, z - 0.11, z + 0.11)
        else:
            yield "keta", block(x0, x1, Y_FLOOR - 0.36, Y_FLOOR - 0.12, z - 0.11, z + 0.11)
    for x in pxs:
        z_s = 3.85 if abs(x - sx) < 0.05 else z_eng
        yield "keta", block(x - 0.10, x + 0.10, Y_FLOOR - 0.28, Y_FLOOR - 0.04, z_s, z_back)

    # Polished hinoki Engawa veranda planks (where visitors sit gazing at the 15-stone garden!)
    yield "board", block(x0, sx - 1.30, Y_FLOOR - 0.04, Y_FLOOR + 0.04, z_eng, z_front + 0.10)
    yield "board", block(sx + 1.30, x1, Y_FLOOR - 0.04, Y_FLOOR + 0.04, z_eng, z_front + 0.10)
    yield "board", block(x0, x1, Y_FLOOR - 0.04, Y_FLOOR + 0.04, z_front + 0.10, z_back)
    # Garden-facing low granite shoe-removal stone (kutsu-nugi-ishi) beside the veranda
    yield "sangi", block(-0.95, 0.95, 0.02, 0.42, 0.95, 1.62)

    # 3. Six-Room Muromachi Zen Hojo Tatami Interior, Painted Fusuma & Central Shitsuchu Zen Altar!
    for ix in range(-5, 5):
        for iz in range(4):
            tx0 = ix * 2.15 + 0.20
            tz0 = 3.15 + iz * 1.75
            yield "black", block(tx0, tx0 + 2.04, Y_FLOOR + 0.04, Y_FLOOR + 0.08, tz0, tz0 + 1.64)
            yield "tatami", block(tx0 + 0.05, tx0 + 1.99, Y_FLOOR + 0.05, Y_FLOOR + 0.09, tz0 + 0.05, tz0 + 1.59)
    # Central Zen Butsudan Altar & Golden Calligraphy Scroll in Shitsuchu (x = -2.4 .. +2.4, z = 9.2)!
    yield "dark_wood", block(-2.25, 2.25, Y_FLOOR + 0.08, Y_FLOOR + 0.88, 8.85, 10.35)
    yield "gold", block(-1.15, 1.15, Y_FLOOR + 0.88, Y_FLOOR + 1.35, 9.25, 10.05)
    yield "gold", taper_cylinder_y(0.0, 9.65, Y_FLOOR + 1.32, Y_FLOOR + 2.38, 0.42, 0.22, sections=14)
    # Flanking painted ink-wash Fusuma interior screen partitions (white_lacquer + dark cedar rails)
    for px in (-4.4, 4.4):
        yield "white_lacquer", block(px - 0.05, px + 0.05, Y_FLOOR + 0.08, Y_EAVE - 0.92, 4.2, 10.2)
        yield "dark_wood", block(px - 0.07, px + 0.07, Y_EAVE - 0.96, Y_EAVE - 0.84, 3.0, 10.4)

    # 4. Hojo Timber Columns, Luminous Front Shoji Facade & White Plaster Upper Ranma!
    for x in pxs:
        for z in (z_front, z_back):
            yield "hashira", block(x - 0.11, x + 0.11, Y_FLOOR + 0.04, Y_EAVE, z - 0.11, z + 0.11)
        if x in (pxs[0], pxs[-1]):
            yield "hashira", block(x - 0.11, x + 0.11, Y_FLOOR + 0.04, Y_EAVE, z_eng - 0.05, z_eng + 0.17)
    for z in (z_eng, z_front, z_back):
        yield "keta", block(x0 - 0.25, x1 + 0.25, Y_EAVE - 0.26, Y_EAVE + 0.06, z - 0.13, z + 0.13)
    for x in pxs:
        yield "beam", block(x - 0.12, x + 0.12, Y_EAVE - 0.24, Y_EAVE + 0.04, z_eng, z_back)

    # Front Shoji sliding screen bays along z = 2.85 (leaving central bays wide open to frame the rock garden!)
    yield "plaster", block(x0 + 0.12, x1 - 0.12, Y_EAVE - 0.88, Y_EAVE - 0.24, z_front - 0.07, z_front + 0.07)
    yield "plaster", block(x0 + 0.12, x1 - 0.12, Y_FLOOR + 0.08, Y_EAVE - 0.24, z_back - 0.14, z_back)
    for side in (-1, 1):
        xe = side * 11.20
        yield "plaster", block(xe - 0.08, xe + 0.08, Y_FLOOR + 0.08, Y_EAVE - 0.24, z_front + 0.12, z_back - 0.12)
    # Flanking luminous Shoji bays (excluding central open bay & signature Shikii joinery bay x in [-3.4..-1.4]!)
    for xa, xb in [(-11.1, -8.5), (-8.3, -5.7), (3.3, 5.9), (6.1, 8.7), (8.9, 11.1)]:
        yield "shoji", block(xa + 0.08, xb - 0.08, Y_FLOOR + 0.06, Y_EAVE - 0.88, z_front - 0.04, z_front + 0.04)
        for k in range(6):
            mx = xa + 0.12 + k * ((xb - xa - 0.24) / 5.0)
            yield "renji", block(mx - 0.02, mx + 0.02, Y_FLOOR + 0.06, Y_EAVE - 0.88, z_front - 0.06, z_front + 0.06)

    # 5. Sweeping Graceful Kokera-buki Wood-Shingle Hojo Irimoya Roof & Attic Trusses!
    cz_r = 6.25
    for x in (-8.4, -4.2, 0.0, 4.2, 8.4):
        yield "truss", block(x - 0.13, x + 0.13, Y_EAVE + 0.04, Y_EAVE + 0.34, z_front, z_back)
        yield "king", block(x - 0.11, x + 0.11, Y_EAVE + 0.34, Y_EAVE + 4.05, cz_r - 0.11, cz_r + 0.11)
    yield "spine", block(-10.2, 10.2, Y_EAVE + 3.98, Y_EAVE + 4.32, cz_r - 0.15, cz_r + 0.15)

    yield from sori_roof(
        a=14.45,
        b=7.15,
        run=3.85,
        rise=2.15,
        y=Y_EAVE + 0.02,
        rows=11,
        corner_lift=0.52,
        tile_density=4.6,
        cx=0.0,
        cz=cz_r,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=10.65,
        half_z=3.35,
        y_base=Y_EAVE + 2.14,
        rise=2.45,
        cx=0.0,
        cz=cz_r,
        steps=12,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        role_gegyo="sill",
        ridge_extend=0.85,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Ryōan-ji Hōjō & 15-Stone Karesansui Garden."""
    yield from _karesansui_fifteen_stone_garden()
    yield from _hojo_abbots_hall()
