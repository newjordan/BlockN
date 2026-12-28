"""Ginkaku-ji Silver Pavilion (Kannonden, Kyoto, 1482 CE), Kogetsudai Moon-Viewing
Sand Cone, Ginshadan Raked Sea of Silver Sand, & Togudo Scholar Hall: Higashiyama
wabi-sabi timber masterpiece — unpainted Shoin lower floor + weathered dark-wood
Zen katomado upper pavilion crowned by a bronze Ho-o phoenix, beside the sculpted
truncated-cone white-sand Kogetsudai, wave-raked Ginshadan dry garden, and moss pond.
"""
from __future__ import annotations

from math import cos, pi, sin
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    irimoya_upper_gable,
    katomado_bay,
    phoenix_finial,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference Higashiyama Shoin corner post + mitered Nageshi tie-rail + Katomado sill joint station!
SHOIN_CORNER_STATION = (-6.5 + 3.6, 4.75, 1.5 - 3.1)


def shoin_nageshi_corner_joint(
    cx: float,
    y_sill: float,
    cz: float,
    arm_len: float = 1.45,
    post_w: float = 0.24,
    rail_h: float = 0.22,
    rail_t: float = 0.16,
):
    """Authentic Higashiyama Shoin corner column (`sumi-bashira`) wrapped by mitered `nageshi` tie-rails
    pinned with decorative bronze nail-covers (`kugikakushi` -> `gold`) & upper corner `keta` tenon!
    """
    hw = post_w / 2.0
    # Corner cypress column shaft (y_sill - 0.65 .. y_sill + 1.55)
    yield "hashira", block(cx - hw, cx + hw, y_sill - 0.65, y_sill + 1.55, cz - hw, cz + hw)
    # Two orthogonal exterior Nageshi tie-rails wrapping cleanly around the south (-Z) & east (+X) column faces!
    yield "kanawa_a", block(cx - arm_len, cx + hw + rail_t, y_sill, y_sill + rail_h, cz - hw - rail_t, cz - hw)
    yield "kanawa_b", block(cx + hw, cx + hw + rail_t, y_sill, y_sill + rail_h, cz - hw, cz + arm_len)
    # Decorative bronze-gold Kugikakushi nail-cover studs pinning the nageshi to the corner post!
    yield "gold", block(cx - 0.06, cx + 0.06, y_sill + 0.06, y_sill + 0.16, cz - hw - rail_t - 0.04, cz - hw - rail_t)
    yield "gold", block(cx + hw + rail_t, cx + hw + rail_t + 0.04, y_sill + 0.06, y_sill + 0.16, cz - 0.06, cz + 0.06)
    # Upper notched corner keta eaves tenon & transverse hardwood pin (`shachi_sen`) at y_sill + 1.15!
    yield "keta", block(cx - arm_len, cx + hw, y_sill + 1.15, y_sill + 1.42, cz - hw, cz + hw)
    yield "shachi_sen", block(cx - 0.05, cx + 0.05, y_sill + 1.22, y_sill + 1.35, cz - hw - 0.14, cz + hw + 0.14)


def _karesansui_sand_garden_and_moss_pond():
    """Sculpted white-sand Kogetsudai moon-viewing cone, wave-raked Ginshadan Sea of Silver Sand, & Kinkyo-chi moss pond."""
    # Deep mossy Kyoto hillside temple grounds
    yield "moss", block(-18.5, 20.5, -0.45, 0.0, -14.5, 16.5)

    # 1) Kinkyo-chi Mirror Moss Pond wrapping the west & south sides of the Silver Pavilion!
    yield "water", block(-17.0, 2.2, -0.40, -0.02, -12.5, 7.2)
    # Pavilion stone peninsula extending into the moss pond under Kannonden (cx = -6.5, cz = 1.5)
    yield "ishi", block(-12.2, -0.8, -0.35, 0.52, -3.6, 6.8)
    yield "sangi", block(-11.6, -1.4, 0.52, 0.80, -3.0, 6.2)
    # Sculpted granite pond rocks & flat stone garden stepping bridge!
    for rx, rz, rad in [(-13.8, -6.5, 1.35), (-3.2, -7.8, 1.65), (-14.5, 3.2, 1.15)]:
        yield "ishi", taper_cylinder_y(rx, rz, -0.35, 0.72, rad, rad * 0.65, sections=7)
        yield "moss", taper_cylinder_y(rx, rz, 0.72, 0.88, rad * 0.62, rad * 0.38, sections=7)
    # Natural flat granite slab bridge crossing the narrow pond neck at z = -3.8
    yield "sangi", block(-1.2, 2.6, 0.02, 0.28, -4.6, -3.0)

    # 2) ICONIC KOGETSUDAI (Moon-Viewing Truncated White-Sand Cone) centered at (5.6, 0.0, -5.8)!
    kx, kz = 5.6, -5.8
    # Crisp stone curb base + 12 finely stepped concentric white Shirakawa sand cone rings (height = 2.15 m!)
    yield "ishi", cylinder_y(kx, kz, 0.0, 0.14, 2.85, sections=24)
    n_k = 12
    for i in range(n_k):
        t0, t1 = i / n_k, (i + 1) / n_k
        ya = 0.14 + 2.05 * t0
        yb = 0.14 + 2.05 * t1
        ra = 2.68 - 1.25 * t0
        rb = 2.68 - 1.25 * t1
        yield "white_lacquer", taper_cylinder_y(kx, kz, ya, yb, ra, rb, sections=28)
    # Flat moon-reflecting raked top platter
    yield "approach", cylinder_y(kx, kz, 2.19, 2.24, 1.40, sections=24)

    # 3) ICONIC GINSHADAN ("Sea of Silver Sand") — 60cm-tall white sand terrace carved into 26 wave-raked ridges!
    # Occupies x in [8.8, 18.8], z in [-11.5, 3.5]!
    gx0, gx1, gz0, gz1 = 9.0, 18.8, -11.5, 3.5
    yield "ishi", block(gx0 - 0.18, gx1 + 0.18, 0.0, 0.25, gz0 - 0.18, gz1 + 0.18)
    yield "white_lacquer", block(gx0, gx1, 0.0, 0.42, gz0, gz1)
    # 26 crisp triangular-crested parallel raked sand wave ridges running along X across the Sea of Silver Sand!
    n_waves = 26
    zs_w = np.linspace(gz0 + 0.15, gz1 - 0.15, n_waves + 1)
    for za, zb in zip(zs_w[:-1], zs_w[1:]):
        zm = 0.5 * (za + zb)
        # Triangular wave crest profile extruded along X!
        pts_w = [(float(za), 0.42), (float(zb), 0.42), (float(zm), 0.64)]
        from .neon_jp_kigumi import extrude_zy
        yield "white_lacquer", extrude_zy(pts_w, gx0 + 0.08, gx1 - 0.08)


def _ginkaku_silver_pavilion():
    """Two-storey Higashiyama Ginkaku-ji Kannonden (Shoin Floor 1 + Zen Katomado Floor 2 + Bronze Ho-o Phoenix)."""
    cx, cz = -6.5, 1.5
    y0 = 0.80
    y1 = 4.55
    y2 = 8.20

    # --- FLOOR 1 (Shinkuden — Shoin Scholar Residence Style, a1 = 4.6, b1 = 3.8) ---
    a1, b1 = 4.6, 3.8
    yield "board", block(cx - a1 - 0.85, cx + a1 + 0.85, y0, y0 + 0.18, cz - b1 - 0.85, cz + b1 + 0.85)
    y_fl = y0 + 0.18
    # Tatami floor mats inside the serene scholar tea-room
    yield "tatami", block(cx - a1 + 0.15, cx + a1 - 0.15, y_fl, y_fl + 0.08, cz - b1 + 0.15, cz + b1 - 0.15)
    xs1 = np.linspace(cx - a1, cx + a1, 5)
    zs1 = np.linspace(cz - b1, cz + b1, 4)
    for x in xs1:
        for sz in SIDES:
            yield "hashira", block(float(x) - 0.12, float(x) + 0.12, y_fl, y1 - 0.30, cz + sz * b1 - 0.12, cz + sz * b1 + 0.12)
    for z in zs1[1:-1]:
        for sx in SIDES:
            yield "hashira", block(cx + sx * a1 - 0.12, cx + sx * a1 + 0.12, y_fl, y1 - 0.30, float(z) - 0.12, float(z) + 0.12)
    for sz in SIDES:
        yield "keta", block(cx - a1 - 0.2, cx + a1 + 0.2, y1 - 0.30, y1, cz + sz * b1 - 0.14, cz + sz * b1 + 0.14)
        for x0, x1 in zip(xs1[:-1], xs1[1:]):
            yield "dark_wood", block(float(x0) + 0.12, float(x1) - 0.12, y_fl, y_fl + 0.72, cz + sz * b1 - 0.08, cz + sz * b1 + 0.08)
            yield "shoji", block(float(x0) + 0.14, float(x1) - 0.14, y_fl + 0.72, y1 - 0.65, cz + sz * b1 - 0.04, cz + sz * b1 + 0.04)
            yield "plaster", block(float(x0) + 0.12, float(x1) - 0.12, y1 - 0.65, y1 - 0.30, cz + sz * b1 - 0.08, cz + sz * b1 + 0.08)
    for sx in SIDES:
        yield "keta", block(cx + sx * a1 - 0.14, cx + sx * a1 + 0.14, y1 - 0.30, y1, cz - b1 - 0.2, cz + b1 + 0.2)
        for z0, z1 in zip(zs1[:-1], zs1[1:]):
            yield "shoji", block(cx + sx * a1 - 0.04, cx + sx * a1 + 0.04, y_fl + 0.72, y1 - 0.65, float(z0) + 0.14, float(z1) - 0.14)
            yield "dark_wood", block(cx + sx * a1 - 0.08, cx + sx * a1 + 0.08, y_fl, y_fl + 0.72, float(z0) + 0.12, float(z1) - 0.12)
            yield "plaster", block(cx + sx * a1 - 0.08, cx + sx * a1 + 0.08, y1 - 0.65, y1 - 0.30, float(z0) + 0.12, float(z1) - 0.12)

    # Lower sweeping dark cypress-bark (hiwadabuki) skirt roof!
    for sz in SIDES:
        for x in xs1:
            yield from tokyo_bracket(float(x), y1, cz + sz * b1, sz, scale=0.68, axis="z")
    yield from sori_roof(
        a1 + 2.2, b1 + 2.2, run=2.6, rise=1.35, y=y1 + 0.28,
        rows=6, corner_lift=0.45, tile_density=3.8, cx=cx, cz=cz,
        role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="fascia",
        include_rolls=False,
    )

    # --- FLOOR 2 (Choonkaku — Austere Dark-Wood Zen Pavilion with Katomado Flame Windows, a2 = 3.6, b2 = 3.1) ---
    a2, b2 = 3.6, 3.1
    va, vb = a2 + 0.85, b2 + 0.85
    yield "board", block(cx - va, cx + va, y1, y1 + 0.16, cz - vb, cz + vb)
    y_fl2 = y1 + 0.16
    yield from balustrade_run(cx - va, cz - vb, cx + va, cz - vb, y_fl2, height=0.84, role_rail="dark_wood", role_cap="black", role_giboshi="bronze")
    yield from balustrade_run(cx - va, cz + vb, cx + va, cz + vb, y_fl2, height=0.84, role_rail="dark_wood", role_cap="black", role_giboshi="bronze")
    yield from balustrade_run(cx - va, cz - vb, cx - va, cz + vb, y_fl2, height=0.84, role_rail="dark_wood", role_cap="black", role_giboshi="bronze")
    yield from balustrade_run(cx + va, cz - vb, cx + va, cz + vb, y_fl2, height=0.84, role_rail="dark_wood", role_cap="black", role_giboshi="bronze")

    # Embed our explicit verified shoin_nageshi_corner_joint at the South-East upper corner (cx+a2, 4.75, cz-b2)!
    yield from shoin_nageshi_corner_joint(SHOIN_CORNER_STATION[0], SHOIN_CORNER_STATION[1], SHOIN_CORNER_STATION[2])

    xs2 = np.linspace(cx - a2, cx + a2, 4)
    zs2 = np.linspace(cz - b2, cz + b2, 4)
    for x in xs2:
        for sz in SIDES:
            yield "hashira", cylinder_y(float(x), cz + sz * b2, y_fl2, y2 - 0.30, 0.14, sections=10)
    for sz in SIDES:
        yield "keta", block(cx - a2 - 0.16, cx + a2 + 0.16, y2 - 0.30, y2, cz + sz * b2 - 0.14, cz + sz * b2 + 0.14)
    for sx in SIDES:
        yield "keta", block(cx + sx * a2 - 0.14, cx + sx * a2 + 0.14, y2 - 0.30, y2, cz - b2 - 0.16, cz + b2 + 0.16)
    for sz in SIDES:
        for x0, x1 in zip(xs2[:-1], xs2[1:]):
            yield from katomado_bay(float(x0) + 0.14, float(x1) - 0.14, y_fl2, y2 - 0.30, cz + sz * b2, axis="z",
                                    role_wall="dark_wood", role_frame="hashira", role_lattice="shoji")
    for sx in SIDES:
        for z0, z1 in zip(zs2[:-1], zs2[1:]):
            yield from katomado_bay(float(z0) + 0.14, float(z1) - 0.14, y_fl2, y2 - 0.30, cx + sx * a2, axis="x",
                                    role_wall="dark_wood", role_frame="hashira", role_lattice="shoji")

    # Interior tranquil wooden Kannon altar & central spire post
    yield "dais", block(cx - 1.2, cx + 1.2, y_fl2, y_fl2 + 0.72, cz - 0.2, cz + 1.4)
    yield "gold", taper_cylinder_y(cx, cz + 0.6, y_fl2 + 0.72, y_fl2 + 2.05, 0.36, 0.18, sections=10)
    yield "king", block(cx - 0.18, cx + 0.18, y2, 13.0, cz - 0.18, cz + 0.18)

    # Soaring Four-Sided Dark Cypress-Bark Pyramidal Hogyo Roof + Sculpted Bronze Ho-o Phoenix!
    ra, rb = a2 + 2.45, b2 + 2.45
    eave_y = y2 + 0.25
    roof_rise = 4.25
    for turn in range(4):
        half, depth = (ra, rb) if turn % 2 == 0 else (rb, ra)
        run_h, run_d = half - 0.50, depth - 0.50
        count = max(10, round(half * 4.0))
        rows = 10
        for i in range(count):
            u = 2.0 * (i + _U) / count - 1.0
            for j in range(rows):
                t = (j + _W) / rows
                x = u * (half - run_h * t)
                z = -depth + run_d * t
                h = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.80 * (u ** 8) * ((1.0 - t) ** 2)
                for _ in range(turn):
                    x, z = -z, x
                yield "dark_wood", solid(np.column_stack((x + cx, h + 0.14 * _V, z + cz)))
                if j == 0:
                    yield "fascia", solid(np.column_stack((x + cx, h - 0.20 + 0.10 * _V, z + cz)))
                if i % 2 == 0:
                    v = (u - (2 * i + 1) / count + 1) * 0.28 + (2 * i + 1) / count - 1
                    hr = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.80 * (v ** 8) * ((1.0 - t) ** 2)
                    xx, zz = v * (half - run_h * t), -depth + run_d * t
                    for _ in range(turn):
                        xx, zz = -zz, xx
                    yield "taruki", solid(np.column_stack((xx + cx, hr - 0.15 + 0.14 * _V, zz + cz)))
    apex_y = eave_y + roof_rise + 0.14
    yield "bronze", taper_cylinder_y(cx, cz, apex_y, apex_y + 0.45, 0.72, 0.46, sections=8)
    yield from phoenix_finial(cx, apex_y + 0.45, cz, scale=1.18, facing_z=-1, role="bronze")


def _togudo_scholar_hall():
    """Historic Togudo (Dojinsai 4.5-tatami tearoom hall, 1486 CE) overlooking the Sea of Silver Sand at (11.5, 9.8)!"""
    tx, tz = 11.5, 9.8
    ta, tb = 5.4, 4.0
    y0, y1 = 0.45, 3.85
    yield "ishi", block(tx - ta - 0.6, tx + ta + 0.6, 0.0, y0, tz - tb - 0.6, tz + tb + 0.6)
    yield "board", block(tx - ta - 0.5, tx + ta + 0.5, y0, y0 + 0.16, tz - tb - 0.5, tz + tb + 0.5)
    yield "tatami", block(tx - ta + 0.2, tx + ta - 0.2, y0 + 0.16, y0 + 0.24, tz - tb + 0.2, tz + tb - 0.2)
    xs = np.linspace(tx - ta, tx + ta, 5)
    for x in xs:
        for sz in SIDES:
            yield "hashira", block(float(x) - 0.11, float(x) + 0.11, y0 + 0.16, y1 - 0.26, tz + sz * tb - 0.11, tz + sz * tb + 0.11)
    for sz in SIDES:
        yield "keta", block(tx - ta - 0.2, tx + ta + 0.2, y1 - 0.26, y1, tz + sz * tb - 0.12, tz + sz * tb + 0.12)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            yield "shoji", block(float(x0) + 0.12, float(x1) - 0.12, y0 + 0.24, y1 - 0.55, tz + sz * tb - 0.04, tz + sz * tb + 0.04)
            yield "plaster", block(float(x0) + 0.12, float(x1) - 0.12, y1 - 0.55, y1 - 0.26, tz + sz * tb - 0.08, tz + sz * tb + 0.08)
    for sx in SIDES:
        yield "plaster", block(tx + sx * ta - 0.08, tx + sx * ta + 0.08, y0 + 0.16, y1 - 0.26, tz - tb, tz + tb)
    yield from sori_roof(
        ta + 2.0, tb + 2.0, run=3.2, rise=1.75, y=y1 + 0.15,
        rows=6, corner_lift=0.42, tile_density=3.2, cx=tx, cz=tz,
        role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="hashira",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=ta - 1.2, half_z=tb - 1.2, y_base=y1 + 1.90, rise=1.85,
        cx=tx, cz=tz, steps=7, role_roof="dark_wood", role_gable="plaster", role_barge="dark_wood", role_ridge="soot",
    )


def members():
    """Yield all watertight solid members of Ginkaku-ji Silver Pavilion, Kogetsudai, Ginshadan & Togudo."""
    yield from _karesansui_sand_garden_and_moss_pond()
    yield from _ginkaku_silver_pavilion()
    yield from _togudo_scholar_hall()
