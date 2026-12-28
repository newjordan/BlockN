"""Dōgo Onsen Honkan — Three-Storey Meiji Timber Bathhouse & Shinrokaku Heron Drum-Tower (Matsuyama, 1894 CE).

Features Japan's iconic three-storey Meiji-period public hot-spring bathhouse
(Important Cultural Property): sunken granite-coped `Kami-no-Yu` thermal bath
hall with central stone `Yugama` spring spout, `karahafu` entrance canopy with
crimson `noren`, overhanging 2nd- and 3rd-storey `shoji` & `tatami` tea-lounge
galleries, stacked curved `irimoya` tiled roofs, and the unmistakable crowning
crimson-mullioned `Shinrokaku` drum-tower housing the Meiji `Toki-daiko` drum
and topped by the sculpted white `Shirasagi` heron finial.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    balustrade_run,
    block,
    chidori_hafu,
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

# Signature Crowning Shinrokaku Drum-Tower Frame + Meiji Toki-daiko Drum Suspension Station
SHINROKAKU_DRUM_STATION = (0.0, 12.15, 0.0)

Y_BASE = 0.40
Y_FL2 = 4.35
Y_FL3 = 8.15
Y_TOWER = 12.15


def _shinrokaku_drum_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Shinrokaku Drum-Tower Frame & Toki-daiko Suspension Assembly at (0, 12.15, 0):
    cross-lapped perimeter base sills (kanawa_a along X, kanawa_b along Z) + 4 crimson drum-tower
    corner posts (vermilion) + tapered corner kusabi wedges + overhead drum suspension yoke beam
    (ari_o) + vertical hardwood locking draw-pin (shachi_sen) + forged-iron hanger straps (hoop) +
    central golden Meiji Toki-daiko time-keeping drum (gold & dark_wood)!
    """
    hr = 1.18
    h_post = 2.05

    # 1. Cross-lapped base sill ring seating the Shinrokaku pavilion squarely atop the 3rd-floor roof ridge!
    for side_z in (-1, 1):
        yield "kanawa_a", block(sx - hr - 0.24, sx + hr + 0.24, sy - 0.16, sy + 0.08, sz + side_z * hr - 0.11, sz + side_z * hr + 0.11)
    for side_x in (-1, 1):
        yield "kanawa_b", block(sx + side_x * hr - 0.11, sx + side_x * hr + 0.11, sy - 0.08, sy + 0.16, sz - hr - 0.24, sz + hr + 0.24)

    # 2. Four crimson corner mullions (hashira) rising from the cross-lapped sill corners + tapered kusabi wedges!
    for side_x in (-1, 1):
        for side_z in (-1, 1):
            px, pz = sx + side_x * hr, sz + side_z * hr
            yield "hashira", block(px - 0.11, px + 0.11, sy + 0.08, sy + h_post, pz - 0.11, pz + 0.11)
            yield "kusabi", block(px + side_x * 0.12 - 0.06, px + side_x * 0.12 + 0.06, sy + 0.04, sy + 0.22, pz - 0.08, pz + 0.08)

    # 3. Overhead horizontal drum-suspension beam (ari_o) spanning across the drum chamber at top of posts!
    yield "ari_o", block(sx - hr - 0.18, sx + hr + 0.18, sy + h_post - 0.26, sy + h_post + 0.06, sz - 0.13, sz + 0.13)
    # Central vertical hardwood draw-pin (shachi_sen) locking the drum hanger saddle into ari_o!
    yield "shachi_sen", block(sx - 0.055, sx + 0.055, sy + h_post - 0.42, sy + h_post + 0.34, sz - 0.055, sz + 0.055)

    # 4. Forged-iron suspension straps (hoop) & Meiji Toki-daiko time-keeping drum hanging dead-center!
    for side_x in (-1, 1):
        yield "hoop", block(sx + side_x * 0.32 - 0.035, sx + side_x * 0.32 + 0.035, sy + 1.05, sy + h_post + 0.08, sz - 0.05, sz + 0.05)
    # Horizontal barrel-shaped drum body (aligned along Z so drumhead faces front -Z!)
    n_s = 12
    for side_z in (-1, 1):
        yield "gold", block(sx - 0.42, sx + 0.42, sy + 0.62, sy + 1.46, sz + side_z * 0.32 - 0.06, sz + side_z * 0.32 + 0.06)
    yield "dark_wood", block(sx - 0.48, sx + 0.48, sy + 0.56, sy + 1.52, sz - 0.30, sz + 0.30)
    # Decorative gilded drumhead medallions facing -Z and +Z
    yield "white_lacquer", block(sx - 0.34, sx + 0.34, sy + 0.70, sy + 1.38, sz - 0.41, sz - 0.35)
    yield "white_lacquer", block(sx - 0.34, sx + 0.34, sy + 0.70, sy + 1.38, sz + 0.35, sz + 0.41)


def _shirasagi_white_heron_finial(cx: float, y0: float, cz: float):
    """Sculpted white-lacquer Shirasagi (White Heron/Egret) finial perched atop the Shinrokaku roof!"""
    # Bronze lotus pedestal
    yield "bronze", taper_cylinder_y(cx, cz, y0, y0 + 0.24, 0.34, 0.20, sections=12)
    # Slender heron legs & oval feathered body
    for dx in (-0.08, 0.08):
        yield "white_lacquer", cylinder_y(cx + dx, cz, y0 + 0.22, y0 + 0.62, 0.035, sections=8)
    yield "white_lacquer", taper_cylinder_y(cx, cz, y0 + 0.58, y0 + 1.02, 0.26, 0.16, sections=12)
    # Graceful curved S-neck, crested head & pointed beak facing -Z!
    yield "white_lacquer", cylinder_y(cx, cz - 0.14, y0 + 0.96, y0 + 1.44, 0.075, sections=10)
    yield "white_lacquer", block(cx - 0.09, cx + 0.09, y0 + 1.38, y0 + 1.56, cz - 0.32, cz - 0.06)
    yield "gold", block(cx - 0.035, cx + 0.035, y0 + 1.42, y0 + 1.50, cz - 0.62, cz - 0.28)
    # Sweeping outstretched white heron wings on ±X!
    for side in (-1, 1):
        prof_w = [
            (cx + side * 0.16, y0 + 0.74),
            (cx + side * 0.96, y0 + 1.24),
            (cx + side * 1.12, y0 + 1.06),
            (cx + side * 0.22, y0 + 0.58),
        ]
        if side < 0:
            prof_w = list(reversed(prof_w))
        yield "white_lacquer", extrude_xy(prof_w, cz - 0.06, cz + 0.06)


def _ground_bath_hall_and_facade():
    """Street flagstones, sunken Kami-no-Yu granite thermal bath pool + Yugama spout, Karahafu porch & noren."""
    # Cobblestone Dogo Onsen street apron
    for ix in range(-12, 13, 2):
        for iz in range(-9, 10, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    # Raised granite bathhouse base plinth (x = -7.8..+7.8, z = -5.4..+5.4)
    yield "ishi", block(-7.9, 7.9, 0.0, Y_BASE, -5.5, 5.5)

    # Iconic Sunken Granite Kami-no-Yu Thermal Bath Pool inside the ground floor (x = -4.6..+4.6, z = -2.2..+3.8)!
    yield "sangi", block(-4.85, 4.85, Y_BASE, Y_BASE + 0.42, -2.45, -2.05)
    yield "sangi", block(-4.85, 4.85, Y_BASE, Y_BASE + 0.42, 3.65, 4.05)
    yield "sangi", block(-4.85, -4.45, Y_BASE, Y_BASE + 0.42, -2.05, 3.65)
    yield "sangi", block(4.45, 4.85, Y_BASE, Y_BASE + 0.42, -2.05, 3.65)
    # Steaming mineral hot-spring water filling the bath hall!
    yield "water", block(-4.48, 4.48, Y_BASE + 0.04, Y_BASE + 0.34, -2.08, 3.68)
    # Famous Central Carved Granite Yugama (Cylindrical Hot-Spring Spout Pillar crowned with golden bowl!)
    yield "sangi", taper_cylinder_y(0.0, 0.80, Y_BASE + 0.06, Y_BASE + 1.55, 0.68, 0.56, sections=14)
    yield "ishi", cylinder_y(0.0, 0.80, Y_BASE + 1.52, Y_BASE + 2.15, 0.42, sections=14)
    yield "gold", taper_cylinder_y(0.0, 0.80, Y_BASE + 2.12, Y_BASE + 2.45, 0.34, 0.48, sections=14)

    # Ground-floor timber colonnade grid
    gxs = (-7.6, -5.0, -2.5, 0.0, 2.5, 5.0, 7.6)
    gzs = (-5.2, -2.6, 4.2, 5.2)
    for ix, x in enumerate(gxs):
        for iz, z in enumerate(gzs):
            if iz == 1 and 1 <= ix <= 5:
                continue
            yield "hashira", block(x - 0.14, x + 0.14, Y_BASE, Y_FL2, z - 0.14, z + 0.14)

    # Ground-floor dark Meiji cedar wainscoting (shitami), translucent shoji & vertical street grilles (koshi)!
    for side in (-1, 1):
        x = side * 7.6
        yield "shitami", block(x - 0.09, x + 0.09, Y_BASE + 0.06, Y_FL2 - 0.15, -5.1, 5.1)
    yield "plaster", block(-7.5, 7.5, Y_BASE + 0.06, Y_FL2 - 0.15, 5.12, 5.26)
    # Front bathhouse street facade along z = -5.2 (leaving grand central entrance x = -2.2..+2.2 open!)
    for xa, xb in [(-7.5, -2.5), (2.5, 7.5)]:
        yield "shitami", block(xa + 0.12, xb - 0.12, Y_BASE + 0.06, Y_BASE + 1.35, -5.28, -5.12)
        yield "shoji", block(xa + 0.16, xb - 0.16, Y_BASE + 1.35, Y_FL2 - 0.85, -5.24, -5.16)
        yield "plaster", block(xa + 0.12, xb - 0.12, Y_FL2 - 0.85, Y_FL2 - 0.12, -5.28, -5.12)
        for k in range(11):
            gx = xa + 0.25 + k * ((xb - xa - 0.50) / 10.0)
            yield "renji", block(gx - 0.032, gx + 0.032, Y_BASE + 1.35, Y_FL2 - 0.85, -5.28, -5.12)

    # Grand Front Karahafu Entrance Porch projecting at z = -7.2..-5.2 + Crimson Bathhouse Noren Curtain!
    for px in (-2.35, 2.35):
        yield "sangi", block(px - 0.22, px + 0.22, 0.0, 0.36, -7.15, -6.75)
        yield "hashira", block(px - 0.15, px + 0.15, 0.34, Y_FL2 - 0.25, -7.08, -6.82)
    # Hanging 4-panel crimson-and-white Dogo Onsen Noren entrance curtains!
    for k in range(4):
        nx0 = -1.95 + k * 1.00
        yield "vermilion", block(nx0, nx0 + 0.88, Y_FL2 - 1.55, Y_FL2 - 0.45, -7.00, -6.92)
        yield "white_lacquer", block(nx0 + 0.28, nx0 + 0.60, Y_FL2 - 1.22, Y_FL2 - 0.82, -7.02, -6.90)
    # Iconic undulating Karahafu porch canopy over the bathhouse entrance!
    yield from karahafu_gable(
        cx=0.0,
        y=Y_FL2 - 0.30,
        z=-7.05,
        half_w=2.85,
        rise=1.75,
        depth=2.25,
        side=-1,
        role_cap="kawara",
        role_barge="dark_wood",
        role_gable="plaster",
        role_gegyo="gold",
    )


def _upper_galleries_roofs_and_shinrokaku():
    """2nd & 3rd floor Meiji tatami tea-galleries, stacked curved roofs, Shinrokaku drum tower & White Heron!"""
    sx, sy, sz = SHINROKAKU_DRUM_STATION

    # 1. Second-Floor Deck, Tatami Tea-Lounge, Overhanging Shoji Veranda & Sweeping 1st-Storey Roof Skirt!
    for x in (-7.6, -5.0, -2.5, 0.0, 2.5, 5.0, 7.6):
        yield "beam", block(x - 0.14, x + 0.14, Y_FL2 - 0.32, Y_FL2 - 0.04, -5.2, 5.2)
    for z in (-5.2, -2.0, 1.5, 5.2):
        yield "keta", block(-7.8, 7.8, Y_FL2 - 0.30, Y_FL2 - 0.04, z - 0.14, z + 0.14)
    yield "board", block(-7.6, 7.6, Y_FL2 - 0.04, Y_FL2 + 0.06, -5.2, 5.2)
    # Black-bordered woven tatami tea-room mats across the 2nd floor!
    for ix in range(-3, 3):
        for iz in range(-2, 2):
            tx0, tz0 = ix * 2.15 + 0.15, iz * 1.95 + 0.15
            yield "black", block(tx0, tx0 + 2.02, Y_FL2 + 0.06, Y_FL2 + 0.10, tz0, tz0 + 1.82)
            yield "tatami", block(tx0 + 0.05, tx0 + 1.97, Y_FL2 + 0.07, Y_FL2 + 0.11, tz0 + 0.05, tz0 + 1.77)

    # First-storey wide overhanging eaves roof encircling the bathhouse
    yield from sori_roof(a=9.65, b=7.25, run=2.45, rise=1.45, y=Y_FL2 - 0.12, rows=6, corner_lift=0.45, tile_density=3.4)

    # 2nd-floor timber gallery columns, glowing continuous shoji screen bays & dark Meiji timber railings!
    f2x, f2z = 7.25, 4.95
    for x in (-f2x, -4.8, -2.4, 0.0, 2.4, 4.8, f2x):
        for z in (-f2z, f2z):
            yield "hashira", block(x - 0.12, x + 0.12, Y_FL2 + 0.06, Y_FL3, z - 0.12, z + 0.12)
    for z in (-2.4, 0.0, 2.4):
        for x in (-f2x, f2x):
            yield "hashira", block(x - 0.12, x + 0.12, Y_FL2 + 0.06, Y_FL3, z - 0.12, z + 0.12)
    # Continuous glowing shoji & cedar-mullion bathhouse veranda glazing on 2nd floor!
    for side in (-1, 1):
        z = side * f2z
        yield "shoji", block(-f2x + 0.14, f2x - 0.14, Y_FL2 + 0.95, Y_FL3 - 0.65, z - 0.06, z + 0.06)
        yield "plaster", block(-f2x + 0.14, f2x - 0.14, Y_FL3 - 0.65, Y_FL3 - 0.08, z - 0.09, z + 0.09)
        for k in range(25):
            mx = -f2x + 0.30 + k * ((2 * f2x - 0.60) / 24.0)
            yield "renji", block(mx - 0.025, mx + 0.025, Y_FL2 + 0.95, Y_FL3 - 0.65, z - 0.09, z + 0.09)
        yield from balustrade_run(-f2x, z + side * 0.16, f2x, z + side * 0.16, Y_FL2 + 0.08, height=0.88, post_step=2.4, role_rail="dark_wood", role_cap="sill", role_giboshi="gold")
        x = side * f2x
        yield "shoji", block(x - 0.06, x + 0.06, Y_FL2 + 0.95, Y_FL3 - 0.65, -f2z + 0.14, f2z - 0.14)
        yield "plaster", block(x - 0.09, x + 0.09, Y_FL3 - 0.65, Y_FL3 - 0.08, -f2z + 0.14, f2z - 0.14)
        yield from balustrade_run(x + side * 0.16, -f2z, x + side * 0.16, f2z, Y_FL2 + 0.08, height=0.88, post_step=2.4, role_rail="dark_wood", role_cap="sill", role_giboshi="gold")

    # 2. Third-Floor Private Pavilion Deck (5.25 x 3.85 m), Tatami Rooms & Sweeping 2nd-Storey Roof!
    yield from sori_roof(a=9.15, b=6.85, run=3.85, rise=2.15, y=Y_FL3 - 0.08, rows=8, corner_lift=0.58, tile_density=3.6)
    yield from chidori_hafu(cx=0.0, y=Y_FL3 + 0.65, z=-6.25, half_w=2.85, rise=1.95, depth=2.15, side=-1)

    f3x, f3z = 5.25, 3.85
    for x in (-f3x, -2.6, 0.0, 2.6, f3x):
        yield "beam", block(x - 0.13, x + 0.13, Y_FL3 - 0.28, Y_FL3 - 0.04, -f3z, f3z)
    yield "board", block(-f3x, f3x, Y_FL3 - 0.04, Y_FL3 + 0.06, -f3z, f3z)
    # 3rd-floor tatami mats & columns
    for ix in range(-2, 2):
        for iz in range(-1, 1):
            tx0, tz0 = ix * 2.25 + 0.2, iz * 2.45 + 0.2
            yield "tatami", block(tx0, tx0 + 2.05, Y_FL3 + 0.06, Y_FL3 + 0.11, tz0, tz0 + 2.25)
    for x in (-f3x, -2.6, 0.0, 2.6, f3x):
        for z in (-f3z, f3z):
            yield "hashira", block(x - 0.12, x + 0.12, Y_FL3 + 0.06, Y_TOWER - 1.15, z - 0.12, z + 0.12)
    for side in (-1, 1):
        z = side * f3z
        yield "shoji", block(-f3x + 0.12, f3x - 0.12, Y_FL3 + 0.85, Y_TOWER - 1.65, z - 0.06, z + 0.06)
        yield "plaster", block(-f3x + 0.12, f3x - 0.12, Y_TOWER - 1.65, Y_TOWER - 1.15, z - 0.09, z + 0.09)
        for k in range(17):
            mx = -f3x + 0.30 + k * ((2 * f3x - 0.60) / 16.0)
            yield "renji", block(mx - 0.025, mx + 0.025, Y_FL3 + 0.85, Y_TOWER - 1.65, z - 0.09, z + 0.09)
        yield from balustrade_run(-f3x, z + side * 0.16, f3x, z + side * 0.16, Y_FL3 + 0.08, height=0.82, post_step=2.2, role_rail="dark_wood", role_cap="sill", role_giboshi="gold")
        x = side * f3x
        yield "shoji", block(x - 0.06, x + 0.06, Y_FL3 + 0.85, Y_TOWER - 1.65, -f3z + 0.12, f3z - 0.12)
        yield "plaster", block(x - 0.09, x + 0.09, Y_TOWER - 1.65, Y_TOWER - 1.15, -f3z + 0.12, f3z - 0.12)

    # 3rd-floor curved roof skirt framing the central Shinrokaku Drum-Tower base!
    for x in (-3.6, 0.0, 3.6):
        yield "truss", block(x - 0.13, x + 0.13, Y_TOWER - 1.25, Y_TOWER - 0.92, -f3z, f3z)
    yield from sori_roof(a=7.25, b=5.65, run=5.65 - 1.35, rise=1.25, y=Y_TOWER - 1.18, rows=8, corner_lift=0.62, tile_density=3.8)

    # 3. Iconic Crowning Crimson-Mullioned Shinrokaku Drum-Tower + Toki-daiko Drum + White Heron!
    yield from _shinrokaku_drum_joinery(sx, sy, sz)
    # Crimson Meiji stained-glass & lattice shoji drum-tower walls encircling the Toki-daiko drum!
    hr = 1.18
    for side in (-1, 1):
        z = side * hr
        yield "vermilion", block(-hr - 0.06, hr + 0.06, Y_TOWER + 0.16, Y_TOWER + 0.42, z - 0.08, z + 0.08)
        yield "vermilion", block(-hr - 0.06, hr + 0.06, Y_TOWER + 1.88, Y_TOWER + 2.08, z - 0.08, z + 0.08)
        for k in range(5):
            mx = -0.82 + k * 0.41
            yield "vermilion", block(mx - 0.035, mx + 0.035, Y_TOWER + 0.40, Y_TOWER + 1.90, z - 0.06, z + 0.06)
        x = side * hr
        yield "vermilion", block(x - 0.08, x + 0.08, Y_TOWER + 0.16, Y_TOWER + 0.42, -hr - 0.06, hr + 0.06)
        yield "vermilion", block(x - 0.08, x + 0.08, Y_TOWER + 1.88, Y_TOWER + 2.08, -hr - 0.06, hr + 0.06)
        for k in range(5):
            mz = -0.82 + k * 0.41
            yield "vermilion", block(x - 0.06, x + 0.06, Y_TOWER + 0.40, Y_TOWER + 1.90, mz - 0.035, mz + 0.035)
    # Graceful pyramidal tiled Shinrokaku roof crowning the crimson drum tower!
    yield from sori_roof(a=2.35, b=2.35, run=2.15, rise=1.65, y=Y_TOWER + 2.04, rows=6, corner_lift=0.48, tile_density=4.2)
    # Sculpted White Shirasagi Heron spreading its wings at the very summit (y = 15.8 .. 17.4m)!
    yield from _shirasagi_white_heron_finial(0.0, Y_TOWER + 3.68, 0.0)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Dōgo Onsen Honkan Bathhouse."""
    yield from _ground_bath_hall_and_facade()
    yield from _upper_galleries_roofs_and_shinrokaku()
