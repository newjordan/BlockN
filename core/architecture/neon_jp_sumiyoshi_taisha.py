"""Sumiyoshi Taisha — Sumiyoshi-zukuri Grand Shrine & Taiko-bashi Drum Bridge (Osaka).

Features Japan's archetypal straight-roofed `Sumiyoshi-zukuri` National Treasure
shrine: gable-end (`tsuma-iri`) entrance, bright vermilion columns against pure
white plaster walls, straight steep cypress-bark `kirizuma` roof planes crowned
with dramatic crossed `chigi` finials and five `katsuogi` ridge billets, an
elevated `tamagaki` fenced sanctuary terrace, a square-pillared Sumiyoshi
`kaku-torii`, and the legendary high-arched crimson `Taiko-bashi` drum bridge
spanning the reflection pond.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    solid,
    taper_cylinder_y,
)

# Signature Sumiyoshi-zukuri Straight-Gable Ridge Apex + Crossed Chigi + Katsuogi Joinery Station
SUMIYOSHI_RIDGE_STATION = (0.0, 9.20, 0.25)

Y_PRECINCT = 1.25
Y_FLOOR = 2.65
Y_EAVE = 5.95
Y_RIDGE = 9.20


def _sumiyoshi_ridge_apex_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Sumiyoshi-zukuri Straight-Gable Ridge Apex at (0, 9.20, 0.25):
    vermilion gable king-post (hashira) + twin sloped straight hafu barge rafters (kanawa_a, kanawa_b)
    + heavy ridge purlin (spine) + crossed diagonal chigi gable horns notched in a half-lap saddle
    (ari_o, ari_me) + tapered kusabi ridge wedge + vertical hardwood shachi-sen pin + front katsuogi billet!
    """
    # 1. Vermilion gable king-post (tsuka / muna-bashira) rising cleanly to support the ridge beam
    yield "hashira", block(sx - 0.14, sx + 0.14, sy - 1.55, sy - 0.02, sz - 0.14, sz + 0.14)
    # Horizontal gable collar tie-beam (nuki) bracing the king-post
    yield "nuki", block(sx - 1.55, sx + 1.55, sy - 1.28, sy - 1.02, sz - 0.10, sz + 0.10)

    # 2. Twin straight steep Sumiyoshi barge rafters (kanawa_a left -X, kanawa_b right +X) mitering at apex!
    prof_l = [
        (sx - 2.05, sy - 1.78),
        (sx - 1.85, sy - 2.00),
        (sx + 0.06, sy - 0.10),
        (sx - 0.06, sy + 0.12),
    ]
    prof_r = [
        (sx + 0.06, sy + 0.12),
        (sx - 0.06, sy - 0.10),
        (sx + 1.85, sy - 2.00),
        (sx + 2.05, sy - 1.78),
    ]
    yield "kanawa_a", extrude_xy(prof_l, sz - 0.14, sz + 0.14)
    yield "kanawa_b", extrude_xy(prof_r, sz - 0.14, sz + 0.14)

    # 3. Heavy central ridge purlin segment (munagi, role spine) seated squarely over king-post & rafter miter!
    yield "spine", block(sx - 0.18, sx + 0.18, sy - 0.12, sy + 0.28, sz - 0.52, sz + 1.55)

    # 4. Iconic Crossed Straight-Cut Sumiyoshi Chigi Horns (ari_o & ari_me) half-lapped over the ridge!
    chigi_l = [
        (sx - 1.15, sy - 1.05),
        (sx - 0.94, sy - 1.24),
        (sx + 1.48, sy + 1.52),
        (sx + 1.22, sy + 1.74),
    ]
    chigi_r = [
        (sx + 1.15, sy - 1.05),
        (sx + 0.94, sy - 1.24),
        (sx - 1.48, sy + 1.52),
        (sx - 1.22, sy + 1.74),
    ]
    yield "ari_o", extrude_xy(chigi_l, sz - 0.13, sz + 0.01)
    yield "ari_me", extrude_xy(chigi_r, sz - 0.01, sz + 0.13)

    # 5. Tapered locking kusabi ridge collar wedge & vertical hardwood shachi-sen apex pin!
    yield "kusabi", block(sx - 0.34, sx + 0.34, sy + 0.26, sy + 0.44, sz - 0.16, sz + 0.16)
    yield "shachi_sen", block(sx - 0.06, sx + 0.06, sy - 0.42, sy + 0.72, sz - 0.06, sz + 0.06)

    # 6. First heavy horizontal cigar-shaped Katsuogi ridge billet seated directly behind the chigi!
    kz = sz + 1.12
    yield "gold", block(sx - 0.96, sx + 0.96, sy + 0.32, sy + 0.68, kz - 0.18, kz + 0.18)
    for side_x in (-1, 1):
        yield "gold", block(sx + side_x * 0.94 - 0.06, sx + side_x * 0.94 + 0.06, sy + 0.36, sy + 0.64, kz - 0.15, kz + 0.15)


def _pond_taiko_bashi_and_torii():
    """Sacred reflection pond, high-arched crimson Taiko-bashi drum bridge & square Sumiyoshi kaku-torii."""
    # Sacred pond spanning front (-Z: z = -13.2 .. -4.2)
    yield "water", block(-10.5, 10.5, -0.32, 0.08, -13.4, -4.15)
    # Stone pond banks & south approach bank
    yield "ishi", block(-10.5, 10.5, -0.25, Y_PRECINCT - 0.14, -4.35, -3.95)
    yield "ishi", block(-10.5, 10.5, -0.25, 0.95, -13.5, -12.8)
    yield "flagstone", block(-10.5, 10.5, 0.0, 0.95, -15.8, -13.3)
    # Stone promenade & elevated shrine terrace (z = -4.15 .. +11.6)
    yield "sangi", block(-10.5, 10.5, Y_PRECINCT - 0.16, Y_PRECINCT, -4.38, -3.92)
    for ix in range(-10, 11, 2):
        for iz in range(-3, 12, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, 0.0, Y_PRECINCT, iz - 0.96, iz + 0.96)

    # Iconic High-Arched Crimson Taiko-bashi (Sorihashi Drum Bridge) spanning z = -12.8 .. -4.2!
    hw = 1.95
    z_s, z_n = -12.8, -4.2
    z_mid = 0.5 * (z_s + z_n)
    half_l = 0.5 * (z_n - z_s)
    # Twin stone bridge abutments & central stone water pier piers
    yield "sangi", block(-hw - 0.25, hw + 0.25, -0.20, 1.05, z_s - 0.35, z_s + 0.55)
    yield "sangi", block(-hw - 0.25, hw + 0.25, -0.20, Y_PRECINCT + 0.05, z_n - 0.55, z_n + 0.35)
    for px in (-1.35, 0.0, 1.35):
        for pz in (-10.1, -6.9):
            yield "sangi", block(px - 0.18, px + 0.18, -0.30, 2.25, pz - 0.18, pz + 0.18)

    # Dramatic high semicircular timber arch ribs (radius ~4.8m, crown rising to y = 3.55m!)
    n_seg = 18
    for k in range(n_seg):
        u0 = -1.0 + 2.0 * k / n_seg
        u1 = -1.0 + 2.0 * (k + 1) / n_seg
        um = 0.5 * (u0 + u1)
        za = z_mid + u0 * half_l
        zb = z_mid + u1 * half_l
        # Steep drum-bridge circular-like arch profile
        y_base = 1.08 + 0.15 * (um + 1.0) * 0.5
        arch_y = y_base + 2.38 * math.cos(um * math.pi * 0.5)
        # Three arched dark-timber structural ribs under the deck
        for rx in (-hw + 0.18, 0.0, hw - 0.18):
            yield "beam", block(rx - 0.14, rx + 0.14, arch_y - 0.42, arch_y - 0.02, za, zb)
        # Stepped wooden drum-bridge walkway treads
        yield "tread", block(-hw + 0.16, hw - 0.16, arch_y - 0.04, arch_y + 0.12, za + 0.02, zb - 0.02)
        # Vibrant vermilion arched balustrades & gilded giboshi finials!
        for side in (-1, 1):
            rx = side * (hw - 0.12)
            yield "vermilion", block(rx - 0.08, rx + 0.08, arch_y + 0.72, arch_y + 0.88, za, zb)
            yield "vermilion", block(rx - 0.06, rx + 0.06, arch_y + 0.36, arch_y + 0.46, za, zb)
            if k % 3 == 0 or k == n_seg - 1:
                zm = 0.5 * (za + zb)
                yield "vermilion", block(rx - 0.09, rx + 0.09, arch_y, arch_y + 0.96, zm - 0.09, zm + 0.09)
                yield "gold", taper_cylinder_y(rx, zm, arch_y + 0.96, arch_y + 1.22, 0.10, 0.035, sections=10)

    # Distinctive Square-Pillared Sumiyoshi Kaku-Torii framing the precinct entrance at z = -3.15!
    tz = -3.15
    for side in (-1, 1):
        tx = side * 2.15
        yield "sangi", block(tx - 0.34, tx + 0.34, Y_PRECINCT, Y_PRECINCT + 0.48, tz - 0.34, tz + 0.34)
        yield "sangi", block(tx - 0.24, tx + 0.24, Y_PRECINCT + 0.46, Y_PRECINCT + 5.15, tz - 0.24, tz + 0.24)
    # Straight square-section nuki tie & kasagi top lintel (hallmark of Sumiyoshi kaku-torii!)
    yield "sangi", block(-2.95, 2.95, Y_PRECINCT + 3.95, Y_PRECINCT + 4.30, tz - 0.18, tz + 0.18)
    yield "sangi", block(-3.45, 3.45, Y_PRECINCT + 5.05, Y_PRECINCT + 5.48, tz - 0.28, tz + 0.28)
    yield "black", block(-3.55, 3.55, Y_PRECINCT + 5.46, Y_PRECINCT + 5.62, tz - 0.32, tz + 0.32)
    yield "gold", block(-0.34, 0.34, Y_PRECINCT + 4.30, Y_PRECINCT + 5.06, tz - 0.22, tz + 0.22)

    # Vermilion & white Tamagaki sacred precinct fence with slatted shrine pickets & granite lanterns!
    for side in (-1, 1):
        # Front fence wings leaving central portal around Torii open
        fx0, fx1 = (2.85, 8.65) if side > 0 else (-8.65, -2.85)
        yield "sangi", block(fx0, fx1, Y_PRECINCT, Y_PRECINCT + 0.48, -3.28, -3.02)
        yield "plaster", block(fx0, fx1, Y_PRECINCT + 0.46, Y_PRECINCT + 1.15, -3.20, -3.10)
        yield "vermilion", block(fx0, fx1, Y_PRECINCT + 1.12, Y_PRECINCT + 1.26, -3.24, -3.06)
        yield "vermilion", block(fx0, fx1, Y_PRECINCT + 1.62, Y_PRECINCT + 1.76, -3.26, -3.04)
        for k in range(16):
            px = fx0 + 0.18 + k * ((fx1 - fx0 - 0.36) / 15.0)
            yield "vermilion", block(px - 0.045, px + 0.045, Y_PRECINCT + 1.18, Y_PRECINCT + 1.66, -3.20, -3.10)
        yield "kawara", block(fx0 - 0.1, fx1 + 0.1, Y_PRECINCT + 1.74, Y_PRECINCT + 1.98, -3.48, -2.82)
        # Side tamagaki walls with vermilion slatted upper gallery
        sx_f = side * 8.65
        yield "sangi", block(sx_f - 0.14, sx_f + 0.14, Y_PRECINCT, Y_PRECINCT + 0.48, -3.25, 10.85)
        yield "plaster", block(sx_f - 0.08, sx_f + 0.08, Y_PRECINCT + 0.46, Y_PRECINCT + 1.15, -3.20, 10.80)
        yield "vermilion", block(sx_f - 0.12, sx_f + 0.12, Y_PRECINCT + 1.12, Y_PRECINCT + 1.26, -3.24, 10.84)
        yield "vermilion", block(sx_f - 0.12, sx_f + 0.12, Y_PRECINCT + 1.62, Y_PRECINCT + 1.76, -3.24, 10.84)
        for k in range(34):
            pz = -3.0 + k * (13.6 / 33.0)
            yield "vermilion", block(sx_f - 0.05, sx_f + 0.05, Y_PRECINCT + 1.18, Y_PRECINCT + 1.66, pz - 0.045, pz + 0.045)
        yield "kawara", block(sx_f - 0.34, sx_f + 0.34, Y_PRECINCT + 1.74, Y_PRECINCT + 1.98, -3.30, 10.90)
    # Rear tamagaki wall
    yield "sangi", block(-8.75, 8.75, Y_PRECINCT, Y_PRECINCT + 0.48, 10.72, 10.98)
    yield "plaster", block(-8.70, 8.70, Y_PRECINCT + 0.46, Y_PRECINCT + 1.55, 10.78, 10.92)
    yield "kawara", block(-8.85, 8.85, Y_PRECINCT + 1.70, Y_PRECINCT + 1.94, 10.52, 11.18)

    # Eight iconic Sumiyoshi granite shrine lanterns (ishidoro) lining the pond bank & sanctuary approach!
    for lx, lz, y_l in [
        (-4.2, -13.9, 0.95), (4.2, -13.9, 0.95),
        (-4.6, -3.65, Y_PRECINCT), (4.6, -3.65, Y_PRECINCT),
        (-5.2, -1.25, Y_PRECINCT), (5.2, -1.25, Y_PRECINCT),
        (-5.2, 4.45, Y_PRECINCT), (5.2, 4.45, Y_PRECINCT),
    ]:
        yield "sangi", taper_cylinder_y(lx, lz, y_l, y_l + 0.32, 0.42, 0.28, sections=6)
        yield "ishi", cylinder_y(lx, lz, y_l + 0.30, y_l + 1.32, 0.14, sections=10)
        yield "sangi", taper_cylinder_y(lx, lz, y_l + 1.30, y_l + 1.55, 0.20, 0.36, sections=6)
        yield "lantern", cylinder_y(lx, lz, y_l + 1.53, y_l + 1.98, 0.22, sections=6)
        yield "sangi", taper_cylinder_y(lx, lz, y_l + 1.96, y_l + 2.34, 0.48, 0.08, sections=6)
        yield "gold", taper_cylinder_y(lx, lz, y_l + 2.32, y_l + 2.52, 0.08, 0.02, sections=8)


def _sumiyoshi_honden_sanctuary():
    """Iconic Sumiyoshi-zukuri Main Sanctuary (Honden): elevated deck, vermilion columns, white plaster,
    dual Gejin/Naijin chambers, front gable stairs, straight cypress-bark roof, chigi & 5 katsuogi!
    """
    sx, sy, sz = SUMIYOSHI_RIDGE_STATION
    x_lo, x_hi = -3.35, 3.35
    z_lo, z_hi = 0.25, 8.65

    # 1. Raised stone plinth & stout under-floor cypress stilts (yuka-bashira)
    yield "ishi", block(x_lo - 0.75, x_hi + 0.75, Y_PRECINCT, Y_PRECINCT + 0.45, z_lo - 0.75, z_hi + 0.75)
    cxs = (-3.20, -1.08, 1.08, 3.20)
    czs = (0.40, 2.45, 4.50, 6.55, 8.50)
    for x in cxs:
        for z in czs:
            yield "sangi", cylinder_y(x, z, Y_PRECINCT + 0.42, Y_PRECINCT + 0.62, 0.24, sections=10)
            yield "stilt", cylinder_y(x, z, Y_PRECINCT + 0.60, Y_FLOOR - 0.22, 0.16, sections=12)

    # Under-floor joists, thick hinoki shrine deck & perimeter veranda (mawari-en)
    for x in cxs:
        yield "keta", block(x - 0.13, x + 0.13, Y_FLOOR - 0.28, Y_FLOOR - 0.04, z_lo - 0.55, z_hi + 0.55)
    for z in czs:
        yield "keta", block(x_lo - 0.55, x_hi + 0.55, Y_FLOOR - 0.28, Y_FLOOR - 0.04, z - 0.13, z + 0.13)
    yield "board", block(x_lo - 0.68, x_hi + 0.68, Y_FLOOR - 0.04, Y_FLOOR + 0.08, z_lo - 0.68, z_hi + 0.68)

    # Bright vermilion perimeter balustrade (koran) with gilded giboshi caps encircling the Honden veranda!
    yield from balustrade_run(x_lo - 0.62, z_lo - 0.62, -1.35, z_lo - 0.62, Y_FLOOR + 0.08, height=0.88, post_step=1.4, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(1.35, z_lo - 0.62, x_hi + 0.62, z_lo - 0.62, Y_FLOOR + 0.08, height=0.88, post_step=1.4, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(x_lo - 0.62, z_hi + 0.62, x_hi + 0.62, z_hi + 0.62, Y_FLOOR + 0.08, height=0.88, post_step=1.8, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(x_lo - 0.62, z_lo - 0.62, x_lo - 0.62, z_hi + 0.62, Y_FLOOR + 0.08, height=0.88, post_step=1.8, role_rail="vermilion", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(x_hi + 0.62, z_lo - 0.62, x_hi + 0.62, z_hi + 0.62, Y_FLOOR + 0.08, height=0.88, post_step=1.8, role_rail="vermilion", role_cap="black", role_giboshi="gold")

    # 2. Front Gable-End Ceremonial Stairs (Tsuma-iri entrance!) with vermilion handrails
    for s in range(7):
        sy0 = Y_PRECINCT + s * ((Y_FLOOR - Y_PRECINCT) / 7.0)
        sy1 = Y_PRECINCT + (s + 1) * ((Y_FLOOR - Y_PRECINCT) / 7.0)
        z0 = (z_lo - 0.68) - (7 - s) * 0.28
        z1 = (z_lo - 0.68) - (6 - s) * 0.28 + 0.06
        yield "tread", block(-1.25, 1.25, sy0, sy1, z0, z1)
    for side in (-1, 1):
        rx = side * 1.32
        yield "vermilion", block(rx - 0.08, rx + 0.08, Y_PRECINCT, Y_FLOOR + 0.85, z_lo - 2.68, z_lo - 0.62)
        yield "gold", taper_cylinder_y(rx, z_lo - 2.60, Y_PRECINCT + 0.85, Y_PRECINCT + 1.12, 0.10, 0.03, sections=10)

    # 3. Iconic Bright Vermilion Round Columns & Pure White Lime-Plaster Walls!
    for ix, x in enumerate(cxs):
        for iz, z in enumerate(czs):
            if ix in (0, 3) or iz in (0, 4) or iz == 2:
                yield "vermilion", cylinder_y(x, z, Y_FLOOR + 0.06, Y_EAVE, 0.18, sections=14)
    # White plaster enclosure walls with bright vermilion horizontal nuki rails (Sumiyoshi signature contrast!)
    for side in (-1, 1):
        x = side * 3.20
        yield "plaster", block(x - 0.09, x + 0.09, Y_FLOOR + 0.08, Y_EAVE - 0.24, z_lo + 0.18, z_hi - 0.18)
        for ry in (Y_FLOOR + 0.65, Y_FLOOR + 2.15, Y_EAVE - 0.30):
            yield "vermilion", block(x - 0.15, x + 0.15, ry - 0.09, ry + 0.09, z_lo + 0.08, z_hi - 0.08)
    # Rear white plaster wall & interior partition separating outer Gejin and inner sacred Naijin!
    yield "plaster", block(x_lo + 0.18, x_hi - 0.18, Y_FLOOR + 0.08, Y_EAVE - 0.24, z_hi - 0.24, z_hi - 0.06)
    yield "plaster", block(x_lo + 0.18, -0.95, Y_FLOOR + 0.08, Y_EAVE - 0.24, 4.42, 4.58)
    yield "plaster", block(0.95, x_hi - 0.18, Y_FLOOR + 0.08, Y_EAVE - 0.24, 4.42, 4.58)
    # Front gable-end plaster wings flanking the golden sanctuary portal!
    yield "plaster", block(x_lo + 0.18, -1.08, Y_FLOOR + 0.08, Y_EAVE - 0.24, z_lo + 0.06, z_lo + 0.24)
    yield "plaster", block(1.08, x_hi - 0.18, Y_FLOOR + 0.08, Y_EAVE - 0.24, z_lo + 0.06, z_lo + 0.24)
    yield "vermilion", block(-1.18, 1.18, Y_EAVE - 0.65, Y_EAVE - 0.24, z_lo + 0.04, z_lo + 0.26)
    # Twin vermilion & gold sanctuary double doors swung open + sacred gilded mirror shrine altar inside Naijin!
    for side in (-1, 1):
        dx = side * 0.96
        yield "vermilion", block(dx - 0.07, dx + 0.07, Y_FLOOR + 0.08, Y_EAVE - 0.66, z_lo - 0.65, z_lo + 0.14)
        yield "gold", block(dx - 0.09, dx + 0.09, Y_FLOOR + 1.15, Y_FLOOR + 1.48, z_lo - 0.45, z_lo - 0.15)
    # Sacred gilded Naijin inner altar & circular mirror (shinkyo) in the rear chamber (z = 6.8)!
    yield "dais", block(-1.45, 1.45, Y_FLOOR + 0.08, Y_FLOOR + 0.72, 6.25, 7.65)
    yield "vermilion", block(-1.25, 1.25, Y_FLOOR + 0.72, Y_FLOOR + 1.15, 6.45, 7.45)
    yield "gold", cylinder_y(0.0, 6.95, Y_FLOOR + 1.15, Y_FLOOR + 1.45, 0.45, sections=14)
    yield "gold", block(-0.42, 0.42, Y_FLOOR + 1.45, Y_FLOOR + 2.28, 6.88, 7.02)

    # Eaves beams & interior tie trusses
    for x in cxs:
        yield "keta", block(x - 0.15, x + 0.15, Y_EAVE - 0.26, Y_EAVE + 0.08, z_lo - 0.25, z_hi + 0.25)
    for z in czs:
        yield "beam", block(x_lo - 0.25, x_hi + 0.25, Y_EAVE - 0.22, Y_EAVE + 0.10, z - 0.14, z + 0.14)
        if z > 1.5:
            yield "king", block(-0.12, 0.12, Y_EAVE + 0.10, Y_RIDGE - 0.08, z - 0.12, z + 0.12)
            yield "truss", block(-1.65, 1.65, Y_EAVE + 1.45, Y_EAVE + 1.72, z - 0.10, z + 0.10)

    # 4. Explicit Signature Sumiyoshi Straight-Gable Ridge Apex Joinery at Front Gable (0, 9.20, 0.25)!
    yield from _sumiyoshi_ridge_apex_joinery(sx, sy, sz)

    # 5. Pure Straight Steep Sumiyoshi-zukuri Cypress-Bark Kirizuma Roof (ZERO concave curve!)
    # Flanking ridge beam behind the signature apex spine (z = sz + 1.55 .. z_hi + 0.95)
    yield "spine", block(-0.18, 0.18, Y_RIDGE - 0.12, Y_RIDGE + 0.28, sz + 1.55, z_hi + 0.95)
    # Straight roof bark shingle planes spanning z = z_lo - 0.85 .. z_hi + 0.85, x = ±4.75 up to ridge x = 0!
    z_r0, z_r1 = z_lo - 0.85, z_hi + 0.85
    nz = 46
    ns = 24
    for side_x in (-1, 1):
        for iz in range(nz):
            za = z_r0 + (z_r1 - z_r0) * iz / nz
            zb = z_r0 + (z_r1 - z_r0) * (iz + 1) / nz
            for j in range(ns):
                t0, t1 = j / ns, (j + 1) / ns
                # Pure linear straight pitch from outer eave (x=±4.75, y=Y_EAVE-0.45) to ridge (x=0, y=Y_RIDGE+0.25)!
                x0 = side_x * 4.75 * (1.0 - t0)
                x1 = side_x * 4.75 * (1.0 - t1)
                y0 = (Y_EAVE - 0.45) + (Y_RIDGE + 0.25 - (Y_EAVE - 0.45)) * t0
                y1 = (Y_EAVE - 0.45) + (Y_RIDGE + 0.25 - (Y_EAVE - 0.45)) * t1
                # Slanted watertight roof shingle prism
                pts = [
                    (x0, y0), (x1, y1), (x1, y1 + 0.22), (x0, y0 + 0.22),
                ]
                yield "brace", extrude_xy(pts, za + 0.01, zb - 0.01)
                if iz % 2 == 0 and j < 5:
                    yield "taruki", extrude_xy([(x0, y0 - 0.14), (x1, y1 - 0.14), (x1, y1), (x0, y0)], za + 0.05, zb - 0.05)

    # White plaster triangular gable infill panels (front & rear gable triangles!)
    for gz in (z_lo + 0.15, z_hi - 0.15):
        prof_g = [(-3.25, Y_EAVE + 0.05), (3.25, Y_EAVE + 0.05), (0.0, Y_RIDGE - 0.12)]
        yield "plaster", extrude_xy(prof_g, gz - 0.08, gz + 0.08)
    # Dark heavy gable bargeboards with gold ornamental plates at rear gable (front uses kanawa_a/b!)
    for side_x in (-1, 1):
        prof_b = [
            (side_x * 4.80, Y_EAVE - 0.50),
            (side_x * 4.60, Y_EAVE - 0.72),
            (0.0, Y_RIDGE + 0.10),
            (0.0, Y_RIDGE + 0.36),
        ]
        yield "barge", extrude_xy(prof_b, z_r1 - 0.22, z_r1 + 0.06)
        # Lower outer front barge extension below kanawa_a/b
        prof_bf = [
            (side_x * 4.80, Y_EAVE - 0.50),
            (side_x * 4.60, Y_EAVE - 0.72),
            (side_x * 1.85, Y_RIDGE - 2.00),
            (side_x * 2.05, Y_RIDGE - 1.78),
        ]
        yield "barge", extrude_xy(prof_bf, z_r0 - 0.06, z_r0 + 0.22)

    # Heavy straight dark ridge box & remaining 4 gilded horizontal Katsuogi billets + rear crossed Chigi!
    yield "dark_wood", block(-0.28, 0.28, Y_RIDGE + 0.18, Y_RIDGE + 0.42, z_r0 - 0.10, z_r1 + 0.10)
    # Remaining 4 Katsuogi billets evenly spaced along ridge (total 5 including front signature billet!)
    for kz in (2.85, 4.35, 5.85, 7.35):
        yield "gold", block(-0.96, 0.96, Y_RIDGE + 0.32, Y_RIDGE + 0.68, kz - 0.18, kz + 0.18)
    # Rear crossed straight-cut Chigi horns at z = z_hi!
    for side_x in (-1, 1):
        ch_pts = [
            (side_x * -1.15, Y_RIDGE - 1.05),
            (side_x * -0.94, Y_RIDGE - 1.24),
            (side_x * 1.48, Y_RIDGE + 1.52),
            (side_x * 1.22, Y_RIDGE + 1.74),
        ]
        yield "gold", extrude_xy(ch_pts, z_hi - 0.10, z_hi + 0.10)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Sumiyoshi Taisha & Taiko-bashi Bridge."""
    yield from _pond_taiko_bashi_and_torii()
    yield from _sumiyoshi_honden_sanctuary()
