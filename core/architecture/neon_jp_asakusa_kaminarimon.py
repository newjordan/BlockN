"""Sensō-ji Kaminarimon — Great Thunder Gate, Giant Crimson Chōchin Lantern & Nakamise Arcade (Tokyo).

Features Tokyo's iconic Edo-style `Kaminarimon` ("Thunder Gate") of Senso-ji:
massive vermilion colonnade on granite `soseki` bases, recessed guardian niches
housing sculpted `Fujin` (Wind God with billowing wind-bag) and `Raijin`
(Thunder God ringed by taiko thunder drums), the colossal ribbed vermilion
`O-Chochin` giant paper lantern with black-and-gold lacquer collars suspended
at the central portal, multi-tier vermilion `mitesaki` bracketry, sweeping
`irimoya` `hongawara` roof, and flanking red-columned `Nakamise-dori` arcade
stalls extending northward behind the gate.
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
    mitesaki_bracket,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Kaminarimon Central Portal Rainbow Beam + Giant Lantern Suspension Yoke Station
CHOCHIN_YOKE_STATION = (0.0, 5.25, 0.0)

Y_PLAZA = 0.45
Y_EAVE = 5.65


def _chochin_suspension_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Kaminarimon Central Portal Lantern-Suspension Assembly at (0, 5.25, 0):
    twin inner portal column capitals (hashira) + heavy cambered central portal girder (kanawa_a)
    + orthogonal notched suspension yoke (kanawa_b) + twin tapered kusabi wedges + vertical locking
    draw-pin (shachi_sen) + forged-iron lantern shackle (hoop) + giant Cho-chin upper lacquer collar!
    """
    # 1. Upper shafts & capitals of the twin central portal columns flanking the giant lantern (x = ±2.35)
    for side in (-1, 1):
        px = sx + side * 2.35
        yield "hashira", cylinder_y(px, sz, sy - 1.35, sy + 0.04, 0.28, sections=16)
        yield "masu", block(px - 0.34, px + 0.34, sy - 0.08, sy + 0.14, sz - 0.34, sz + 0.34)

    # 2. Heavy cambered central portal tie-beam (koryo, role kanawa_a) spanning between the twin portal columns!
    n = 10
    top_pts, bot_pts = [], []
    for i in range(n + 1):
        u = -1.0 + 2.0 * i / n
        x = sx + u * 2.55
        camber = 0.26 * (1.0 - u * u)
        top_pts.append((x, sy + 0.10 + camber + 0.42))
        bot_pts.append((x, sy + 0.10 + camber))
    yield "kanawa_a", extrude_xy(top_pts + list(reversed(bot_pts)), sz - 0.22, sz + 0.22)

    # 3. Orthogonal notched saddle suspension yoke (kanawa_b) straddling the cambered tie-beam at x=0!
    prof_yoke = [
        (sz - 0.78, sy + 0.62),
        (sz - 0.78, sy + 0.94),
        (sz + 0.78, sy + 0.94),
        (sz + 0.78, sy + 0.62),
        (sz + 0.24, sy + 0.62),
        (sz + 0.24, sy + 0.38),
        (sz - 0.24, sy + 0.38),
        (sz - 0.24, sy + 0.62),
    ]
    yield "kanawa_b", extrude_zy(prof_yoke, sx - 0.24, sx + 0.24)

    # 4. Twin opposed tapered kusabi locking wedges tightening the saddle yoke onto the rainbow beam!
    for side_z in (-1, 1):
        yield "kusabi", block(sx - 0.32, sx + 0.32, sy + 0.54, sy + 0.72, sz + side_z * 0.32 - 0.10, sz + side_z * 0.32 + 0.10)

    # 5. Vertical hardwood & iron locking pin (shachi_sen) piercing rainbow beam -> saddle yoke -> shackle!
    yield "shachi_sen", block(sx - 0.065, sx + 0.065, sy + 0.16, sy + 1.18, sz - 0.065, sz + 0.065)

    # 6. Forged-iron suspension shackle (hoop) & hanger rod descending from saddle yoke to lantern crown!
    yield "hoop", block(sx - 0.30, sx + 0.30, sy + 0.92, sy + 1.04, sz - 0.14, sz + 0.14)
    for side_x in (-1, 1):
        yield "hoop", block(sx + side_x * 0.26 - 0.04, sx + side_x * 0.26 + 0.04, sy - 0.22, sy + 0.98, sz - 0.12, sz + 0.12)
    yield "hoop", block(sx - 0.30, sx + 0.30, sy - 0.28, sy - 0.14, sz - 0.14, sz + 0.14)
    # Lantern upper black-and-gold lacquer crown collar directly gripped by the shackle!
    yield "black", taper_cylinder_y(sx, sz, sy - 0.58, sy - 0.22, 0.98, 0.84, sections=22)
    yield "gold", cylinder_y(sx, sz, sy - 0.36, sy - 0.26, 0.94, sections=22)


def _giant_kaminarimon_chochin():
    """Colossal 3.6m-tall ribbed crimson Kaminarimon O-Chochin lantern hanging in the central portal!"""
    sx, sy, sz = CHOCHIN_YOKE_STATION
    # Upper collar sits at y = sy - 0.58 .. sy - 0.22 (already yielded by joinery!);
    # Hang the dramatic ribbed crimson paper globe from y = 1.65 up to y = sy - 0.56 (= 4.69)!
    y_bot = 1.72
    y_top = sy - 0.56
    n_ribs = 12
    for k in range(n_ribs):
        t0, t1 = k / n_ribs, (k + 1) / n_ribs
        ya = y_bot + (y_top - y_bot) * t0
        yb = y_bot + (y_top - y_bot) * t1
        # Barrel-curved lantern profile: swells smoothly to 1.48m radius at mid-height!
        r0 = 0.96 + 0.52 * math.sin(math.pi * t0)
        r1 = 0.96 + 0.52 * math.sin(math.pi * t1)
        yield "vermilion", taper_cylinder_y(sx, sz, ya, yb, r0, r1, sections=24)
        # Subtle dark bamboo rib band between paper pleats
        if k > 0:
            yield "dark_wood", cylinder_y(sx, sz, ya - 0.015, ya + 0.015, r0 + 0.02, sections=24)

    # Iconic vertical white-and-black calligraphy cartouche plaque ("Kaminarimon") on the front (-Z) face!
    yield "white_lacquer", block(sx - 0.34, sx + 0.34, y_bot + 0.48, y_top - 0.48, sz - 1.54, sz - 1.38)
    for idx, ky in enumerate([y_top - 0.85, 0.5 * (y_bot + y_top), y_bot + 0.85]):
        yield "black", block(sx - 0.22, sx + 0.22, ky - 0.16, ky + 0.16, sz - 1.57, sz - 1.50)

    # Lower heavy black-lacquer & gold bronze collar ring + carved golden dragon bottom medallion!
    yield "black", taper_cylinder_y(sx, sz, y_bot - 0.34, y_bot + 0.02, 0.84, 0.98, sections=22)
    yield "gold", cylinder_y(sx, sz, y_bot - 0.28, y_bot - 0.18, 0.94, sections=22)
    yield "gold", cylinder_y(sx, sz, y_bot - 0.40, y_bot - 0.32, 0.62, sections=16)


def _fujin_and_raijin_guardians():
    """Sculpted Fujin (Wind God, emerald-patina + wind-bag) & Raijin (Thunder God + ring of drums) in side niches!"""
    # Fujin (Right niche: x = +4.15, z = -0.35) & Raijin (Left niche: x = -4.15, z = -0.35)
    for cx, is_fujin in [(4.15, True), (-4.15, False)]:
        cz = -0.35
        y0 = Y_PLAZA
        body_role = "moss" if is_fujin else "bronze"
        # Cloud pedestal
        yield "sangi", taper_cylinder_y(cx, cz, y0, y0 + 0.58, 0.86, 0.68, sections=12)
        # Dynamic stance legs & gilded waistcloth
        for dx in (-0.22, 0.22):
            yield body_role, taper_cylinder_y(cx + dx, cz, y0 + 0.55, y0 + 1.62, 0.17, 0.13, sections=10)
        yield "gold", taper_cylinder_y(cx, cz, y0 + 1.32, y0 + 1.80, 0.42, 0.28, sections=12)
        # Muscular torso, head & fierce hair crown
        yield body_role, taper_cylinder_y(cx, cz, y0 + 1.75, y0 + 2.62, 0.28, 0.38, sections=12)
        yield body_role, taper_cylinder_y(cx, cz, y0 + 2.62, y0 + 3.00, 0.18, 0.16, sections=12)
        yield "hair", taper_cylinder_y(cx, cz, y0 + 2.96, y0 + 3.22, 0.20, 0.10, sections=10)
        if is_fujin:
            # Billowing white-gold Wind Bag (Kazabukuro) slung high across Fujin's shoulders!
            for k in range(7):
                ang = -1.1 + k * (2.2 / 6.0)
                bx = cx + 0.85 * math.sin(ang)
                by = y0 + 2.55 + 0.72 * math.cos(ang)
                yield "white_lacquer", taper_cylinder_y(bx, cz + 0.18, by - 0.18, by + 0.18, 0.22, 0.22, sections=10)
        else:
            # Iconic Ring of 7 Gilded Taiko Thunder Drums encircling Raijin's shoulders!
            for k in range(7):
                ang = -1.35 + k * (2.70 / 6.0)
                bx = cx + 0.92 * math.sin(ang)
                by = y0 + 2.55 + 0.85 * math.cos(ang)
                yield "gold", cylinder_y(bx, cz + 0.18, by - 0.14, by + 0.14, 0.16, sections=10)


def _kaminarimon_gate_structure():
    """Monumental 3x2-bay Kaminarimon Thunder Gate: granite podium, vermilion colonnade, brackets & irimoya roof."""
    sx, sy, sz = CHOCHIN_YOKE_STATION

    # Paved Senso-ji arrival plaza & Nakamise approach flagstones
    for ix in range(-12, 13, 2):
        for iz in range(-9, 17, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    # Low stepped granite gate podium beneath the Kaminarimon bays
    yield "ishi", block(-6.45, 6.45, 0.0, Y_PLAZA - 0.10, -3.25, 3.25)
    yield "sangi", block(-6.55, 6.55, Y_PLAZA - 0.12, Y_PLAZA, -3.32, 3.32)

    # 12 massive vermilion columns (x = ±5.85, ±2.35; z = -2.45, 0.0, +2.45)
    gxs = (-5.85, -2.35, 2.35, 5.85)
    gzs = (-2.45, 0.0, 2.45)
    for ix, x in enumerate(gxs):
        for iz, z in enumerate(gzs):
            yield "sangi", taper_cylinder_y(x, z, Y_PLAZA, Y_PLAZA + 0.24, 0.42, 0.30, sections=14)
            # Central pair (±2.35, 0.0) stop at sy - 1.32 so the explicit joinery capitals sit cleanly on top!
            if ix in (1, 2) and iz == 1:
                yield "vermilion", cylinder_y(x, z, Y_PLAZA + 0.22, sy - 1.32, 0.28, sections=16)
            else:
                yield "vermilion", cylinder_y(x, z, Y_PLAZA + 0.22, Y_EAVE - 0.35, 0.27, sections=16)
                # Perimeter columns carry lavish 3-tier vermilion & gold mitesaki brackets!
                if iz == 0:
                    yield from mitesaki_bracket(x, Y_EAVE - 0.45, z, side=-1, axis="z", scale=0.88, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")
                elif iz == 2:
                    yield from mitesaki_bracket(x, Y_EAVE - 0.45, z, side=1, axis="z", scale=0.88, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")
                elif ix == 0:
                    yield from mitesaki_bracket(x, Y_EAVE - 0.45, z, side=-1, axis="x", scale=0.88, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")
                elif ix == 3:
                    yield from mitesaki_bracket(x, Y_EAVE - 0.45, z, side=1, axis="x", scale=0.88, role_masu="vermilion", role_hijiki="vermilion", role_makito="gold")

    # Outer Guardian Bays (Fujin on east +4.1, Raijin on west -4.1): white plaster back/side walls & timber grilles!
    for side in (-1, 1):
        xa, xb = (2.35, 5.85) if side > 0 else (-5.85, -2.35)
        xe = side * 5.85
        xi = side * 2.35
        yield "plaster", block(xe - 0.10, xe + 0.10, Y_PLAZA + 0.12, Y_EAVE - 0.45, -2.32, 2.32)
        yield "plaster", block(xi - 0.09, xi + 0.09, Y_PLAZA + 0.12, Y_EAVE - 0.45, -2.25, 2.25)
        yield "plaster", block(xa + 0.22, xb - 0.22, Y_PLAZA + 0.12, Y_EAVE - 0.45, 2.35, 2.52)
        # Front protective timber vertical grille (renji) framing Fujin & Raijin
        yield "sill", block(xa + 0.16, xb - 0.16, Y_PLAZA + 0.04, Y_PLAZA + 0.65, -2.56, -2.34)
        yield "sill", block(xa + 0.16, xb - 0.16, Y_EAVE - 1.15, Y_EAVE - 0.92, -2.56, -2.34)
        for k in range(9):
            gx = xa + 0.36 + k * ((xb - xa - 0.72) / 8.0)
            yield "vermilion", block(gx - 0.045, gx + 0.045, Y_PLAZA + 0.62, Y_EAVE - 1.12, -2.50, -2.40)

    # Perimeter head-beams, upper gilded imperial calligraphy plaque ("Furajinmon") & roof ceiling beams!
    for z in (-2.45, 2.45):
        yield "vermilion", block(-6.25, 6.25, Y_EAVE - 0.88, Y_EAVE - 0.42, z - 0.18, z + 0.18)
        yield "girder", block(-6.85, 6.85, Y_EAVE + 0.18, Y_EAVE + 0.50, z + (-0.85 if z < 0 else 0.85) - 0.18, z + (-0.85 if z < 0 else 0.85) + 0.18)
    for x in (-5.85, 5.85):
        yield "vermilion", block(x - 0.18, x + 0.18, Y_EAVE - 0.88, Y_EAVE - 0.42, -2.85, 2.85)
    # Grand black-and-gold framed imperial nameplate ("Kaminarimon") above front central portal!
    yield "black", block(-1.05, 1.05, Y_EAVE - 0.25, Y_EAVE + 1.15, -2.88, -2.68)
    yield "gold", block(-1.12, 1.12, Y_EAVE - 0.30, Y_EAVE - 0.18, -2.92, -2.66)
    yield "gold", block(-1.12, 1.12, Y_EAVE + 1.08, Y_EAVE + 1.20, -2.92, -2.66)
    yield "gold", block(-0.22, 0.22, Y_EAVE - 0.02, Y_EAVE + 0.92, -2.92, -2.84)

    # Explicit signature Chochin Suspension Yoke Joinery, Giant Lantern & Fujin/Raijin Guardians!
    yield from _chochin_suspension_joinery(sx, sy, sz)
    yield from _giant_kaminarimon_chochin()
    yield from _fujin_and_raijin_guardians()

    # Heavy interior attic trusses & Monumental Sweeping Irimoya Hongawara Roof!
    for x in (-4.8, -2.35, 2.35, 4.8):
        yield "truss", block(x - 0.16, x + 0.16, Y_EAVE + 0.12, Y_EAVE + 0.48, -2.45, 2.45)
        yield "king", block(x - 0.14, x + 0.14, Y_EAVE + 0.48, Y_EAVE + 4.35, -0.14, 0.14)
    yield "spine", block(-6.2, 6.2, Y_EAVE + 4.28, Y_EAVE + 4.66, -0.16, 0.16)
    yield from sori_roof(
        a=9.25,
        b=5.85,
        run=3.45,
        rise=2.35,
        y=Y_EAVE + 0.34,
        rows=11,
        corner_lift=0.76,
        tile_density=4.6,
    )
    yield from irimoya_upper_gable(
        half_x=5.85,
        half_z=2.45,
        y_base=Y_EAVE + 2.66,
        rise=2.85,
        steps=12,
        ridge_extend=0.95,
    )
    # Pair of gilded Edo ridge end-caps (onigawara) atop the Kaminarimon ridge!
    y_top = Y_EAVE + 2.66 + 2.85 + 0.32
    for side in (-1, 1):
        ox = side * 6.65
        yield "ridge", block(ox - 0.26, ox + 0.26, y_top - 0.12, y_top + 0.88, -0.42, 0.42)
        yield "gold", block(ox - 0.29, ox + 0.29, y_top + 0.18, y_top + 0.62, -0.24, 0.24)


def _nakamise_shopping_arcade():
    """Flanking iconic red-columned Edo Nakamise-dori merchant stalls marching northward behind the gate (z = 5.5..15.5)!"""
    for side in (-1, 1):
        # Twin parallel shopping arcades flanking the broad central temple promenade (x = ±4.8 .. ±9.2)
        x_in = side * 4.85
        x_out = side * 9.25
        xa, xb = min(x_in, x_out), max(x_in, x_out)
        y_seave = 3.65
        # Stone sill & plaster rear wall
        yield "sangi", block(xa, xb, 0.0, 0.24, 5.4, 15.6)
        yield "plaster", block(x_out - 0.12, x_out + 0.12, 0.24, y_seave, 5.5, 15.5)
        # 5 merchant bays along Z with bright vermilion columns, wooden counter & glowing paper lanterns!
        for k in range(6):
            pz = 5.6 + k * 1.96
            yield "vermilion", block(x_in - 0.11, x_in + 0.11, 0.22, y_seave, pz - 0.11, pz + 0.11)
            if k < 5:
                zm = pz + 0.98
                # Display counter & festive crimson-and-white storefront lantern!
                cx_in = x_in + side * 0.48
                yield "board", block(min(x_in, cx_in) + 0.06, max(x_in, cx_in) - 0.06, 0.24, 0.98, pz + 0.14, pz + 1.82)
                yield "white_lacquer", block(x_in - side * 0.26 - 0.08, x_in - side * 0.26 + 0.08, 2.35, 2.88, zm - 0.16, zm + 0.16)
                yield "vermilion", block(x_in - side * 0.26 - 0.10, x_in - side * 0.26 + 0.10, 2.84, 2.94, zm - 0.18, zm + 0.18)
                yield "vermilion", block(x_in - side * 0.26 - 0.10, x_in - side * 0.26 + 0.10, 2.28, 2.38, zm - 0.18, zm + 0.18)
        # Sloped Nakamise tiled eaves roof leaning toward the promenade!
        for iz in range(18):
            za = 5.2 + iz * (10.6 / 18.0)
            zb = 5.2 + (iz + 1) * (10.6 / 18.0)
            for j in range(6):
                t0, t1 = j / 6.0, (j + 1) / 6.0
                # Slope rises from promenade edge (x_in - side*0.95, y=3.35) up to rear wall (x_out + side*0.2, y=4.85)
                xx0 = (x_in - side * 0.95) + side * (5.55 * t0)
                xx1 = (x_in - side * 0.95) + side * (5.55 * t1)
                yy0 = 3.35 + 1.48 * t0
                yy1 = 3.35 + 1.48 * t1
                pts = [(xx0, yy0), (xx1, yy1), (xx1, yy1 + 0.16), (xx0, yy0 + 0.16)]
                if side < 0:
                    pts = list(reversed(pts))
                yield "kawara", extrude_xy(pts, za + 0.01, zb - 0.01)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Sensō-ji Kaminarimon & Nakamise Arcade."""
    yield from _kaminarimon_gate_structure()
    yield from _nakamise_shopping_arcade()
