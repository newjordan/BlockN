"""Tōshōdai-ji Kondō — Classical Tenpyō Golden Hall (Nara, c. 759 CE).

Features the iconic 7x4-bay classical Tenpyō hall founded by Ganjin: an open
Parthenon-like 7-bay front colonnade loggia (`fukihanachi`) of 8 massive entasis
columns, 3-tier `mitesaki-tokyo` bracketry with projecting `odaruki` tail rafters,
a monolithic hipped `yosemune` tile roof crowned by monumental gilded `shibi`
horns, an interior `Shumidan` altar with the Rushana / Yakushi / Senju Kannon
golden triad, and the signature Tenpyō `niju-koryo` double-tier arched rainbow
truss with carved `taiheiguka` bottle-struts.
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
    mitesaki_bracket,
    shibi_horn,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Tenpyo Double-Tier Arched Rainbow Truss (Niju-koryo) + Taiheiguka Bottle-Strut Station
NIJU_KORYO_STATION = (0.0, 7.35, 0.0)

# Authentic classical Tenpyo graduated 7-bay frontage (widest at center, narrowing to ends!)
COL_XS = (-12.40, -9.20, -5.80, -2.05, 2.05, 5.80, 9.20, 12.40)
# 4-bay depth: front loggia at z=-6.30, recessed main hall wall at z=-3.25, inner sanctuary rows, rear wall at z=+6.30
COL_ZS = (-6.30, -3.25, 0.0, 3.25, 6.30)
Y_PODIUM = 1.35
Y_EAVE = 6.95


def _entasis_pillar(cx: float, cz: float, y0: float, y1: float, r_base: float = 0.34, role: str = "hashira"):
    """Massive Tenpyo entasis column with granite soseki pad and subtle convex bulge."""
    h = y1 - y0
    y_mid = y0 + h * 0.36
    yield "sangi", taper_cylinder_y(cx, cz, y0 - 0.14, y0 + 0.08, r_base * 1.46, r_base * 1.18, sections=16)
    yield role, taper_cylinder_y(cx, cz, y0 + 0.06, y_mid, r_base, r_base * 1.09, sections=16)
    yield role, taper_cylinder_y(cx, cz, y_mid - 0.02, y1, r_base * 1.09, r_base * 0.86, sections=16)


def _arched_koryo_beam(
    cx: float,
    y_base: float,
    cz: float,
    half_span: float,
    arch_rise: float,
    depth: float,
    thickness: float,
    role: str = "beam",
    axis: str = "z",
):
    """Gracefully arched Tenpyo rainbow tie-beam (koryo) extruded watertight along X or Z."""
    n = 10
    top_pts = []
    bot_pts = []
    for i in range(n + 1):
        u = -1.0 + 2.0 * i / n
        s = u * half_span
        camber = arch_rise * (1.0 - u * u)
        top_pts.append((s, y_base + camber + depth))
        bot_pts.append((s, y_base + camber))
    prof = top_pts + list(reversed(bot_pts))
    if axis == "z":
        pts = [(cz + s, y) for s, y in prof]
        yield role, extrude_zy(pts, cx - thickness / 2.0, cx + thickness / 2.0)
    else:
        pts = [(cx + s, y) for s, y in prof]
        yield role, extrude_xy(pts, cz - thickness / 2.0, cz + thickness / 2.0)


def _taiheiguka_bottle_strut(cx: float, y0: float, cz: float, height: float = 1.15, scale: float = 1.0, role: str = "king"):
    """Sculpted Tenpyo vase/bottle-shaped truss strut (taiheiguka) with lotus base & flared neck."""
    s = scale
    # Wide lotus-petal base plinth
    yield role, taper_cylinder_y(cx, cz, y0, y0 + 0.16 * height, 0.24 * s, 0.19 * s, sections=14)
    # Swollen bottle belly
    yield role, taper_cylinder_y(cx, cz, y0 + 0.14 * height, y0 + 0.56 * height, 0.19 * s, 0.25 * s, sections=14)
    # Tapered waist neck
    yield role, taper_cylinder_y(cx, cz, y0 + 0.54 * height, y0 + 0.84 * height, 0.25 * s, 0.14 * s, sections=14)
    # Flared capital lip carrying the daito bearing block
    yield role, taper_cylinder_y(cx, cz, y0 + 0.82 * height, y0 + height, 0.14 * s, 0.22 * s, sections=14)


def _niju_koryo_signature_truss(sx: float, sy: float, sz: float):
    """Signature Tenpyo double-tier rainbow roof truss (Niju-koryo) at central sanctuary bay (x=0, z=0):
    lower arched dai-koryo (kanawa_a) + central & twin flanking sculpted taiheiguka bottle-struts
    (kanawa_b / kusabi) + daito/hijiki brackets + upper arched sho-koryo (ari_o) + locking
    vertical tenon pin (shachi_sen) + crowning ridge purlin (spine)!
    """
    # 1. Supporting inner-sanctuary column stubs & capitals at z = ±3.25
    for dz in (-3.25, 3.25):
        yield "hashira", taper_cylinder_y(sx, sz + dz, sy - 1.10, sy + 0.02, 0.31, 0.29, sections=16)
        yield "masu", block(sx - 0.34, sx + 0.34, sy - 0.06, sy + 0.16, sz + dz - 0.34, sz + dz + 0.34)

    # 2. Lower Grand Arched Rainbow Beam (Dai-koryo, role kanawa_a) spanning z = -3.35 .. +3.35
    yield from _arched_koryo_beam(
        sx, sy + 0.12, sz, half_span=3.38, arch_rise=0.42, depth=0.44, thickness=0.34, role="kanawa_a", axis="z"
    )

    # 3. Twin Flanking Taiheiguka Bottle-Struts (kusabi) rising at z = ±1.75 to carry upper rainbow beam
    for dz in (-1.75, 1.75):
        y_seat = sy + 0.12 + 0.42 * (1.0 - (dz / 3.38) ** 2) + 0.40
        yield from _taiheiguka_bottle_strut(sx, y_seat, sz + dz, height=1.08, scale=0.95, role="kusabi")
        yield "masu", block(sx - 0.26, sx + 0.26, y_seat + 1.04, y_seat + 1.24, sz + dz - 0.26, sz + dz + 0.26)
        yield "hijiki", block(sx - 0.14, sx + 0.14, y_seat + 1.20, y_seat + 1.38, sz + dz - 0.68, sz + dz + 0.68)

    # 4. Upper Arched Rainbow Beam (Sho-koryo, role ari_o) spanning z = -2.15 .. +2.15 over the bottle-struts!
    y_upper = sy + 2.18
    yield from _arched_koryo_beam(
        sx, y_upper, sz, half_span=2.20, arch_rise=0.32, depth=0.36, thickness=0.28, role="ari_o", axis="z"
    )

    # 5. Central Taiheiguka Bottle-Strut (kanawa_b) crowning the upper rainbow beam to support the ridge!
    y_crown = y_upper + 0.32 + 0.32
    yield from _taiheiguka_bottle_strut(sx, y_crown, sz, height=1.06, scale=1.05, role="kanawa_b")
    yield "masu", block(sx - 0.28, sx + 0.28, y_crown + 1.02, y_crown + 1.24, sz - 0.28, sz + 0.28)
    yield "hijiki", block(sx - 0.85, sx + 0.85, y_crown + 1.20, y_crown + 1.40, sz - 0.16, sz + 0.16)
    yield "makito", block(sx - 0.78, sx - 0.54, y_crown + 1.38, y_crown + 1.54, sz - 0.16, sz + 0.16)
    yield "makito", block(sx + 0.54, sx + 0.78, y_crown + 1.38, y_crown + 1.54, sz - 0.16, sz + 0.16)

    # 6. Vertical Locking Tenon Pin (Shachi-sen) piercing upper rainbow beam -> central bottle-strut -> daito!
    yield "shachi_sen", block(sx - 0.065, sx + 0.065, y_upper + 0.10, y_crown + 1.32, sz - 0.065, sz + 0.065)

    # 7. Central ridge purlin segment seated directly over the central bottle-strut crown
    yield "spine", block(sx - 1.35, sx + 1.35, y_crown + 1.52, y_crown + 1.88, sz - 0.18, sz + 0.18)


def _podium_and_three_stairs():
    """Monumental Tenpyo stone podium (kidan) with 3 granite approach stairways & courtyard paving."""
    for ix in range(-18, 19, 2):
        for iz in range(-11, 11, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    hx, hz = 14.45, 8.15
    # Perimeter stone blocks (kidan ashlar)
    for i in range(22):
        xa = -hx + (2 * hx) * i / 22.0
        xb = -hx + (2 * hx) * (i + 1) / 22.0
        for side in (-1, 1):
            z0, z1 = (hz - 0.45, hz) if side > 0 else (-hz, -hz + 0.45)
            yield "ishi", block(xa + 0.02, xb - 0.02, 0.0, Y_PODIUM - 0.12, z0, z1)
    for j in range(12):
        za = -hz + (2 * hz) * j / 12.0
        zb = -hz + (2 * hz) * (j + 1) / 12.0
        for side in (-1, 1):
            x0, x1 = (hx - 0.45, hx) if side > 0 else (-hx, -hx + 0.45)
            yield "ishi", block(x0, x1, 0.0, Y_PODIUM - 0.12, za + 0.02, zb - 0.02)
    # Coping cornice & core fill
    yield "sangi", block(-hx - 0.12, hx + 0.12, Y_PODIUM - 0.16, Y_PODIUM, -hz - 0.12, hz + 0.12)
    yield "cellar", block(-hx + 0.45, hx - 0.45, 0.0, Y_PODIUM - 0.16, -hz + 0.45, hz - 0.45)

    # Three classical front stairways (wide grand central stair + two flanking stairs)
    for cx_s, hw in [(0.0, 2.35), (-7.50, 1.45), (7.50, 1.45)]:
        for s in range(6):
            sy0 = s * (Y_PODIUM / 6.0)
            sy1 = (s + 1) * (Y_PODIUM / 6.0)
            depth = 2.15 - s * 0.30
            yield "threshold", block(cx_s - hw, cx_s + hw, sy0, sy1, -hz - depth, -hz)
        for dx in (-hw - 0.22, hw + 0.22):
            yield "sangi", block(cx_s + dx - 0.18, cx_s + dx + 0.18, 0.0, Y_PODIUM + 0.08, -hz - 2.25, -hz)

    # Single rear stairway
    for s in range(6):
        sy0 = s * (Y_PODIUM / 6.0)
        sy1 = (s + 1) * (Y_PODIUM / 6.0)
        depth = 1.95 - s * 0.28
        yield "threshold", block(-2.05, 2.05, sy0, sy1, hz, hz + depth)


def _rushana_buddha_triad():
    """Sacred Tenpyo Shumidan altar with seated Rushana Buddha, standing Yakushi & Senju Kannon."""
    # Stepped dark-lacquer & stone Shumidan dais across central 5 bays (x = -7.8 .. +7.8, z = -0.8 .. +3.0)
    yield "dais", block(-7.8, 7.8, Y_PODIUM, Y_PODIUM + 0.58, -0.75, 2.95)
    yield "black", block(-7.4, 7.4, Y_PODIUM + 0.58, Y_PODIUM + 0.96, -0.45, 2.65)
    yield "gold", block(-7.5, 7.5, Y_PODIUM + 0.94, Y_PODIUM + 1.04, -0.52, 2.72)

    y_altar = Y_PODIUM + 1.04

    # 1. Central Colossal Seated Rushana Buddha (x = 0.0, z = 1.15)
    yield "lotus", taper_cylinder_y(0.0, 1.15, y_altar, y_altar + 0.52, 1.45, 1.65, sections=16)
    yield "lotus", taper_cylinder_y(0.0, 1.15, y_altar + 0.50, y_altar + 0.85, 1.65, 1.25, sections=16)
    # Crossed lotus-posture legs & flowing robes
    yield "gold", taper_cylinder_y(0.0, 1.15, y_altar + 0.82, y_altar + 1.55, 1.32, 0.88, sections=16)
    # Torso, shoulders & head
    yield "gold", taper_cylinder_y(0.0, 1.15, y_altar + 1.50, y_altar + 2.85, 0.68, 0.78, sections=14)
    yield "gold", taper_cylinder_y(0.0, 1.15, y_altar + 2.85, y_altar + 3.45, 0.36, 0.34, sections=14)
    yield "hair", taper_cylinder_y(0.0, 1.15, y_altar + 3.38, y_altar + 3.74, 0.36, 0.22, sections=12)
    # Radiant Boat-Shaped Gilded Mandorla Halo (Kōhai) studded with miniature Buddhas behind Rushana!
    prof_halo = [
        (-1.45, 0.0), (-1.65, 1.4), (-1.40, 2.9), (-0.80, 4.0), (0.0, 4.65),
        (0.80, 4.0), (1.40, 2.9), (1.65, 1.4), (1.45, 0.0),
    ]
    yield "gold", extrude_xy([(u, y_altar + 0.75 + v) for u, v in prof_halo], 1.88, 2.04)

    # 2. Flanking Standing Yakushi Nyorai (x = -4.2) & Senju Kannon (x = +4.2)
    for bx, is_kannon in [(-4.25, False), (4.25, True)]:
        yield "lotus", taper_cylinder_y(bx, 1.15, y_altar, y_altar + 0.45, 0.88, 0.96, sections=14)
        yield "gold", taper_cylinder_y(bx, 1.15, y_altar + 0.42, y_altar + 2.35, 0.56, 0.42, sections=14)
        yield "gold", taper_cylinder_y(bx, 1.15, y_altar + 2.32, y_altar + 3.42, 0.44, 0.52, sections=14)
        yield "gold", taper_cylinder_y(bx, 1.15, y_altar + 3.42, y_altar + 3.92, 0.26, 0.24, sections=12)
        yield "hair", taper_cylinder_y(bx, 1.15, y_altar + 3.88, y_altar + 4.18, 0.26, 0.14, sections=12)
        # Tall gilded halo behind each attendant
        h_pts = [(-0.92, 0.0), (-1.05, 1.5), (-0.82, 3.1), (0.0, 4.15), (0.82, 3.1), (1.05, 1.5), (0.92, 0.0)]
        yield "gold", extrude_xy([(bx + u, y_altar + 0.45 + v) for u, v in h_pts], 1.72, 1.84)
        if is_kannon:
            # Radiating golden fan of arms of the Thousand-Armed Senju Kannon!
            for k in range(7):
                ang = -1.15 + k * (2.30 / 6.0)
                ex = bx + 1.25 * math.sin(ang)
                ey = y_altar + 2.65 + 1.25 * math.cos(ang)
                yield "gold", block(min(bx, ex) - 0.05, max(bx, ex) + 0.05, min(y_altar + 2.65, ey) - 0.05, max(y_altar + 2.65, ey) + 0.05, 1.48, 1.58)


def _colonnade_walls_and_brackets():
    """8-column open front fukihanachi loggia, recessed doors, perimeter walls & 3-tier mitesaki brackets."""
    # All columns across the 8x5 grid (omitting central altar interior where Rushana sits!)
    for ix, x in enumerate(COL_XS):
        for iz, z in enumerate(COL_ZS):
            # Keep central nave sanctuary open over Shumidan (skip interior z=0 except outer perimeter!)
            if iz == 2 and 1 <= ix <= 6:
                continue
            # Also skip z=±3.25 interior columns at x=0 (Wait: x=0 isn't in COL_XS! COL_XS has ±2.05, clean!)
            yield from _entasis_pillar(x, z, Y_PODIUM, Y_EAVE - 0.45, r_base=0.33, role="hashira")

            # Perimeter columns carry lavish 3-tier mitesaki-tokyo brackets facing outward!
            if iz == 0:
                yield from mitesaki_bracket(x, Y_EAVE - 0.55, z, side=-1, axis="z", scale=0.92)
            elif iz == 4:
                yield from mitesaki_bracket(x, Y_EAVE - 0.55, z, side=1, axis="z", scale=0.92)
            elif ix == 0:
                yield from mitesaki_bracket(x, Y_EAVE - 0.55, z, side=-1, axis="x", scale=0.92)
            elif ix == 7:
                yield from mitesaki_bracket(x, Y_EAVE - 0.55, z, side=1, axis="x", scale=0.92)

    # Continuous perimeter head-beams (kashiranuki), eaves plates (keta) & deep outer girders
    for z in (COL_ZS[0], COL_ZS[-1]):
        yield "nuki", block(-12.8, 12.8, Y_EAVE - 1.15, Y_EAVE - 0.85, z - 0.16, z + 0.16)
        yield "keta", block(-12.9, 12.9, Y_EAVE - 0.58, Y_EAVE - 0.28, z - 0.20, z + 0.20)
        sign_z = -1 if z < 0 else 1
        yield "girder", block(-13.8, 13.8, Y_EAVE + 0.22, Y_EAVE + 0.52, z + sign_z * 0.92 - 0.18, z + sign_z * 0.92 + 0.18)
        # Intercolumnar kaerumata struts above kashiranuki
        for i in range(len(COL_XS) - 1):
            mx = 0.5 * (COL_XS[i] + COL_XS[i + 1])
            yield "masu", block(mx - 0.20, mx + 0.20, Y_EAVE - 0.85, Y_EAVE - 0.56, z - 0.16, z + 0.16)

    for x in (COL_XS[0], COL_XS[-1]):
        yield "nuki", block(x - 0.16, x + 0.16, Y_EAVE - 1.15, Y_EAVE - 0.85, -6.6, 6.6)
        yield "keta", block(x - 0.20, x + 0.20, Y_EAVE - 0.58, Y_EAVE - 0.28, -6.7, 6.7)
        sign_x = -1 if x < 0 else 1
        yield "girder", block(x + sign_x * 0.92 - 0.18, x + sign_x * 0.92 + 0.18, Y_EAVE + 0.22, Y_EAVE + 0.52, -7.6, 7.6)

    # Recessed Front Sanctuary Wall along z = -3.25 (leaving z = -6.30 .. -3.25 as the open Fukihanachi loggia!)
    z_front = COL_ZS[1]
    yield "keta", block(-12.6, 12.6, Y_EAVE - 0.58, Y_EAVE - 0.28, z_front - 0.18, z_front + 0.18)
    for i in range(len(COL_XS) - 1):
        xa, xb = COL_XS[i], COL_XS[i + 1]
        if i in (0, 6):
            # End bays: white plaster with classic Tenpyo vertical renji-mado lattice windows
            yield "plaster", block(xa + 0.24, xb - 0.24, Y_PODIUM + 0.10, Y_EAVE - 0.58, z_front - 0.10, z_front + 0.10)
            yield "sill", block(xa + 0.35, xb - 0.35, Y_PODIUM + 1.55, Y_PODIUM + 1.72, z_front - 0.18, z_front + 0.18)
            yield "sill", block(xa + 0.35, xb - 0.35, Y_PODIUM + 3.85, Y_PODIUM + 4.02, z_front - 0.18, z_front + 0.18)
            for k in range(7):
                gx = xa + 0.55 + k * ((xb - xa - 1.10) / 6.0)
                yield "renji", block(gx - 0.055, gx + 0.055, Y_PODIUM + 1.70, Y_PODIUM + 3.86, z_front - 0.14, z_front + 0.14)
        else:
            # Central 5 sanctuary bays: heavy double-leaved paneled timber portals (central bay wide open!)
            yield "plaster", block(xa + 0.24, xb - 0.24, Y_EAVE - 1.45, Y_EAVE - 0.58, z_front - 0.10, z_front + 0.10)
            yield "sill", block(xa + 0.18, xb - 0.18, Y_EAVE - 1.58, Y_EAVE - 1.38, z_front - 0.18, z_front + 0.18)
            if i == 3:
                # Grand central portal swung open inward so Rushana Buddha gleams from the open loggia!
                for sx_d in (xa + 0.34, xb - 0.34):
                    yield "dark_wood", block(sx_d - 0.09, sx_d + 0.09, Y_PODIUM + 0.06, Y_EAVE - 1.56, z_front + 0.08, z_front + 1.42)
            else:
                # Closed heavy paneled timber double doors with gilded bronze studs
                xm = 0.5 * (xa + xb)
                yield "dark_wood", block(xa + 0.28, xm - 0.04, Y_PODIUM + 0.08, Y_EAVE - 1.56, z_front - 0.08, z_front + 0.08)
                yield "dark_wood", block(xm + 0.04, xb - 0.28, Y_PODIUM + 0.08, Y_EAVE - 1.56, z_front - 0.08, z_front + 0.08)
                yield "gold", block(xm - 0.24, xm + 0.24, Y_PODIUM + 2.15, Y_PODIUM + 2.38, z_front - 0.11, z_front + 0.11)

    # Side walls (west x=-12.4, east x=+12.4) from z=-3.25 to +6.30, and full rear plaster wall (z=+6.30)
    for x in (COL_XS[0], COL_XS[-1]):
        yield "plaster", block(x - 0.10, x + 0.10, Y_PODIUM + 0.10, Y_EAVE - 0.58, COL_ZS[1] + 0.22, COL_ZS[-1] - 0.22)
    yield "plaster", block(-12.25, 12.25, Y_PODIUM + 0.10, Y_EAVE - 0.58, COL_ZS[-1] - 0.10, COL_ZS[-1] + 0.10)

    # Interior coffered nave ceiling grid (kumiire-tenjo) & perimeter tie beams
    for x in COL_XS[1:-1]:
        yield "beam", block(x - 0.15, x + 0.15, Y_EAVE - 0.42, Y_EAVE - 0.08, -6.30, 6.30)
    for z in (-3.25, 3.25):
        yield "beam", block(-12.40, 12.40, Y_EAVE - 0.36, Y_EAVE - 0.04, z - 0.16, z + 0.16)
    # Coffered ceiling beams over the central sanctuary bays
    for ix in range(-5, 6):
        cx_c = ix * 1.65
        yield "coffer", block(cx_c - 0.07, cx_c + 0.07, Y_EAVE - 0.08, Y_EAVE + 0.08, -3.20, 3.20)
    for iz in (-2.0, -0.7, 0.7, 2.0):
        yield "coffer", block(-9.1, 9.1, Y_EAVE - 0.08, Y_EAVE + 0.08, iz - 0.07, iz + 0.07)


def _roof_trusses_and_yosemune():
    """Tenpyo double-tier rainbow trusses (including explicit NIJU_KORYO_STATION) + monumental Yosemune hipped roof."""
    sx, sy, sz = NIJU_KORYO_STATION

    # 1. Explicit signature Tenpyo double-tier rainbow truss at x = 0.0!
    yield from _niju_koryo_signature_truss(sx, sy, sz)

    # 2. Additional double-tier rainbow trusses along the inner sanctuary columns (±2.05, ±5.80, ±9.20)
    for tx in (-9.20, -5.80, -2.05, 2.05, 5.80, 9.20):
        yield from _arched_koryo_beam(tx, sy + 0.12, 0.0, half_span=3.35, arch_rise=0.40, depth=0.42, thickness=0.30, role="truss", axis="z")
        for dz in (-1.75, 1.75):
            yield from _taiheiguka_bottle_strut(tx, sy + 0.85, dz, height=1.08, scale=0.88, role="king")
        yield from _arched_koryo_beam(tx, sy + 2.18, 0.0, half_span=2.15, arch_rise=0.30, depth=0.34, thickness=0.25, role="truss", axis="z")
        yield from _taiheiguka_bottle_strut(tx, sy + 2.82, 0.0, height=1.06, scale=0.92, role="king")

    # Longitudinal attic purlins & flanking ridge beam segments tucked cleanly inside the Yosemune hip slopes!
    yield "spine", block(-6.45, -1.35, sy + 4.34, sy + 4.70, -0.18, 0.18)
    yield "spine", block(1.35, 6.45, sy + 4.34, sy + 4.70, -0.18, 0.18)
    for dz in (-2.0, 2.0):
        yield "beam", block(-8.4, 8.4, sy + 2.12, sy + 2.42, dz - 0.14, dz + 0.14)

    # 3. Monumental Classical Yosemune (pure hipped) tiled roof sweeping seamlessly to the long main ridge!
    # Lower deep sori roof skirt (a=16.4, b=10.2 -> rises smoothly to a=11.6, b=5.4)
    yield from sori_roof(
        a=16.45,
        b=10.25,
        run=4.85,
        rise=2.55,
        y=Y_EAVE + 0.42,
        rows=8,
        corner_lift=0.72,
        tile_density=3.0,
    )
    # Upper steep Yosemune hipped crown (a=11.65, b=5.45 -> closes to crisp horizontal ridge at z=0, x=±6.25!)
    yield from sori_roof(
        a=11.65,
        b=5.45,
        run=5.38,
        rise=3.25,
        y=Y_EAVE + 2.94,
        rows=9,
        corner_lift=0.22,
        tile_density=3.0,
        include_rolls=True,
    )

    # Grand horizontal Yosemune main ridge (omune) with tiled crest & smooth concave hip-ridge ribs!
    y_ridge = Y_EAVE + 2.94 + 3.25 + 0.18
    yield "ridge", block(-6.55, 6.55, y_ridge - 0.16, y_ridge + 0.42, -0.34, 0.34)
    yield "kawara_roll", block(-6.68, 6.68, y_ridge + 0.38, y_ridge + 0.56, -0.38, 0.38)
    # Four smooth diagonal hip ridges (kudari-mune) matching exact concave upper & lower sori curves!
    for sx_h in (-1, 1):
        for sz_h in (-1, 1):
            # Upper hip seam: t in [0, 1] from corner (11.65, 5.45) to ridge end (6.27, 0.07)
            for k in range(12):
                t0, t1 = k / 12.0, (k + 1) / 12.0
                tm = 0.5 * (t0 + t1)
                h0 = (Y_EAVE + 2.94) + 3.25 * (0.46 * t0 + 0.54 * t0 * t0) + 0.22 * ((1.0 - t0) ** 2)
                h1 = (Y_EAVE + 2.94) + 3.25 * (0.46 * t1 + 0.54 * t1 * t1) + 0.22 * ((1.0 - t1) ** 2)
                x0, x1 = sx_h * (11.65 - 5.38 * t0), sx_h * (11.65 - 5.38 * t1)
                z0, z1 = sz_h * (5.45 - 5.38 * t0), sz_h * (5.45 - 5.38 * t1)
                hx_p, hz_p, hy_p = 0.5 * (x0 + x1), 0.5 * (z0 + z1), 0.5 * (h0 + h1)
                yield "ridge", block(hx_p - 0.26, hx_p + 0.26, hy_p + 0.02, hy_p + 0.26, hz_p - 0.26, hz_p + 0.26)
            # Lower hip seam: t in [0, 1] from outer eave corner (16.45, 10.25) to knee (11.60, 5.40)
            for k in range(12):
                t0, t1 = k / 12.0, (k + 1) / 12.0
                h0 = (Y_EAVE + 0.42) + 2.55 * (0.46 * t0 + 0.54 * t0 * t0) + 0.72 * ((1.0 - t0) ** 2)
                h1 = (Y_EAVE + 0.42) + 2.55 * (0.46 * t1 + 0.54 * t1 * t1) + 0.72 * ((1.0 - t1) ** 2)
                x0, x1 = sx_h * (16.45 - 4.85 * t0), sx_h * (16.45 - 4.85 * t1)
                z0, z1 = sz_h * (10.25 - 4.85 * t0), sz_h * (10.25 - 4.85 * t1)
                hx_p, hz_p, hy_p = 0.5 * (x0 + x1), 0.5 * (z0 + z1), 0.5 * (h0 + h1)
                yield "ridge", block(hx_p - 0.26, hx_p + 0.26, hy_p + 0.02, hy_p + 0.26, hz_p - 0.26, hz_p + 0.26)

    # Pair of monumental Tenpyo gilded bronze Shibi ridge-end horns (iconic Toshodai-ji silhouette!)
    yield from shibi_horn(-6.45, y_ridge + 0.38, 0.0, facing=-1, scale=1.35, role="gold")
    yield from shibi_horn(6.45, y_ridge + 0.38, 0.0, facing=1, scale=1.35, role="gold")


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Tōshōdai-ji Kondō Golden Hall."""
    yield from _podium_and_three_stairs()
    yield from _rushana_buddha_triad()
    yield from _colonnade_walls_and_brackets()
    yield from _roof_trusses_and_yosemune()
