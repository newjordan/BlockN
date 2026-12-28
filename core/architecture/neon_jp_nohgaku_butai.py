"""Nishi Hongan-ji Kita-Nōbutai — Classical Momoyama Noh Stage Pavilion (Kyoto, 1581 CE).

Features the freestanding square hinoki main stage (`Hon-butai`) with its four
named corner pillars (`Shite`, `Metsuke`, `Waki`, `Fue`), rear `Kagami-ita`
ancient pine backdrop, east `Jiutai-za` chorus veranda, front `Kizahashi` steps
to the white raked-gravel `Shirasu` court, seven subterranean ceramic acoustic
resonance jars (`kame`) beneath the floor, the west `Hashigakari` bridgeway
lined by the three graduated `San-no-matsu` pines, the 5-color `Agemaku`
curtain, `Kagami-no-ma` mirror room, and sweeping `hiwadabuki` bark `irimoya` roof.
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
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Noh Stage Corner Acoustic Joist + Metsuke-bashira Post + Resonance Jar Station
NOH_RESONANCE_STATION = (-3.00, 1.05, -3.00)

Y_STAGE = 1.05
Y_EAVE = 5.40


def _acoustic_jar(cx: float, cz: float, y_pit: float = 0.02, scale: float = 1.0):
    """Turned ceramic acoustic resonance jar (kame) on stone tripod cradle beneath the stage floor."""
    s = scale
    # Three stone cradle pads supporting the jar mouth-up beneath the floorboards
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0) + 0.3
        px, pz = cx + 0.30 * s * math.cos(ang), cz + 0.30 * s * math.sin(ang)
        yield "sangi", block(px - 0.10 * s, px + 0.10 * s, y_pit, y_pit + 0.16 * s, pz - 0.10 * s, pz + 0.10 * s)
    # Tapered earthenware belly + flared mouth tilted upward as a Helmholtz resonator
    yield "bronze", taper_cylinder_y(cx, cz, y_pit + 0.08 * s, y_pit + 0.42 * s, 0.24 * s, 0.42 * s, sections=16)
    yield "bronze", taper_cylinder_y(cx, cz, y_pit + 0.40 * s, y_pit + 0.68 * s, 0.42 * s, 0.30 * s, sections=16)
    yield "bronze", taper_cylinder_y(cx, cz, y_pit + 0.66 * s, y_pit + 0.78 * s, 0.30 * s, 0.36 * s, sections=16)


def _noh_corner_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Metsuke-bashira corner post + perimeter kamachi beams + acoustic neda
    joists + draw-pin shachi-sen + tapered kusabi wedge + sounding board + acoustic jar beneath!
    """
    # 1. Granite foundation pad (soseki) & lower stub of Metsuke-bashira square post
    yield "sangi", block(sx - 0.26, sx + 0.26, 0.0, 0.24, sz - 0.26, sz + 0.26)
    yield "hashira", block(sx - 0.16, sx + 0.16, 0.22, sy + 1.05, sz - 0.16, sz + 0.16)

    # 2. Front perimeter Kamachi girder (kanawa_a) running +X with stepped tenon shoulder into post
    yield "kanawa_a", block(sx - 0.14, sx + 1.65, sy - 0.28, sy - 0.02, sz - 0.14, sz + 0.14)
    # 3. West perimeter Kamachi girder (kanawa_b) running +Z meeting orthogonally at post
    yield "kanawa_b", block(sx - 0.14, sx + 0.14, sy - 0.34, sy - 0.08, sz - 0.14, sz + 1.65)

    # 4. Locking horizontal shachi-sen draw-pin through post & kanawa_a tenon + diagonal kusabi wedge!
    yield "shachi_sen", block(sx - 0.26, sx + 0.26, sy - 0.22, sy - 0.10, sz - 0.24, sz + 0.24)
    yield "kusabi", block(sx + 0.12, sx + 0.30, sy - 0.36, sy - 0.04, sz + 0.12, sz + 0.30)

    # 5. Three acoustic hinoki floor joists (neda) notched onto kanawa_a/b
    for k in range(3):
        jx = sx + 0.48 + k * 0.46
        yield "joist", block(jx - 0.06, jx + 0.06, sy - 0.16, sy - 0.02, sz + 0.08, sz + 1.62)

    # 6. Polished hinoki sounding floorboards (ita-yuka) above the joists
    for k in range(4):
        bx0 = sx + 0.18 + k * 0.36
        yield "board", block(bx0, bx0 + 0.34, sy - 0.02, sy + 0.05, sz + 0.16, sz + 1.60)

    # 7. Dedicated ceramic acoustic resonance jar (kame) positioned right beneath the corner sounding deck!
    yield from _acoustic_jar(sx + 0.92, sz + 0.92, y_pit=0.02, scale=0.96)


def _shirasu_courtyard():
    """White raked-gravel Shirasu courtyard with crisp gravel rake-lines & granite perimeter curb."""
    for ix in range(-15, 9, 2):
        for iz in range(-7, 8, 2):
            yield "approach", block(ix - 0.97, ix + 0.97, -0.18, 0.0, iz - 0.97, iz + 0.97)
    # Subtle raked gravel ridges along the front Shirasu apron (z = -7.6 .. -4.6)
    for k in range(14):
        rz = -7.5 + k * 0.22
        yield "approach", block(-15.5, 8.5, 0.0, 0.035, rz - 0.05, rz + 0.05)
    # Stone curb framing the courtyard
    yield "sangi", block(-16.1, 9.1, -0.18, 0.14, -8.1, -7.8)
    yield "sangi", block(-16.1, 9.1, -0.18, 0.14, 7.8, 8.1)
    yield "sangi", block(-16.1, -15.8, -0.18, 0.14, -7.8, 7.8)
    yield "sangi", block(8.8, 9.1, -0.18, 0.14, -7.8, 7.8)


def _potted_pine(cx: float, cz: float, height: float):
    """Sculpted ceremonial pine (San-no-matsu) standing in gravel in front of the Hashigakari."""
    # Granite collar ring
    yield "sangi", cylinder_y(cx, cz, 0.0, 0.18, 0.38, sections=12)
    # Gently leaning dark pine trunk
    yield "brace", taper_cylinder_y(cx, cz, 0.16, height * 0.55, 0.09, 0.065, sections=10)
    yield "brace", taper_cylinder_y(cx + 0.05, cz - 0.03, height * 0.50, height * 0.85, 0.065, 0.04, sections=10)
    # Layered stylized pine needle cloud pads (moss green)
    tiers = [
        (0.0, 0.0, height * 0.52, 0.44, 0.18),
        (-0.22, -0.10, height * 0.64, 0.38, 0.16),
        (0.24, 0.08, height * 0.72, 0.36, 0.16),
        (0.04, -0.04, height * 0.88, 0.32, 0.18),
    ]
    for dx, dz, ty, rad, th in tiers:
        yield "moss", taper_cylinder_y(cx + dx, cz + dz, ty, ty + th, rad, rad * 0.68, sections=12)


def _kagami_ita_pine_backdrop():
    """Rear cedar Kagami-ita backdrop wall with sculpted ancient Yogo Pine (Oi-matsu) & bamboo side door."""
    z_wall = 5.45
    # Heavy cedar planks spanning rear Atoza wall (-3.0 .. +4.6)
    for k in range(14):
        xa = -3.0 + k * (7.6 / 14.0)
        xb = -3.0 + (k + 1) * (7.6 / 14.0)
        yield "board", block(xa + 0.01, xb - 0.01, Y_STAGE + 0.05, Y_EAVE - 0.15, z_wall - 0.08, z_wall + 0.08)
    # Timber framing stiles & rails
    for x in (-3.0, 0.0, 3.0, 4.6):
        yield "hashira", block(x - 0.13, x + 0.13, Y_STAGE, Y_EAVE, z_wall - 0.14, z_wall + 0.14)
    yield "keta", block(-3.15, 4.75, Y_STAGE + 0.04, Y_STAGE + 0.24, z_wall - 0.14, z_wall + 0.14)
    yield "keta", block(-3.15, 4.75, Y_EAVE - 0.28, Y_EAVE - 0.04, z_wall - 0.14, z_wall + 0.14)

    # Sculpted relief of the ancient Yogo Pine on the Kagami-ita face (-z facing audience)!
    z_art = z_wall - 0.12
    # Curved gnarly trunk rising at x=0.35
    yield "brace", block(0.18, 0.54, Y_STAGE + 0.28, Y_STAGE + 1.55, z_art - 0.05, z_art + 0.02)
    yield "brace", block(0.05, 0.44, Y_STAGE + 1.48, Y_STAGE + 2.55, z_art - 0.05, z_art + 0.02)
    # Sweeping horizontal boughs spreading left and right
    yield "brace", block(-1.75, 0.35, Y_STAGE + 2.15, Y_STAGE + 2.38, z_art - 0.05, z_art + 0.02)
    yield "brace", block(0.25, 2.25, Y_STAGE + 1.85, Y_STAGE + 2.08, z_art - 0.05, z_art + 0.02)
    yield "brace", block(-1.15, 1.55, Y_STAGE + 2.85, Y_STAGE + 3.04, z_art - 0.05, z_art + 0.02)
    # Stylized emerald pine needle fans (moss)
    foliage = [
        (-1.85, -0.75, Y_STAGE + 2.30, Y_STAGE + 2.68),
        (-1.25, -0.10, Y_STAGE + 2.95, Y_STAGE + 3.38),
        (-0.20, 1.15, Y_STAGE + 3.25, Y_STAGE + 3.68),
        (0.85, 2.10, Y_STAGE + 2.75, Y_STAGE + 3.16),
        (1.35, 2.55, Y_STAGE + 1.98, Y_STAGE + 2.38),
        (-2.25, -1.35, Y_STAGE + 1.95, Y_STAGE + 2.28),
    ]
    for x0, x1, y0, y1 in foliage:
        yield "moss", block(x0, x1, y0, y1, z_art - 0.08, z_art + 0.01)

    # Right side wall (x = 4.6) with subtle low Kirido-guchi sliding crawl-door & bamboo motif
    yield "board", block(4.52, 4.68, Y_STAGE + 0.05, Y_EAVE - 0.15, 3.0, z_wall)
    yield "dark_wood", block(4.46, 4.54, Y_STAGE + 0.05, Y_STAGE + 1.25, 3.65, 4.55)
    for k in range(3):
        bz = 3.25 + k * 0.42
        yield "moss", block(4.45, 4.52, Y_STAGE + 1.35, Y_STAGE + 3.45, bz - 0.03, bz + 0.03)


def _main_stage_and_chorus():
    """Square Hon-butai stage, Atoza musicians' bay, Jiutai-za chorus veranda, Kizahashi stairs & acoustic jars."""
    sx, sy, sz = NOH_RESONANCE_STATION

    # Explicit corner joinery at Metsuke-bashira (-3.0, 1.05, -3.0)
    yield from _noh_corner_joinery(sx, sy, sz)

    # Remaining 6 acoustic resonance jars (kame) beneath stage & atoza (total 7 jars including corner!)
    for jx, jz in [(1.15, -1.25), (-1.15, 1.25), (1.15, 1.25), (0.0, 3.95), (-5.8, 3.85), (-9.4, 3.85)]:
        yield from _acoustic_jar(jx, jz, y_pit=0.02, scale=0.96)

    # Perimeter stone foundation piers (tsuka-ishi) & under-stage timber posts (yuka-zuka)
    for px in (-3.0, -1.0, 1.0, 3.0, 4.6):
        for pz in (-3.0, -1.0, 1.0, 3.0, 5.45):
            if abs(px - sx) < 0.05 and abs(pz - sz) < 0.05:
                continue
            if px > 3.1 and pz < -3.1:
                continue
            yield "sangi", block(px - 0.22, px + 0.22, 0.0, 0.24, pz - 0.22, pz + 0.22)
            yield "stilt", block(px - 0.11, px + 0.11, 0.22, Y_STAGE - 0.26, pz - 0.11, pz + 0.11)

    # Perimeter Kamachi floor sill beams (avoiding overlap with corner kanawa_a/b at [-3..-1.35, -3..-1.35])
    yield "keta", block(-1.35, 4.65, Y_STAGE - 0.28, Y_STAGE - 0.02, -3.14, -2.86)
    yield "keta", block(-3.14, -2.86, Y_STAGE - 0.34, Y_STAGE - 0.08, -1.35, 5.55)
    yield "keta", block(2.86, 3.14, Y_STAGE - 0.34, Y_STAGE - 0.08, -3.14, 5.55)
    yield "keta", block(4.46, 4.74, Y_STAGE - 0.34, Y_STAGE - 0.08, -3.14, 5.55)
    yield "keta", block(-3.14, 4.74, Y_STAGE - 0.28, Y_STAGE - 0.02, 2.86, 3.14)
    yield "keta", block(-3.14, 4.74, Y_STAGE - 0.28, Y_STAGE - 0.02, 5.31, 5.59)

    # Under-stage acoustic joists (neda) across main stage, Atoza & Jiutai-za
    for ix in range(-5, 11):
        jx = ix * 0.48
        if jx < -2.85 or jx > 4.50:
            continue
        z_start = -1.35 if jx < -1.35 else -2.92
        yield "joist", block(jx - 0.055, jx + 0.055, Y_STAGE - 0.16, Y_STAGE - 0.02, z_start, 5.38)

    # Hinoki sounding floorboards (Hon-butai runs along Z; Atoza & Jiutai-za run along X!)
    for k in range(16):
        xa = -2.86 + k * (5.72 / 16.0)
        xb = -2.86 + (k + 1) * (5.72 / 16.0)
        z_start = -1.36 if xa < -1.38 else -2.90
        yield "board", block(xa + 0.01, xb - 0.01, Y_STAGE - 0.02, Y_STAGE + 0.05, z_start, 2.94)
    # Atoza (musicians' rear stage: z = 2.95 .. 5.45)
    for k in range(7):
        za = 2.96 + k * (2.44 / 7.0)
        zb = 2.96 + (k + 1) * (2.44 / 7.0)
        yield "board", block(-2.96, 4.56, Y_STAGE - 0.02, Y_STAGE + 0.05, za + 0.01, zb - 0.01)
    # Jiutai-za (east chorus veranda: x = 3.0 .. 4.6, z = -2.95 .. 2.95)
    for k in range(14):
        za = -2.92 + k * (5.84 / 14.0)
        zb = -2.92 + (k + 1) * (5.84 / 14.0)
        yield "walk", block(3.02, 4.58, Y_STAGE - 0.02, Y_STAGE + 0.05, za + 0.01, zb - 0.01)

    # Low wooden rim balustrade (Jiutai-za outer east edge)
    yield from balustrade_run(4.56, -2.92, 4.56, 2.92, Y_STAGE + 0.05, height=0.58, post_step=1.45, role_rail="hashira", role_cap="sill", role_giboshi="sill")

    # Four iconic named square Hinoki Stage Pillars rising to the stage roof eaves!
    # Metsuke (-3,-3) already has lower post up to sy+1.05; extend upper shaft cleanly above!
    yield "hashira", block(sx - 0.16, sx + 0.16, sy + 1.04, Y_EAVE, sz - 0.16, sz + 0.16)
    for px, pz in [(3.0, -3.0), (-3.0, 3.0), (3.0, 3.0)]:
        yield "hashira", block(px - 0.16, px + 0.16, Y_STAGE, Y_EAVE, pz - 0.16, pz + 0.16)
    # Supporting outer pillars at Jiutai-za east edge
    for pz in (-3.0, 3.0):
        yield "hashira", block(4.46, 4.74, Y_STAGE, Y_EAVE, pz - 0.14, pz + 0.14)

    # Open overhead perimeter beams (keta) & carved tie rails (nageshi)
    for z in (-3.0, 3.0):
        yield "keta", block(-3.25, 4.85, Y_EAVE - 0.34, Y_EAVE, z - 0.16, z + 0.16)
    for x in (-3.0, 3.0, 4.6):
        yield "keta", block(x - 0.16, x + 0.16, Y_EAVE - 0.34, Y_EAVE, -3.25, 5.65)
    # Coffered-style open ceiling tie beams over Hon-butai
    for bx in (-1.5, 0.0, 1.5):
        yield "beam", block(bx - 0.12, bx + 0.12, Y_EAVE - 0.28, Y_EAVE + 0.04, -3.0, 5.45)
    for bz in (-1.5, 0.0, 1.5, 4.2):
        yield "beam", block(-3.0, 4.6, Y_EAVE - 0.26, Y_EAVE + 0.02, bz - 0.11, bz + 0.11)

    # Front ceremonial Kizahashi stairs (4 hinoki steps descending from z=-3.0 to gravel courtyard)
    for s in range(4):
        sy0 = s * (Y_STAGE / 4.0)
        sy1 = (s + 1) * (Y_STAGE / 4.0)
        z0 = -3.0 - (4 - s) * 0.34
        z1 = -3.0 - (3 - s) * 0.34 + 0.06
        yield "tread", block(-1.15, 1.15, sy0, sy1, z0, z1)
    for side_x in (-1.22, 1.22):
        yield "string", block(side_x - 0.08, side_x + 0.08, 0.0, Y_STAGE + 0.18, -4.42, -2.96)

    # Rear Kagami-ita pine backdrop
    yield from _kagami_ita_pine_backdrop()


def _hashigakari_and_mirror_room():
    """West Hashigakari bridgeway gallery, 3 San-no-matsu pines, 5-color Agemaku curtain & Kagami-no-ma."""
    z_mid = 3.85
    z0_b, z1_b = z_mid - 1.25, z_mid + 1.25
    x_east, x_west = -3.0, -11.4
    y_beave = 4.55

    # Under-bridgeway piers & joists
    for x in (-4.4, -6.1, -7.8, -9.5, -11.4):
        for z in (z0_b + 0.15, z1_b - 0.15):
            yield "sangi", block(x - 0.18, x + 0.18, 0.0, 0.22, z - 0.18, z + 0.18)
            yield "stilt", block(x - 0.10, x + 0.10, 0.20, Y_STAGE - 0.24, z - 0.10, z + 0.10)
            # Bridgeway gallery columns rising to bridgeway roof
            yield "hashira", block(x - 0.11, x + 0.11, Y_STAGE, y_beave, z - 0.11, z + 0.11)
        yield "beam", block(x - 0.10, x + 0.10, y_beave - 0.24, y_beave, z0_b, z1_b)
        yield "king", block(x - 0.08, x + 0.08, y_beave, y_beave + 1.15, z_mid - 0.08, z_mid + 0.08)

    # Bridgeway deck beams & hinoki planks
    for z in (z0_b + 0.15, z1_b - 0.15):
        yield "keta", block(x_west - 0.2, x_east, Y_STAGE - 0.26, Y_STAGE - 0.02, z - 0.12, z + 0.12)
        yield "keta", block(x_west - 0.2, x_east, y_beave - 0.26, y_beave, z - 0.12, z + 0.12)
    for k in range(18):
        xa = x_west + k * ((x_east - x_west) / 18.0)
        xb = x_west + (k + 1) * ((x_east - x_west) / 18.0)
        yield "board", block(xa + 0.01, xb - 0.01, Y_STAGE - 0.02, Y_STAGE + 0.05, z0_b + 0.05, z1_b - 0.05)

    # Low balustrades along both front and back of the Hashigakari bridgeway
    yield from balustrade_run(x_west + 0.1, z0_b + 0.12, x_east - 0.1, z0_b + 0.12, Y_STAGE + 0.05, height=0.62, post_step=1.45, role_rail="hashira", role_cap="sill", role_giboshi="sill")
    yield from balustrade_run(x_west + 0.1, z1_b - 0.12, x_east - 0.1, z1_b - 0.12, Y_STAGE + 0.05, height=0.62, post_step=1.45, role_rail="hashira", role_cap="sill", role_giboshi="sill")
    # Cedar rear backdrop board behind bridgeway
    yield "board", block(x_west, x_east, Y_STAGE + 0.05, y_beave - 0.24, z1_b - 0.04, z1_b + 0.06)

    # Five-color striped silk Agemaku curtain at the entrance to the Mirror Room (x = -11.4)!
    stripe_roles = ("moss", "gold", "vermilion", "white_lacquer", "kawara")
    for idx, role in enumerate(stripe_roles):
        za = z0_b + 0.20 + idx * ((z1_b - z0_b - 0.40) / 5.0)
        zb = z0_b + 0.20 + (idx + 1) * ((z1_b - z0_b - 0.40) / 5.0)
        yield role, block(x_west - 0.06, x_west + 0.06, Y_STAGE + 0.22, y_beave - 0.34, za + 0.01, zb - 0.01)
    # Bamboo lift poles & valance bar above Agemaku
    yield "sill", block(x_west - 0.10, x_west + 0.10, y_beave - 0.38, y_beave - 0.26, z0_b + 0.12, z1_b - 0.12)

    # Three graduated San-no-matsu ceremonial pines standing along front of Hashigakari!
    yield from _potted_pine(-4.65, z0_b - 0.95, height=2.15)   # Ichi-no-matsu (tallest)
    yield from _potted_pine(-7.45, z0_b - 0.95, height=1.80)   # Ni-no-matsu (medium)
    yield from _potted_pine(-10.15, z0_b - 0.95, height=1.48)  # San-no-matsu (shortest)

    # Bridgeway pitched bark roof (dark warm cypress bark shingles)
    yield from irimoya_upper_gable(
        half_x=4.35,
        half_z=2.15,
        y_base=y_beave + 0.04,
        rise=1.55,
        cx=0.5 * (x_west + x_east),
        cz=z_mid,
        steps=7,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        ridge_extend=0.35,
    )

    # Kagami-no-ma (Mirror Room) dressing pavilion west of the Agemaku curtain (x = -14.8 .. -11.4)
    xm0, xm1 = -14.8, -11.4
    zm0, zm1 = z_mid - 2.1, z_mid + 2.1
    yield "ishi", block(xm0, xm1, 0.0, Y_STAGE, zm0, zm1)
    for x in (xm0 + 0.15, xm1 - 0.15):
        for z in (zm0 + 0.15, zm1 - 0.15):
            yield "hashira", block(x - 0.12, x + 0.12, Y_STAGE, y_beave + 0.35, z - 0.12, z + 0.12)
    yield "plaster", block(xm0 + 0.06, xm0 + 0.18, Y_STAGE, y_beave + 0.25, zm0 + 0.12, zm1 - 0.12)
    yield "plaster", block(xm0 + 0.12, xm1 - 0.12, Y_STAGE, y_beave + 0.25, zm1 - 0.18, zm1 - 0.06)
    yield "plaster", block(xm0 + 0.12, xm1 - 0.12, Y_STAGE, y_beave + 0.25, zm0 + 0.06, zm0 + 0.18)
    # Shoji window on front of Mirror Room
    yield "shoji", block(xm0 + 0.85, xm1 - 0.85, Y_STAGE + 0.95, Y_STAGE + 2.45, zm0 - 0.02, zm0 + 0.12)
    yield from sori_roof(
        a=2.55,
        b=2.95,
        run=1.65,
        rise=1.25,
        y=y_beave + 0.30,
        rows=5,
        corner_lift=0.35,
        tile_density=3.0,
        cx=0.5 * (xm0 + xm1),
        cz=z_mid,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=1.45,
        half_z=1.30,
        y_base=y_beave + 1.50,
        rise=1.15,
        cx=0.5 * (xm0 + xm1),
        cz=z_mid,
        steps=5,
        role_roof="brace",
        role_gable="plaster",
        role_barge="dark_wood",
        role_ridge="dark_wood",
        ridge_extend=0.30,
    )


def _stage_hiwadabuki_roof():
    """Freestanding sweeping cypress-bark (hiwadabuki) irimoya roof & attic king-post trusses over Hon-butai."""
    cx_r = 0.80
    cz_r = 1.25

    # Exposed attic koya-gumi king-post roof trusses above stage ceiling
    for z in (-2.2, 0.2, 2.6, 4.8):
        yield "truss", block(-2.9, 4.5, Y_EAVE + 0.02, Y_EAVE + 0.34, z - 0.13, z + 0.13)
        yield "king", block(cx_r - 0.12, cx_r + 0.12, Y_EAVE + 0.34, Y_EAVE + 3.55, z - 0.12, z + 0.12)
        for dx in (-2.0, 2.0):
            yield "truss", block(cx_r + dx - 0.10, cx_r + dx + 0.10, Y_EAVE + 0.34, Y_EAVE + 2.15, z - 0.10, z + 0.10)
        yield "beam", block(cx_r - 2.25, cx_r + 2.25, Y_EAVE + 2.05, Y_EAVE + 2.32, z - 0.11, z + 0.11)
    yield "spine", block(cx_r - 0.15, cx_r + 0.15, Y_EAVE + 3.45, Y_EAVE + 3.80, -3.2, 5.6)

    # Thick cypress-bark sori lower skirt (hiwadabuki warm umber bark layers)
    yield from sori_roof(
        a=5.85,
        b=6.25,
        run=3.15,
        rise=2.15,
        y=Y_EAVE + 0.06,
        rows=12,
        corner_lift=0.64,
        tile_density=5.2,
        cx=cx_r,
        cz=cz_r,
        role_tile="brace",
        role_roll="dark_wood",
        include_rolls=False,
    )
    # Upper irimoya hip-and-gable crown spanning front-to-back (gable facing audience -Z!)
    from .neon_jp_kigumi import turn90

    yield from turn90(
        irimoya_upper_gable(
            half_x=3.15,
            half_z=2.70,
            y_base=Y_EAVE + 2.18,
            rise=2.35,
            cx=cx_r,
            cz=cz_r,
            steps=12,
            role_roof="brace",
            role_gable="plaster",
            role_barge="dark_wood",
            role_ridge="dark_wood",
            role_gegyo="gold",
            ridge_extend=0.85,
        ),
        1,
        cx=cx_r,
        cz=cz_r,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Nishi Hongan-ji Kita-Nōbutai."""
    yield from _shirasu_courtyard()
    yield from _main_stage_and_chorus()
    yield from _hashigakari_and_mirror_room()
    yield from _stage_hiwadabuki_roof()
