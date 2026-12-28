"""Tōdai-ji Shōrō — Monumental Daibutsuyō Great Belfry & Bonshō Bell (Nara, c. 1207 CE).

Features the National Treasure Kamakura-period Daibutsuyo belfry built to
suspend Japan's colossal 26-ton Great Bronze Bell (`Bonsho`): a battered granite
stone bastion with ceremonial stairs, an open 3x3-bay timber frame pierced by
six stacked tiers of projecting `Daibutsuyo` through-ties (`nuki`) and stepped
`sashi-hijiki` brackets, the colossal hanging bronze `Bonsho` bell with raised
studs (`chichi`) and suspended wooden striking log (`shumoku`), a towering steep
curved `irimoya` tiled roof, and the central `tsurigi` bell-suspension yoke.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    block,
    curved_ishigaki,
    cylinder_y,
    daibutsuyo_mast,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
)

# Signature Central Bell-Suspension Yoke (Tsurigi) + Cross-Beam Saddle Lock + Ryuzu Bell Crown
BELL_YOKE_STATION = (0.0, 7.15, 0.0)

Y_PODIUM = 2.25
Y_EAVE = 7.25
BAY_COORDS = (-3.75, -1.35, 1.35, 3.75)


def _granite_bastion_and_stairs():
    """Battered granite stone bastion (ishigaki) with paved courtyard and stepped approach stairs."""
    for ix in range(-10, 11, 2):
        for iz in range(-10, 11, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    # Battered stone bastion (5.55m base tapering cleanly to 4.95m top at y=Y_PODIUM)
    yield from curved_ishigaki(
        a=4.95,
        b=4.95,
        y0=0.0,
        y1=Y_PODIUM - 0.14,
        courses=6,
        batter_max=0.62,
        power=1.6,
    )
    # Granite coping deck & stepped stone sill curbing
    yield "sangi", block(-5.05, 5.05, Y_PODIUM - 0.16, Y_PODIUM, -5.05, 5.05)
    yield "flagstone", block(-4.45, 4.45, Y_PODIUM - 0.02, Y_PODIUM + 0.05, -4.45, 4.45)

    # Front ceremonial granite stairs ascending from -Z courtyard to the belfry deck
    for s in range(9):
        sy0 = s * (Y_PODIUM / 9.0)
        sy1 = (s + 1) * (Y_PODIUM / 9.0)
        depth = 2.75 - s * 0.28
        yield "threshold", block(-1.75, 1.75, sy0, sy1, -5.05 - depth, -4.95)
    for sx_c in (-1.96, 1.96):
        yield "sangi", block(sx_c - 0.22, sx_c + 0.22, 0.0, Y_PODIUM + 0.14, -7.85, -4.95)

    # Rear access stone steps
    for s in range(9):
        sy0 = s * (Y_PODIUM / 9.0)
        sy1 = (s + 1) * (Y_PODIUM / 9.0)
        depth = 2.45 - s * 0.25
        yield "threshold", block(-1.45, 1.45, sy0, sy1, 4.95, 5.05 + depth)

    # Pair of Nara granite temple lanterns (ishidoro) flanking the front stair approach
    for lx in (-3.25, 3.25):
        lz = -7.85
        yield "sangi", taper_cylinder_y(lx, lz, 0.0, 0.35, 0.45, 0.32, sections=6)
        yield "ishi", cylinder_y(lx, lz, 0.34, 1.38, 0.16, sections=10)
        yield "sangi", taper_cylinder_y(lx, lz, 1.36, 1.62, 0.22, 0.38, sections=6)
        yield "lantern", cylinder_y(lx, lz, 1.60, 2.04, 0.24, sections=6)
        yield "sangi", taper_cylinder_y(lx, lz, 2.02, 2.38, 0.50, 0.10, sections=6)
        yield "gold", taper_cylinder_y(lx, lz, 2.36, 2.58, 0.10, 0.02, sections=8)


def _bell_yoke_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Daibutsuyo Bell-Suspension Yoke (Tsurigi) at (0, 7.15, 0):
    twin parallel main suspension girders (kanawa_a, kanawa_b) + orthogonal notched saddle yoke
    (ari_o) + forged iron suspension shackle (hoop) + vertical locking key-pin (shachi_sen)
    + twin opposed tapered kusabi wedges + bronze dragon-loop bell crown (ryuzu)!
    """
    # 1. Twin massive suspension girders (kanawa_a at z=-0.42, kanawa_b at z=+0.42) spanning inner columns (±3.75)
    # Yield central signature segments (-1.65..+1.65) in kanawa_a / kanawa_b, flanking spans in girder!
    yield "kanawa_a", block(sx - 1.65, sx + 1.65, sy - 0.28, sy + 0.24, sz - 0.56, sz - 0.24)
    yield "kanawa_b", block(sx - 1.65, sx + 1.65, sy - 0.28, sy + 0.24, sz + 0.24, sz + 0.56)

    # 2. Orthogonal saddle cross-yoke (ari_o) spanning Z across both twin girders, notched down between them!
    prof_yoke = [
        (sz - 0.92, sy + 0.20),
        (sz - 0.92, sy + 0.56),
        (sz + 0.92, sy + 0.56),
        (sz + 0.92, sy + 0.20),
        (sz + 0.56, sy + 0.20),
        (sz + 0.56, sy + 0.26),
        (sz + 0.24, sy + 0.26),
        (sz + 0.24, sy - 0.08),
        (sz - 0.24, sy - 0.08),
        (sz - 0.24, sy + 0.26),
        (sz - 0.56, sy + 0.26),
        (sz - 0.56, sy + 0.20),
    ]
    yield "ari_o", extrude_zy(prof_yoke, sx - 0.26, sx + 0.26)

    # 3. Opposed tapered kusabi shear wedges driven between the saddle yoke and twin suspension girders!
    for side_z in (-1, 1):
        zc = sz + side_z * 0.40
        yield "kusabi", block(sx - 0.34, sx + 0.34, sy + 0.20, sy + 0.34, zc - 0.14, zc + 0.14)

    # 4. Vertical forged-iron & oak suspension shackle (hoop) & horizontal shear-lock pin (shachi_sen)!
    # Vertical shackle side straps hugging the saddle yoke and descending to the bell's ryuzu crown!
    for side_x in (-1, 1):
        yield "hoop", block(sx + side_x * 0.26 - 0.04, sx + side_x * 0.26 + 0.04, sy - 0.92, sy + 0.64, sz - 0.14, sz + 0.14)
    # Top iron yoke collar bar & bottom suspension clevis bar
    yield "hoop", block(sx - 0.32, sx + 0.32, sy + 0.56, sy + 0.68, sz - 0.16, sz + 0.16)
    yield "hoop", block(sx - 0.32, sx + 0.32, sy - 0.96, sy - 0.80, sz - 0.14, sz + 0.14)

    # Heavy horizontal draw-pin (shachi_sen) piercing shackle straps + saddle yoke!
    yield "shachi_sen", block(sx - 0.52, sx + 0.52, sy + 0.30, sy + 0.46, sz - 0.08, sz + 0.08)

    # 5. Sculpted Bronze Dragon-Head Loop (Ryuzu) + Upper Bell Crown Cap directly engaged by the shackle!
    # Twin arched dragon necks rising from the bell crown around the shackle clevis bar!
    yield "bronze", block(sx - 0.24, sx + 0.24, sy - 1.18, sy - 0.66, sz - 0.18, sz - 0.08)
    yield "bronze", block(sx - 0.24, sx + 0.24, sy - 1.18, sy - 0.66, sz + 0.08, sz + 0.18)
    yield "bronze", block(sx - 0.26, sx + 0.26, sy - 0.74, sy - 0.58, sz - 0.20, sz + 0.20)
    # Bell upper dome shoulder directly beneath the ryuzu
    yield "bronze", taper_cylinder_y(sx, sz, sy - 1.56, sy - 1.16, 1.05, 0.76, sections=22)


def _colossal_bonsho_and_shumoku():
    """Colossal 26-ton Nara Bronze Great Bell (Bonsho) & suspended horizontal wooden striking log (Shumoku)."""
    sx, sy, sz = BELL_YOKE_STATION
    # Main tapered bronze bell body hanging from y = sy - 1.54 down to y = Y_PODIUM + 0.82 (= 3.07)
    y_bot = Y_PODIUM + 0.82
    y_top = sy - 1.54
    # Lower flared mouth skirt (koma-no-tsume)
    yield "bronze", taper_cylinder_y(sx, sz, y_bot, y_bot + 0.75, 1.38, 1.24, sections=24)
    # Mid-bell body
    yield "bronze", taper_cylinder_y(sx, sz, y_bot + 0.72, y_bot + 1.85, 1.24, 1.12, sections=24)
    # Upper-bell body up to dome shoulder
    yield "bronze", taper_cylinder_y(sx, sz, y_bot + 1.82, y_top + 0.04, 1.12, 1.04, sections=24)

    # Raised bronze/copper horizontal relief bands (kusa-machi) & vertical panel ribs (kensa)
    for hy, rad in [(y_bot + 0.45, 1.34), (y_bot + 1.48, 1.20), (y_bot + 2.38, 1.10)]:
        yield "copper", cylinder_y(sx, sz, hy - 0.05, hy + 0.05, rad, sections=24)

    # Traditional 4 panels of raised bronze acoustic bosses (chichi studs) around the upper bell!
    for panel in range(4):
        base_ang = panel * (math.pi / 2.0) + math.pi / 4.0
        for row in range(3):
            by = y_bot + 1.66 + row * 0.24
            rad = 1.16 - row * 0.025
            for col in range(3):
                ang = base_ang + (col - 1) * 0.22
                bx = sx + rad * math.cos(ang)
                bz = sz + rad * math.sin(ang)
                yield "gold", block(bx - 0.045, bx + 0.045, by - 0.045, by + 0.045, bz - 0.045, bz + 0.045)

    # Raised gilded lotus striking medallion (tsukiza) facing -Z toward the striking log!
    yield "gold", block(sx - 0.24, sx + 0.24, y_bot + 0.56, y_bot + 1.04, sz - 1.39, sz - 1.26)

    # Suspended Horizontal Wooden Striking Ram (Shumoku) hanging from overhead eaves on -Z side!
    y_ram = y_bot + 0.80
    # Massive cedar striking log (z = -4.25 .. -1.62) aligned squarely with the lotus medallion!
    yield "shinbashira", block(-0.18, 0.18, y_ram - 0.18, y_ram + 0.18, -4.28, -1.62)
    # Iron reinforcing collar bands around the striking tip & butt
    for rz in (-1.75, -3.95):
        yield "hoop", block(-0.20, 0.20, y_ram - 0.20, y_ram + 0.20, rz - 0.07, rz + 0.07)
    # Twin suspension chains/rods rising from the striking log up to the front overhang beams!
    for rz in (-2.25, -3.65):
        yield "hoop", cylinder_y(0.0, rz, y_ram + 0.16, Y_EAVE - 0.15, 0.035, sections=8)
    # Trailing pull rope hanging at rear of ram (-4.28)
    yield "approach", cylinder_y(0.0, -4.25, Y_PODIUM + 0.65, y_ram - 0.12, 0.03, sections=8)


def _sashi_hijiki_stepped(x: float, y_start: float, z: float, side: int, axis: str = "z", tiers: int = 4):
    """Daibutsuyo stepped through-bracket arms (sashi-hijiki) piercing a perimeter column."""
    for t in range(tiers):
        yt = y_start + t * 0.44
        reach = 0.58 + t * 0.24
        if axis == "z":
            z0 = z - 0.24 if side > 0 else z - reach
            z1 = z + reach if side > 0 else z + 0.24
            yield "sashi_hijiki", block(x - 0.10, x + 0.10, yt, yt + 0.22, z0, z1)
            tip_z = z + side * (reach - 0.14)
            yield "masu", block(x - 0.16, x + 0.16, yt + 0.20, yt + 0.34, tip_z - 0.16, tip_z + 0.16)
        else:
            x0 = x - 0.24 if side > 0 else x - reach
            x1 = x + reach if side > 0 else x + 0.24
            yield "sashi_hijiki", block(x0, x1, yt, yt + 0.22, z - 0.10, z + 0.10)
            tip_x = x + side * (reach - 0.14)
            yield "masu", block(tip_x - 0.16, tip_x + 0.16, yt + 0.20, yt + 0.34, z - 0.16, z + 0.16)


def _daibutsuyo_open_belfry():
    """Open 3x3-bay Daibutsuyo timber pavilion with 12 massive columns, 6-tier pierced nuki & brackets."""
    sx, sy, sz = BELL_YOKE_STATION

    # 12 massive perimeter columns (omitting the 4 interior grid points so the Great Bell swings free!)
    for ix, x in enumerate(BAY_COORDS):
        for iz, z in enumerate(BAY_COORDS):
            if ix in (1, 2) and iz in (1, 2):
                continue
            # Granite foundation stone (soseki) & stout tapering cedar column
            yield "sangi", taper_cylinder_y(x, z, Y_PODIUM, Y_PODIUM + 0.22, 0.44, 0.34, sections=14)
            yield "hashira", taper_cylinder_y(x, z, Y_PODIUM + 0.20, Y_EAVE + 0.10, 0.29, 0.26, sections=16)

            # Daibutsuyo multi-tier stepped sashi-hijiki brackets projecting from perimeter columns!
            if iz == 0:
                yield from _sashi_hijiki_stepped(x, Y_EAVE - 1.52, z, side=-1, axis="z", tiers=4)
            elif iz == 3:
                yield from _sashi_hijiki_stepped(x, Y_EAVE - 1.52, z, side=1, axis="z", tiers=4)
            if ix == 0:
                yield from _sashi_hijiki_stepped(x, Y_EAVE - 1.52, z, side=-1, axis="x", tiers=4)
            elif ix == 3:
                yield from _sashi_hijiki_stepped(x, Y_EAVE - 1.52, z, side=1, axis="x", tiers=4)

    # Characteristic Daibutsuyo stacked horizontal penetrating tie-beams (tsuki-nuki) at 3 heights around perimeter!
    for ny in (Y_PODIUM + 1.05, Y_PODIUM + 3.25, Y_EAVE - 0.55):
        for side in (-1, 1):
            z = side * 3.75
            # Leave lower front bay open for the Shumoku striking log & bell ringers!
            if ny < Y_PODIUM + 2.0 and side < 0:
                yield "nuki", block(-4.15, -1.35, ny - 0.12, ny + 0.12, z - 0.10, z + 0.10)
                yield "nuki", block(1.35, 4.15, ny - 0.12, ny + 0.12, z - 0.10, z + 0.10)
            else:
                yield "nuki", block(-4.15, 4.15, ny - 0.12, ny + 0.12, z - 0.10, z + 0.10)
            x = side * 3.75
            yield "nuki", block(x - 0.10, x + 0.10, ny - 0.12, ny + 0.12, -4.15, 4.15)

    # Massive eaves girders & outer purlin ring carried on the Daibutsuyo stepped brackets
    for side in (-1, 1):
        z = side * 3.75
        yield "keta", block(-4.25, 4.25, Y_EAVE - 0.25, Y_EAVE + 0.18, z - 0.20, z + 0.20)
        yield "girder", block(-5.35, 5.35, Y_EAVE + 0.18, Y_EAVE + 0.52, z + side * 1.15 - 0.18, z + side * 1.15 + 0.18)
        x = side * 3.75
        yield "keta", block(x - 0.20, x + 0.20, Y_EAVE - 0.25, Y_EAVE + 0.18, -4.25, 4.25)
        yield "girder", block(x + side * 1.15 - 0.18, x + side * 1.15 + 0.18, Y_EAVE + 0.18, Y_EAVE + 0.52, -5.35, 5.35)

    # Overhead heavy tie-beams spanning the belfry ceiling to carry the Great Bell!
    # Outer flanking segments of the twin bell-suspension girders (connecting kanawa_a/b at ±1.65 to walls ±3.75!)
    for dz in (-0.40, 0.40):
        yield "girder", block(-3.85, -1.65, sy - 0.28, sy + 0.24, dz - 0.16, dz + 0.16)
        yield "girder", block(1.65, 3.85, sy - 0.28, sy + 0.24, dz - 0.16, dz + 0.16)
    # Cross-beams at x = ±1.35 and z = ±1.35 framing the central bell well
    for x in (-1.35, 1.35):
        yield "beam", block(x - 0.16, x + 0.16, Y_EAVE - 0.22, Y_EAVE + 0.20, -3.75, 3.75)
    for z in (-1.35, 1.35):
        yield "beam", block(-3.75, 3.75, Y_EAVE - 0.22, Y_EAVE + 0.20, z - 0.16, z + 0.16)

    # Explicit central Bell-Suspension Yoke (Tsurigi) & Bonsho Bell + Shumoku Ram!
    yield from _bell_yoke_joinery(sx, sy, sz)
    yield from _colossal_bonsho_and_shumoku()


def _towering_irimoya_roof():
    """Heavy, soaring Kamakura-Daibutsuyo curved irimoya tiled roof & attic truss framing."""
    # Attic heavy Daibutsuyo roof trusses over the bell chamber
    for x in (-3.6, -1.35, 1.35, 3.6):
        yield "truss", block(x - 0.15, x + 0.15, Y_EAVE + 0.20, Y_EAVE + 0.56, -3.75, 3.75)
        yield "king", block(x - 0.13, x + 0.13, Y_EAVE + 0.56, Y_EAVE + 4.35, -0.13, 0.13)
        for sz_t in (-1.85, 1.85):
            yield "truss", block(x - 0.11, x + 0.11, Y_EAVE + 0.56, Y_EAVE + 2.65, sz_t - 0.11, sz_t + 0.11)
        yield "beam", block(x - 0.13, x + 0.13, Y_EAVE + 2.55, Y_EAVE + 2.86, -2.15, 2.15)
    yield "spine", block(-4.15, 4.15, Y_EAVE + 4.28, Y_EAVE + 4.64, -0.16, 0.16)

    # Massive deep lower sori eaves skirt (characteristic overhanging crown of Todai-ji Shoro!)
    yield from sori_roof(
        a=7.85,
        b=7.55,
        run=3.55,
        rise=2.45,
        y=Y_EAVE + 0.36,
        rows=11,
        corner_lift=0.82,
        tile_density=4.6,
    )
    # Steep upper irimoya hip-and-gable roof with prominent white plaster gables & golden gegyo
    yield from irimoya_upper_gable(
        half_x=4.30,
        half_z=4.00,
        y_base=Y_EAVE + 2.78,
        rise=3.65,
        steps=11,
        ridge_extend=1.05,
    )
    # Heavy sculpted demon-tile ridge end-caps (onigawara) with gilded crest plates!
    y_top = Y_EAVE + 2.78 + 3.65 + 0.35
    for side in (-1, 1):
        ox = side * 5.25
        yield "ridge", block(ox - 0.24, ox + 0.24, y_top - 0.15, y_top + 0.92, -0.44, 0.44)
        yield "gold", block(ox - 0.27, ox + 0.27, y_top + 0.20, y_top + 0.65, -0.26, 0.26)


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Tōdai-ji Shōrō Great Belfry."""
    yield from _granite_bastion_and_stairs()
    yield from _daibutsuyo_open_belfry()
    yield from _towering_irimoya_roof()
