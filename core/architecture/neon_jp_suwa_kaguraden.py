"""Grand Shrine Kaguraden — Ceremonial Dance Hall & Colossal Braided Ō-Shimenawa Sacred Rope.

Features Japan's iconic hinoki timber ceremonial Kagura dance pavilion,
instantly recognizable by the colossal 13-meter braided golden-straw
`O-Shimenawa` sacred rope suspended across its monumental front porch with
hanging tapered tassels and giant crisp white zigzag `shide` paper pendants:
granite plinth and grand stairs, massive hinoki colonnade with `tokyo`
brackets, open sacred dance hall with `saisen-bako` offering chest, twin
ceremonial shrine drums, gilded sanctuary altar mirror, sweeping copper-
patina `irimoya` roof, and an explicit `kanawa-tsugi` front porch lintel
carrying the colossal sacred rope.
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
    irimoya_upper_gable,
    kanawa_tsugi,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)

# Signature Front Porch Kanawa-tsugi Lintel + Colossal O-Shimenawa Suspension Joint Station
SHIMENAWA_PORCH_STATION = (0.0, 5.45, -5.65)

Y_PODIUM = 1.35
Y_EAVE = 6.15


def _shide_zigzag(cx: float, y_top: float, cz: float, scale: float = 1.0):
    """Crisp white folded-paper Shinto zigzag lightning pendant (shide) hanging from the O-Shimenawa."""
    s = scale
    # Four staggered angled-step rectangular paper folds descending cleanly from y_top
    folds = [
        (-0.12, 0.12, -0.32, 0.0),
        (0.02, 0.28, -0.66, -0.26),
        (-0.22, 0.06, -1.02, -0.60),
        (-0.04, 0.24, -1.38, -0.96),
    ]
    for x0, x1, y0, y1 in folds:
        yield "white_lacquer", block(
            cx + x0 * s, cx + x1 * s, y_top + y0 * s, y_top + y1 * s, cz - 0.04 * s, cz + 0.04 * s
        )


def _shimenawa_porch_joinery(sx: float, sy: float, sz: float):
    """Explicit interlocking Kaguraden Front Porch Kanawa-tsugi Scarf Lintel & O-Shimenawa Suspension:
    rabbeted-keyed kanawa-tsugi lintel halves (kanawa_a left, kanawa_b right) locked by central
    shachi-sen key + overhead vertical king-strut (king) & twin tapered kusabi wedges + forged-iron
    suspension loops (hoop) + central colossal braided straw coil (tatami) & white zigzag shide!
    """
    # 1. Authentic Japanese kanawa-tsugi scarf joint spanning x = -2.25 .. +2.25 directly above the rope center!
    yield from kanawa_tsugi(
        cx=sx,
        y=sy,
        cz=sz,
        half_span=2.25,
        axis="x",
        width=0.42,
        height=0.46,
        role_a="kanawa_a",
        role_b="kanawa_b",
        role_pin="shachi_sen",
    )

    # 2. Overhead central king-strut (tsuka) & twin tapered kusabi shear collars bracing the lintel!
    yield "king", block(sx - 0.18, sx + 0.18, sy + 0.42, sy + 1.25, sz - 0.18, sz + 0.18)
    for side_x in (-1, 1):
        yield "kusabi", block(sx + side_x * 0.65 - 0.12, sx + side_x * 0.65 + 0.12, sy + 0.44, sy + 0.60, sz - 0.26, sz + 0.26)

    # 3. Twin forged-iron heavy suspension yoke collars (hoop) embracing the kanawa-tsugi lintel to hang the 5-ton rope!
    for side_x in (-1, 1):
        hx = sx + side_x * 0.95
        yield "hoop", block(hx - 0.08, hx + 0.08, sy - 0.42, sy + 0.52, sz - 0.26, sz - 0.19)
        yield "hoop", block(hx - 0.08, hx + 0.08, sy - 0.42, sy + 0.52, sz + 0.19, sz + 0.26)
        yield "hoop", block(hx - 0.09, hx + 0.09, sy + 0.46, sy + 0.54, sz - 0.26, sz + 0.26)
        yield "hoop", block(hx - 0.09, hx + 0.09, sy - 0.46, sy - 0.34, sz - 0.26, sz + 0.26)

    # 4. Central colossal braided straw O-Shimenawa core coils (x = -1.75 .. +1.75) suspended directly beneath!
    for k in range(7):
        t = -1.0 + 2.0 * k / 6.0
        cx_c = sx + t * 1.45
        # Dramatic braided rope sag & massive central bulge (r = 0.62m at center!)
        rad = 0.62 - 0.08 * (t * t)
        cy_c = sy - 1.15 - 0.12 * (1.0 - t * t)
        # Octagonal braided straw barrel segment oriented along X!
        pts = [
            (cy_c + rad * math.sin(a), sz + rad * math.cos(a))
            for a in (i * math.pi / 5.0 for i in range(10))
        ]
        # extrude_zy takes (z, y) profile extruded along X!
        zy_pts = [(z_p, y_p) for y_p, z_p in pts]
        yield "tatami", extrude_zy(zy_pts, cx_c - 0.25, cx_c + 0.25)

    # Hanging central twisted straw tassel & iconic white zigzag Shide lightning pendant!
    yield "tatami", taper_cylinder_y(sx, sz, sy - 2.35, sy - 1.55, 0.12, 0.24, sections=10)
    yield from _shide_zigzag(sx, sy - 1.78, sz - 0.52, scale=0.88)


def _colossal_o_shimenawa_wings():
    """Remaining tapered left & right braided wings of the 13-meter O-Shimenawa sacred rope + 4 hanging shide!"""
    sx, sy, sz = SHIMENAWA_PORCH_STATION
    # Left & right tapered braided coils from |x| = 1.75 out to |x| = 6.15!
    for side in (-1, 1):
        for k in range(10):
            u = (k + 0.5) / 10.0  # 0 at ±1.75, 1 at ±6.15
            cx_c = side * (1.75 + u * 4.40)
            rad = 0.54 * (1.0 - 0.68 * u) + 0.12
            cy_c = sy - 1.12 + 0.42 * (u * u)
            zy_pts = [
                (sz + rad * math.cos(i * math.pi / 5.0), cy_c + rad * math.sin(i * math.pi / 5.0))
                for i in range(10)
            ]
            yield "tatami", extrude_zy(zy_pts, cx_c - 0.23, cx_c + 0.23)
            # Binding white hemp cords every 3 coils
            if k in (2, 6):
                yield "white_lacquer", extrude_zy(
                    [(sz + (rad + 0.04) * math.cos(i * math.pi / 5.0), cy_c + (rad + 0.04) * math.sin(i * math.pi / 5.0)) for i in range(10)],
                    cx_c - 0.05,
                    cx_c + 0.05,
                )
        # Hanging heavy twisted straw tassels & white zigzag Shide pendants along both wings!
        for tx, s_sc in [(side * 2.85, 0.86), (side * 4.65, 0.72)]:
            yield "tatami", taper_cylinder_y(tx, sz, sy - 2.15, sy - 1.35, 0.10, 0.20, sections=10)
            yield from _shide_zigzag(tx, sy - 1.55, sz - 0.36, scale=s_sc)
        # End suspension ropes rising from rope tips (±5.9) up to porch eaves!
        yield "hoop", cylinder_y(side * 5.85, sz, sy - 0.72, sy + 0.42, 0.045, sections=8)


def _podium_stairs_and_lanterns():
    """Broad granite sanctuary plinth, grand front stairs & flanking granite shrine lanterns."""
    for ix in range(-14, 15, 2):
        for iz in range(-10, 10, 2):
            yield "flagstone", block(ix - 0.96, ix + 0.96, -0.18, 0.0, iz - 0.96, iz + 0.96)

    hx, hz = 10.65, 7.65
    yield "ishi", block(-hx, hx, 0.0, Y_PODIUM - 0.14, -hz, hz)
    yield "sangi", block(-hx - 0.12, hx + 0.12, Y_PODIUM - 0.16, Y_PODIUM, -hz - 0.12, hz + 0.12)
    # Grand front stone ceremonial steps ascending into the Kaguraden porch
    for s in range(7):
        sy0 = s * (Y_PODIUM / 7.0)
        sy1 = (s + 1) * (Y_PODIUM / 7.0)
        depth = 2.55 - s * 0.32
        yield "threshold", block(-4.45, 4.45, sy0, sy1, -hz - depth, -hz)
    for sx_c in (-4.72, 4.72):
        yield "sangi", block(sx_c - 0.24, sx_c + 0.24, 0.0, Y_PODIUM + 0.14, -hz - 2.65, -hz)

    # Four tall granite shrine lanterns (ishidoro) flanking the ceremonial approach!
    for lx, lz in [(-6.8, -9.2), (6.8, -9.2), (-9.2, -5.8), (9.2, -5.8)]:
        y0 = 0.0 if lz < -8.0 else Y_PODIUM
        yield "sangi", taper_cylinder_y(lx, lz, y0, y0 + 0.34, 0.44, 0.30, sections=6)
        yield "ishi", cylinder_y(lx, lz, y0 + 0.32, y0 + 1.48, 0.15, sections=10)
        yield "sangi", taper_cylinder_y(lx, lz, y0 + 1.46, y0 + 1.72, 0.22, 0.38, sections=6)
        yield "lantern", cylinder_y(lx, lz, y0 + 1.70, y0 + 2.18, 0.24, sections=6)
        yield "sangi", taper_cylinder_y(lx, lz, y0 + 2.16, y0 + 2.56, 0.52, 0.10, sections=6)
        yield "gold", taper_cylinder_y(lx, lz, y0 + 2.54, y0 + 2.76, 0.09, 0.02, sections=8)


def _kaguraden_hall_and_copper_roof():
    """Massive hinoki Kaguraden colonnade, open dance floor, drums, altar & sweeping verdigris copper roof!"""
    sx, sy, sz = SHIMENAWA_PORCH_STATION

    # 1. Hinoki sanctuary floor deck & perimeter wooden veranda (mawari-en)
    yield "board", block(-9.2, 9.2, Y_PODIUM, Y_PODIUM + 0.22, -6.2, 6.4)
    yield from balustrade_run(-9.15, -6.15, -9.15, 6.35, Y_PODIUM + 0.22, height=0.88, post_step=2.0, role_rail="hashira", role_cap="sill", role_giboshi="gold")
    yield from balustrade_run(9.15, -6.15, 9.15, 6.35, Y_PODIUM + 0.22, height=0.88, post_step=2.0, role_rail="hashira", role_cap="sill", role_giboshi="gold")
    yield from balustrade_run(-9.15, 6.35, 9.15, 6.35, Y_PODIUM + 0.22, height=0.88, post_step=2.2, role_rail="hashira", role_cap="sill", role_giboshi="gold")

    # 2. Colossal Hinoki Colonnade (stout unpainted cypress columns with gilded bronze collar caps!)
    cxs = (-8.20, -4.60, -2.25, 2.25, 4.60, 8.20)
    czs = (-5.65, -2.25, 1.85, 5.65)
    for ix, x in enumerate(cxs):
        for iz, z in enumerate(czs):
            # Keep central Kagura dance floor open (omit interior columns at z=-2.25, 1.85 for x=±2.25!)
            if iz in (1, 2) and ix in (2, 3):
                continue
            # Also keep the dramatic front porch open directly behind the colossal O-Shimenawa (omit ±2.25 at z=-5.65!)
            if iz == 0 and ix in (2, 3):
                continue
            r_col = 0.36 if iz == 0 else 0.29
            yield "sangi", taper_cylinder_y(x, z, Y_PODIUM + 0.16, Y_PODIUM + 0.40, r_col * 1.42, r_col * 1.15, sections=14)
            yield "hashira", taper_cylinder_y(x, z, Y_PODIUM + 0.38, Y_EAVE - 0.35, r_col, r_col * 0.88, sections=16)
            yield "gold", cylinder_y(x, z, Y_PODIUM + 0.42, Y_PODIUM + 0.68, r_col * 1.03, sections=14)
            if iz in (0, 3):
                yield from tokyo_bracket(x, Y_EAVE - 0.48, z, side=-1 if iz == 0 else 1, scale=0.95)
            elif ix in (0, 5):
                yield from tokyo_bracket(x, Y_EAVE - 0.48, z, side=-1 if ix == 0 else 1, axis="x", scale=0.95)

    # Front porch massive eaves lintel flanking the central explicit kanawa-tsugi (-2.25..+2.25)!
    yield "keta", block(-8.65, -2.25, sy, sy + 0.46, sz - 0.21, sz + 0.21)
    yield "keta", block(2.25, 8.65, sy, sy + 0.46, sz - 0.21, sz + 0.21)
    yield "girder", block(-9.25, 9.25, Y_EAVE + 0.08, Y_EAVE + 0.44, sz - 0.24, sz + 0.24)
    # Rear & side eaves plates + overhead open dance hall tie-beams
    yield "keta", block(-8.65, 8.65, Y_EAVE - 0.38, Y_EAVE + 0.06, 5.65 - 0.20, 5.65 + 0.20)
    for side in (-1, 1):
        yield "keta", block(side * 8.20 - 0.20, side * 8.20 + 0.20, Y_EAVE - 0.38, Y_EAVE + 0.06, -6.0, 6.0)
    for x in (-4.60, 0.0, 4.60):
        yield "beam", block(x - 0.16, x + 0.16, Y_EAVE - 0.24, Y_EAVE + 0.12, -5.65, 5.65)

    # Explicit signature Kanawa-tsugi Porch Lintel + Colossal O-Shimenawa Sacred Rope!
    yield from _shimenawa_porch_joinery(sx, sy, sz)
    yield from _colossal_o_shimenawa_wings()

    # 3. Open Sacred Kagura Interior: Saisen-bako Offering Chest, Twin Ceremonial O-Daiko Drums & Gilded Mirror Altar!
    # Slatted wooden offering box (saisen-bako) centered beneath the O-Shimenawa!
    yield "dark_wood", block(-1.65, 1.65, Y_PODIUM + 0.22, Y_PODIUM + 1.18, -3.45, -2.45)
    for k in range(7):
        sx_b = -1.45 + k * (2.90 / 6.0)
        yield "sill", block(sx_b - 0.04, sx_b + 0.04, Y_PODIUM + 1.16, Y_PODIUM + 1.24, -3.40, -2.50)
    # Twin ceremonial red-and-gold Kagura O-Daiko shrine drums flanking the dance stage!
    for dx in (-3.65, 3.65):
        yield "vermilion", block(dx - 0.55, dx + 0.55, Y_PODIUM + 0.22, Y_PODIUM + 1.85, 0.85, 1.15)
        yield "gold", block(dx - 0.58, dx + 0.58, Y_PODIUM + 0.85, Y_PODIUM + 1.85, 0.72, 1.28)
        yield "white_lacquer", block(dx - 0.44, dx + 0.44, Y_PODIUM + 0.96, Y_PODIUM + 1.74, 0.68, 1.32)
    # Raised inner gilded Shinto altar & sacred circular mirror (shinkyo) at rear (z = 4.2)!
    yield "dais", block(-2.65, 2.65, Y_PODIUM + 0.22, Y_PODIUM + 1.10, 3.35, 5.15)
    yield "vermilion", block(-2.15, 2.15, Y_PODIUM + 1.10, Y_PODIUM + 1.65, 3.65, 4.85)
    yield "gold", cylinder_y(0.0, 4.25, Y_PODIUM + 1.65, Y_PODIUM + 2.05, 0.55, sections=16)
    yield "gold", block(-0.56, 0.56, Y_PODIUM + 2.05, Y_PODIUM + 3.15, 4.18, 4.32)
    # Rear & side white plaster sanctuary walls with crisp dark hinoki lattice transoms
    yield "plaster", block(-8.05, 8.05, Y_PODIUM + 0.24, Y_EAVE - 0.42, 5.56, 5.74)
    for side in (-1, 1):
        yield "plaster", block(side * 8.20 - 0.09, side * 8.20 + 0.09, Y_PODIUM + 0.24, Y_EAVE - 0.42, -2.15, 5.55)

    # 4. Monumental Sweeping Verdigris Copper-Patina Irimoya Roof + Dramatic Front Gable Canopy over O-Shimenawa!
    for x in (-6.4, -3.2, 0.0, 3.2, 6.4):
        yield "truss", block(x - 0.16, x + 0.16, Y_EAVE + 0.12, Y_EAVE + 0.48, -5.65, 5.65)
        yield "king", block(x - 0.14, x + 0.14, Y_EAVE + 0.48, Y_EAVE + 5.15, -0.14, 0.14)
    yield "spine", block(-8.4, 8.4, Y_EAVE + 5.08, Y_EAVE + 5.48, -0.18, 0.18)

    yield from sori_roof(
        a=12.45,
        b=9.65,
        run=4.45,
        rise=2.75,
        y=Y_EAVE + 0.28,
        rows=10,
        corner_lift=0.82,
        tile_density=3.8,
        role_tile="copper",
        role_roll="copper",
    )
    yield from irimoya_upper_gable(
        half_x=8.05,
        half_z=5.20,
        y_base=Y_EAVE + 2.98,
        rise=3.45,
        steps=10,
        role_roof="copper",
        role_gable="plaster",
        role_barge="gold",
        role_ridge="bronze",
        role_gegyo="gold",
        ridge_extend=1.05,
    )
    # Dramatic front triangular gable dormer (chidori-style ceremonial porch gable) sheltering the O-Shimenawa!
    from .neon_jp_kigumi import chidori_hafu

    yield from chidori_hafu(
        cx=0.0,
        y=Y_EAVE + 0.45,
        z=-8.15,
        half_w=6.45,
        rise=3.15,
        depth=3.65,
        side=-1,
        role_gable="plaster",
        role_barge="gold",
        role_cap="copper",
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Grand Shrine Kaguraden & Ō-Shimenawa."""
    yield from _podium_stairs_and_lanterns()
    yield from _kaguraden_hall_and_copper_roof()
