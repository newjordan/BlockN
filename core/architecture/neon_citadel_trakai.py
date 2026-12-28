"""Trakai Island Castle — Lithuanian Baltic Brick-Gothic Lake Fortress (Lake Galvė, 1409).

Architectural layout (Y-up metres, oriented south-north across the twin castle islands):
- Broad glacial-blue Lake Galvė (86m x 72m) crossed from the south shore by a long
  timber-trestle pedestrian footbridge (z = -38..-22)
- Outer Trapezoidal Fore-Castle Island (Przedzamcze, z = -22..-2):
  - Glacial-boulder stone plinths + red Baltic brick curtain walls & 3 massive circular
    corner artillery towers with conical terracotta spires
  - Vaulted brick garrison casemates lining the east & west Fore-Castle wings
- Internal water-filled castle moat channel (z = -2..+4) spanned by an articulated oak
  drawbridge with iron chains entering the Inner Ducal Keep
- Inner Ducal Palace Island (z = +4..+24):
  - Towering Square Ducal Donjon Gatehouse Keep (x = 0, z = 7.2, rising to y = 34.5m)
  - Twin Brick-Gothic Palace Wings with crow-stepped gables, plastered lancet niches,
    and rib-vaulted Grand Ducal Reception Hall
  - Iconic Two-Tier Cantilevered Oak Timber Courtyard Galleries (Galerijos) lining the
    narrow inner palace courtyard
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    conical_spire,
    crenellated_parapet,
    cylinder_y,
    floor_disk,
    place_on_segment,
    pointed_arch_ring,
    portcullis_grate,
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
DONJON_CX = 0.0
DONJON_CZ = 7.2
DONJON_HW = 4.4
DONJON_Y_TOP = 26.8
DONJON_APEX_Y = 35.0

FORE_TOWERS = [
    (-19.0, -21.5, 4.7, 13.8),  # SW Corner Artillery Tower
    (19.0, -21.5, 4.7, 13.8),   # SE Corner Artillery Tower
    (15.5, -2.5, 4.3, 13.2),    # NE Fore-Castle Tower
]

SHORE_BRIDGE_Z0 = -38.5
SHORE_BRIDGE_Z1 = -21.5
INNER_DRAWBRIDGE_Z0 = -2.2
INNER_DRAWBRIDGE_Z1 = 3.2


def _lake_galve_and_islands():
    """Glacial-blue Lake Galvė, south timber approach bridge, outer Fore-Castle island & inner Palace island."""
    # Deep lake bed & water surface (84m x 78m)
    yield 'bedrock', box(-44.0, 44.0, -3.6, -2.6, -42.0, 34.0)
    yield 'water', box(-42.0, 42.0, -2.6, -1.1, -39.5, 32.0)
    # South lake shore embankment (z = -42..-38.2)
    yield 'earth', box(-44.0, 44.0, -2.6, 0.25, -42.0, -38.2)

    # 1. Outer Fore-Castle Island (trapezoidal island z in [-22.5, -1.8], x tapering +/-20 -> +/-16.5)
    yield 'darkstone', prism_quad((-20.5, -22.5), (20.5, -22.5), (17.0, -1.8), (-17.0, -1.8), -2.6, -0.25)
    yield 'flagstone', prism_quad((-19.8, -21.8), (19.8, -21.8), (16.4, -2.2), (-16.4, -2.2), -0.25, 0.06)

    # 2. Inner Ducal Palace Island (z in [+3.0, +25.5], x in [-14.5, +14.5] separated by the 4.8m water moat!)
    yield 'darkstone', prism_quad((-14.8, 3.0), (14.8, 3.0), (13.6, 25.5), (-13.6, 25.5), -2.6, -0.25)
    yield 'flagstone', prism_quad((-14.0, 3.4), (14.0, 3.4), (12.8, 24.8), (-12.8, 24.8), -0.25, 0.06)

    # 3. Long South Timber-Trestle Footbridge across Lake Galvė (z = -38.5..-21.5)!
    bw = 1.85
    n_bents = 6
    dz = (SHORE_BRIDGE_Z1 - SHORE_BRIDGE_Z0) / n_bents
    for k in range(n_bents + 1):
        pz = SHORE_BRIDGE_Z0 + k * dz
        for sx in (-bw + 0.25, bw - 0.25):
            yield 'timber', box(sx - 0.14, sx + 0.14, -2.6, 0.0, pz - 0.14, pz + 0.14)
        yield 'timber', box(-bw - 0.1, bw + 0.1, -0.42, -0.18, pz - 0.14, pz + 0.14)
        if k < n_bents:
            yield 'oak', box(-bw, bw, -0.18, 0.06, pz + 0.02, pz + dz - 0.02)
            for sx in (-bw, bw):
                yield 'timber', box(sx - 0.08, sx + 0.08, 0.88, 1.05, pz, pz + dz)
                yield 'timber', box(sx - 0.07, sx + 0.07, 0.06, 1.05, pz + 0.5 * dz - 0.07, pz + 0.5 * dz + 0.07)

    # 4. Internal Water-Moat Oak Drawbridge & Iron Chains linking Fore-Castle (-2.2) -> Ducal Donjon (+3.2)!
    n_p = 10
    dp = (INNER_DRAWBRIDGE_Z1 - INNER_DRAWBRIDGE_Z0) / n_p
    for k in range(n_p):
        za = INNER_DRAWBRIDGE_Z0 + k * dp
        yield 'oak', box(-1.75, 1.75, -0.18, 0.06, za + 0.02, za + dp - 0.02)
    for sx in (-1.45, 1.45):
        for seg in range(9):
            t0, t1 = seg / 9.0, (seg + 1) / 9.0
            cz0, cy0 = -1.6 + 4.5 * t0, 0.08 + 6.4 * t0
            cz1, cy1 = -1.6 + 4.5 * t1, 0.08 + 6.4 * t1
            yield 'iron', tapered_quad_prism(
                (sx - 0.05, cz0 - 0.05), (sx + 0.05, cz0 - 0.05), (sx + 0.05, cz0 + 0.05), (sx - 0.05, cz0 + 0.05),
                (sx - 0.05, cz1 - 0.05), (sx + 0.05, cz1 - 0.05), (sx + 0.05, cz1 + 0.05), (sx - 0.05, cz1 + 0.05),
                cy0, cy1,
            )


def _fore_castle_fortifications():
    """Trapezoidal Outer Fore-Castle: boulder-and-brick curtains, 3 circular corner towers & vaulted casemates."""
    # Fore-Castle perimeter polygon (CCW around outer island)
    fc_pts = [
        (-19.0, -21.5),
        (19.0, -21.5),
        (15.5, -2.5),
        (-15.5, -2.5),
    ]
    for i in range(4):
        p0, p1 = fc_pts[i], fc_pts[(i + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        # South Fore-Castle Entrance Gate (i == 0) and North Drawbridge Exit Gate (i == 2)
        openings = [(mid - 2.0, mid + 2.0, 0.0, 4.2)] if i in (0, 2) else []
        y_wall = 7.4 if i != 2 else 5.2
        # Signature Baltic glacial-boulder stone base (-1.4..2.4) topped by red Teutonic brick!
        yield from ashlar_wall(p0, p1, -1.6, 2.4, thick_bot=2.4, thick_top=1.75, course_h=0.72, block_len=1.8, role='darkstone', openings=openings)
        yield from ashlar_wall(p0, p1, 2.4, y_wall, thick_bot=1.75, thick_top=1.6, course_h=0.68, block_len=1.65, role='brick',
                               band_role='darkstone', band_every=5, openings=openings, stringcourse_ys=(y_wall - 0.3,))
        yield from wall_walk_paving(p0, p1, y_wall, 1.6)
        yield from crenellated_parapet(p0, p1, y_wall, 1.6, role='brick', cap_role='coping', machicolation=False)
        if i in (0, 2):
            arc = list(pointed_arch_ring(4.0, 2.0, 1.9, 0.36, n_voussoirs=9, role='voussoir', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=mid, ty=2.25), p0, p1, 0.0)
            if i == 0:
                # Raised square Brick-Gothic South Fore-Castle Gatehouse turret over the lake footbridge!
                g_pts = [(-3.0, -23.0), (3.0, -23.0), (3.0, -19.8), (-3.0, -19.8)]
                for s in range(4):
                    qa, qb = g_pts[s], g_pts[(s + 1) % 4]
                    op_g = [(1.1, 4.9, 0.0, 4.2)] if s in (0, 2) else []
                    yield from ashlar_wall(qa, qb, 0.0, 11.4, 0.95, course_h=0.68, block_len=1.45, role='brick', openings=op_g)
                # Steep red-tile hipped gatehouse roof
                for j in range(5):
                    t0, t1 = j / 5.0, (j + 1) / 5.0
                    wx0, wx1 = 3.3 * (1.0 - 0.85 * t0), 3.3 * (1.0 - 0.85 * t1)
                    wz0, wz1 = 1.9 * (1.0 - 0.85 * t0), 1.9 * (1.0 - 0.85 * t1)
                    ry0, ry1 = 11.4 + 3.6 * t0, 11.4 + 3.6 * t1 + 0.04
                    yield 'terracotta', tapered_quad_prism(
                        (-wx0, -21.4 - wz0), (wx0, -21.4 - wz0), (wx0, -21.4 + wz0), (-wx0, -21.4 + wz0),
                        (-wx1, -21.4 - wz1), (wx1, -21.4 - wz1), (wx1, -21.4 + wz1), (-wx1, -21.4 + wz1),
                        ry0, ry1,
                    )

    # Three Massive Circular Baltic Corner Artillery Towers with Boulder Bases & Conical Terracotta Spires!
    for cx, cz, r, yt in FORE_TOWERS:
        slits = [(-0.5 * pi + da - 0.09, -0.5 * pi + da + 0.09, ys, ys + 1.9) for ys in (5.0, 9.2) for da in (-1.0, 0.0, 1.0)]
        yield from round_tower(cx, cz, r + 0.65, r, -2.0, 2.8, 1.25, segs=18, course_h=0.76, role='darkstone')
        yield from round_tower(cx, cz, r, r, 2.8, yt, 1.15, segs=18, course_h=0.70, role='brick', openings=slits, stringcourse_ys=(yt - 0.4,))
        yield from round_tower_crown(cx, cz, r, yt, segs=18, role='brick', cap_role='coping', machicolation=False)
        yield from conical_spire(cx, cz, r + 0.35, yt + 1.9, height=7.2, segs=18, tiers=8, role='terracotta', trim_role='copper', finial_h=1.4, bell_flare=0.14)

    # Vaulted Brick Garrison Casemates lining the East & West sides of the Fore-Castle Courtyard (z = -18..-5)!
    for sgn in (-1, 1):
        cx = sgn * 13.6
        yield from ashlar_wall(
            (cx - sgn * 2.2, -17.5 if sgn > 0 else -5.5),
            (cx - sgn * 2.2, -5.5 if sgn > 0 else -17.5),
            0.0, 6.2, 0.80, course_h=0.68, block_len=1.5, role='brick',
            openings=[(1.8, 3.4, 0.0, 3.0), (5.2, 6.8, 0.0, 3.0), (8.6, 10.2, 0.0, 3.0)],
        )
        yield from transform_parts(
            barrel_vault(11.6, span=4.0, rise=1.65, thick=0.30, bays=4, n_voussoirs=9, pointed=True, role='vault', rib_role='trim'),
            tx=cx, ty=2.2, tz=-17.3,
        )
        # Sloped terracotta casemate roof
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            xa = cx - sgn * 2.4 + sgn * 4.8 * t0
            xb = cx - sgn * 2.4 + sgn * 4.8 * t1
            ry0, ry1 = 6.2 + 2.2 * t0, 6.2 + 2.2 * t1
            yield 'terracotta', prism_quad(
                (min(xa, xb), -17.6), (max(xa, xb), -17.6), (max(xa, xb), -5.4), (min(xa, xb), -5.4),
                ry0, ry1 + 0.16,
            )


def _crow_gable(width: float, height: float, thick: float, steps: int = 6):
    hw = 0.5 * width
    dh = height / steps
    for s in range(steps):
        w = hw * (1.0 - s / (steps + 0.5))
        y0, y1 = s * dh, (s + 1) * dh
        yield 'brick', box(-w, w, y0, y1, -0.5 * thick, 0.5 * thick)
        yield 'coping', box(-w - 0.05, w + 0.05, y1, y1 + 0.14, -0.5 * thick - 0.04, 0.5 * thick + 0.04)
    for x_off in (-hw * 0.45, 0.0, hw * 0.45):
        yield 'plaster', box(x_off - 0.34, x_off + 0.34, 0.25, height * (0.78 if x_off == 0 else 0.52), 0.5 * thick - 0.03, 0.5 * thick + 0.06)


def _inner_ducal_palace_and_donjon():
    """Towering Square Ducal Donjon Keep, Twin Brick-Gothic Palace Wings & Two-Tier Oak Timber Courtyard Galleries!"""
    # 1. TOWERING SQUARE DUCAL DONJON GATEHOUSE KEEP (x = 0, z = 7.2, 8.8m x 8.8m, brick to y = 26.8 -> spire apex 35m!)
    dx, dz = DONJON_CX, DONJON_CZ
    dhw = DONJON_HW
    d_pts = [(dx - dhw, dz - dhw), (dx + dhw, dz - dhw), (dx + dhw, dz + dhw), (dx - dhw, dz + dhw)]
    for side in range(4):
        p0, p1 = d_pts[side], d_pts[(side + 1) % 4]
        # South drawbridge gate portal (side=0) & North courtyard exit portal (side=2)
        op = [(dhw - 1.75, dhw + 1.75, 0.0, 4.2)] if side in (0, 2) else []
        op += [(dhw - 0.75, dhw + 0.75, yw, yw + 2.4) for yw in (10.2, 16.5, 22.0)]
        yield from ashlar_wall(p0, p1, -1.5, 2.4, 2.1, 1.5, course_h=0.72, block_len=1.55, role='darkstone', openings=op)
        yield from ashlar_wall(p0, p1, 2.4, DONJON_Y_TOP, 1.5, 1.35, course_h=0.68, block_len=1.50, role='brick',
                               band_role='darkstone', band_every=6, openings=op, stringcourse_ys=(14.5, 21.0, DONJON_Y_TOP - 0.35))
        yield from crenellated_parapet(p0, p1, DONJON_Y_TOP, 1.35, role='brick', cap_role='coping', machicolation=False)
        if side in (0, 2):
            arc = list(pointed_arch_ring(3.5, 1.9, 1.65, 0.36, n_voussoirs=9, role='voussoir', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=dhw, ty=2.35), p0, p1, 0.0)
    # Iron portcullis & vaulted Donjon carriageway + internal helical stair + steep pyramidal terracotta roof!
    yield from transform_parts(portcullis_grate(3.3, 4.0, n_bars=6, n_rails=4), ty=1.45, tz=dz - dhw + 0.45)
    yield from transform_parts(barrel_vault(2 * dhw - 0.8, span=3.5, rise=1.85, thick=0.34, bays=3, n_voussoirs=9, pointed=True), tz=dz - dhw + 0.4, ty=2.35)
    for fy in (7.4, 13.8, 20.2, DONJON_Y_TOP):
        yield 'flagstone', box(dx - dhw + 1.0, dx + dhw - 1.0, fy - 0.30, fy, dz - dhw + 1.0, dz + dhw - 1.0)
    yield from spiral_stair(dx + 1.4, dz + 1.4, 0.28, 1.25, 0.0, DONJON_Y_TOP - 0.2, n_steps=68, turns=4.0, role='stair', newel_role='limestone')
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = (dhw + 0.35) * (1.0 - 0.90 * t0), (dhw + 0.35) * (1.0 - 0.90 * t1)
        ry0, ry1 = DONJON_Y_TOP + 1.5 + 6.4 * t0, DONJON_Y_TOP + 1.5 + 6.4 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (dx - w0, dz - w0), (dx + w0, dz - w0), (dx + w0, dz + w0), (dx - w0, dz + w0),
            (dx - w1, dz - w1), (dx + w1, dz - w1), (dx + w1, dz + w1), (dx - w1, dz + w1),
            ry0, ry1,
        )
    yield 'gold', cylinder_y(0.13, DONJON_Y_TOP + 7.8, DONJON_APEX_Y + 0.4, dx, dz, sections=8)

    # 2. TWIN SYMMETRICAL BRICK-GOTHIC DUCAL PALACE WINGS (West & East of narrow inner courtyard, z = 7.2..24.2)!
    # Outer enclosure spans x in [-12.6, 12.6], inner narrow courtyard x in [-5.2, 5.2], z in [11.2, 23.2]!
    y_eave = 14.2
    # West Wing (x in [-12.6, -5.2]) and East Wing (x in [5.2, 12.6])
    for sgn in (-1, 1):
        x_out = sgn * 12.6
        x_in = sgn * 5.2
        xc = sgn * 8.9
        # Outer lakeside wall with tall Gothic pointed lancets!
        p_out0, p_out1 = ((x_out, 24.2), (x_out, 7.2)) if sgn < 0 else ((x_out, 7.2), (x_out, 24.2))
        op_out = [(2.6 + b * 3.8, 4.2 + b * 3.8, 6.8, 11.4) for b in range(4)]
        yield from ashlar_wall(p_out0, p_out1, -1.5, 2.2, 1.85, 1.35, course_h=0.72, block_len=1.6, role='darkstone')
        yield from ashlar_wall(p_out0, p_out1, 2.2, y_eave, 1.35, 1.20, course_h=0.68, block_len=1.55, role='brick',
                               band_role='darkstone', band_every=5, openings=op_out, stringcourse_ys=(6.0, y_eave - 0.3))
        # Inner courtyard wall facing the narrow palace court!
        p_in0, p_in1 = ((x_in, 11.2), (x_in, 23.2)) if sgn < 0 else ((x_in, 23.2), (x_in, 11.2))
        op_in = [(1.8 + b * 3.6, 3.2 + b * 3.6, yw, yw + 3.2) for b in range(3) for yw in (0.0, 5.6)]
        yield from ashlar_wall(p_in0, p_in1, 0.0, y_eave, 0.95, course_h=0.68, block_len=1.5, role='brick', openings=op_in)
        # End walls at z = 7.2 and z = 24.2
        yield from ashlar_wall((min(x_out, x_in), 7.2), (max(x_out, x_in), 7.2), 0.0, y_eave, 1.1, course_h=0.68, block_len=1.5, role='brick')
        yield from ashlar_wall((max(x_out, x_in), 24.2), (min(x_out, x_in), 24.2), 0.0, y_eave, 1.1, course_h=0.68, block_len=1.5, role='brick')

        # Interior Ducal Palace floors & Quadripartite Gothic Rib-Vaulted Reception Hall (Piano Nobile y = 6.0..12.8)!
        yield 'flagstone', box(min(x_out, x_in) + 0.6, max(x_out, x_in) - 0.6, 5.68, 6.0, 7.6, 23.8)
        for b in range(4):
            zc = 9.4 + b * 4.1
            yield from transform_parts(
                rib_vault_bay(6.2, 4.0, 9.6, 2.75, rib_t=0.18, web_t=0.15, role='plaster', rib_role='trim', boss_role='gold'),
                tx=xc, tz=zc,
            )

        # Steep Pitched Baltic Clay-Tile Saddle Roof + Crow-Stepped Brick-Gothic Gables on both ends!
        for j in range(6):
            t0, t1 = j / 6.0, (j + 1) / 6.0
            w0, w1 = 4.0 * (1.0 - 0.92 * t0), 4.0 * (1.0 - 0.92 * t1)
            ry0, ry1 = y_eave + 5.8 * t0, y_eave + 5.8 * t1 + 0.04
            yield 'terracotta', tapered_quad_prism(
                (xc - w0, 7.0), (xc + w0, 7.0), (xc + w0, 24.4), (xc - w0, 24.4),
                (xc - w1, 7.0), (xc + w1, 7.0), (xc + w1, 24.4), (xc - w1, 24.4),
                ry0, ry1,
            )
        for gz in (7.4, 24.0):
            yield from transform_parts(_crow_gable(7.4, 6.2, 0.90, steps=6), tx=xc, ty=y_eave, tz=gz)

        # ICONIC TRAKAI TWO-TIER CANTILEVERED OAK TIMBER COURTYARD GALLERIES (GALERIJOS) along both sides of inner court!
        gx_edge = x_in - sgn * 1.45  # Projects 1.45m into the inner palace courtyard!
        for lvl, gy in enumerate((5.4, 9.6)):
            # Gallery deck planks, posts, angled knee braces & timber balustrade rails!
            yield 'oak', box(min(x_in, gx_edge), max(x_in, gx_edge), gy - 0.16, gy, 11.4, 23.0)
            yield 'timber', box(gx_edge - 0.09, gx_edge + 0.09, gy + 0.95, gy + 1.12, 11.4, 23.0)
            yield 'hoard', box(gx_edge - 0.07, gx_edge + 0.07, gy, gy + 0.95, 11.4, 23.0)
            for b in range(5):
                pz = 11.6 + b * 2.8
                # Vertical oak gallery post
                yield 'timber', box(gx_edge - 0.11, gx_edge + 0.11, 0.0 if lvl == 0 else gy - 4.2, gy + 3.6, pz - 0.11, pz + 0.11)
                # Diagonal oak knee bracket supporting the gallery!
                yield 'timber', tapered_quad_prism(
                    (x_in - sgn * 0.1, pz - 0.09), (x_in - sgn * 0.3, pz - 0.09), (x_in - sgn * 0.3, pz + 0.09), (x_in - sgn * 0.1, pz + 0.09),
                    (gx_edge + sgn * 0.25, pz - 0.09), (gx_edge + sgn * 0.05, pz - 0.09), (gx_edge + sgn * 0.05, pz + 0.09), (gx_edge + sgn * 0.25, pz + 0.09),
                    gy - 1.35, gy - 0.16,
                )

    # North Curtain Wall closing the north end of the inner Palace Courtyard (z = 23.8)
    yield from ashlar_wall((5.2, 23.8), (-5.2, 23.8), 0.0, 12.6, 1.25, course_h=0.68, block_len=1.5, role='brick',
                           openings=[(3.4, 7.0, 5.2, 9.4)])
    yield from crenellated_parapet((5.2, 23.8), (-5.2, 23.8), 12.6, 1.25, role='brick', cap_role='coping')


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Trakai Island Castle."""
    yield from _lake_galve_and_islands()
    yield from _fore_castle_fortifications()
    yield from _inner_ducal_palace_and_donjon()
