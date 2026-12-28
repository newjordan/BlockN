"""Malbork Castle — Teutonic Order Brick-Gothic High Castle & Dansker Bridge (Marienburg).

Architectural layout (Y-up metres, centered on the High Castle Cloister Courtyard):
- Nogat River moat & fortified outer Parcham rampart ring with corner bastions (y = -3.8..6.2)
- Massive quadrangular Brick-Gothic High Castle (32m x 32m, eave y = 16.5m) with steep
  pitched clay-tile roofs, crow-stepped Brick-Gothic gables & glazed header bands
- Inner Cloister Quadrangle (17m x 17m) lined on all 4 sides by two-tier pointed Gothic
  cloister galleries (krużganki) and the central courtyard well pavilion
- Vaulted Knights' Chapter House & Refectory (West Wing) with central granite piers and
  radiating stellar/palm Gothic rib vaults; polygonal St. Mary's Church Choir (East Wing)
- Iconic Detached Dansker Tower standing in the western moat (x = -33.5m), linked to the
  West Wing by a soaring 5-arch covered defensive brick gallery bridge (x = -30..-16m)
- Towering Northeast Belfry Keep (Wieża Główna) with overhanging watch gallery & octagonal
  copper-and-tile spire rising to y = 44.5m
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    cone_y,
    conical_spire,
    crenellated_parapet,
    cylinder_y,
    place_on_segment,
    pointed_arch_ring,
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
QUAD_OUT = 16.0
QUAD_IN = 8.6
EAVE_Y = 16.4
KEEP_CX = 13.5
KEEP_CZ = 13.5
KEEP_TOP_Y = 44.5

DANSKER_CX = -34.0
DANSKER_CZ = -2.0
DANSKER_BRIDGE_X0 = -30.5
DANSKER_BRIDGE_X1 = -16.0
DANSKER_N_ARCHES = 5


def _moat_and_outer_parcham():
    """Flooded Nogat River moat, fortified outer Parcham wall, corner bastions & north gate bridge."""
    # Deep moat water basin on west (under Dansker!), north, east & south
    yield 'bedrock', box(-44.0, 34.0, -4.6, -3.4, -30.0, 32.0)
    yield 'moat', box(-43.5, 33.5, -3.4, -2.0, -29.5, 31.5)
    # Central island plateau supporting High Castle + outer Parcham lists (x in [-22, 24], z in [-22, 22])
    yield 'bedrock', box(-22.5, 24.5, -3.4, -0.3, -22.5, 22.5)
    yield 'flagstone', box(-22.0, 24.0, -0.3, 0.0, -22.0, 22.0)

    # Outer Parcham Brick-Stone Defensive Curtain Ring (y = -3.2..5.8) with 4 corner bastions
    parch_pts = [(-22.0, -22.0), (24.0, -22.0), (24.0, 22.0), (-22.0, 22.0)]
    for i in range(4):
        p0 = parch_pts[i]
        p1 = parch_pts[(i + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # North gate bridge breach on side 2 (from (24,22) to (-22,22))
        openings = [(0.5 * L - 2.1, 0.5 * L + 2.1, 0.0, 4.2)] if i == 2 else []
        yield from ashlar_wall(
            p0, p1, -3.2, 0.4, thick_bot=2.4, thick_top=1.7,
            course_h=0.72, block_len=1.8, role='darkstone', openings=openings,
        )
        yield from ashlar_wall(
            p0, p1, 0.4, 5.8, thick_bot=1.7, thick_top=1.5,
            course_h=0.68, block_len=1.6, role='brick', band_role='darkstone', band_every=5,
            openings=openings, stringcourse_ys=(5.5,),
        )
        yield from wall_walk_paving(p0, p1, 5.8, 1.5)
        yield from crenellated_parapet(p0, p1, 5.8, 1.5, role='brick', cap_role='coping', machicolation=False)
        if i == 2:
            # Fortified northern causeway bridge crossing the moat to the Middle Castle
            arch = list(pointed_arch_ring(4.2, 2.0, 1.8, 0.34, n_voussoirs=9, role='voussoir'))
            yield from place_on_segment(transform_parts(arch, tx=0.5 * L, ty=2.2), p0, p1, 0.0)
            bridge = [
                ('flagstone', box(0.5 * L - 2.3, 0.5 * L + 2.3, -0.3, 0.08, 0.8, 10.2)),
                ('brick', box(0.5 * L - 2.5, 0.5 * L - 2.1, -3.4, 1.1, 0.8, 10.2)),
                ('brick', box(0.5 * L + 2.1, 0.5 * L + 2.5, -3.4, 1.1, 0.8, 10.2)),
            ]
            yield from place_on_segment(bridge, p0, p1, 0.0)

    # Four outer Parcham corner watch bastions with pitched red-tile roofs
    for cx, cz in parch_pts:
        yield from round_tower(cx, cz, 3.2, 2.9, -3.2, 8.2, 0.85, segs=14, course_h=0.72, role='brick')
        yield from round_tower_crown(cx, cz, 2.9, 8.2, segs=14, role='brick', cap_role='coping', machicolation=False)
        yield from conical_spire(cx, cz, 3.1, 10.2, height=4.8, segs=14, tiers=6, role='terracotta', trim_role='copper', finial_h=0.9)


def _crow_step_gable(width: float, height: float, thick: float, steps: int = 7):
    """Baltic Brick-Gothic crow-stepped gable with recessed white-plastered pointed blind lancets!"""
    hw = 0.5 * width
    dh = height / steps
    for s in range(steps):
        frac = 1.0 - s / (steps + 0.6)
        w = hw * frac
        y0, y1 = s * dh, (s + 1) * dh
        yield 'brick', box(-w, w, y0, y1, -0.5 * thick, 0.5 * thick)
        # Coping cap atop each crow step
        yield 'coping', box(-w - 0.06, w + 0.06, y1, y1 + 0.14, -0.5 * thick - 0.05, 0.5 * thick + 0.05)
    # Recessed pale plaster Gothic vertical blind panels ornamenting the gable face!
    for idx, x_off in enumerate((-hw * 0.52, -hw * 0.26, 0.0, hw * 0.26, hw * 0.52)):
        panel_h = height * (0.82 - 0.24 * abs(idx - 2))
        if panel_h > 1.2:
            yield 'plaster', box(x_off - 0.36, x_off + 0.36, 0.25, panel_h, 0.5 * thick - 0.04, 0.5 * thick + 0.06)
            yield 'plaster', box(x_off - 0.36, x_off + 0.36, 0.25, panel_h, -0.5 * thick - 0.06, -0.5 * thick + 0.04)


def _high_castle_quadrangle():
    """Four sheer Brick-Gothic High Castle wings, 2-tier Cloister Galleries, Refectory vaults & St. Mary's Choir."""
    Q = QUAD_OUT
    QI = QUAD_IN
    # Four outer monumental Brick-Gothic walls (CCW around [-Q, Q] x [-Q, Q])
    corners = [(-Q, -Q), (Q, -Q), (Q, Q), (-Q, Q)]
    for side in range(4):
        p0, p1 = corners[side], corners[(side + 1) % 4]
        L = 2 * Q  # 32m
        # Openings: tall Gothic lancet windows across ground cellar, piano nobile (Refectory/Church) & attic loopholes
        openings = []
        for b in range(5):
            sc = 4.6 + b * 5.7
            if side == 2 and b == 2:
                # Grand North High Castle Gate portal into Cloister Courtyard
                openings.append((sc - 1.85, sc + 1.85, 0.0, 4.4))
            else:
                openings.append((sc - 0.72, sc + 0.72, 1.8, 4.6))
            # Tall piano nobile Gothic traceried windows (y = 7.4..12.8)
            openings.append((sc - 0.95, sc + 0.95, 7.4, 12.8))
            # Top machicolation/defence gallery embrasures (y = 14.2..15.6)
            openings.append((sc - 0.45, sc + 0.45, 14.2, 15.6))

        yield from ashlar_wall(
            p0, p1, 0.0, 2.4, thick_bot=2.1, thick_top=1.5,
            course_h=0.68, block_len=1.7, role='darkstone', openings=openings,
        )
        yield from ashlar_wall(
            p0, p1, 2.4, EAVE_Y, thick_bot=1.5, thick_top=1.35,
            course_h=0.66, block_len=1.6, role='brick', band_role='darkstone', band_every=6,
            openings=openings, stringcourse_ys=(6.4, 13.6, EAVE_Y - 0.3), string_role='trim',
        )
        # Gothic window mullions, pointed stone voussoir hoods & plaster sill panels!
        w_parts = []
        for b in range(5):
            sc = 4.6 + b * 5.7
            arc = list(pointed_arch_ring(1.9, 1.15, 0.85, 0.24, n_voussoirs=7, role='trim', key_role='keystone'))
            w_parts.extend(transform_parts(arc, tx=sc, ty=11.8, tz=0.35))
            w_parts.append(('trim', cylinder_y(0.08, 7.4, 12.0, sc, 0.42, sections=8)))
            if side == 2 and b == 2:
                g_arc = list(pointed_arch_ring(3.7, 2.0, 1.65, 0.38, n_voussoirs=11, role='voussoir'))
                w_parts.extend(transform_parts(g_arc, tx=sc, ty=2.5, tz=0.0))
        yield from place_on_segment(w_parts, p0, p1, 0.0)

    # Four Inner Courtyard Walls & Iconic Two-Tier Pointed Gothic Cloister Galleries (Krużganki)!
    in_corners = [(-QI, -QI), (QI, -QI), (QI, QI), (-QI, QI)]
    for side in range(4):
        # Reverse order so outward normal faces INWARD into the courtyard!
        p0, p1 = in_corners[(side + 1) % 4], in_corners[side]
        L = 2 * QI  # 17.2m
        n_bays = 6
        bw = L / n_bays
        openings = []
        for b in range(n_bays):
            sc = (b + 0.5) * bw
            openings.append((sc - 0.95, sc + 0.95, 0.0, 3.6))     # Ground cloister portal
            openings.append((sc - 0.85, sc + 0.85, 6.4, 10.2))    # Upper cloister bay
        yield from ashlar_wall(p0, p1, 0.0, EAVE_Y, 0.95, course_h=0.68, block_len=1.5, role='brick', openings=openings)

        # Projecting Two-Tier Gothic Cloister Arcade Gallery (1.9m into the courtyard!)
        cl_parts = []
        # Ground-floor vaulted stone/brick cloister arcade + Upper-floor pointed cloister gallery + red-tile pent roof!
        for lvl, fy in enumerate((0.0, 5.2)):
            h_col = 3.2 if lvl == 0 else 2.8
            for b in range(n_bays + 1):
                sx = b * bw
                cl_parts.append(('trim' if lvl == 1 else 'brick', box(sx - 0.24, sx + 0.24, fy, fy + h_col, 1.65, 2.15)))
                if b < n_bays:
                    sc = sx + 0.5 * bw
                    arc = list(pointed_arch_ring(bw - 0.48, 1.15, 0.45, 0.22, n_voussoirs=7, role='trim', key_role='keystone'))
                    cl_parts.extend(transform_parts(arc, tx=sc, ty=fy + h_col, tz=1.90))
                    if lvl == 1:
                        # Carved Gothic cloister balustrade parapet on upper tier
                        cl_parts.append(('brick', box(sx + 0.22, sx + bw - 0.22, fy, fy + 1.0, 1.72, 2.08)))
                        cl_parts.append(('coping', box(sx + 0.18, sx + bw - 0.18, fy + 1.0, fy + 1.16, 1.68, 2.12)))
            cl_parts.append(('flagstone', box(0.0, L, fy + h_col + 1.15, fy + h_col + 1.48, 0.2, 2.18)))
            cl_parts.append(('brick', box(0.0, L, fy + h_col + 1.05, fy + h_col + 1.55, 1.70, 2.16)))
        # Pitched terracotta tile cloister roof overhanging the courtyard!
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            z0_r = 0.2 + 2.35 * t0
            z1_r = 0.2 + 2.35 * t1
            y0_r = 10.9 - 1.35 * t0
            y1_r = 10.9 - 1.35 * t1
            cl_parts.append(('terracotta', tapered_quad_prism(
                (0.0, z0_r), (L, z0_r), (L, z1_r), (0.0, z1_r),
                (0.0, z0_r), (L, z0_r), (L, z1_r), (0.0, z1_r),
                min(y0_r, y1_r), max(y0_r, y1_r) + 0.18,
            )))
        yield from place_on_segment(cl_parts, p0, p1, 0.0)

    # Central High Castle Courtyard Wellhead Pavilion (iconic carved stone well + conical roof + golden pelican!)
    yield from round_tower(0.0, 0.0, 1.35, 1.35, 0.0, 1.15, 0.35, segs=8, course_h=0.40, role='limestone')
    for k in range(4):
        a = k * pi * 0.5 + pi * 0.25
        yield 'timber', cylinder_y(0.11, 1.15, 3.85, 1.18 * cos(a), 1.18 * sin(a), sections=8)
    yield from conical_spire(0.0, 0.0, 1.85, 3.85, height=2.6, segs=8, tiers=5, role='terracotta', trim_role='gold', finial_h=0.85)

    # Interior Floors & Teutonic Rib-Vaulted Halls across all 4 wings (y = 0, 6.4, 13.6)
    # West Wing: Grand Knights' Chapter House & Refectory (x in [-15.2, -9.0], z in [-14.5, 14.5]) with central granite shafts & rib vaults!
    for fy in (6.4, 13.6):
        yield 'flagstone', box(-Q + 0.8, -QI - 0.5, fy - 0.32, fy, -Q + 0.8, Q - 0.8)
        yield 'flagstone', box(QI + 0.5, Q - 0.8, fy - 0.32, fy, -Q + 0.8, Q - 0.8)
        yield 'flagstone', box(-QI - 0.5, QI + 0.5, fy - 0.32, fy, -Q + 0.8, -QI - 0.5)
        yield 'flagstone', box(-QI - 0.5, QI + 0.5, fy - 0.32, fy, QI + 0.5, Q - 0.8)

    # Stellar/Quadripartite Gothic Rib Vaults in West Wing Refectory & South Wing (y_spring = 10.0, rise = 3.1)
    for b in range(5):
        zc = -12.0 + b * 6.0
        # West Wing grand vaulted hall (ground + upper Refectory!)
        for y_sp in (3.2, 9.8):
            yield from transform_parts(
                rib_vault_bay(6.2, 5.8, y_sp, 2.85, rib_t=0.20, web_t=0.16, role='plaster', rib_role='trim', boss_role='keystone'),
                tx=-12.3, tz=zc,
            )
        if b < 4:
            # Slender polished granite pier along West Refectory centerline!
            yield 'darkstone', cylinder_y(0.26, 6.4, 10.0, -12.3, zc + 3.0, sections=10)
            yield 'trim', cylinder_y(0.42, 9.85, 10.15, -12.3, zc + 3.0, sections=10)
        # East Wing St. Mary's Castle Church tall vaulted nave!
        yield from transform_parts(
            rib_vault_bay(6.2, 5.8, 10.2, 3.2, rib_t=0.22, web_t=0.16, role='plaster', rib_role='trim', boss_role='gold'),
            tx=12.3, tz=zc,
        )

    # Steep Pitched Clay-Tile Roofs & Crow-Stepped Brick-Gothic Gables over all 4 High Castle wings!
    # West & East Wing steep saddle roofs (running along Z from -Q to +Q)
    for sgn in (-1, 1):
        xc = sgn * 12.3
        hw = 4.1
        for j in range(6):
            t0, t1 = j / 6.0, (j + 1) / 6.0
            w0, w1 = hw * (1.0 - 0.92 * t0), hw * (1.0 - 0.92 * t1)
            ry0, ry1 = EAVE_Y + 6.4 * t0, EAVE_Y + 6.4 * t1 + 0.04
            yield 'terracotta', tapered_quad_prism(
                (xc - w0, -Q - 0.2), (xc + w0, -Q - 0.2), (xc + w0, Q + 0.2), (xc - w0, Q + 0.2),
                (xc - w1, -Q - 0.2), (xc + w1, -Q - 0.2), (xc + w1, Q + 0.2), (xc - w1, Q + 0.2),
                ry0, ry1,
            )
        # Ornate Crow-Stepped Brick-Gothic Gables at both ends of West & East wings!
        for gz in (-Q + 0.4, Q - 0.4):
            yield from transform_parts(_crow_step_gable(2 * hw - 0.2, 7.2, 0.95, steps=7), tx=xc, ty=EAVE_Y, tz=gz)

    # North & South Wing steep saddle roofs (running along X from -QI to +QI)
    for sgn in (-1, 1):
        zc = sgn * 12.3
        hw = 4.1
        for j in range(6):
            t0, t1 = j / 6.0, (j + 1) / 6.0
            w0, w1 = hw * (1.0 - 0.92 * t0), hw * (1.0 - 0.92 * t1)
            ry0, ry1 = EAVE_Y + 6.4 * t0, EAVE_Y + 6.4 * t1 + 0.04
            yield 'terracotta', tapered_quad_prism(
                (-QI - 1.5, zc - w0), (QI + 1.5, zc - w0), (QI + 1.5, zc + w0), (-QI - 1.5, zc + w0),
                (-QI - 1.5, zc - w1), (QI + 1.5, zc - w1), (QI + 1.5, zc + w1), (-QI - 1.5, zc + w1),
                ry0, ry1,
            )

    # Projecting East Polygonal Apse of St. Mary's Castle Church (extending east to x = +21.8, z = -3.0)!
    ax, az = 16.5, -3.0
    yield from round_tower(ax, az, 5.2, 5.0, 0.0, EAVE_Y, 1.15, segs=10, course_h=0.68, role='brick',
                           openings=[(a - 0.14, a + 0.14, 7.2, 13.8) for a in (-0.95, -0.45, 0.0, 0.45, 0.95)],
                           stringcourse_ys=(6.4, EAVE_Y - 0.3))
    yield from conical_spire(ax, az, 5.4, EAVE_Y, height=6.4, segs=10, tiers=6, role='terracotta', trim_role='copper', finial_h=1.4)


def _dansker_tower_and_arcaded_bridge():
    """Malbork's legendary detached Dansker Tower in the western moat + soaring 5-arch brick bridge!"""
    dx, dz = DANSKER_CX, DANSKER_CZ
    hw = 3.7
    y_eave = 19.2

    # Massive battered square brick-and-stone Dansker Tower standing straight in the Nogat River moat!
    d_pts = [(dx - hw, dz - hw), (dx + hw, dz - hw), (dx + hw, dz + hw), (dx - hw, dz + hw)]
    for side in range(4):
        p0, p1 = d_pts[side], d_pts[(side + 1) % 4]
        # East face (side == 1) receives the covered 5-arch defensive bridge at y = 9.0..13.0!
        openings = [(2.4, 5.0, 8.8, 12.8)] if side == 1 else [(3.1, 4.3, 10.0, 12.6), (3.1, 4.3, 14.8, 17.0)]
        yield from ashlar_wall(p0, p1, -3.6, 1.5, thick_bot=2.1, thick_top=1.45, course_h=0.72, block_len=1.6, role='darkstone')
        yield from ashlar_wall(p0, p1, 1.5, y_eave, thick_bot=1.45, thick_top=1.30, course_h=0.68, block_len=1.5, role='brick',
                               band_role='darkstone', band_every=5, openings=openings, stringcourse_ys=(y_eave - 0.3,))
        # Overhanging Brick-Gothic machicolated defence gallery crown on the Dansker!
        yield from crenellated_parapet(p0, p1, y_eave, 1.30, role='brick', cap_role='coping', corbel_role='darkstone', machicolation=True, corbel_proj=0.52)

    # Steep hipped terracotta roof + copper ridge finial topping the Dansker Tower
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = (hw + 0.72) * (1.0 - 0.88 * t0), (hw + 0.72) * (1.0 - 0.88 * t1)
        ry0, ry1 = y_eave + 2.1 + 6.0 * t0, y_eave + 2.1 + 6.0 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (dx - w0, dz - w0), (dx + w0, dz - w0), (dx + w0, dz + w0), (dx - w0, dz + w0),
            (dx - w1, dz - w1), (dx + w1, dz - w1), (dx + w1, dz + w1), (dx - w1, dz + w1),
            ry0, ry1,
        )
    yield 'copper', cylinder_y(0.14, y_eave + 8.0, y_eave + 10.2, dx, dz, sections=8)

    # SOARING 5-ARCH COVERED DEFENSIVE BRICK GALLERY BRIDGE spanning the moat (x = -30.5 -> -16.0)!
    x0_b, x1_b = DANSKER_BRIDGE_X0, DANSKER_BRIDGE_X1
    n_ar = DANSKER_N_ARCHES
    bay = (x1_b - x0_b) / n_ar  # 2.9m per arch
    bw = 1.65  # Half-width of covered gallery bridge
    pier_t = 0.78
    spring_y = 6.2
    deck_y = 9.0
    gal_top = 12.8

    for k in range(n_ar + 1):
        px = x0_b + k * bay
        # Tall brick-and-stone cutwater pier rising straight from the flooded moat bed (-3.6 -> 6.2)!
        yield 'darkstone', box(px - pier_t * 0.65, px + pier_t * 0.65, -3.6, 0.2, dz - bw - 0.25, dz + bw + 0.25)
        yield 'brick', box(px - pier_t * 0.5, px + pier_t * 0.5, 0.2, spring_y, dz - bw, dz + bw)
        yield 'trim', box(px - pier_t * 0.58, px + pier_t * 0.58, spring_y - 0.22, spring_y + 0.08, dz - bw - 0.1, dz + bw + 0.1)
        if k < n_ar:
            xc = px + 0.5 * bay
            # Tall pointed Teutonic brick bridge arch!
            arch = list(pointed_arch_ring(bay - pier_t, 1.95, 2 * bw - 0.1, 0.36, n_voussoirs=9, role='voussoir', key_role='keystone'))
            yield from transform_parts(arch, tx=xc, ty=spring_y, tz=dz)
            # Spandrel brickwork + covered gallery floor deck
            yield 'brick', box(px + pier_t * 0.25, px + bay - pier_t * 0.25, spring_y + 1.8, deck_y, dz - bw, dz + bw)
            yield 'flagstone', box(px, px + bay, deck_y - 0.25, deck_y, dz - bw + 0.2, dz + bw - 0.2)
            # Covered gallery side walls pierced with arrow-slit loopholes + steep pitched clay-tile gallery roof!
            for sgn in (-1, 1):
                wz = dz + sgn * (bw - 0.22)
                yield 'brick', box(px + 0.05, xc - 0.24, deck_y, gal_top, wz - 0.22, wz + 0.22)
                yield 'brick', box(xc + 0.24, px + bay - 0.05, deck_y, gal_top, wz - 0.22, wz + 0.22)
                yield 'brick', box(xc - 0.24, xc + 0.24, deck_y, deck_y + 1.25, wz - 0.22, wz + 0.22)
                yield 'brick', box(xc - 0.24, xc + 0.24, gal_top - 0.85, gal_top, wz - 0.22, wz + 0.22)
    # Continuous pitched terracotta saddle roof crowning the 5-arch Dansker gallery bridge!
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = (bw + 0.35) * (1.0 - 0.90 * t0), (bw + 0.35) * (1.0 - 0.90 * t1)
        ry0, ry1 = gal_top + 2.4 * t0, gal_top + 2.4 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (x0_b, dz - w0), (x1_b, dz - w0), (x1_b, dz + w0), (x0_b, dz + w0),
            (x0_b, dz - w1), (x1_b, dz - w1), (x1_b, dz + w1), (x0_b, dz + w1),
            ry0, ry1,
        )


def _belfry_keep():
    """Towering Northeast Teutonic Belfry Keep (Wieża Główna) with cantilevered watch-gallery & spire to y = 44.5m."""
    cx, cz = KEEP_CX, KEEP_CZ
    hw = 4.2
    y_gal = 32.5
    pts = [(cx - hw, cz - hw), (cx + hw, cz - hw), (cx + hw, cz + hw), (cx - hw, cz + hw)]
    for side in range(4):
        p0, p1 = pts[side], pts[(side + 1) % 4]
        openings = [(3.4, 5.0, y_w, y_w + 2.6) for y_w in (20.5, 26.8)]
        yield from ashlar_wall(
            p0, p1, 0.0, y_gal, thick_bot=1.6, thick_top=1.35,
            course_h=0.72, block_len=1.55, role='brick', band_role='darkstone', band_every=6,
            openings=openings, stringcourse_ys=(24.5, y_gal - 0.35), string_role='trim',
        )
        # Cantilevered brick-and-timber watch gallery (hoarding collar) crowning the belfry at y = 32.5..35.2
        yield from crenellated_parapet(p0, p1, y_gal, 1.35, role='brick', cap_role='coping', corbel_role='darkstone', machicolation=True, corbel_proj=0.58)
    # Interior belfry staircase & floors
    yield from spiral_stair(cx, cz, 0.35, 1.45, 0.0, y_gal - 0.3, n_steps=82, turns=4.5, role='stair', newel_role='limestone')
    # Towering octagonal copper-trimmed Teutonic needle spire + gilded Order cross at y = 44.5m!
    yield from conical_spire(
        cx, cz, hw + 0.55, y_gal + 2.1, height=9.2,
        segs=8, tiers=9, role='terracotta', trim_role='copper', finial_h=2.0, bell_flare=0.18,
    )
    yield 'gold', box(cx - 0.52, cx + 0.52, KEEP_TOP_Y - 0.9, KEEP_TOP_Y - 0.65, cz - 0.09, cz + 0.09)
    yield 'gold', box(cx - 0.11, cx + 0.11, KEEP_TOP_Y - 1.5, KEEP_TOP_Y + 0.1, cz - 0.11, cz + 0.11)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Malbork Teutonic High Castle."""
    yield from _moat_and_outer_parcham()
    yield from _high_castle_quadrangle()
    yield from _dansker_tower_and_arcaded_bridge()
    yield from _belfry_keep()
