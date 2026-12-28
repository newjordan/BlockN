"""Bodiam Castle — Late-Medieval English Symmetrical Moated Quadrangular Fortress (1385).

Architectural layout (Y-up metres, centered on the quadrangular inner courtyard):
- Broad square artificial Sussex lake moat (76m x 76m, y = -2.8..-1.2) framed by
  grassy sloped earthen banks
- Iconic right-angled defensive northern approach: long timber-trestle causeway
  crossing to a stone-walled Octagonal Moat Island, turning 90 degrees through the
  detached stone Barbican gatehouse and oak drawbridge into the North Gatehouse
- Symmetrical 34m x 34m coursed Wadhurst sandstone quadrangle rising straight out of
  the moat:
  - 4 huge cylindrical corner drum towers (r = 4.6m, y = 18.0m) with internal spiral stairs
  - Monumental twin-square-towered machicolated North Gatehouse (y = 20.6m) with
    vaulted murder-hole carriageway, iron portcullis & upper windlass hall
  - Square Postern Gate Tower (South) with timber bridge, plus East & West flank towers
- Perimeter Courtyard Domestic Ranges: Great Hall with triple screens-passage arches &
  tall Gothic traceried windows, East Chapel with 3-light lancet, and West Great Kitchen
  with twin cavernous corner hearth chimneys
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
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
QUAD_H = 17.0
CORNER_R = 4.55
CORNER_Y_TOP = 18.0
CORNER_CENTERS = [(-QUAD_H, -QUAD_H), (QUAD_H, -QUAD_H), (QUAD_H, QUAD_H), (-QUAD_H, QUAD_H)]

GATE_Z = -QUAD_H  # North Gatehouse on -Z face (facing the camera in exterior 3/4 view!)
GATE_HALF_W = 2.15
GATE_TOWER_X = 3.85
GATE_Y_TOP = 20.6

BARBICAN_Z = -24.8
OCTAGON_CENTER = (0.0, -33.0)
OCTAGON_R = 4.2
CAUSEWAY_WEST_X = -38.5


def _lake_moat_and_banks():
    """Broad mirror-still Sussex lake moat and surrounding sloped earthen banks."""
    # Deep lake bed & water surface (76m x 76m)
    yield 'bedrock', box(-44.0, 44.0, -3.6, -2.6, -44.0, 44.0)
    yield 'moat', box(-38.5, 38.5, -2.6, -1.15, -38.5, 38.5)
    # Surrounding grassy Sussex embankments framing all 4 sides of the square lake
    for sgn in (-1, 1):
        yield 'earth', box(-44.0, 44.0, -2.6, 0.25, sgn * 38.5, sgn * 44.0)
        yield 'earth', box(sgn * 38.5, sgn * 44.0, -2.6, 0.25, -38.5, 38.5)
    # Stone castle foundation island sitting beneath the quadrangle (y = -2.6..0.0)
    yield 'darkstone', box(-QUAD_H - 0.6, QUAD_H + 0.6, -2.6, -0.35, -QUAD_H - 0.6, QUAD_H + 0.6)
    yield 'flagstone', box(-QUAD_H, QUAD_H, -0.35, 0.05, -QUAD_H, QUAD_H)


def _angled_causeway_octagon_and_barbican():
    """Iconic right-angled timber-trestle causeway, Octagonal Moat Island, Barbican & oak drawbridge."""
    ox, oz = OCTAGON_CENTER
    # 1. Stone-revetted Octagonal Island Pier standing in the lake at (0, -33.0)
    for k in range(8):
        a0, a1 = k * tau / 8.0 + pi / 8.0, (k + 1) * tau / 8.0 + pi / 8.0
        p0 = (ox + OCTAGON_R * cos(a0), oz + OCTAGON_R * sin(a0))
        p1 = (ox + OCTAGON_R * cos(a1), oz + OCTAGON_R * sin(a1))
        yield 'darkstone', prism_quad((ox, oz), (ox + 0.02, oz + 0.02), p1, p0, -2.6, -0.25)
        yield 'flagstone', prism_quad((ox, oz), (ox + 0.02, oz + 0.02), p1, p0, -0.25, 0.08)
        # Low stone perimeter parapet wall around the octagon (leave openings west for causeway & south/+Z for barbican bridge!)
        if k not in (1, 2, 5, 6):
            yield from ashlar_wall(p0, p1, 0.0, 1.15, 0.55, course_h=0.58, block_len=1.4, role='sandstone')

    # 2. Long Western Timber-Trestle Causeway Bridge from West Bank (x = -38.5) -> Octagonal Island (x = -3.6)!
    bw = 1.65
    x_start, x_end = CAUSEWAY_WEST_X, -OCTAGON_R + 0.4
    n_bents = 9
    dx_b = (x_end - x_start) / n_bents
    for k in range(n_bents + 1):
        px = x_start + k * dx_b
        # Timber trestle pile bents standing in the lake water with diagonal cross-bracing
        for sz in (-bw + 0.25, bw - 0.25):
            yield 'timber', box(px - 0.14, px + 0.14, -2.6, 0.0, oz + sz - 0.14, oz + sz + 0.14)
        yield 'timber', box(px - 0.14, px + 0.14, -0.45, -0.18, oz - bw - 0.1, oz + bw + 0.1)
        if k < n_bents:
            # Deck planking & timber handrails
            yield 'oak', box(px + 0.02, px + dx_b - 0.02, -0.18, 0.05, oz - bw, oz + bw)
            for sz in (-bw, bw):
                yield 'timber', box(px, px + dx_b, 0.88, 1.04, oz + sz - 0.08, oz + sz + 0.08)
                yield 'timber', box(px + 0.5 * dx_b - 0.07, px + 0.5 * dx_b + 0.07, 0.05, 1.04, oz + sz - 0.07, oz + sz + 0.07)

    # 3. Timber Bridge turning 90 DEGREES from Octagon Island (z = -29.2) -> Detached Stone Barbican (z = -26.5)
    for k in range(2):
        zb = -29.4 + k * 1.65
        yield 'oak', box(-bw, bw, -0.18, 0.05, zb, zb + 1.62)
        for sx in (-bw, bw):
            yield 'timber', box(sx - 0.12, sx + 0.12, -2.6, 1.04, zb - 0.12, zb + 0.12)
            yield 'timber', box(sx - 0.08, sx + 0.08, 0.88, 1.04, zb, zb + 1.65)

    # 4. Detached Stone Gatehouse Barbican standing in the moat (z = -26.5..-22.5, y = -2.6..8.2)!
    bhx, bhz = 3.2, 2.0
    bz_c = BARBICAN_Z
    for sgn in (-1, 1):
        yield 'sandstone', box(sgn * (bw + 0.1), sgn * bhx, -2.6, 7.6, bz_c - bhz, bz_c + bhz)
    # Pointed Gothic barbican entry & exit arches + vaulted passage + crenellated parapet!
    for pz in (bz_c - bhz + 0.35, bz_c + bhz - 0.35):
        arc = list(pointed_arch_ring(2 * (bw + 0.1), 1.95, 0.72, 0.32, n_voussoirs=9, role='voussoir'))
        yield from transform_parts(arc, ty=2.55, tz=pz)
    yield from transform_parts(
        rib_vault_bay(2 * (bw + 0.1), 2 * bhz - 0.4, 2.55, 1.85, rib_t=0.18, web_t=0.16),
        tz=bz_c,
    )
    yield 'sandstone', box(-bhx, bhx, 4.65, 7.6, bz_c - bhz, bz_c + bhz)
    yield from crenellated_parapet((-bhx, bz_c - bhz), (bhx, bz_c - bhz), 7.6, 0.8, role='sandstone', merlon_w=1.0, embrasure_w=0.6)
    yield from crenellated_parapet((bhx, bz_c + bhz), (-bhx, bz_c + bhz), 7.6, 0.8, role='sandstone', merlon_w=1.0, embrasure_w=0.6)

    # 5. Articulated Oak Drawbridge & Iron Hoist Chains linking Barbican (z = -22.8) -> Main North Gatehouse (z = -18.2)!
    n_p = 10
    dz_p = 4.8 / n_p
    for k in range(n_p):
        za = -22.8 + k * dz_p
        yield 'oak', box(-bw, bw, -0.18, 0.05, za + 0.02, za + dz_p - 0.02)
    for sx in (-1.45, 1.45):
        for seg in range(9):
            t0, t1 = seg / 9.0, (seg + 1) / 9.0
            cz0, cy0 = -22.5 + 4.4 * t0, 0.08 + 6.4 * t0
            cz1, cy1 = -22.5 + 4.4 * t1, 0.08 + 6.4 * t1
            yield 'iron', tapered_quad_prism(
                (sx - 0.05, cz0 - 0.05), (sx + 0.05, cz0 - 0.05), (sx + 0.05, cz0 + 0.05), (sx - 0.05, cz0 + 0.05),
                (sx - 0.05, cz1 - 0.05), (sx + 0.05, cz1 - 0.05), (sx + 0.05, cz1 + 0.05), (sx - 0.05, cz1 + 0.05),
                cy0, cy1,
            )

    # 6. Southern Postern Timber Bridge crossing the moat from South Postern Tower (z = 18.8) -> South Bank (z = 38.5)!
    n_sb = 7
    dz_s = (38.5 - 18.8) / n_sb
    for k in range(n_sb + 1):
        pz = 18.8 + k * dz_s
        for sx in (-1.35, 1.35):
            yield 'timber', box(sx - 0.13, sx + 0.13, -2.6, 0.0, pz - 0.13, pz + 0.13)
        if k < n_sb:
            yield 'oak', box(-1.5, 1.5, -0.18, 0.05, pz + 0.02, pz + dz_s - 0.02)
            for sx in (-1.5, 1.5):
                yield 'timber', box(sx - 0.07, sx + 0.07, 0.85, 1.0, pz, pz + dz_s)


def _quadrangular_curtains_and_towers():
    """Four cylindrical drum corner towers, twin-towered North Gatehouse, 3 square flank towers & curtain walls."""
    Q = QUAD_H
    # 1. Four Monumental Cylindrical Corner Drum Towers rising straight from the lake moat!
    for idx, (cx, cz) in enumerate(CORNER_CENTERS):
        ang_out = atan2(cz, cx)
        slits = [
            (ang_out + da - 0.08, ang_out + da + 0.08, ys, ys + 2.1)
            for ys in (3.2, 8.2, 13.0)
            for da in (-0.85, 0.0, 0.85)
        ]
        # Flared battered plinth emerging from water (-2.6..1.2)
        yield from round_tower(cx, cz, CORNER_R + 0.85, CORNER_R, -2.6, 1.2, 1.25, segs=20, course_h=0.76, role='darkstone')
        yield from round_tower(cx, cz, CORNER_R, CORNER_R, 1.2, CORNER_Y_TOP, 1.15, segs=20, course_h=0.72, role='sandstone',
                               openings=slits, stringcourse_ys=(1.2, CORNER_Y_TOP - 0.45))
        yield from round_tower_crown(cx, cz, CORNER_R, CORNER_Y_TOP, segs=20, corbel_proj=0.35, machicolation=False, role='sandstone')
        # Interior circular chamber floors + helical vis staircase in SW & NE corner towers
        for fy in (5.2, 10.6, 15.6):
            yield from floor_disk(cx, cz, 0.65, CORNER_R - 1.05, fy - 0.28, fy, segs=14, role='flagstone')
        if idx in (0, 2):
            yield from spiral_stair(cx, cz, 0.34, 1.42, 0.0, CORNER_Y_TOP - 0.2, n_steps=48, turns=3.0, role='stair', newel_role='limestone')
            # Slender cylindrical stair turret emerging above the drum tower deck!
            yield from round_tower(cx - (0.0 if idx == 0 else 0.0), cz, 1.65, 1.65, CORNER_Y_TOP, CORNER_Y_TOP + 3.4, 0.42, segs=12, course_h=0.68, role='sandstone')
            yield from round_tower_crown(cx, cz, 1.65, CORNER_Y_TOP + 3.4, segs=12, machicolation=False, role='sandstone')

    # 2. Monumental Twin-Square-Towered Machicolated North Gatehouse (z = -Q)!
    gt_hw = 2.05
    gt_hd = 2.65
    for sgn in (-1, 1):
        gx = sgn * GATE_TOWER_X
        gz = GATE_Z - 0.8
        g_pts = [(gx - gt_hw, gz - gt_hd), (gx + gt_hw, gz - gt_hd), (gx + gt_hw, gz + gt_hd), (gx - gt_hw, gz + gt_hd)]
        for side in range(4):
            p0, p1 = g_pts[side], g_pts[(side + 1) % 4]
            L = hypot(p1[0] - p0[0], p1[1] - p0[1])
            op = [(0.5 * L - 0.22, 0.5 * L + 0.22, ys, ys + 2.0) for ys in (3.2, 8.8, 14.2)] if side == 0 else []
            yield from ashlar_wall(p0, p1, -2.6, 1.2, 1.45, 1.05, course_h=0.76, block_len=1.4, role='darkstone')
            yield from ashlar_wall(p0, p1, 1.2, GATE_Y_TOP, 1.05, 0.98, course_h=0.68, block_len=1.4, role='sandstone',
                                   openings=op, stringcourse_ys=(13.6, GATE_Y_TOP - 0.35), quoin_ends=True)
            # Bold stepped machicolations overhanging the gatehouse crown!
            yield from crenellated_parapet(p0, p1, GATE_Y_TOP, 0.98, role='sandstone', cap_role='coping', corbel_role='corbel',
                                           machicolation=True, corbel_proj=0.52, merlon_w=0.95, embrasure_w=0.55)
        for fy in (5.6, 11.4, 16.6, GATE_Y_TOP):
            yield 'flagstone', box(gx - gt_hw + 0.6, gx + gt_hw - 0.6, fy - 0.28, fy, gz - gt_hd + 0.6, gz + gt_hd - 0.6)

    # Central Gatehouse Carriageway (x in [-2.15, 2.15], z in [-19.4, -14.2]) with 3 rib-vaulted bays, iron portcullis & heraldic front!
    for pz in (-19.2, -14.4):
        arc = list(pointed_arch_ring(2 * GATE_HALF_W, 2.25, 0.85, 0.40, n_voussoirs=11, role='voussoir', key_role='keystone'))
        yield from transform_parts(arc, ty=2.85, tz=pz)
    for zc in (-18.0, -16.8, -15.6):
        yield from transform_parts(
            rib_vault_bay(2 * GATE_HALF_W - 0.08, 1.55, 2.85, 2.15, rib_t=0.18, web_t=0.16),
            tz=zc,
        )
    # Iron portcullis raised inside outer gate arch + windlass chamber upstairs
    yield from transform_parts(portcullis_grate(2 * GATE_HALF_W - 0.16, 4.1, n_bars=6, n_rails=5), ty=1.6, tz=-18.8)
    # Upper gatehouse bridge wall (y = 5.2..18.6) with 3 carved heraldic stone shield panels (Dalyngrigge, Wardeux, Radynden!)
    yield from ashlar_wall((-GATE_HALF_W - 0.2, -19.2), (GATE_HALF_W + 0.2, -19.2), 5.2, 18.6, 0.95, course_h=0.68, block_len=1.35, role='sandstone',
                           openings=[(1.7, 3.0, 9.6, 12.6), (1.7, 3.0, 14.4, 16.8)])
    for sx in (-1.2, 0.0, 1.2):
        # Three sculpted heraldic shield plaques above the main gate arch!
        yield 'trim', box(sx - 0.36, sx + 0.36, 6.4, 7.35, -19.82, -19.55)
    yield from crenellated_parapet((-GATE_HALF_W, -19.2), (GATE_HALF_W, -19.2), 18.6, 0.95, role='sandstone', machicolation=True, corbel_proj=0.52)
    yield 'flagstone', box(-GATE_HALF_W, GATE_HALF_W, 5.6, 5.9, -19.0, -14.5)
    yield 'flagstone', box(-GATE_HALF_W, GATE_HALF_W, 18.3, 18.6, -19.0, -14.5)

    # 3. Three Rectangular Mid-Curtain Flank Towers (East Chapel Tower, West Kitchen Tower, South Postern Gate Tower!)
    flank_towers = [
        (0.0, Q + 0.6, 3.2, 2.8, 17.8, True),     # South Postern Gate Tower (with arched doorway to south bridge!)
        (Q + 0.6, 0.0, 2.8, 3.2, 17.4, False),    # East Solar/Chapel Tower
        (-Q - 0.6, 0.0, 2.8, 3.2, 17.4, False),   # West Kitchen Flank Tower
    ]
    for cx, cz, hx, hz, yt, is_postern in flank_towers:
        f_pts = [(cx - hx, cz - hz), (cx + hx, cz - hz), (cx + hx, cz + hz), (cx - hx, cz + hz)]
        for side in range(4):
            p0, p1 = f_pts[side], f_pts[(side + 1) % 4]
            L = hypot(p1[0] - p0[0], p1[1] - p0[1])
            op = []
            if is_postern and side in (0, 2):
                op.append((0.5 * L - 1.35, 0.5 * L + 1.35, 0.0, 3.6))
            elif side in (0, 1, 2, 3):
                op.append((0.5 * L - 0.25, 0.5 * L + 0.25, 6.2, 8.6))
                op.append((0.5 * L - 0.25, 0.5 * L + 0.25, 11.4, 13.8))
            yield from ashlar_wall(p0, p1, -2.6, 1.2, 1.35, 0.98, course_h=0.76, block_len=1.5, role='darkstone')
            yield from ashlar_wall(p0, p1, 1.2, yt, 0.98, 0.92, course_h=0.70, block_len=1.45, role='sandstone', openings=op, quoin_ends=True)
            yield from crenellated_parapet(p0, p1, yt, 0.92, role='sandstone', machicolation=is_postern, corbel_proj=0.45)
        if is_postern:
            arc = list(pointed_arch_ring(2.7, 1.45, 1.05, 0.30, n_voussoirs=9, role='voussoir'))
            yield from transform_parts(arc, ty=2.25, tz=cz + hz - 0.2)
            yield from transform_parts(portcullis_grate(2.5, 3.2, n_bars=5, n_rails=4), ty=1.1, tz=cz + hz - 0.6)

    # 4. Eight Curtain Wall Segments linking the 4 Corner Towers and 4 Mid-Side Gate/Flank Towers!
    curtain_h = 13.2
    curtains = [
        # North curtain (split around North Gatehouse)
        ((-Q + 3.8, -Q), (-GATE_TOWER_X - gt_hw + 0.3, -Q), False),
        ((GATE_TOWER_X + gt_hw - 0.3, -Q), (Q - 3.8, -Q), False),
        # East curtain (split around East Tower — northern bay holds the iconic 3-Light Gothic Chapel Window!)
        ((Q, -Q + 3.8), (Q, -3.0), True),
        ((Q, 3.0), (Q, Q - 3.8), False),
        # South curtain (split around South Postern Tower — holds tall Great Hall Gothic windows!)
        ((Q - 3.8, Q), (3.0, Q), True),
        ((-3.0, Q), (-Q + 3.8, Q), False),
        # West curtain (split around West Kitchen Tower)
        ((-Q, Q - 3.8), (-Q, 3.0), False),
        ((-Q, -3.0), (-Q, -Q + 3.8), False),
    ]
    for p0, p1, has_gothic_win in curtains:
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        openings = [(mid - 1.55, mid + 1.55, 5.2, 10.6)] if has_gothic_win else [(mid - 0.65, mid + 0.65, 5.8, 9.2)]
        yield from ashlar_wall(p0, p1, -2.6, 1.2, thick_bot=2.5, thick_top=1.9, course_h=0.76, block_len=1.75, role='darkstone')
        yield from ashlar_wall(p0, p1, 1.2, curtain_h, thick_bot=1.9, thick_top=1.75, course_h=0.70, block_len=1.65, role='sandstone',
                               openings=openings, stringcourse_ys=(1.2, curtain_h - 0.35))
        yield from wall_walk_paving(p0, p1, curtain_h, 1.75)
        yield from crenellated_parapet(p0, p1, curtain_h, 1.75, role='sandstone', cap_role='coping', inner_parapet=True)
        if has_gothic_win:
            # Iconic Bodiam 3-light Perpendicular Gothic Chapel / Great Hall Traceried Window!
            w_parts = []
            w_parts.extend(transform_parts(pointed_arch_ring(3.1, 1.65, 0.95, 0.28, n_voussoirs=9, role='trim', key_role='keystone'), tx=mid, ty=9.15, tz=0.3))
            for mx in (mid - 0.52, mid + 0.52):
                w_parts.append(('trim', cylinder_y(0.08, 5.2, 9.4, mx, 0.4, sections=8)))
            w_parts.append(('trim', box(mid - 1.55, mid + 1.55, 7.6, 7.78, 0.30, 0.50)))
            yield from place_on_segment(w_parts, p0, p1, 0.0)


def _inner_courtyard_domestic_ranges():
    """Ruined medieval domestic ranges lining the courtyard: Great Hall, Screens Passage, Kitchens & Chapel."""
    # Inner courtyard walls standing 6.2m inside the outer curtains (creating a crisp ~20m x 20m central ward!)
    Q_IN = 10.6
    # 1. SOUTH RANGE — GREAT HALL (x in [2.5, 14.5], z in [Q_IN, 15.6]) & BUTTERY/KITCHEN (x in [-14.5, -2.5])!
    # Courtyard facade of South Range with pointed Gothic Hall porch & tall traceried Hall windows!
    yield from ashlar_wall((15.2, Q_IN), (2.6, Q_IN), 0.0, 9.6, 0.85, course_h=0.68, block_len=1.5, role='sandstone',
                           openings=[(1.8, 3.8, 2.2, 7.4), (5.4, 7.4, 2.2, 7.4), (9.2, 11.4, 0.0, 4.0)])
    # Iconic Bodiam TRIPLE SCREENS-PASSAGE POINTED SERVICE ARCHES dividing the Great Hall from Buttery/Pantry (x = 2.6, z = 10.6..15.6)!
    for idx, az in enumerate((11.5, 13.1, 14.7)):
        yield 'limestone', box(2.3, 2.9, 0.0, 2.4, az - 0.72, az - 0.45)
        yield 'limestone', box(2.3, 2.9, 0.0, 2.4, az + 0.45, az + 0.72)
        s_arc = list(pointed_arch_ring(1.05, 0.85, 0.65, 0.22, n_voussoirs=7, role='voussoir', key_role='keystone'))
        yield from transform_parts(s_arc, angle=pi * 0.5, tx=2.6, ty=2.35, tz=az)
    yield 'sandstone', box(2.3, 2.9, 3.25, 9.4, Q_IN, 15.6)

    # Standing Gothic stone diaphragm roof arches spanning the ruined Great Hall!
    for ax in (6.2, 10.2, 13.4):
        d_arc = list(pointed_arch_ring(5.0, 3.0, 0.48, 0.30, n_voussoirs=9, role='rib', key_role='keystone'))
        yield from transform_parts(d_arc, angle=pi * 0.5, tx=ax, ty=6.6, tz=13.2)

    # 2. WEST RANGE — GREAT KITCHEN with TWIN CAVERNOUS CORNER STONE HEARTHS & TALL CHIMNEY STACKS!
    yield from ashlar_wall((-Q_IN, 15.0), (-Q_IN, -13.0), 0.0, 8.4, 0.85, course_h=0.68, block_len=1.5, role='sandstone',
                           openings=[(3.5, 5.5, 0.0, 3.4), (11.5, 13.5, 1.8, 5.2), (19.5, 21.5, 0.0, 3.4)])
    # Twin colossal medieval Kitchen Fireplace Arches & rising stone Chimney Stacks at (-14.2, +12.5) and (-14.2, +6.5)!
    for kz in (7.5, 13.5):
        yield 'darkstone', box(-15.5, -13.2, 0.0, 3.2, kz - 1.7, kz - 1.2)
        yield 'darkstone', box(-15.5, -13.2, 0.0, 3.2, kz + 1.2, kz + 1.7)
        k_arc = list(pointed_arch_ring(2.4, 1.15, 0.85, 0.32, n_voussoirs=9, role='voussoir'))
        yield from transform_parts(k_arc, angle=pi * 0.5, tx=-13.6, ty=3.1, tz=kz)
        yield 'sandstone', tapered_quad_prism(
            (-15.6, kz - 1.65), (-13.3, kz - 1.65), (-13.3, kz + 1.65), (-15.6, kz + 1.65),
            (-15.5, kz - 0.85), (-14.1, kz - 0.85), (-14.1, kz + 0.85), (-15.5, kz + 0.85),
            4.2, 15.8,
        )

    # 3. EAST RANGE — LORD'S SOLAR & CHAPEL (x in [Q_IN, 15.5], z in [-13.5, 10.6]) with vaulted undercroft!
    yield from ashlar_wall((Q_IN, -13.0), (Q_IN, 10.6), 0.0, 9.2, 0.85, course_h=0.68, block_len=1.5, role='sandstone',
                           openings=[(2.8, 4.8, 0.0, 3.6), (10.2, 12.2, 4.6, 8.2), (17.5, 19.5, 0.0, 3.6)])
    # Vaulted Chapel Undercroft & Altar Dais overlooking the East 3-light Gothic Chapel Window!
    yield from transform_parts(
        barrel_vault(10.0, span=4.4, rise=1.85, thick=0.32, bays=3, n_voussoirs=9, pointed=True),
        tx=13.2, ty=2.2, tz=-13.0,
    )
    yield 'flagstone', box(Q_IN + 0.3, 15.6, 4.15, 4.48, -13.0, -3.0)
    # Stone Chapel Altar table beneath the East 3-Light Gothic Window
    yield 'limestone', box(14.5, 15.6, 4.48, 5.55, -10.5, -7.8)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Bodiam Moated Castle."""
    yield from _lake_moat_and_banks()
    yield from _angled_causeway_octagon_and_barbican()
    yield from _quadrangular_curtains_and_towers()
    yield from _inner_courtyard_domestic_ranges()
