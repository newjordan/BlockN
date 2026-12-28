"""Dover Castle ('Key to England') — Henry II's Great Tower Keep, Forebuilding & Roman Pharos.

Architectural layout (Y-up metres, perched atop the White Cliffs of Dover):
- Sheer bright-white Kentish chalk cliffs plunging to the English Channel on South (z < -26)
- Henry II's colossal square Great Tower Keep (24m x 24m, y = 0..26.5m, turrets to 30.8m)
  with Norman pilaster buttresses, massive central spine wall, mural galleries & vaulted halls
- Iconic East Projecting Forebuilding (x = 12..18.5m): fortified ceremonial stone entrance
  staircase climbing through 3 defensive forebuilding towers & vaulted St. Thomas Becket Chapel
- Concentric Inner Bailey Curtain (42m x 36m) with 10 square Norman mural flanking towers
  + Outer Curtain Wall with the multi-towered Constable's Gate & drawbridge on the West
- 43 AD Roman Pharos (stepped octagonal red-tile-banded Roman lighthouse, y = 0..18.5m)
  standing beside the cruciform Anglo-Saxon Church of St. Mary in Castro (SE Outer Ward)
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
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
KEEP_CX = -2.0
KEEP_CZ = 2.0
KEEP_H = 11.8
KEEP_Y_TOP = 26.2
KEEP_TURRET_TOP = 30.6

FOREBUILDING_X0 = KEEP_CX + KEEP_H
FOREBUILDING_X1 = FOREBUILDING_X0 + 5.6
FOREBUILDING_STAIR_STEPS = 24

PHAROS_CENTER = (22.0, -18.5)
PHAROS_Y_TOP = 18.4
SAXON_CHURCH_CENTER = (31.5, -18.5)


def _white_cliffs_and_downs():
    """Sheer white Kentish chalk cliffs plunging to the English Channel + green grassy castle plateau."""
    yield 'bedrock', box(-44.0, 44.0, -12.5, -11.5, -42.0, 34.0)
    yield 'water', box(-43.5, 43.5, -11.5, -10.2, -41.5, -26.0)
    # Sheer white chalk cliff face along South (z = -27.5..-25.5) rising 11.5m to the grassy Kentish downs!
    yield 'chalk', tapered_quad_prism(
        (-43.5, -28.5), (43.5, -28.5), (43.5, 33.5), (-43.5, 33.5),
        (-43.5, -25.8), (43.5, -25.8), (43.5, 33.5), (-43.5, 33.5),
        -11.5, -0.35,
    )
    yield 'earth', box(-43.5, 43.5, -0.35, 0.05, -25.8, 33.5)
    # Cobbled Inner Bailey courtyard around the Great Tower Keep
    yield 'flagstone', box(-23.0, 19.0, -0.15, 0.08, -16.0, 20.0)


def _great_tower_keep_and_forebuilding():
    """Henry II's colossal square Great Tower Keep (24m x 24m) & iconic East Forebuilding Staircase!"""
    cx, cz = KEEP_CX, KEEP_CZ
    H = KEEP_H
    yt = KEEP_Y_TOP

    # 1. Four Colossal Square Norman Keep Walls with Battered Plinths, Shallow Pilaster Buttresses & Round-Headed Windows!
    pts = [(cx - H, cz - H), (cx + H, cz - H), (cx + H, cz + H), (cx - H, cz + H)]
    for side in range(4):
        p0, p1 = pts[side], pts[(side + 1) % 4]
        L = 2 * H
        n_bays = 4
        bw = L / n_bays
        openings = []
        for b in range(n_bays):
            sc = (b + 0.5) * bw
            # Upper Royal Hall windows (y = 14.8..18.2) & Mural Gallery windows (y = 20.4..23.2)
            openings.append((sc - 0.80, sc + 0.80, 14.8, 18.2))
            openings.append((sc - 0.65, sc + 0.65, 20.4, 23.0))
            if side != 1:
                openings.append((sc - 0.55, sc + 0.55, 7.2, 10.0))
        # High portal doorway on East wall (side == 1) entering from the Forebuilding Upper Landing at y = 12.6!
        if side == 1:
            openings.append((L - 6.8, L - 3.6, 12.6, 16.8))

        yield from ashlar_wall(p0, p1, 0.0, 4.2, thick_bot=3.8, thick_top=2.7, course_h=0.72, block_len=1.65, role='ashlar', quoin_ends=True)
        yield from ashlar_wall(p0, p1, 4.2, yt, thick_bot=2.7, thick_top=2.4, course_h=0.72, block_len=1.60, role='limestone',
                               openings=openings, stringcourse_ys=(12.6, 19.4, yt - 0.35), string_role='trim', quoin_ends=True)
        yield from crenellated_parapet(p0, p1, yt, 2.4, role='limestone', cap_role='trim', merlon_w=1.35, embrasure_w=0.72, merlon_h=1.35)

        # Classic Norman Vertical Pilaster Buttresses rising between every window bay
        p_parts = []
        for b in range(1, n_bays):
            sx = b * bw
            p_parts.append(('trim', box(sx - 0.60, sx + 0.60, 0.0, yt, 1.10, 1.52)))
        yield from place_on_segment(p_parts, p0, p1, 0.0)

    # 2. Four Massive Square Corner Turrets rising to y = 30.6m + Internal Spiral Stairs!
    for sx in (-1, 1):
        for sz in (-1, 1):
            tx, tz = cx + sx * (H - 0.6), cz + sz * (H - 0.6)
            thw = 2.85
            t_pts = [(tx - thw, tz - thw), (tx + thw, tz - thw), (tx + thw, tz + thw), (tx - thw, tz + thw)]
            for s in range(4):
                qa, qb = t_pts[s], t_pts[(s + 1) % 4]
                yield from ashlar_wall(qa, qb, yt - 0.5, KEEP_TURRET_TOP, 0.90, course_h=0.70, block_len=1.45, role='limestone', quoin_ends=True)
                yield from crenellated_parapet(qa, qb, KEEP_TURRET_TOP, 0.90, role='limestone', cap_role='trim', merlon_w=1.0, embrasure_w=0.55)
            yield 'flagstone', box(tx - thw + 0.6, tx + thw - 0.6, KEEP_TURRET_TOP - 0.3, KEEP_TURRET_TOP, tz - thw + 0.6, tz + thw - 0.6)
            if sx < 0:
                yield from spiral_stair(tx, tz, 0.30, 1.45, 0.0, KEEP_TURRET_TOP - 0.3, n_steps=72, turns=4.5, role='stair', newel_role='trim')

    # 3. Interior Norman Spine Wall, Stacked Royal Halls & Vaulted Basement inside the Great Tower Keep!
    yield from ashlar_wall((cx, cz - H + 2.2), (cx, cz + H - 2.2), 0.0, yt - 0.5, 1.65, course_h=0.74, block_len=1.6, role='limestone',
                           openings=[(6.0, 9.2, 0.0, 4.2), (6.0, 9.2, 6.4, 10.6), (6.0, 9.2, 12.6, 17.2), (13.0, 16.2, 12.6, 17.2)])
    for fy in (6.4, 12.6, yt - 0.4):
        yield 'flagstone', box(cx - H + 2.2, cx + H - 2.2, fy - 0.36, fy, cz - H + 2.2, cz + H - 2.2)
    # Vaulted Norman State Hall Bays on BOTH sides of the spine wall (y_spring = 19.2, rise = 3.6)!
    for sgn in (-1, 1):
        hx_v = cx + sgn * 5.2
        for b in range(3):
            zc = cz - 6.6 + b * 6.6
            yield from transform_parts(
                rib_vault_bay(8.2, 6.2, 18.8, 3.6, rib_t=0.24, web_t=0.20, role='vault', rib_role='trim', boss_role='keystone'),
                tx=hx_v, tz=zc,
            )

    # 4. HENRY II'S ICONIC PROJECTING EAST FOREBUILDING (x = 9.8..15.4, z = -10.5..+14.0)!
    # Fortified ceremonial stone entrance staircase ascending along the East Keep wall + 3 Forebuilding Towers & Becket Chapel!
    fx0, fx1 = FOREBUILDING_X0, FOREBUILDING_X1
    # Lower Forebuilding Entrance Portal Tower (SE corner, z = -10.2..-4.8, y = 0..14.8)
    for z_t0, z_t1, yt_f in [(-10.6, -5.2, 14.8), (8.2, 14.2, 22.8)]:
        f_pts = [(fx0, z_t0), (fx1, z_t0), (fx1, z_t1), (fx0, z_t1)]
        for s in range(4):
            qa, qb = f_pts[s], f_pts[(s + 1) % 4]
            op_f = [(1.4, 4.2, 0.0, 3.8)] if (z_t0 < 0 and s in (0, 2)) else ([(1.6, 4.0, 14.5, 18.2)] if s == 1 else [])
            yield from ashlar_wall(qa, qb, 0.0, yt_f, 1.05, course_h=0.68, block_len=1.45, role='limestone', openings=op_f, quoin_ends=True)
            yield from crenellated_parapet(qa, qb, yt_f, 1.05, role='limestone', cap_role='trim')
        yield 'flagstone', box(fx0 + 0.6, fx1 - 0.6, yt_f - 0.3, yt_f, z_t0 + 0.6, z_t1 - 0.6)
    # Vaulted St. Thomas Becket Royal Chapel inside the Upper NE Forebuilding Tower (y = 12.6..19.5)!
    yield from transform_parts(
        rib_vault_bay(4.0, 4.4, 15.8, 2.2, rib_t=0.18, web_t=0.15, role='vault', rib_role='trim', boss_role='gold'),
        tx=0.5 * (fx0 + fx1), tz=11.2,
    )
    # Enclosed Outer Forebuilding Stair Wall (x = fx1, z = -5.2..+8.2) & 24 Ceremonial Stone Steps climbing y = 0.0 -> y = 12.6m!
    yield from ashlar_wall((fx1, -5.2), (fx1, 8.2), 0.0, 16.5, 1.15, course_h=0.68, block_len=1.5, role='limestone',
                           openings=[(2.2, 3.4, 5.2, 7.6), (6.0, 7.2, 8.6, 11.0), (9.8, 11.0, 12.0, 14.4)])
    yield from crenellated_parapet((fx1, -5.2), (fx1, 8.2), 16.5, 1.15, role='limestone', cap_role='trim')
    n_st = FOREBUILDING_STAIR_STEPS
    dz_s = 13.4 / n_st
    for k in range(n_st):
        za = -5.2 + k * dz_s
        hy = 0.08 + (k + 1) * (12.52 / n_st)
        yield 'stair', box(fx0 + 0.4, fx1 - 0.7, 0.0, hy, za, za + dz_s + 0.02)
    # Upper ceremonial landing deck at y = 12.6 entering the Great Keep portal!
    yield 'flagstone', box(fx0 + 0.2, fx1 - 0.6, 12.25, 12.6, 8.2, 13.6)


def _concentric_baileys_and_constables_gate():
    """Henry II's square-towered Inner Bailey Curtain & Outer Curtain with multi-towered Constable's Gate."""
    # 1. INNER BAILEY CURTAIN RING (x in [-23, 19], z in [-16, 20], y = 0..10.8m) with 10 Square Norman Mural Towers!
    in_pts = [(-23.0, -16.0), (19.0, -16.0), (19.0, 20.0), (-23.0, 20.0)]
    for i in range(4):
        p0, p1 = in_pts[i], in_pts[(i + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # King's Gate (North i==2) & Palace Gate (South i==0) portals
        op = [(0.5 * L - 2.0, 0.5 * L + 2.0, 0.0, 4.2)] if i in (0, 2) else []
        yield from ashlar_wall(p0, p1, 0.0, 2.4, 2.4, 1.8, course_h=0.72, block_len=1.75, role='darkstone', openings=op)
        yield from ashlar_wall(p0, p1, 2.4, 10.6, 1.8, 1.65, course_h=0.72, block_len=1.70, role='ashlar', openings=op, stringcourse_ys=(10.2,))
        yield from wall_walk_paving(p0, p1, 10.6, 1.65)
        yield from crenellated_parapet(p0, p1, 10.6, 1.65, role='ashlar', cap_role='coping', inner_parapet=True)
        if i in (0, 2):
            arc = list(pointed_arch_ring(4.0, 1.9, 1.9, 0.36, n_voussoirs=9, pointed=False, role='voussoir'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=2.3), p0, p1, 0.0)

    # Ten Classic Henry II Rectangular Mural Flanking Towers ringing the Inner Bailey!
    sq_towers = [
        (-23.0, -16.0), (-2.0, -16.0), (19.0, -16.0),
        (19.0, 2.0), (19.0, 20.0), (-2.0, 20.0),
        (-23.0, 20.0), (-23.0, 2.0),
    ]
    for cx, cz in sq_towers:
        hw = 3.1
        yt = 14.2
        t_pts = [(cx - hw, cz - hw), (cx + hw, cz - hw), (cx + hw, cz + hw), (cx - hw, cz + hw)]
        for s in range(4):
            qa, qb = t_pts[s], t_pts[(s + 1) % 4]
            op_t = [(1.1, 5.1, 0.0, 4.2)] if (abs(cx + 2.0) < 0.5 and s in (0, 2)) else []
            yield from ashlar_wall(qa, qb, 0.0, yt, 0.98, course_h=0.72, block_len=1.5, role='ashlar', openings=op_t, quoin_ends=True)
            yield from crenellated_parapet(qa, qb, yt, 0.98, role='ashlar', cap_role='coping')
        yield 'flagstone', box(cx - hw + 0.6, cx + hw - 0.6, yt - 0.3, yt, cz - hw + 0.6, cz + hw - 0.6)

    # 2. OUTER CURTAIN WALL (West & North flanking walls) + ICONIC MULTI-TOWERED CONSTABLE'S GATE (x = -33, z = -4)!
    out_segs = [
        ((-33.0, -24.5), (-33.0, -8.5)),
        ((-33.0, 0.5), (-33.0, 26.5)),
        ((-33.0, 26.5), (34.0, 26.5)),
        ((34.0, 26.5), (38.0, -24.5)),
    ]
    for p0, p1 in out_segs:
        yield from ashlar_wall(p0, p1, 0.0, 7.6, 2.0, 1.55, course_h=0.74, block_len=1.85, role='ashlar', stringcourse_ys=(7.2,))
        yield from crenellated_parapet(p0, p1, 7.6, 1.55, role='ashlar', cap_role='coping')

    # Constable's Gate (Clustered Multi-D-Towered West Entry Gatehouse at x = -33, z = -4)!
    for dz in (-4.2, 4.2):
        yield from round_tower(-33.0, -4.0 + dz, 3.6, 3.3, 0.0, 14.8, 0.95, segs=16, course_h=0.72, role='ashlar')
        yield from round_tower_crown(-33.0, -4.0 + dz, 3.3, 14.8, segs=16, role='ashlar', machicolation=True, corbel_proj=0.45)
    yield 'ashlar', box(-35.0, -30.5, 4.8, 13.6, -6.2, -1.8)
    yield from transform_parts(pointed_arch_ring(3.6, 1.85, 2.2, 0.36, n_voussoirs=9, role='voussoir'), angle=pi * 0.5, tx=-34.8, ty=2.6, tz=-4.0)
    yield from transform_parts(portcullis_grate(3.4, 3.8, n_bars=6, n_rails=4), angle=pi * 0.5, tx=-34.2, ty=1.4, tz=-4.0)
    yield 'oak', box(-42.0, -34.8, -0.15, 0.12, -5.8, -2.2)


def _roman_pharos_and_saxon_church():
    """43 AD Roman Pharos Octagonal Lighthouse & c. 1000 AD Anglo-Saxon St. Mary in Castro Church!"""
    # 1. THE 43 AD ROMAN PHAROS LIGHTHOUSE (x = 22.0, z = -18.5, stepped octagonal Roman tufa & red-tile bands!)
    px, pz = PHAROS_CENTER
    # Three stepped tapering octagonal Roman storeys with signature red Roman tile levelling courses every 3 courses!
    pharos_tiers = [
        (0.0, 6.2, 4.8, 4.4, 1.45),
        (6.2, 12.4, 4.15, 3.85, 1.25),
        (12.4, PHAROS_Y_TOP, 3.6, 3.4, 1.05),
    ]
    for y0, y1, r_b, r_t, wt in pharos_tiers:
        n_c = round((y1 - y0) / 0.62)
        dy = (y1 - y0) / n_c
        ri = r_t - wt
        for s in range(8):
            a0, a1 = s * tau / 8.0 + pi / 8.0, (s + 1) * tau / 8.0 + pi / 8.0
            for c in range(n_c):
                cy0, cy1 = y0 + c * dy, y0 + (c + 1) * dy
                t0, t1 = (cy0 - y0) / (y1 - y0), (cy1 - y0) / (y1 - y0)
                ro0, ro1 = r_b + (r_t - r_b) * t0, r_b + (r_t - r_b) * t1
                # Authentic Roman opus mixtum red-brick bonding courses every 3 courses!
                role = 'brick' if (c % 3 == 0) else 'sandstone'
                # Roman arched doorway on south face (s == 6) & upper beacon slits
                if (s == 6 and 0.0 <= cy0 < 3.0) or (s % 2 == 0 and 13.5 <= cy0 < 15.8):
                    continue
                yield role, tapered_quad_prism(
                    (px + ri * cos(a0), pz + ri * sin(a0)), (px + ri * cos(a1), pz + ri * sin(a1)),
                    (px + ro0 * cos(a1), pz + ro0 * sin(a1)), (px + ro0 * cos(a0), pz + ro0 * sin(a0)),
                    (px + ri * cos(a0), pz + ri * sin(a0)), (px + ri * cos(a1), pz + ri * sin(a1)),
                    (px + ro1 * cos(a1), pz + ro1 * sin(a1)), (px + ro1 * cos(a0), pz + ro1 * sin(a0)),
                    cy0, cy1,
                )
        # Roman tile setback cornice ledge between octagonal tiers
        yield 'brick', cylinder_y(r_t + 0.14, y1 - 0.16, y1 + 0.06, px, pz, sections=8)
    # Medieval crenellated belfry parapet added atop the Roman Pharos + interior floor
    yield from round_tower_crown(px, pz, 3.4, PHAROS_Y_TOP, segs=8, role='sandstone', cap_role='brick', machicolation=False)

    # 2. ANGLO-SAXON CRUCIFORM CHURCH OF ST. MARY IN CASTRO (x = 31.5, z = -18.5, c. 1000 AD)!
    sx, sz = SAXON_CHURCH_CENTER
    # Nave & Chancel (E-W: 11m x 5.2m) + Transepts (N-S: 4.8m x 10.6m) + Square Central Crossing Tower (y = 0..13.5m)!
    yield 'sandstone', box(sx - 5.5, sx + 5.5, 0.0, 6.2, sz - 2.5, sz + 2.5)
    yield 'sandstone', box(sx - 2.4, sx + 2.4, 0.0, 6.2, sz - 5.2, sz + 5.2)
    # Recycled Roman brick corner quoins on the Saxon church!
    for qx in (sx - 5.5, sx + 5.5):
        for qz in (sz - 2.5, sz + 2.5):
            yield 'brick', box(qx - 0.25, qx + 0.25, 0.0, 6.2, qz - 0.25, qz + 0.25)
    # Pitched terracotta Saxon roofs on nave & transepts
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = 2.75 * (1.0 - 0.90 * t0), 2.75 * (1.0 - 0.90 * t1)
        ry0, ry1 = 6.2 + 2.8 * t0, 6.2 + 2.8 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (sx - 5.6, sz - w0), (sx + 5.6, sz - w0), (sx + 5.6, sz + w0), (sx - 5.6, sz + w0),
            (sx - 5.6, sz - w1), (sx + 5.6, sz - w1), (sx + 5.6, sz + w1), (sx - 5.6, sz + w1),
            ry0, ry1,
        )
        yield 'terracotta', tapered_quad_prism(
            (sx - w0, sz - 5.3), (sx + w0, sz - 5.3), (sx + w0, sz + 5.3), (sx - w0, sz + 5.3),
            (sx - w1, sz - 5.3), (sx + w1, sz - 5.3), (sx + w1, sz + 5.3), (sx - w1, sz + 5.3),
            ry0, ry1,
        )
    # Massive Square Anglo-Saxon Central Crossing Tower with Roman brick bands & pyramidal roof!
    chw = 2.65
    c_pts = [(sx - chw, sz - chw), (sx + chw, sz - chw), (sx + chw, sz + chw), (sx - chw, sz + chw)]
    for s in range(4):
        qa, qb = c_pts[s], c_pts[(s + 1) % 4]
        yield from ashlar_wall(qa, qb, 6.2, 13.6, 0.78, course_h=0.66, block_len=1.35, role='sandstone', band_role='brick', band_every=4,
                               openings=[(1.9, 3.4, 9.6, 12.2)])
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = 2.85 * (1.0 - 0.90 * t0), 2.85 * (1.0 - 0.90 * t1)
        ry0, ry1 = 13.6 + 2.6 * t0, 13.6 + 2.6 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (sx - w0, sz - w0), (sx + w0, sz - w0), (sx + w0, sz + w0), (sx - w0, sz + w0),
            (sx - w1, sz - w1), (sx + w1, sz - w1), (sx + w1, sz + w1), (sx - w1, sz + w1),
            ry0, ry1,
        )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Dover Castle."""
    yield from _white_cliffs_and_downs()
    yield from _great_tower_keep_and_forebuilding()
    yield from _concentric_baileys_and_constables_gate()
    yield from _roman_pharos_and_saxon_church()
