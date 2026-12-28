"""Harlech Castle — Edward I's Concentric Sea-Cliff Fortress & Way from the Sea (Wales, 1283).

Architectural layout (Y-up metres, oriented west sea-crag -> east rock-cut moat):
- Sheer 14m dark Welsh gritstone sea-cliff plunging to Tremadog Bay on the west (x < -19)
- Legendary fortified "Way from the Sea": crenellated stepped stone stairway descending
  14m down the sheer western crag from the Outer Postern to the fortified Water Gate
- Rock-cut eastern landward dry moat (x = 20..28, y = -7..0) spanned by a stone-and-oak
  drawbridge entering the low concentric Outer Curtain Wall (narrow 4m killing lists)
- Quadrangular Inner Curtain (30m x 28m, y = 0..13.5m) with 4 huge cylindrical corner
  drum towers (r = 4.8m, y = 17.6m) & western stair watch-turrets
- Monumental 3-Storey Twin-D-Towered East Gatehouse Keep (x = 13.5, y = 0..22.2m) with
  twin rear stair turrets (y = 26.2m), 3 sequential iron portcullises, rib-vaulted
  murder-hole passage, Royal Chapel & grand state chambers
- Western Great Hall ruins with standing Gothic diaphragm arches, sea-facing lancets
  and royal stone fireplace hearth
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
INNER_HX = 14.5
INNER_HZ = 13.5
CORNER_R = 4.75
CORNER_CENTERS = [(-INNER_HX, -INNER_HZ), (INNER_HX, -INNER_HZ), (INNER_HX, INNER_HZ), (-INNER_HX, INNER_HZ)]

GATE_X = INNER_HX
GATE_TOWER_Z = 4.4
GATE_PORTCULLIS_XS = (18.2, 14.6, 11.0)  # Three sequential iron portcullises!
GATE_Y_TOP = 21.8
GATE_TURRET_Y_TOP = 26.2

SEA_CLIFF_Y_BOT = -14.0
WATERGATE_X = -32.5
WATERGATE_Z = -8.5
WAY_STEPS = 32


def _sea_crag_and_rock_cut_moat():
    """Sheer 14m Welsh sea-cliff plunging west to Tremadog Bay & rock-cut eastern landward dry moat."""
    # Western bay sea floor & blue Tremadog Bay waters (x in [-44, -22], y = -14..-12.6)
    yield 'bedrock', box(-44.0, 40.0, -15.2, SEA_CLIFF_Y_BOT, -30.0, 30.0)
    yield 'water', box(-43.5, -24.5, SEA_CLIFF_Y_BOT, -12.6, -29.5, 29.5)

    # Sheer tiered dark Welsh slate-gritstone crag supporting the concentric fortress (x in [-21, 20.5], z in [-19, 19])
    for y_top, y_bot, w_x0, w_x1, w_z in [
        (0.0, -4.5, -20.5, 20.5, 19.5),
        (-4.5, -9.2, -23.5, 20.5, 21.5),
        (-9.2, SEA_CLIFF_Y_BOT, -27.0, 20.5, 24.0),
    ]:
        yield 'cliff', tapered_quad_prism(
            (w_x0 - 2.0, -w_z - 1.5), (w_x1, -w_z - 1.5), (w_x1, w_z + 1.5), (w_x0 - 2.0, w_z + 1.5),
            (w_x0, -w_z), (w_x1, -w_z), (w_x1, w_z), (w_x0, w_z),
            y_bot, y_top,
        )

    # Eastern Rock-Cut Dry Moat (x in [20.5, 29.0], floor y = -6.8) & East Landward Bank (x in [29.0, 40.0])!
    yield 'bedrock', box(20.5, 29.2, SEA_CLIFF_Y_BOT, -6.8, -28.0, 28.0)
    yield 'cliff', box(29.0, 40.0, SEA_CLIFF_Y_BOT, -0.25, -28.0, 28.0)
    yield 'earth', box(29.0, 40.0, -0.25, 0.20, -28.0, 28.0)
    yield from ashlar_wall((29.0, -24.0), (29.0, 24.0), -6.8, 0.45, 1.15, role='darkstone', course_h=0.75, block_len=1.9,
                           openings=[(21.5, 26.5, -0.5, 1.0)])
    # Inner Ward & Outer Lists Flagstone Paving (y = -0.2..0.06)
    yield 'flagstone', box(-19.8, 19.8, -0.25, 0.06, -18.8, 18.8)


def _way_from_the_sea():
    """Legendary fortified 'Way from the Sea' descending 14m down the sheer western crag to the Water Gate!"""
    # Runs along a bold diagonal stone ramp from Upper West Postern (-19.8, y=0.0, z=+7.5) down to Water Gate (-32.5, y=-12.4, z=-8.5)!
    p_top = (-19.8, 7.5)
    p_bot = (WATERGATE_X, WATERGATE_Z)
    dx, dz = p_bot[0] - p_top[0], p_bot[1] - p_top[1]
    L = hypot(dx, dz)
    ux, uz = dx / L, dz / L
    nx, nz = uz, -ux  # Outward toward west/sea
    rw = 1.65         # Half-width of fortified stairway

    # 32 stepped stone treads + sheer stone retaining buttress wall descending straight to sea floor (-14.0)!
    step_L = L / WAY_STEPS
    dy_s = (0.0 - (-12.2)) / WAY_STEPS
    for k in range(WAY_STEPS):
        s0, s1 = k * step_L, (k + 1) * step_L
        yt = 0.0 - k * dy_s
        p00 = (p_top[0] + ux * s0 - nx * rw, p_top[1] + uz * s0 - nz * rw)
        p10 = (p_top[0] + ux * s1 - nx * rw, p_top[1] + uz * s1 - nz * rw)
        p11 = (p_top[0] + ux * s1 + nx * rw, p_top[1] + uz * s1 + nz * rw)
        p01 = (p_top[0] + ux * s0 + nx * rw, p_top[1] + uz * s0 + nz * rw)
        # Solid masonry under-ramp wall descending to bedrock
        yield 'darkstone', prism_quad(p00, p10, p11, p01, SEA_CLIFF_Y_BOT, yt - 0.18)
        # Stepped stone stair tread
        yield 'stair', prism_quad(p00, p10, p11, p01, yt - 0.18, yt + 0.05)
        # Outer seaward crenellated protective parapet wall hugging the stair!
        par0 = (p_top[0] + ux * s0 + nx * (rw - 0.48), p_top[1] + uz * s0 + nz * (rw - 0.48))
        par1 = (p_top[0] + ux * s1 + nx * (rw - 0.48), p_top[1] + uz * s1 + nz * (rw - 0.48))
        mh = 2.05 if (k % 2 == 0) else 1.15
        yield 'ashlar', prism_quad(par0, par1, p11, p01, yt, yt + mh)
        if k % 2 == 0:
            yield 'coping', prism_quad(par0, par1, p11, p01, yt + mh, yt + mh + 0.15)

    # Fortified Sea-Level Water Gate Bastion Tower & Landing Quay at (-32.5, -8.5, y = -14.0..-5.0)!
    wx, wz = WATERGATE_X, WATERGATE_Z
    yield 'flagstone', box(wx - 4.2, wx + 3.2, SEA_CLIFF_Y_BOT, -12.1, wz - 4.2, wz + 4.2)
    yield from round_tower(wx - 1.2, wz - 1.2, 3.2, 2.9, SEA_CLIFF_Y_BOT, -5.2, 0.85, segs=14, course_h=0.72, role='ashlar',
                           openings=[(pi - 0.4, pi + 0.4, -12.1, -9.2)])
    yield from round_tower_crown(wx - 1.2, wz - 1.2, 2.9, -5.2, segs=14, role='ashlar', machicolation=False)


def _concentric_outer_curtain_and_bridge():
    """Low concentric Outer Curtain Wall tightly ringing the inner ward + East moat stone-and-oak drawbridge."""
    OX, OZ = 19.8, 18.6
    out_pts = [(-OX, -OZ), (OX, -OZ), (OX, OZ), (-OX, OZ)]
    for i in range(4):
        p0, p1 = out_pts[i], out_pts[(i + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        # East Barbican Gate on i == 1 (from (OX,-OZ) to (OX,OZ)) & West Postern to Way from the Sea on i == 3!
        op = []
        if i == 1:
            op = [(mid - 2.1, mid + 2.1, 0.0, 4.0)]
        elif i == 3:
            op = [(9.6, 12.6, 0.0, 3.4)]
        yield from ashlar_wall(p0, p1, -1.8, 4.8, thick_bot=1.8, thick_top=1.35, course_h=0.70, block_len=1.7, role='darkstone', openings=op)
        yield from wall_walk_paving(p0, p1, 4.8, 1.35)
        yield from crenellated_parapet(p0, p1, 4.8, 1.35, role='ashlar', cap_role='coping', merlon_w=1.2, embrasure_w=0.68, merlon_h=1.15)
        if i == 1:
            # Twin outer Barbican Gate Turrets flanking the East Moat Drawbridge!
            for sgn in (-1, 1):
                yield from round_tower(OX + 0.5, sgn * 3.2, 2.0, 1.85, -3.5, 7.4, 0.62, segs=12, course_h=0.70, role='ashlar')
                yield from round_tower_crown(OX + 0.5, sgn * 3.2, 1.85, 7.4, segs=12, role='ashlar', machicolation=False)
            arc = list(pointed_arch_ring(4.2, 1.9, 1.5, 0.34, n_voussoirs=9, role='voussoir'))
            yield from place_on_segment(transform_parts(arc, tx=mid, ty=2.1), p0, p1, 0.0)
    # Four low rounded concentric outer corner bartizans
    for cx, cz in out_pts:
        yield from round_tower(cx, cz, 2.7, 2.5, -2.5, 5.6, 0.72, segs=14, course_h=0.70, role='darkstone')
        yield from round_tower_crown(cx, cz, 2.5, 5.6, segs=14, role='ashlar', machicolation=False)

    # Fortified Stone Pier & Articulated Oak Drawbridge spanning the 8.5m East Rock-Cut Dry Moat (x = 20.5..29.2)!
    bw = 2.05
    yield 'darkstone', box(24.2, 25.8, -6.8, -0.25, -bw - 0.3, bw + 0.3)
    arc_e = list(pointed_arch_ring(3.2, 1.5, 2 * bw, 0.34, n_voussoirs=7, pointed=False, role='voussoir'))
    yield from transform_parts(arc_e, tx=27.4, ty=-1.75, tz=0.0)
    yield 'flagstone', box(24.4, 29.5, -0.30, 0.06, -bw, bw)
    for k in range(8):
        xa = 20.2 + k * 0.52
        yield 'oak', box(xa + 0.02, xa + 0.49, -0.20, 0.06, -bw + 0.15, bw - 0.15)
    for sz in (-bw, bw):
        yield 'timber', box(20.2, 29.2, 0.85, 1.05, sz - 0.08, sz + 0.08)


def _inner_quadrangle_and_great_gatehouse_keep():
    """Massive Quadrangular Inner Curtain, 4 Drum Corner Towers & Palatial 3-Storey East Gatehouse Keep!"""
    HX, HZ = INNER_HX, INNER_HZ
    # 1. FOUR HUGE CYLINDRICAL DRUM CORNER TOWERS (r = 4.75m, y = 0..17.6m) + Western Watch Turrets!
    for idx, (cx, cz) in enumerate(CORNER_CENTERS):
        ang_out = atan2(cz, cx)
        slits = [(ang_out + da - 0.08, ang_out + da + 0.08, ys, ys + 2.1) for ys in (4.5, 10.2, 14.2) for da in (-0.85, 0.0, 0.85)]
        yield from round_tower(cx, cz, CORNER_R + 0.75, CORNER_R, -1.2, 2.8, 1.35, segs=20, course_h=0.76, role='darkstone')
        yield from round_tower(cx, cz, CORNER_R, CORNER_R, 2.8, 17.6, 1.25, segs=20, course_h=0.72, role='ashlar',
                               openings=slits, stringcourse_ys=(17.2,))
        yield from round_tower_crown(cx, cz, CORNER_R, 17.6, segs=20, role='ashlar', cap_role='coping', machicolation=False)
        for fy in (5.6, 11.4, 17.6):
            yield from floor_disk(cx, cz, 0.5, CORNER_R - 1.15, fy - 0.30, fy, segs=14, role='flagstone')
        # Tall cylindrical stair watch-turrets rising above the two western sea-cliff corner towers!
        if cx < 0:
            yield from round_tower(cx + 1.8, cz - (1.4 if cz > 0 else -1.4), 1.65, 1.65, 17.6, 22.8, 0.45, segs=12, course_h=0.68, role='ashlar')
            yield from round_tower_crown(cx + 1.8, cz - (1.4 if cz > 0 else -1.4), 1.65, 22.8, segs=12, role='ashlar', machicolation=False)

    # 2. INNER HIGH CURTAIN WALLS (y = 0..13.4m, thick 3.0m masonry!)
    curtains = [
        ((-HX + 3.6, -HZ), (HX - 3.6, -HZ), False),  # South Curtain
        ((HX - 3.6, HZ), (-HX + 3.6, HZ), False),    # North Curtain
        ((-HX, HZ - 3.6), (-HX, -HZ + 3.6), True),   # West Sea-Cliff Curtain (tall Great Hall Gothic windows!)
    ]
    for p0, p1, is_west in curtains:
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        op = [(4.0 + k * 4.6, 5.6 + k * 4.6, 4.2, 8.8) for k in range(3)] if is_west else []
        yield from ashlar_wall(p0, p1, -1.0, 2.6, thick_bot=3.4, thick_top=2.7, course_h=0.74, block_len=1.8, role='darkstone', openings=op)
        yield from ashlar_wall(p0, p1, 2.6, 13.4, thick_bot=2.7, thick_top=2.5, course_h=0.72, block_len=1.75, role='ashlar',
                               openings=op, stringcourse_ys=(13.0,))
        yield from wall_walk_paving(p0, p1, 13.4, 2.5)
        yield from crenellated_parapet(p0, p1, 13.4, 2.5, role='ashlar', cap_role='coping', inner_parapet=True)

    # 3. HARLECH'S MONUMENTAL 3-STOREY TWIN-D-TOWERED EAST GATEHOUSE KEEP (x in [7.2, 20.5], z in [-9.0, 9.0], y = 0..21.8m)!
    gx = GATE_X
    gw = 2.05
    # Twin Massive Forward D-Shaped Gatehouse Drum Towers projecting eastward over the lists (x = 16.5, z = +/-4.4, r = 4.5m)!
    for sgn in (-1, 1):
        tz = sgn * GATE_TOWER_Z
        slits = [(da - 0.08, da + 0.08, ys, ys + 2.2) for ys in (4.8, 10.6, 16.2) for da in (-0.8, 0.0, 0.8)]
        yield from round_tower(gx + 1.8, tz, 5.1, 4.55, -1.0, 2.8, 1.35, segs=20, course_h=0.76, role='darkstone')
        yield from round_tower(gx + 1.8, tz, 4.55, 4.55, 2.8, GATE_Y_TOP, 1.25, segs=20, course_h=0.72, role='ashlar',
                               openings=slits, stringcourse_ys=(13.6, GATE_Y_TOP - 0.4))
        yield from round_tower_crown(gx + 1.8, tz, 4.55, GATE_Y_TOP, segs=20, corbel_proj=0.45, role='ashlar', machicolation=True)
        for fy in (6.4, 12.8, 18.2, GATE_Y_TOP):
            yield from floor_disk(gx + 1.8, tz, 0.4, 3.3, fy - 0.30, fy, segs=14, role='flagstone')

    # Rear Palatial Gatehouse Keep Block (x in [7.6, 16.5], z in [-8.6, 8.6], y = 0..GATE_Y_TOP) housing Royal State Halls & Chapel!
    # West Courtyard Facade of the Gatehouse Keep (tall palatial 2-light Gothic windows looking into the Inner Ward!)
    yield from ashlar_wall(
        (7.8, 8.4), (7.8, -8.4), 0.0, GATE_Y_TOP, 1.25, 1.15, course_h=0.72, block_len=1.6, role='ashlar',
        openings=[
            (6.4, 10.4, 0.0, 4.4),    # Grand Courtyard Gate Portal
            (2.2, 4.4, 7.4, 11.4), (7.0, 9.8, 7.4, 11.4), (12.4, 14.6, 7.4, 11.4),     # 2nd-storey Royal Hall windows
            (2.2, 4.4, 13.8, 18.0), (7.0, 9.8, 13.8, 18.0), (12.4, 14.6, 13.8, 18.0),   # 3rd-storey Royal Solar windows
        ],
        stringcourse_ys=(6.6, 13.2, GATE_Y_TOP - 0.4), string_role='sandstone',
    )
    yield from crenellated_parapet((7.8, 8.4), (7.8, -8.4), GATE_Y_TOP, 1.15, role='ashlar', cap_role='coping')
    # North & South flanking walls of rear gatehouse block
    yield from ashlar_wall((7.8, -8.4), (16.5, -8.4), 0.0, GATE_Y_TOP, 1.25, course_h=0.72, block_len=1.6, role='ashlar')
    yield from ashlar_wall((16.5, 8.4), (7.8, 8.4), 0.0, GATE_Y_TOP, 1.25, course_h=0.72, block_len=1.6, role='ashlar')
    # East front bridge wall between the twin D-towers (y = 5.4..GATE_Y_TOP) with Royal Chapel East Lancet Window!
    yield from ashlar_wall((19.0, -2.5), (19.0, 2.5), 5.4, GATE_Y_TOP, 1.20, course_h=0.70, block_len=1.4, role='ashlar',
                           openings=[(1.4, 3.6, 8.0, 12.4), (1.4, 3.6, 14.2, 18.2)])
    yield from crenellated_parapet((19.0, -2.5), (19.0, 2.5), GATE_Y_TOP, 1.20, role='ashlar', machicolation=True, corbel_proj=0.45)

    # TWIN ICONIC REAR COURTYARD STAIR TURRETS rising to y = 26.2m on the NW & SW corners of the Gatehouse Keep!
    for sgn in (-1, 1):
        stz = sgn * 8.2
        yield from round_tower(8.0, stz, 2.15, 2.0, 0.0, GATE_TURRET_Y_TOP, 0.55, segs=14, course_h=0.68, role='ashlar', stringcourse_ys=(GATE_Y_TOP,))
        yield from round_tower_crown(8.0, stz, 2.0, GATE_TURRET_Y_TOP, segs=14, role='ashlar', machicolation=False)
        yield from spiral_stair(8.0, stz, 0.28, 1.38, 0.0, GATE_TURRET_Y_TOP - 0.3, n_steps=64, turns=4.0, role='stair', newel_role='sandstone')

    # Vaulted 3-Portcullis Gate Passageway (x = 7.8..19.2) with rib-vaulted murder-hole bays + State Hall floors!
    for px in (7.8, 19.0):
        arc = list(pointed_arch_ring(2 * gw, 2.15, 1.15, 0.40, n_voussoirs=11, role='sandstone', key_role='keystone'))
        yield from transform_parts(arc, angle=pi * 0.5, tx=px, ty=2.65, tz=0.0)
    for xc in (9.4, 12.8, 16.4):
        yield from transform_parts(
            rib_vault_bay(3.0, 2 * gw - 0.1, 2.65, 2.0, rib_t=0.18, web_t=0.16, role='vault', rib_role='sandstone'),
            tx=xc, tz=0.0,
        )
    # THREE SEQUENTIAL HEAVY IRON PORTCULLISES suspended along the Gatehouse Passage!
    for idx, px in enumerate(GATE_PORTCULLIS_XS):
        yl = 1.65 if idx != 1 else 0.90
        yield from transform_parts(portcullis_grate(2 * gw - 0.16, 4.1, n_bars=6, n_rails=5), angle=pi * 0.5, tx=px, ty=yl, tz=0.0)
    # Gatehouse Keep State Floor Decks (y = 6.6, 13.2, 21.8) + Guardroom partition walls
    for fy in (6.6, 13.2, GATE_Y_TOP):
        yield 'flagstone', box(8.4, 18.6, fy - 0.32, fy, -7.8, 7.8)
    for sgn in (-1, 1):
        yield 'ashlar', box(8.2, 18.6, 0.0, 6.4, sgn * (gw + 0.45) - 0.45, sgn * (gw + 0.45) + 0.45)

    # 4. GREAT HALL RUINS AGAINST THE WESTERN SEA-CLIFF CURTAIN (x in [-13.5, -5.5], z in [-9.5, 9.5])!
    yield from ashlar_wall((-5.5, -9.5), (-5.5, 9.5), 0.0, 8.6, 0.90, course_h=0.68, block_len=1.5, role='ashlar',
                           openings=[(3.0, 5.2, 1.8, 6.4), (8.2, 10.6, 0.0, 3.8), (13.6, 15.8, 1.8, 6.4)])
    for az in (-5.5, 0.0, 5.5):
        d_arc = list(pointed_arch_ring(7.2, 3.1, 0.52, 0.32, n_voussoirs=11, role='sandstone', key_role='keystone'))
        yield from transform_parts(d_arc, tx=-9.6, ty=5.8, tz=az)
    # Great Hall stone fireplace hearth & chimney breast on the north gable wall
    yield 'sandstone', box(-11.5, -7.8, 0.0, 3.0, 8.6, 9.6)
    yield 'ashlar', box(-10.8, -8.5, 3.0, 11.4, 8.8, 9.8)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Harlech Concentric Sea-Cliff Castle."""
    yield from _sea_crag_and_rock_cut_moat()
    yield from _way_from_the_sea()
    yield from _concentric_outer_curtain_and_bridge()
    yield from _inner_quadrangle_and_great_gatehouse_keep()
