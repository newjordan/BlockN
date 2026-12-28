"""Monumental architectural geometry for Conwy Castle (Master James of St George, Wales).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Rugged dark-slate rocky promontory plunging directly into the Conwy River Estuary (`water`)
- Eight massive cylindrical Welsh gritstone drum towers (`4` North, `4` South) arranged along
  the elongated rocky ridge, with the four Inner Ward Royal Towers crowned by Conwy's iconic
  soaring secondary cylindrical watch turrets (`y = 29m`)
- West Barbican Gatehouse with steep cliffside stone approach ramp, timber drawbridge &
  iron portcullis grate, plus East Estuary Watergate Barbican overlooking the river
- Outer Ward Great Hall spanned by FIVE iconic soaring transverse stone diaphragm arches
  above rib-vaulted royal cellars & stone fireplaces
- Inner Ward Royal Apartments (`King's Hall`) separated by a crenellated cross-wall, plus
  the vaulted Gothic Royal Chapel inside the Northeast Chapel Tower
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    cone_y,
    crenellated_parapet,
    cylinder_y,
    floor_disk,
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

# Canonical dimensions exported for tests & plates
# Castle ridge runs West (-X = West Barbican & Outer Ward) to East (+X = Inner Royal Ward & Estuary Watergate)
# Eight colossal drum towers: (cx, cz, has_high_watch_turret)
EIGHT_TOWERS = [
    # South Row (West -> East)
    (-24.0, -10.2, False),  # Southwest Tower (Outer Ward)
    ( -7.5, -10.8, False),  # Kitchen / Prison Tower (Outer Ward)
    (  7.5, -10.2, True),   # Stockhouse Tower (Inner Ward - high watch turret!)
    ( 23.0,  -8.8, True),   # King's Tower (Inner Ward SE - high watch turret!)
    # North Row (West -> East)
    (-24.0,  10.2, False),  # Northwest Tower (Outer Ward)
    ( -7.5,  10.8, False),  # Bakehouse Tower (Outer Ward)
    (  7.5,  10.2, True),   # Queen's / Watch Tower (Inner Ward - high watch turret!)
    ( 23.0,   8.8, True),   # Chapel Tower (Inner Ward NE - high watch turret!)
]

TOWER_R_BOT, TOWER_R_TOP = 4.65, 4.25
TOWER_TOP_Y = 21.6
TURRET_TOP_Y = 28.4

# Five iconic soaring Great Hall transverse stone diaphragm arches in Outer Ward South (x in [-20.5, +4.5], z in [-9.6, -2.4])
GREAT_HALL_ARCH_XS = (-18.5, -13.5, -8.5, -3.5, 1.5)
GREAT_HALL_Z_MID = -6.0

BRIDGE_X0, BRIDGE_X1 = -35.8, -29.2
BRIDGE_Y = 1.6


def _conwy_estuary_and_slate_promontory():
    """Conwy River Estuary (`water`) & rugged dark-slate rocky promontory."""
    # Deep tidal Conwy Estuary water wrapping South, East & North flanks
    yield 'water', box(-40.0, 40.0, -6.2, -4.6, -26.0, 26.0)
    # Western town ridge slope & green Welsh embankment
    yield 'earth', tapered_quad_prism(
        (-42.0, -24.0), (-29.5, -24.0), (-29.5, 24.0), (-42.0, 24.0),
        (-41.0, -19.0), (-34.5, -19.0), (-34.5, 19.0), (-41.0, 19.0),
        -5.8, 1.4,
    )
    # Dark Welsh slate crag ridge supporting the 8-towered castle (rising from estuary bed to y=0.0)
    yield 'slate_rock', tapered_quad_prism(
        (-31.0, -15.8), (32.5, -14.0), (32.5, 14.0), (-31.0, 15.8),
        (-28.8, -12.6), (29.8, -11.0), (29.8, 11.0), (-28.8, 12.6),
        -5.8, -0.35,
    )
    yield 'cliff', box(-28.4, 29.2, -0.35, 0.0, -11.4, 11.4)
    # Rugged slate rock buttress ribs plunging into the Conwy Estuary along South & East edges
    for i in range(12):
        rx = -26.0 + i * 5.0
        for sz in (-1.0, 1.0):
            yield 'slate_rock', tapered_quad_prism(
                (rx - 2.2, sz * 15.8), (rx + 2.2, sz * 15.8), (rx + 1.8, sz * 11.2), (rx - 1.8, sz * 11.2),
                (rx - 1.4, sz * 13.0), (rx + 1.4, sz * 13.0), (rx + 1.2, sz * 10.8), (rx - 1.2, sz * 10.8),
                -5.6, -0.4,
            )
    # Raised Outer & Inner Ward courtyard flagstones (y = 0.04 .. 0.18 to avoid Z-fighting)
    for ix in range(-22, 22, 4):
        for iz in range(-8, 9, 4):
            yield 'flagstone', box(ix, min(22.5, ix + 3.92), 0.02, 0.18, iz, min(9.0, iz + 3.92))


def _eight_conwy_drum_towers():
    """Eight colossal identical cylindrical Welsh gritstone drum towers, with Conwy's signature
    soaring cylindrical watch turrets (`y = 28.4m`) atop the 4 Inner Royal Ward towers!"""
    for idx, (cx, cz, has_turret) in enumerate(EIGHT_TOWERS):
        ang_in = atan2(-cz, 0.0 - cx)
        ops = [
            (ang_in - 0.22, ang_in + 0.22, 0.2, 3.6),
            (ang_in + pi - 0.11, ang_in + pi + 0.11, 7.2, 9.6),
            (ang_in + pi - 0.11, ang_in + pi + 0.11, 13.6, 16.0),
        ]
        # Main battered Welsh gritstone cylindrical drum (y = -0.6 .. TOWER_TOP_Y = 21.6)
        yield from round_tower(
            cx, cz, TOWER_R_BOT, TOWER_R_TOP, -0.6, TOWER_TOP_Y, wall_t=1.45,
            segs=20, course_h=0.62, role='gritstone', band_role='trim', band_every=7,
            openings=ops, stringcourse_ys=(6.8, 13.4, 20.6), string_role='trim',
        )
        # Machicolated & crenellated fighting crown atop every one of the 8 drum towers!
        yield from round_tower_crown(
            cx, cz, TOWER_R_TOP, TOWER_TOP_Y, segs=20,
            corbel_proj=0.52, breast_h=0.88, merlon_h=1.28, parapet_t=0.48,
            role='gritstone', cap_role='coping', corbel_role='corbel',
            machicolation=True, deck_role='flagstone', deck_r_inner=1.2 if has_turret else 0.35,
        )
        # Interior stone floor decks + helical stairs inside King's Tower (idx=3) & NW Tower (idx=4)
        yield from floor_disk(cx, cz, 0.4, TOWER_R_TOP - 1.35, 6.6, 6.95, segs=16, role='flagstone')
        yield from floor_disk(cx, cz, 0.4, TOWER_R_TOP - 1.35, 13.2, 13.55, segs=16, role='flagstone')
        if idx in (0, 3, 7):
            yield from spiral_stair(
                cx, cz, 0.36, 1.85, 0.2, TOWER_TOP_Y - 0.2, n_steps=64,
                turns=3.6, role='stair', newel_role='trim',
            )

        # SIGNATURE CONWY FEATURE: Tall slender cylindrical Watch Turret rising 6.8m ABOVE the 4 Inner Ward Towers!
        if has_turret:
            # Offset toward the inner courtyard edge of the drum tower just like real Conwy Castle!
            ux, uz = cos(ang_in), sin(ang_in)
            tcx, tcz = cx + ux * 1.95, cz + uz * 1.95
            yield from round_tower(
                tcx, tcz, 1.85, 1.78, TOWER_TOP_Y, TURRET_TOP_Y, wall_t=0.46,
                segs=14, course_h=0.56, role='gritstone',
                openings=[(k * pi * 0.5 - 0.14, k * pi * 0.5 + 0.14, TURRET_TOP_Y - 3.2, TURRET_TOP_Y - 1.2) for k in range(4)],
                stringcourse_ys=(TURRET_TOP_Y - 0.6,), string_role='trim',
            )
            yield from round_tower_crown(
                tcx, tcz, 1.78, TURRET_TOP_Y, segs=14, machicolation=False,
                breast_h=0.55, merlon_h=0.85, parapet_t=0.34,
                role='gritstone', cap_role='coping', deck_role='flagstone',
            )
            # Royal Plantagenet bronze flagpole atop King's Tower (idx=3)
            if idx == 3:
                yield 'iron', cylinder_y(0.09, TURRET_TOP_Y, TURRET_TOP_Y + 4.8, tcx, tcz, sections=8)
                yield 'gold', box(tcx + 0.08, tcx + 2.2, TURRET_TOP_Y + 3.2, TURRET_TOP_Y + 4.4, tcz - 0.05, tcz + 0.05)


def _curtains_barbicans_great_hall_and_royal_ward():
    """Massive gritstone curtains, West & East Barbicans with portcullis & drawbridge,
    Outer Ward Great Hall with 5 soaring stone diaphragm arches, Inner Cross-Wall & Royal Chapel."""
    # --- 1. Perimeter High Curtain Walls linking the 8 Drum Towers (CCW in XZ so outward normal faces OUTWARD!) ---
    # South curtains (West->East): 0->1, 1->2, 2->3
    # East end wall (South->North): 3->7
    # North curtains (East->West): 7->6, 6->5, 5->4
    # West end wall (North->South): 4->0
    order = [0, 1, 2, 3, 7, 6, 5, 4]
    h_curt = 15.6
    for k in range(8):
        c0 = EIGHT_TOWERS[order[k]]
        c1 = EIGHT_TOWERS[order[(k + 1) % 8]]
        p0, p1 = (c0[0], c0[1]), (c1[0], c1[1])
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        L = hypot(dx, dz)
        ux, uz = dx / L, dz / L
        q0 = (p0[0] + ux * 3.4, p0[1] + uz * 3.4)
        q1 = (p1[0] - ux * 3.4, p1[1] - uz * 3.4)
        Lq = hypot(q1[0] - q0[0], q1[1] - q0[1])

        ops = []
        if k == 7:
            # West Main Entrance Portal into Outer Ward (centered along West wall between NW & SW towers)
            ops.append((0.5 * Lq - 1.9, 0.5 * Lq + 1.9, 0.1, 4.8))
        elif k == 3:
            # East Watergate Portal into East Estuary Barbican
            ops.append((0.5 * Lq - 1.5, 0.5 * Lq + 1.5, 0.1, 4.2))
        elif k in (0, 1):
            # Tall pointed Gothic Great Hall windows piercing the South curtain wall!
            ops.append((0.28 * Lq - 0.85, 0.28 * Lq + 0.85, 5.6, 10.6))
            ops.append((0.72 * Lq - 0.85, 0.72 * Lq + 0.85, 5.6, 10.6))
        elif k in (2, 4, 5):
            # Royal Ward & Garrison arrow loops / lancets
            ops.append((0.35 * Lq - 0.7, 0.35 * Lq + 0.7, 6.2, 9.8))
            ops.append((0.65 * Lq - 0.7, 0.65 * Lq + 0.7, 6.2, 9.8))

        yield from ashlar_wall(
            q0, q1, -0.5, h_curt, 2.75, 2.25, course_h=0.62, block_len=1.55,
            role='gritstone', band_role='trim', band_every=7, openings=ops,
            stringcourse_ys=(6.4, 14.6), string_role='trim',
        )
        yield from wall_walk_paving(q0, q1, h_curt, 2.25, role='flagstone')
        yield from crenellated_parapet(
            q0, q1, h_curt, 2.25, breast_h=0.88, merlon_w=1.35, embrasure_w=0.70, merlon_h=1.22,
            role='gritstone', cap_role='coping', corbel_role='corbel',
            machicolation=(k in (3, 7)), inner_parapet=True,
        )

    # Arched West Portal & Iron Portcullis Grate + Vaulted Passage
    yield from transform_parts(
        pointed_arch_ring(3.8, 2.1, 2.85, 0.45, n_voussoirs=11, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=-24.0, ty=2.8, tz=0.0,
    )
    yield from transform_parts(
        portcullis_grate(3.5, 3.6, n_bars=6, n_rails=4, role='iron'),
        angle=pi * 0.5, tx=-24.4, ty=0.8, tz=0.0,
    )

    # --- 2. West Barbican Forecourt & Steep Cliff Approach Drawbridge (x = -36 .. -24) ---
    # Twin projecting lower Barbican walls & corner bartizans guarding the West entrance
    for p0, p1 in (((-29.4, -7.2), (-24.0, -7.2)), ((-24.0, 7.2), (-29.4, 7.2))):
        yield from ashlar_wall(p0, p1, -0.5, 9.2, 1.85, 1.50, course_h=0.60, role='gritstone')
        yield from crenellated_parapet(p0, p1, 9.2, 1.50, role='gritstone', cap_role='coping')
    yield from ashlar_wall((-29.4, 7.2), (-29.4, -7.2), -0.5, 9.2, 1.85, 1.50, course_h=0.60, role='gritstone', openings=[(5.4, 9.0, 1.2, 5.2)])
    yield from crenellated_parapet((-29.4, 7.2), (-29.4, -7.2), 9.2, 1.50, role='gritstone', cap_role='coping', machicolation=True)
    yield from transform_parts(
        pointed_arch_ring(3.6, 1.85, 1.95, 0.40, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=-29.4, ty=3.4, tz=0.0,
    )
    # Three slender open-backed Bartizan Turrets along the West Barbican front (classic Conwy hallmark!)
    for bz in (-7.2, 0.0, 7.2):
        yield from round_tower(-29.6, bz, 1.45, 1.38, -0.5, 11.4, wall_t=0.40, segs=12, course_h=0.58, role='gritstone')
        yield from round_tower_crown(-29.6, bz, 1.38, 11.4, segs=12, machicolation=False, breast_h=0.45, merlon_h=0.72, parapet_t=0.28, role='gritstone', cap_role='coping', deck_role='flagstone')

    # Timber Drawbridge & Stone Pier spanning the rock-cut West chasm (x = BRIDGE_X0 .. BRIDGE_X1)
    n_p = 12
    dx_p = (BRIDGE_X1 - BRIDGE_X0) / n_p
    for i in range(n_p):
        px = BRIDGE_X0 + i * dx_p
        yield 'oak', box(px + 0.02, px + dx_p - 0.02, BRIDGE_Y - 0.14, BRIDGE_Y + 0.10, -1.75, 1.75)
    for zs in (-1.72, 1.54):
        yield 'timber', box(BRIDGE_X0, BRIDGE_X1, BRIDGE_Y - 0.42, BRIDGE_Y - 0.14, zs, zs + 0.18)
        yield 'timber', box(BRIDGE_X0, BRIDGE_X1, BRIDGE_Y + 0.92, BRIDGE_Y + 1.08, zs, zs + 0.16)
    yield 'gritstone', box(-33.2, -31.8, -5.2, BRIDGE_Y - 0.40, -2.0, 2.0)

    # East Estuary Watergate Barbican terrace projecting over the river (x = +23.0 .. +28.8)
    for p0, p1 in (((23.0, -6.2), (28.8, -6.2)), ((28.8, -6.2), (28.8, 6.2)), ((28.8, 6.2), (23.0, 6.2))):
        yield from ashlar_wall(p0, p1, -0.5, 8.6, 1.65, 1.35, course_h=0.60, role='gritstone')
        yield from crenellated_parapet(p0, p1, 8.6, 1.35, role='gritstone', cap_role='coping')
    for bz in (-6.2, 0.0, 6.2):
        yield from round_tower(29.0, bz, 1.35, 1.28, -0.5, 10.6, wall_t=0.38, segs=12, course_h=0.58, role='gritstone')

    # --- 3. THE ICONIC GREAT HALL (`Outer Ward South`, x in [-20.5, +4.5], z in [-9.6, -2.4]) ---
    # Inner North wall of Great Hall facing the Outer Ward Courtyard (z = -2.4) with Gothic doorway & tall lancet windows
    gh_ops = [(2.2 + k * 4.8, 4.0 + k * 4.8, 5.4, 10.4) for k in range(5)] + [(11.2, 13.8, 0.1, 4.2)]
    yield from ashlar_wall(
        (4.5, -2.4), (-20.5, -2.4), 0.1, 12.6, 1.15, 1.05, course_h=0.60, block_len=1.45,
        role='gritstone', openings=gh_ops, stringcourse_ys=(4.8, 12.2), string_role='trim',
    )
    # Vaulted Great Hall Undercroft Cellars (y = 0.1 .. 4.8) & Oak Banquet Floor Deck!
    yield 'flagstone', box(-20.2, 4.2, 4.55, 4.92, -9.2, -2.8)
    for kx in (-17.5, -12.5, -7.5, -2.5, 2.0):
        yield from transform_parts(
            rib_vault_bay(4.8, 6.2, 2.2, 2.3, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=GREAT_HALL_Z_MID,
        )
    # FIVE ICONIC SOARING STONE DIAPHRAGM TRANSVERSE ARCHES spanning the Great Hall (Conwy's world-famous trademark!)
    for ax in GREAT_HALL_ARCH_XS:
        # Left & right wall stone corbel piers + soaring full-span pointed Gothic transverse stone arch!
        yield 'trim', box(ax - 0.42, ax + 0.42, 4.92, 8.8, -9.2, -8.4)
        yield 'trim', box(ax - 0.42, ax + 0.42, 4.92, 8.8, -3.6, -2.8)
        yield from transform_parts(
            pointed_arch_ring(6.6, 4.4, 0.72, 0.56, n_voussoirs=13, role='trim', key_role='keystone', pointed=True),
            angle=pi * 0.5, tx=ax, ty=8.6, tz=GREAT_HALL_Z_MID,
        )
    # Longitudinal oak roof purlins & ridge beam resting cleanly across the 5 soaring stone diaphragm arches!
    for pz_beam, py_beam in ((-8.2, 11.4), (-6.0, 13.4), (-3.8, 11.4)):
        yield 'timber', box(-20.4, 4.4, py_beam - 0.18, py_beam + 0.18, pz_beam - 0.16, pz_beam + 0.16)

    # --- 4. Fortified Middle Cross-Wall & Inner Royal Ward (`King's Hall` + Vaulted Royal Chapel) ---
    # Towering crenellated Cross-Wall dividing Outer Ward from Inner Royal Ward (along x = 7.5, z = -6.8 .. +6.8)
    yield from ashlar_wall(
        (7.5, 6.8), (7.5, -6.8), 0.1, 14.8, 2.2, 1.85, course_h=0.60, role='gritstone',
        openings=[(5.1, 8.5, 0.1, 4.6)], stringcourse_ys=(14.0,), string_role='trim',
    )
    yield from wall_walk_paving((7.5, 6.8), (7.5, -6.8), 14.8, 1.85, role='flagstone')
    yield from crenellated_parapet((7.5, 6.8), (7.5, -6.8), 14.8, 1.85, role='gritstone', cap_role='coping', machicolation=True)
    yield from transform_parts(
        pointed_arch_ring(3.4, 1.85, 2.3, 0.42, n_voussoirs=11, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=7.5, ty=2.8, tz=0.0,
    )
    # Inner Royal Ward (`King's Chamber & Presence Hall`, x in [9.5, 20.5], z in [-7.6, -2.0])
    yield from ashlar_wall((20.5, -2.0), (9.5, -2.0), 0.1, 12.2, 1.05, 0.95, course_h=0.60, role='gritstone', openings=[(2.0, 4.2, 5.2, 9.4), (6.8, 9.0, 5.2, 9.4), (4.5, 6.6, 0.1, 3.8)], stringcourse_ys=(4.8, 11.8), string_role='trim')
    yield 'flagstone', box(9.8, 20.2, 4.55, 4.90, -7.8, -2.4)
    for kx in (12.2, 17.6):
        yield from transform_parts(
            rib_vault_bay(5.0, 5.0, 2.2, 2.2, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=-5.1,
        )
        yield from transform_parts(
            rib_vault_bay(5.0, 5.0, 8.4, 2.6, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=-5.1,
        )
    # Royal Chapel Gothic Rib Vault & Gilded Altar inside the Northeast Chapel Tower (23.0, 8.8, y = 7.0..13.0)!
    yield from transform_parts(
        rib_vault_bay(5.0, 5.0, 9.2, 3.0, role='vault', rib_role='rib', boss_role='keystone'),
        tx=23.0, ty=0.0, tz=8.8,
    )
    yield 'gold', box(23.6, 24.4, 7.0, 8.6, 8.0, 9.6)


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Conwy Castle (North Wales)."""
    yield from _conwy_estuary_and_slate_promontory()
    yield from _eight_conwy_drum_towers()
    yield from _curtains_barbicans_great_hall_and_royal_ward()
