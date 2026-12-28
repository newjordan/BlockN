"""Monumental architectural geometry for Burg Hohenwerfen (Salzburg Alps, Austria).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Sheer conical Alpine limestone peak soaring above forested Salzach Gorge flanks
- Iconic crisp white-limewashed Salzburg Alpine citadel walls with dressed stone quoins,
  steep dark-shingle gable roofs & cantilevered covered wooden defense galleries (`Wehrgang`)
- Towering Cylindrical Bell Tower (`Glockenturm`) crowned by a Baroque Copper Onion Dome,
  open belfry lantern & suspended bronze "Burgstall" bell over a vaulted dungeon (`Verlies`)
- Massive battered Southern Artillery Round Bastion (`Wallerturm`) & steep covered stone
  approach ramp (`Dunkle Stiege`) climbing through an arched portcullis gatehouse
- Monumental 4-storey Prince-Archbishop's Palas housing a columned rib-vaulted Gothic
  Armoury & Knights' Hall, oak-beamed Fürstenzimmer chambers & St. Sigismund Castle Chapel
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    cone_y,
    conical_spire,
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
    timber_hoarding,
    transform_parts,
    wall_walk_paving,
)

# Canonical dimensions exported for tests & plates
# Peak oriented South (-Z = Wallerturm & Approach Ramp) to North (+Z = Prince-Archbishop's Palas & Glockenturm)
BELL_CX, BELL_CZ = -9.5, 8.5
BELL_TOP_Y = 23.8
BELL_FINIAL_Y = 33.4

WALLER_CX, WALLER_CZ = 0.0, -16.8
WALLER_TOP_Y = 14.4

PALAS_X0, PALAS_X1 = -6.5, 11.5
PALAS_Z0, PALAS_Z1 = 3.5, 13.5
PALAS_EAVE_Y = 16.4

CHAPEL_X0, CHAPEL_X1 = 4.5, 11.5
CHAPEL_Z0, CHAPEL_Z1 = -8.5, 2.5


def _alpine_shingle_gable_roof(
    x0: float, x1: float, z0: float, z1: float, y_eave: float, ridge_h: float, *,
    ridge_axis: str = 'x', role: str = 'shingle', gable_role: str = 'plaster',
    trim_role: str = 'coping', overhang: float = 0.55,
):
    """Steep Salzburg Alpine wood-shingle gabled roof with deep snow-shedding eaves."""
    xa, xb = x0 - overhang, x1 + overhang
    za, zb = z0 - overhang, z1 + overhang
    tiers = 8
    if ridge_axis == 'x':
        midz = 0.5 * (za + zb)
        hz = 0.5 * (zb - za)
        for t in range(tiers):
            f0, f1 = t / tiers, (t + 1) / tiers
            y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h + 0.05
            dz0, dz1 = max(0.10, hz * (1.0 - f0)), max(0.06, hz * (1.0 - f1))
            yield role, tapered_quad_prism(
                (xa, midz - dz0), (xb, midz - dz0), (xb, midz + dz0), (xa, midz + dz0),
                (xa, midz - dz1), (xb, midz - dz1), (xb, midz + dz1), (xa, midz + dz1),
                y0, y1,
            )
        for gx in (x0 + 0.06, x1 - 0.56):
            for t in range(tiers - 1):
                f0, f1 = t / tiers, (t + 1) / tiers
                y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h
                dz0 = max(0.18, 0.5 * (z1 - z0) * (1.0 - f0))
                dz1 = max(0.10, 0.5 * (z1 - z0) * (1.0 - f1))
                yield gable_role, tapered_quad_prism(
                    (gx, midz - dz0), (gx + 0.50, midz - dz0), (gx + 0.50, midz + dz0), (gx, midz + dz0),
                    (gx, midz - dz1), (gx + 0.50, midz - dz1), (gx + 0.50, midz + dz1), (gx, midz + dz1),
                    y0, y1,
                )
        yield trim_role, box(xa, xb, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.24, midz - 0.16, midz + 0.16)
    else:
        midx = 0.5 * (xa + xb)
        hx = 0.5 * (xb - xa)
        for t in range(tiers):
            f0, f1 = t / tiers, (t + 1) / tiers
            y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h + 0.05
            dx0, dx1 = max(0.10, hx * (1.0 - f0)), max(0.06, hx * (1.0 - f1))
            yield role, tapered_quad_prism(
                (midx - dx0, za), (midx + dx0, za), (midx + dx0, zb), (midx - dx0, zb),
                (midx - dx1, za), (midx + dx1, za), (midx + dx1, zb), (midx - dx1, zb),
                y0, y1,
            )
        for gz in (z0 + 0.06, z1 - 0.56):
            for t in range(tiers - 1):
                f0, f1 = t / tiers, (t + 1) / tiers
                y0, y1 = y_eave + f0 * ridge_h, y_eave + f1 * ridge_h
                dx0 = max(0.18, 0.5 * (x1 - x0) * (1.0 - f0))
                dx1 = max(0.10, 0.5 * (x1 - x0) * (1.0 - f1))
                yield gable_role, tapered_quad_prism(
                    (midx - dx0, gz), (midx + dx0, gz), (midx + dx0, gz + 0.50), (midx - dx0, gz + 0.50),
                    (midx - dx1, gz), (midx + dx1, gz), (midx + dx1, gz + 0.50), (midx - dx1, gz + 0.50),
                    y0, y1,
                )
        yield trim_role, box(midx - 0.16, midx + 0.16, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.24, za, zb)


def _salzburg_onion_dome(cx: float, cz: float, r_base: float, y_base: float, height: float, *, segs: int = 18):
    """Iconic Austrian Baroque Copper Onion Dome (`Zwiebelturm`) with open lantern & gilded finial."""
    # Profile curve of an authentic Salzburg onion dome (flare out -> pinched neck -> lantern -> spire!)
    profile = [
        (0.00, 1.00),
        (0.16, 1.16),
        (0.32, 1.12),
        (0.48, 0.88),
        (0.62, 0.52),
        (0.74, 0.28),
        (0.86, 0.36),  # secondary upper bulb
        (1.00, 0.08),
    ]
    for j in range(len(profile) - 1):
        t0, s0 = profile[j]
        t1, s1 = profile[j + 1]
        y0, y1 = y_base + t0 * height, y_base + t1 * height + 0.03
        r0, r1 = max(0.10, r_base * s0), max(0.06, r_base * s1)
        ri0, ri1 = max(0.04, r0 - 0.16), max(0.03, r1 - 0.16)
        for i in range(segs):
            a0, a1 = i * tau / segs, (i + 1) * tau / segs
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            yield 'copper', tapered_quad_prism(
                (cx + ri0 * ca0, cz + ri0 * sa0), (cx + ri0 * ca1, cz + ri0 * sa1),
                (cx + r0 * ca1, cz + r0 * sa1), (cx + r0 * ca0, cz + r0 * sa0),
                (cx + ri1 * ca0, cz + ri1 * sa0), (cx + ri1 * ca1, cz + ri1 * sa1),
                (cx + r1 * ca1, cz + r1 * sa1), (cx + r1 * ca0, cz + r1 * sa0),
                y0, y1,
            )
    # Gilded Habsburg/Salzburg orb & finial cross crowning the onion dome!
    yt = y_base + height
    yield 'gold', cylinder_y(0.10, yt - 0.15, yt + 2.4, cx, cz, sections=8)
    yield 'gold', cylinder_y(0.34, yt + 0.45, yt + 0.95, cx, cz, sections=10)
    yield 'gold', box(cx - 0.55, cx + 0.55, yt + 1.55, yt + 1.75, cz - 0.08, cz + 0.08)


def _alpine_peak_crag():
    """Steep conical Alpine conglomerate peak rising dramatically above the forested Salzach Gorge."""
    # Deep pine-forested lower mountain cone
    segs = 18
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'earth', tapered_quad_prism(
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (28.0 * ca1, 33.5 * sa1), (28.0 * ca0, 33.5 * sa0),
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (21.5 * ca1, 26.5 * sa1), (21.5 * ca0, 26.5 * sa0),
            -14.0, -6.2,
        )
        # Sheer grey Alpine bedrock cliff stratum rising to citadel foundations
        yield 'bedrock', tapered_quad_prism(
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (21.5 * ca1, 26.5 * sa1), (21.5 * ca0, 26.5 * sa0),
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (15.2 * ca1, 20.5 * sa1), (15.2 * ca0, 20.5 * sa0),
            -6.4, -0.35,
        )
    # Citadel summit terrace plateau (y = -0.35 .. 0.0) & raised courtyard flagstones (y = 0.04 .. 0.18)
    yield 'cliff', box(-14.2, 13.8, -0.35, 0.0, -16.8, 15.2)
    for ix in range(-10, 10, 4):
        for iz in range(-12, 6, 4):
            yield 'flagstone', box(ix, min(11.0, ix + 3.92), 0.02, 0.16, iz, min(4.2, iz + 3.92))


def _glockenturm_palas_and_chapel():
    """Towering Cylindrical Glockenturm with Copper Onion Dome & Bronze Bell,
    4-storey Prince-Archbishop's Palas & St. Sigismund Gothic Chapel."""
    # --- 1. Iconic Towering Cylindrical Bell Tower (`Glockenturm`, cx=-9.5, cz=8.5) ---
    bx, bz = BELL_CX, BELL_CZ
    # Lower battered grey stone dungeon base (`Verlies`, y = -2.5 .. 6.0)
    yield from round_tower(
        bx, bz, 4.95, 4.35, -2.5, 6.0, wall_t=1.45, segs=20, course_h=0.60,
        role='stone', stringcourse_ys=(5.8,), string_role='trim',
    )
    # Crisp whitewashed Salzburg cylindrical shaft (y = 6.0 .. 19.6) with arrow slits
    yield from round_tower(
        bx, bz, 4.35, 4.15, 6.0, 19.6, wall_t=1.15, segs=20, course_h=0.60,
        role='plaster', band_role='stone', band_every=8,
        openings=[(k * tau / 4.0 - 0.12, k * tau / 4.0 + 0.12, 11.2, 13.6) for k in range(4)],
        stringcourse_ys=(13.8, 19.2), string_role='trim',
    )
    # Open Arched Belfry Storey (y = 19.6 .. BELL_TOP_Y = 23.8) housing the famous 4.5-ton Bronze Bell!
    belfry_ops = [(k * tau / 6.0 - 0.24, k * tau / 6.0 + 0.24, 20.0, 22.8) for k in range(6)]
    yield from round_tower(
        bx, bz, 4.15, 4.15, 19.6, BELL_TOP_Y, wall_t=0.85, segs=20, course_h=0.58,
        role='plaster', openings=belfry_ops, stringcourse_ys=(BELL_TOP_Y - 0.25,), string_role='trim',
    )
    # Suspended 4.5-ton Bronze "Burgstall" Bell hanging on oak yoke inside the open belfry!
    yield 'timber', box(bx - 2.6, bx + 2.6, 22.6, 23.0, bz - 0.24, bz + 0.24)
    yield 'bronze', cone_y(1.25, 20.2, 2.25, bx, bz, sections=14)
    yield 'bronze', cylinder_y(1.28, 20.1, 20.45, bx, bz, sections=14)
    # Interior vaulted dungeon floor & spiral staircase climbing inside Glockenturm
    yield from floor_disk(bx, bz, 0.4, 2.95, 5.8, 6.15, segs=16, role='flagstone')
    yield from floor_disk(bx, bz, 0.4, 2.95, 13.6, 13.95, segs=16, role='flagstone')
    yield from floor_disk(bx, bz, 0.4, 3.15, 19.4, 19.8, segs=16, role='flagstone')
    yield from spiral_stair(bx, bz, 0.38, 1.95, 0.2, 19.4, n_steps=60, turns=3.4, role='stair', newel_role='stone')
    # Iconic Austrian Baroque Copper Onion Dome (`Zwiebelturm`) crowning Glockenturm!
    yield from _salzburg_onion_dome(bx, bz, 4.25, BELL_TOP_Y, 7.2, segs=20)

    # --- 2. Monumental 4-Storey Prince-Archbishop's Palas (`Palas`, x in [-6.5, 11.5], z in [3.5, 13.5]) ---
    px0, px1, pz0, pz1 = PALAS_X0, PALAS_X1, PALAS_Z0, PALAS_Z1
    ptop = PALAS_EAVE_Y  # 16.4m
    # Ground stone rusticated base (y = 0.0 .. 4.4) + 3 whitewashed plaster Alpine storeys (y = 4.4 .. 16.4)
    p_ops = []
    for wy0, wy1 in ((5.8, 8.2), (10.2, 12.6), (13.6, 15.6)):
        for k in range(4):
            sa = 2.0 + k * 3.9
            p_ops.append((sa, sa + 1.85, wy0, wy1))
    # South Courtyard Facade (z0, facing -Z) & North Gorge Facade (z1, facing +Z)
    for q0, q1, ops in (
        ((px0, pz0), (px1, pz0), p_ops + [(7.5, 10.5, 0.1, 3.8)]),
        ((px1, pz1), (px0, pz1), p_ops),
    ):
        yield from ashlar_wall(q0, q1, -0.5, 4.4, 1.45, 1.35, course_h=0.58, block_len=1.45, role='stone', openings=ops, stringcourse_ys=(4.3,), string_role='trim')
        yield from ashlar_wall(q0, q1, 4.4, ptop, 1.30, 1.15, course_h=0.58, block_len=1.45, role='plaster', quoin_ends=True, quoin_role='stone', openings=ops, stringcourse_ys=(9.2, 13.0, ptop - 0.25), string_role='trim')
    for q0, q1 in (((px1, pz0), (px1, pz1)), ((px0, pz1), (px0, pz0))):
        yield from ashlar_wall(q0, q1, -0.5, 4.4, 1.40, 1.30, course_h=0.58, role='stone')
        yield from ashlar_wall(q0, q1, 4.4, ptop, 1.25, 1.15, course_h=0.58, role='plaster', quoin_ends=True, quoin_role='stone', openings=[(3.8, 6.2, 10.2, 12.8)], stringcourse_ys=(9.2, 13.0, ptop - 0.25), string_role='trim')

    # Arched Courtyard Entrance Portal + Steep Dark Wood-Shingle Alpine Palas Roof + Roof Dormers!
    yield from transform_parts(
        pointed_arch_ring(3.0, 1.65, 1.45, 0.36, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        tx=2.5, ty=2.2, tz=pz0,
    )
    yield from _alpine_shingle_gable_roof(px0, px1, pz0, pz1, ptop, 5.8, ridge_axis='x', role='shingle', gable_role='plaster')
    # Corner Alpine overhanging bartizan turrets on North-East & North-West Palas crag corners!
    yield from bartizan_turret(px1 + 0.2, pz1 + 0.2, y_corbel=14.4, body_h=3.6, radius=1.22, spire_h=4.0, segs=12, role='plaster', corbel_role='stone', roof_role='shingle', trim_role='gold')

    # Authentic Vaulted Palas Interior: Columned Rib-Vaulted Gothic Armoury & Knights' Hall (`Rüstkammer` & `Fürstenzimmer`)!
    yield 'flagstone', box(px0 + 0.6, px1 - 0.6, 0.0, 0.24, pz0 + 0.6, pz1 - 0.6)
    yield 'flagstone', box(px0 + 0.6, px1 - 0.6, 4.2, 4.55, pz0 + 0.6, pz1 - 0.6)
    yield 'oak', box(px0 + 0.6, px1 - 0.6, 9.0, 9.35, pz0 + 0.6, pz1 - 0.6)
    yield 'oak', box(px0 + 0.6, px1 - 0.6, 12.8, 13.15, pz0 + 0.6, pz1 - 0.6)
    # Central row of massive stone pillars supporting 2 tiers of Gothic rib vaults!
    for cx_p in (-2.0, 2.5, 7.0):
        yield 'stone', cylinder_y(0.38, 0.24, 4.2, cx_p, 8.5, sections=12)
        yield 'stone', cylinder_y(0.34, 4.55, 9.0, cx_p, 8.5, sections=12)
    for kx in (-4.0, 0.5, 5.0, 9.2):
        for kz in (6.1, 10.9):
            yield from transform_parts(
                rib_vault_bay(4.3, 4.5, 2.1, 2.0, role='vault', rib_role='rib', boss_role='keystone'),
                tx=kx, ty=0.0, tz=kz,
            )
            yield from transform_parts(
                rib_vault_bay(4.3, 4.5, 6.6, 2.2, role='vault', rib_role='rib', boss_role='keystone'),
                tx=kx, ty=0.0, tz=kz,
            )
    # Heavy dark oak coffered beams in the upper Prince-Archbishop's State Chambers (y = 12.5 & 15.8)
    for bx_t in (-4.2, -1.0, 2.2, 5.4, 8.6):
        yield 'timber', box(bx_t - 0.18, bx_t + 0.18, 15.6, 16.2, pz0 + 0.8, pz1 - 0.8)

    # --- 3. St. Sigismund Castle Chapel (`Burgkapelle`, East Courtyard wing: x in [4.5, 11.5], z in [-8.5, 2.5]) ---
    cx0, cx1, cz0, cz1 = CHAPEL_X0, CHAPEL_X1, CHAPEL_Z0, CHAPEL_Z1
    c_top = 11.8
    ch_ops = [(2.0 + k * 3.0, 3.3 + k * 3.0, 3.2, 8.4) for k in range(3)]
    yield from ashlar_wall((cx0, cz1), (cx0, cz0), 0.1, c_top, 0.95, 0.90, course_h=0.58, role='plaster', quoin_ends=True, quoin_role='stone', openings=ch_ops, stringcourse_ys=(2.8, c_top - 0.25), string_role='trim')
    yield from ashlar_wall((cx1, cz0), (cx1, cz1), -0.5, c_top, 1.25, 1.05, course_h=0.58, role='plaster', quoin_ends=True, quoin_role='stone', openings=ch_ops, stringcourse_ys=(2.8, c_top - 0.25), string_role='trim')
    yield from ashlar_wall((cx0, cz0), (cx1, cz0), 0.1, c_top, 0.95, 0.90, course_h=0.58, role='plaster', openings=[(2.2, 4.8, 0.1, 3.8)])
    # Quadripartite Gothic Rib Vaults & Gilded Winged Altarpiece inside St. Sigismund Chapel!
    for kz in (-6.4, -3.0, 0.4):
        yield from transform_parts(
            rib_vault_bay(5.8, 3.2, 6.2, 3.4, role='vault', rib_role='rib', boss_role='keystone'),
            tx=0.5 * (cx0 + cx1), ty=0.0, tz=kz,
        )
    yield 'gold', box(6.8, 9.2, 1.2, 4.4, 1.4, 1.9)  # Gilded Gothic winged altarpiece
    yield from _alpine_shingle_gable_roof(cx0, cx1, cz0, cz1, c_top, 4.0, ridge_axis='z', role='shingle', gable_role='plaster')


def _wallerturm_curtains_hoardings_and_dark_stair():
    """Massive battered Southern Artillery Round Bastion (`Wallerturm`), perimeter Alpine curtains
    with cantilevered timber `Wehrgang` hoardings, Gatehouse & covered approach ramp (`Dunkle Stiege`)."""
    # --- 1. Massive Battered Southern Artillery Round Bastion (`Wallerturm`, cx=0.0, cz=-16.8) ---
    wx, wz = WALLER_CX, WALLER_CZ
    # Steep battered grey stone bastion drum plunging down the southern cliff face (y = -4.5 .. 6.2)
    yield from round_tower(
        wx, wz, 6.8, 5.6, -4.5, 6.2, wall_t=2.1, segs=22, course_h=0.60,
        role='stone', stringcourse_ys=(5.9,), string_role='trim',
    )
    # Upper whitewashed artillery casemate drum (y = 6.2 .. WALLER_TOP_Y = 14.4) with radial cannon ports
    w_ops = [(pi * 1.15 + k * 0.45 - 0.11, pi * 1.15 + k * 0.45 + 0.11, 8.2, 10.6) for k in range(5)]
    yield from round_tower(
        wx, wz, 5.6, 5.4, 6.2, WALLER_TOP_Y, wall_t=1.65, segs=22, course_h=0.60,
        role='plaster', band_role='stone', band_every=7, openings=w_ops,
        stringcourse_ys=(13.6,), string_role='trim',
    )
    yield from round_tower_crown(
        wx, wz, 5.4, WALLER_TOP_Y, segs=22, machicolation=True,
        role='stone', cap_role='coping', corbel_role='corbel', deck_role='flagstone',
    )
    # Steep Alpine conical wood-shingle bastion roof with gilded weathervane!
    yield from conical_spire(
        wx, wz, 5.8, WALLER_TOP_Y + 2.1, 6.4,
        segs=22, tiers=8, role='shingle', trim_role='gold', finial_h=1.6, bell_flare=0.14,
    )

    # --- 2. Perimeter Curtain Walls with Iconic Salzburg Covered Timber `Wehrgang` Hoardings ---
    # Walk CCW in XZ so outward normal (uz, -ux) points STRICTLY OUTWARD over the Alpine cliffs!
    # West Curtain: (-12.5, 5.2) -> (-12.5, -10.5)  [normal = (-1, 0) West!]
    # SW Curtain:   (-12.5, -10.5) -> (-5.0, -15.5) [normal = SW!]
    # SE Curtain:   (5.0, -15.5) -> (11.5, -8.5)    [normal = SE!]
    curtains = [
        ((-12.5, 5.2), (-12.5, -10.5), 10.4, [(9.5, 12.7, 0.0, 4.4)]),
        ((-12.5, -10.5), (-5.0, -15.5), 9.6, []),
        ((5.0, -15.5), (11.5, -8.5), 9.6, []),
    ]
    for p0, p1, h_w, ops in curtains:
        # Stone lower scarp + whitewashed upper curtain + outward-projecting timber Wehrgang hoarding!
        yield from ashlar_wall(p0, p1, -3.5, 3.8, 2.4, 1.85, course_h=0.60, role='stone', openings=ops, stringcourse_ys=(3.6,), string_role='trim')
        yield from ashlar_wall(p0, p1, 3.8, h_w, 1.85, 1.55, course_h=0.60, role='plaster', openings=ops)
        yield from wall_walk_paving(p0, p1, h_w, 1.55, role='flagstone')
        yield from timber_hoarding(p0, p1, h_w, 1.55, proj=0.88, height=2.2, bay_w=2.1, timber_role='timber', plank_role='oak', roof_role='shingle')

    # --- 3. Fortified West Entry Gatehouse & Covered Steep Cliff Approach Ramp (`Dunkle Stiege`) ---
    # Arched Entry Portal & Iron Portcullis on the West Curtain at (x=-12.5, z=-5.9)
    yield from transform_parts(
        pointed_arch_ring(3.2, 1.75, 1.85, 0.38, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=-12.5, ty=2.6, tz=-5.9,
    )
    yield from transform_parts(
        portcullis_grate(2.9, 3.2, n_bars=5, n_rails=3, role='iron'),
        angle=pi * 0.5, tx=-12.2, ty=0.8, tz=-5.9,
    )
    # Steep timber-and-stone approach viaduct ramp (`Dunkle Stiege`) winding down the West crag flank!
    for st in range(18):
        sx = -13.2 - st * 0.62
        sy = 0.05 - st * 0.34
        yield 'oak', box(sx - 0.66, sx, sy - 0.22, sy + 0.06, -7.6, -4.2)
        if st % 3 == 0:
            yield 'stone', box(sx - 0.55, sx - 0.05, -11.5, sy - 0.22, -7.7, -4.1)
    # Side oak railings along the steep approach bridge
    for zs in (-7.55, -4.35):
        for st in range(18):
            sx = -13.2 - st * 0.62
            sy = 0.05 - st * 0.34
            yield 'timber', box(sx - 0.66, sx, sy + 0.88, sy + 1.06, zs, zs + 0.16)
            if st % 2 == 0:
                yield 'timber', box(sx - 0.40, sx - 0.24, sy + 0.06, sy + 0.96, zs, zs + 0.16)


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Burg Hohenwerfen (Salzburg Alps, Austria)."""
    yield from _alpine_peak_crag()
    yield from _glockenturm_palas_and_chapel()
    yield from _wallerturm_curtains_hoardings_and_dark_stair()
