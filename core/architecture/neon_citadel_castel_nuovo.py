"""Monumental architectural geometry for Castel Nuovo (Maschio Angioino, Naples).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Deep flooded moat, Tyrrhenian harbour quay & stepped volcanic-basalt piperno talus plinth
- Five colossal battered Aragonese cylindrical towers (Torre di Guardia, Torre di Mezzo,
  Torre di San Giorgio, Torre del Beverello, Torre dell'Oro) with flared volcanic-stone
  scarps, torus stringcourses, cantilevered machicolations & interior helical stairs/casemates
- The iconic White Carrara Marble Triumphal Arch of Alfonso of Aragon (1453-1467) wedged
  tightly between the twin western entrance towers: 4-tier Renaissance stacked twin triumphal
  arches, paired fluted Corinthian/Ionic columns, relief frieze, curved pediment & St. Michael finial
- Grand paved central Courtyard (`Cortile`) with open Catalan-Gothic stone grand staircase
- Hall of the Barons (`Sala dei Baroni`, Guillem Sagrera): towering square ceremonial hall
  crowned by an iconic Catalan-Gothic 8-pointed Star Ribbed Octagonal Vault & central oculus
- Palatine Chapel (`Cappella Palatina`) with Gothic rose window, pointed portal & rib vaults
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    cone_y,
    conical_spire,
    crenellated_parapet,
    cylinder_y,
    floor_disk,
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

# Canonical dimensions exported for tests & plates
# West entrance front along x = -18.5; Triumphal Arch centered at (x = -19.8, z = 0.0)
ARCH_X = -19.8
ARCH_Z = 0.0
ARCH_TOP_Y = 25.4

# Five colossal Aragonese cylindrical towers (cx, cz, r_scarp, r_shaft, top_y)
# Torre di Guardia & Torre di Mezzo sit at z = ±8.1 (r_shaft = 4.55) -> clean 7.1m bay framing the Marble Triumphal Arch!
TOWERS = [
    (-18.5, -16.5, 7.2, 5.5, 25.0),  # Torre di San Giorgio (SW)
    (-18.5,  -8.1, 6.0, 4.55, 25.6), # Torre di Guardia (West-South flanking Triumphal Arch)
    (-18.5,   8.1, 6.0, 4.55, 25.6), # Torre di Mezzo (West-North flanking Triumphal Arch)
    ( 16.5,  15.5, 7.6, 5.8, 25.2),  # Torre dell'Oro (NE sea tower)
    ( 16.5, -15.5, 7.6, 5.8, 25.2),  # Torre del Beverello (SE sea tower)
]

# Hall of the Barons (Sala dei Baroni) centered at NE inner wing
BARONS_CX, BARONS_CZ = 7.2, 7.2
BARONS_HALF = 7.2
BARONS_SPRING_Y = 12.2
BARONS_OCULUS_Y = 20.6

BRIDGE_X0, BRIDGE_X1 = -34.5, -20.5
BRIDGE_Y = 2.6


def _moat_quay_and_plinth():
    """Flooded fortress moat, Neapolitan harbour apron & sloped volcanic piperno plinth."""
    # Deep moat water surrounding the entire castle
    yield 'water', box(-40.0, 32.0, -4.4, -2.6, -29.0, 29.0)
    # Outer stone counterscarp quay enclosing the moat on West, North & South
    yield 'quoin', box(-40.0, -33.2, -4.2, 2.55, -29.0, 29.0)
    yield 'flagstone', box(-39.6, -33.3, 2.55, 2.75, -28.6, 28.6)
    yield 'quoin', box(-33.2, 32.0, -4.2, 1.4, 24.5, 29.0)
    yield 'quoin', box(-33.2, 32.0, -4.2, 1.4, -29.0, -24.5)
    # Stone balustrade parapet along outer counterscarp leaving bridge opening at z in [-3.2, 3.2]
    yield 'coping', box(-33.7, -33.1, 2.75, 3.65, -28.2, -3.4)
    yield 'coping', box(-33.7, -33.1, 2.75, 3.65, 3.4, 28.2)

    # Massive volcanic-basalt trapezoidal fortress island / scarp base rising out of the moat
    yield 'basalt', tapered_quad_prism(
        (-22.2, -19.5), (21.0, -19.5), (21.0, 19.5), (-22.2, 19.5),
        (-20.4, -17.5), (19.2, -17.5), (19.2, 17.5), (-20.4, 17.5),
        -4.2, 0.0,
    )
    # Courtyard raised flagstone paving (y = 0.08 .. 0.24 to prevent Z-fighting)
    for ix in range(-15, 13, 4):
        for iz in range(-13, 13, 4):
            yield 'flagstone', box(ix, min(14.5, ix + 3.92), 0.02, 0.20, iz, min(13.5, iz + 3.92))


def _five_aragonese_towers():
    """Five massive battered Neapolitan volcanic-tuff cylindrical towers with flared piperno scarps."""
    for idx, (cx, cz, r_scarp, r_shaft, top_y) in enumerate(TOWERS):
        # 1. Steep flared volcanic-basalt scarp base (y = -3.8 .. 6.2)
        yield from round_tower(
            cx, cz, r_scarp, r_shaft + 0.15, -3.8, 6.2, wall_t=2.1,
            segs=22, course_h=0.72, role='basalt', stringcourse_ys=(5.95,), string_role='trim',
        )
        # 2. Towering dark Neapolitan tuff cylindrical shaft (y = 6.2 .. top_y)
        openings = []
        for k in range(5):
            ang = 0.4 + k * tau / 5.0
            openings.append((ang - 0.07, ang + 0.07, 10.2, 12.4))
            openings.append((ang - 0.07, ang + 0.07, 16.5, 18.7))
        # Courtyard access portal facing center
        ang_in = atan2(-cz, -cx)
        openings.append((ang_in - 0.20, ang_in + 0.20, 0.2, 3.6))

        yield from round_tower(
            cx, cz, r_shaft + 0.12, r_shaft, 6.2, top_y, wall_t=1.75,
            segs=22, course_h=0.72, role='tuff', band_role='quoin', band_every=7,
            openings=openings, stringcourse_ys=(13.6, 20.4, top_y - 1.1), string_role='trim',
        )
        # 3. Cantilevered Aragonese machicolation crown & fighting deck
        yield from round_tower_crown(
            cx, cz, r_shaft, top_y, segs=22,
            corbel_proj=0.68, breast_h=0.95, merlon_h=1.35, parapet_t=0.52,
            role='tuff', cap_role='coping', corbel_role='corbel',
            machicolation=True, deck_role='flagstone', deck_r_inner=1.5 if idx in (1, 2) else 0.4,
        )
        # Interior vaulted artillery floors & helical stone staircases in the two western gate towers
        yield from floor_disk(cx, cz, 0.4, r_shaft - 1.65, 6.0, 6.35, segs=18, role='flagstone')
        yield from floor_disk(cx, cz, 0.4, r_shaft - 1.65, 13.4, 13.75, segs=18, role='flagstone')
        yield from floor_disk(cx, cz, 0.4, r_shaft - 1.65, 19.6, 19.95, segs=18, role='flagstone')
        if idx in (1, 2, 3):
            yield from spiral_stair(
                cx, cz, 0.45, 2.25, 0.25, top_y - 0.2, n_steps=72,
                turns=3.8, role='stair', newel_role='trim',
            )


def _triumphal_arch_of_alfonso():
    """The iconic 4-storey White Carrara Marble Triumphal Arch of Alfonso of Aragon (1453-1467),
    wedged dramatically between Torre di Guardia (z=-8.1) and Torre di Mezzo (z=+8.1)."""
    ax = ARCH_X
    # Full white-marble architectural frontispiece spanning z in [-3.9, +3.9], proudly projecting west to x_front = -22.0
    x_front = ax - 2.15
    x_back = ax + 2.85

    # --- TIER 1: Lower Corinthian Triumphal Portal (y = 0.0 .. 10.6) ---
    # Solid flanking marble pedestals & piers framing the deep vaulted entrance portal (z in [-1.75, 1.75])
    for sz in (-1.0, 1.0):
        z_in = sz * 1.75
        z_out = sz * 4.10
        za, zb = min(z_in, z_out), max(z_in, z_out)
        yield 'marble', box(x_front + 0.35, x_back, -0.2, 10.2, za, zb)
        # Paired projecting fluted Corinthian columns on molded marble pedestals (2 per side, fully visible!)
        for col_z in (sz * 2.18, sz * 3.22):
            yield 'marble_trim', box(x_front - 0.42, x_front + 0.50, 0.0, 2.55, col_z - 0.38, col_z + 0.38)
            yield 'marble', cylinder_y(0.27, 2.55, 8.65, x_front - 0.04, col_z, sections=14)
            yield 'marble_trim', tapered_quad_prism(
                (x_front - 0.30, col_z - 0.30), (x_front + 0.26, col_z - 0.30),
                (x_front + 0.26, col_z + 0.30), (x_front - 0.30, col_z + 0.30),
                (x_front - 0.42, col_z - 0.42), (x_front + 0.38, col_z - 0.42),
                (x_front + 0.38, col_z + 0.42), (x_front - 0.42, col_z + 0.42),
                8.65, 9.45,
            )
    # Lower Triumphal Arch ring + deep coffered marble barrel-vaulted portal tunnel
    yield from transform_parts(
        pointed_arch_ring(3.5, 1.85, 1.25, 0.48, n_voussoirs=13, role='marble', key_role='marble_trim', pointed=False),
        angle=pi * 0.5, tx=x_front + 0.45, ty=6.6, tz=ARCH_Z,
    )
    yield from transform_parts(
        barrel_vault(4.6, 3.45, 1.80, 0.34, bays=3, n_voussoirs=11, pointed=False, role='marble', rib_role='marble_trim', key_role='marble_trim'),
        angle=-pi * 0.5, tx=x_front + 0.35, ty=6.6, tz=ARCH_Z,
    )
    # Spandrel wall & Lower Corinthian Entablature (architrave + frieze + dentil cornice)
    yield 'marble', box(x_front + 0.35, x_back, 8.35, 9.65, -1.80, 1.80)
    yield 'marble_trim', box(x_front - 0.52, x_back + 0.15, 9.65, 10.65, -4.15, 4.15)

    # --- TIER 2: Sculpted Triumphal Relief Frieze Attic (Procession of Alfonso, y = 10.65 .. 13.6) ---
    yield 'marble', box(x_front + 0.20, x_back, 10.65, 13.25, -3.95, 3.95)
    for k in range(7):
        fz = -2.85 + k * 0.95
        yield 'marble_trim', box(x_front - 0.18, x_front + 0.25, 11.05, 12.85, fz - 0.28, fz + 0.28)
    yield 'marble_trim', box(x_front - 0.54, x_back + 0.15, 13.25, 13.95, -4.20, 4.20)

    # --- TIER 3: Upper Ionic Triumphal Loggia Arch (y = 13.95 .. 20.6) ---
    for sz in (-1.0, 1.0):
        za, zb = min(sz * 1.65, sz * 3.95), max(sz * 1.65, sz * 3.95)
        yield 'marble', box(x_front + 0.35, x_back, 13.95, 19.8, za, zb)
        for col_z in (sz * 2.12, sz * 3.16):
            yield 'marble_trim', box(x_front - 0.36, x_front + 0.42, 13.95, 15.1, col_z - 0.34, col_z + 0.34)
            yield 'marble', cylinder_y(0.24, 15.1, 19.2, x_front - 0.04, col_z, sections=14)
            yield 'marble_trim', box(x_front - 0.36, x_front + 0.34, 19.2, 19.75, col_z - 0.38, col_z + 0.38)
    yield from transform_parts(
        pointed_arch_ring(3.3, 1.68, 1.15, 0.44, n_voussoirs=11, role='marble', key_role='marble_trim', pointed=False),
        angle=pi * 0.5, tx=x_front + 0.42, ty=17.4, tz=ARCH_Z,
    )
    yield 'marble', box(x_front + 1.15, x_back, 13.95, 19.75, -1.70, 1.70)
    yield 'marble', box(x_front + 0.35, x_back, 19.0, 19.85, -1.70, 1.70)
    yield 'marble_trim', box(x_front - 0.52, x_back + 0.15, 19.75, 20.65, -4.15, 4.15)

    # --- TIER 4: Four Cardinal Virtues Attic & Semicircular Renaissance Crown Pediment (y = 20.65 .. 25.4) ---
    yield 'marble', box(x_front + 0.35, x_back, 20.65, 22.95, -3.85, 3.85)
    for k in range(4):
        vz = -2.4 + k * 1.6
        yield 'marble_trim', cylinder_y(0.24, 20.9, 22.45, x_front + 0.08, vz, sections=10)
    for k in range(5):
        pz = -3.2 + k * 1.6
        yield 'marble_trim', box(x_front - 0.08, x_front + 0.38, 20.65, 22.95, pz - 0.18, pz + 0.18)
    yield 'marble_trim', box(x_front - 0.42, x_back + 0.10, 22.95, 23.45, -4.05, 4.05)
    yield from transform_parts(
        pointed_arch_ring(6.2, 1.75, 1.65, 0.52, n_voussoirs=13, role='marble_trim', key_role='marble', pointed=False),
        angle=pi * 0.5, tx=x_front + 0.85, ty=23.35, tz=ARCH_Z,
    )
    yield 'marble', box(x_front + 0.45, x_back - 0.2, 23.35, 24.75, -2.5, 2.5)
    yield 'marble_trim', box(x_front + 0.10, x_front + 1.10, 25.0, 25.55, -0.52, 0.52)
    yield 'gold', cylinder_y(0.30, 25.55, 27.05, x_front + 0.55, ARCH_Z, sections=10)
    yield 'gold', cone_y(0.24, 27.05, 0.55, x_front + 0.55, ARCH_Z, sections=10)

    # --- Arched Volcanic-Stone Entrance Bridge over the Flooded Moat leading into the Triumphal Arch ---
    bz0, bz1 = -2.25, 2.25
    pier_xs = (-33.0, -29.2, -25.4, -21.6)
    for px in pier_xs:
        yield 'basalt', tapered_quad_prism(
            (px - 0.68, bz0 - 0.20), (px + 0.68, bz0 - 0.20), (px + 0.68, bz1 + 0.20), (px - 0.68, bz1 + 0.20),
            (px - 0.52, bz0), (px + 0.52, bz0), (px + 0.52, bz1), (px - 0.52, bz1),
            -4.2, BRIDGE_Y - 1.5,
        )
    for k in range(len(pier_xs) - 1):
        midx = 0.5 * (pier_xs[k] + pier_xs[k + 1])
        span = pier_xs[k + 1] - pier_xs[k] - 1.04
        yield from transform_parts(
            pointed_arch_ring(span, 1.35, bz1 - bz0, 0.42, n_voussoirs=9, role='quoin', key_role='trim', pointed=False),
            tx=midx, ty=BRIDGE_Y - 1.55, tz=ARCH_Z,
        )
        yield 'tuff', box(pier_xs[k] + 0.2, pier_xs[k + 1] - 0.2, BRIDGE_Y - 0.42, BRIDGE_Y, bz0, bz1)
    yield 'flagstone', box(BRIDGE_X0, -17.2, BRIDGE_Y, BRIDGE_Y + 0.20, bz0 + 0.32, bz1 - 0.32)
    for zs in (bz0, bz1 - 0.36):
        yield 'tuff', box(BRIDGE_X0, -21.4, BRIDGE_Y, BRIDGE_Y + 1.18, zs, zs + 0.36)
        yield 'coping', box(BRIDGE_X0 - 0.04, -21.36, BRIDGE_Y + 1.18, BRIDGE_Y + 1.34, zs - 0.04, zs + 0.40)
    for st in range(8):
        sx0 = -17.2 + st * 0.42
        sy = BRIDGE_Y - st * 0.30
        yield 'stair', box(sx0, sx0 + 0.46, 0.15, max(0.32, sy), -1.75, 1.75)


def _curtain_wings_and_courtyard():
    """Massive Aragonese perimeter curtain walls, vaulted palace wings & grand Catalan-Gothic courtyard stair."""
    # Perimeter curtains connecting the 5 towers (CCW in XZ so outward normal faces OUTWARD!)
    # S curtain: (-18.5, -14.5) -> (16.5, -15.0)
    # E sea curtain: (16.5, -15.0) -> (16.5, 15.0)
    # N curtain: (16.5, 15.0) -> (-18.5, 14.5) -> (-18.5, 6.2)
    # W flank S: (-18.5, -6.2) -> (-18.5, -14.5)
    h_curt = 21.8
    segs = [
        ((-12.6, -15.0), (10.6, -15.0), [(4.0, 6.4, 9.5, 13.8), (11.0, 13.4, 9.5, 13.8), (17.5, 19.9, 9.5, 13.8)]),
        ((16.5, -9.2), (16.5, 9.2), [(3.5, 5.8, 10.0, 14.5), (8.2, 10.4, 10.0, 14.5), (12.8, 15.0, 10.0, 14.5)]),
        ((10.6, 15.0), (-14.5, 14.5), [(4.5, 6.9, 10.5, 15.5), (10.5, 12.9, 10.5, 15.5), (17.2, 19.6, 10.5, 15.5)]),
        ((-16.5, 14.5), (-18.5, 10.8), []),
        ((-18.5, -10.8), (-18.5, -9.5), []),
    ]
    for p0, p1, ops in segs:
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        if L < 1.2:
            continue
        # Lower volcanic basalt scarp (y = -3.8 .. 6.2)
        yield from ashlar_wall(
            p0, p1, -3.8, 6.2, 4.4, 3.2, course_h=0.72, block_len=1.80,
            role='basalt', stringcourse_ys=(5.95,), string_role='trim',
        )
        # Upper dark tuff masonry curtain (y = 6.2 .. h_curt)
        yield from ashlar_wall(
            p0, p1, 6.2, h_curt, 3.2, 2.8, course_h=0.72, block_len=1.80,
            role='tuff', band_role='quoin', band_every=7, openings=ops,
            stringcourse_ys=(13.6, 20.6), string_role='trim',
        )
        yield from wall_walk_paving(p0, p1, h_curt, 2.8, role='flagstone')
        yield from crenellated_parapet(
            p0, p1, h_curt, 2.8, breast_h=0.95, merlon_w=1.45, embrasure_w=0.72, merlon_h=1.32,
            role='tuff', cap_role='coping', corbel_role='corbel', machicolation=True, inner_parapet=True,
        )

    # South & West Inner Courtyard Palace Arcades (2-storey Aragonese residential wings framing the Cortile)
    # South Wing courtyard facade along z = -8.2 (x from -12.5 to 11.0, facing North into courtyard!)
    s_ops = (
        [(1.8 + k * 4.4, 4.2 + k * 4.4, 0.2, 4.4) for k in range(5)]
        + [(2.2 + k * 4.4, 3.8 + k * 4.4, 7.6, 10.8) for k in range(5)]
        + [(2.2 + k * 4.4, 3.8 + k * 4.4, 13.8, 16.8) for k in range(5)]
    )
    yield from ashlar_wall(
        (11.0, -8.2), (-12.5, -8.2), 0.2, 19.6, 1.15, 1.05, course_h=0.70, block_len=1.65,
        role='tuff', openings=s_ops, stringcourse_ys=(6.4, 12.6, 19.2), string_role='trim',
    )
    # Ground-floor pointed Catalan arches + vaulted portico bays inside South Wing
    for k in range(5):
        ax = 11.0 - (3.0 + k * 4.4)
        yield from transform_parts(
            pointed_arch_ring(2.4, 1.35, 1.20, 0.34, n_voussoirs=9, role='trim', key_role='marble_trim', pointed=True),
            tx=ax, ty=3.2, tz=-8.2,
        )
        yield from transform_parts(
            rib_vault_bay(4.1, 5.2, 3.2, 2.2, role='vault', rib_role='rib', boss_role='keystone'),
            tx=ax, ty=0.0, tz=-11.2,
        )
    # Upper floor slabs & warm Mediterranean terracotta roof deck inside South Wing
    yield 'flagstone', box(-12.5, 11.0, 6.1, 6.45, -13.6, -8.4)
    yield 'flagstone', box(-12.5, 11.0, 12.3, 12.65, -13.6, -8.4)
    yield 'terracotta', box(-12.6, 11.2, 19.4, 19.85, -13.8, -8.0)

    # Iconic Open-Air Monumental Catalan-Gothic Grand Courtyard Staircase (`Scalinata`) along the North-West courtyard wall!
    # Sweeping open stone ramp on stepped pointed flying arches rising from courtyard (x=-12.5, z=4.5) up to the Barons Hall loggia (x=0.0, z=8.2, y=6.4)
    for st in range(22):
        sx = -12.2 + st * 0.54
        sy = 0.25 + st * 0.29
        yield 'stair', box(sx, sx + 0.58, sy - 0.28, sy, 6.0, 8.6)
    # Stepped raking limestone balustrade & supporting Gothic arcade under the grand staircase
    for k in range(3):
        bx = -9.6 + k * 3.6
        bh = 1.6 + k * 1.45
        yield 'trim', box(bx - 0.32, bx + 0.32, 0.2, bh, 5.9, 8.6)
        yield from transform_parts(
            pointed_arch_ring(2.9, 1.15, 2.5, 0.32, n_voussoirs=9, role='trim', key_role='marble_trim', pointed=True),
            tx=bx + 1.8, ty=bh - 0.35, tz=7.25,
        )
    # Landing balcony & marble parapet outside the Barons Hall entrance
    yield 'flagstone', box(-1.2, 2.2, 6.15, 6.55, 5.2, 9.4)
    yield 'marble_trim', box(-1.2, 0.2, 6.55, 7.65, 5.2, 5.52)


def _hall_of_the_barons_and_palatine_chapel():
    """Hall of the Barons (`Sala dei Baroni`, Guillem Sagrera) with Catalan-Gothic 8-pointed
    Star Ribbed Octagonal Vault & oculus, plus the Gothic Palatine Chapel (`Cappella Palatina`)."""
    cx, cz, h = BARONS_CX, BARONS_CZ, BARONS_HALF
    # 1. Towering Square Ceremonial Chamber Walls (x in [0.0, 14.4], z in [0.0, 14.4], y = 0.2 .. 21.8)
    # Inner West facade (x = 0.0, facing courtyard) with grand Catalan portal at y=6.5 and tall lancet windows
    w_ops = [(5.2, 9.2, 6.4, 11.4), (2.2, 4.2, 13.0, 17.5), (10.2, 12.2, 13.0, 17.5)]
    yield from ashlar_wall(
        (cx - h, cz + h), (cx - h, cz - h), 0.2, 21.6, 1.45, 1.35, course_h=0.72, block_len=1.65,
        role='tuff', openings=w_ops, stringcourse_ys=(6.4, 12.2, 20.8), string_role='trim',
    )
    # Inner South facade (z = 0.0, separating Hall of Barons from Palatine Chapel)
    s_ops = [(4.8, 9.6, 0.2, 5.4), (3.0, 5.2, 13.0, 17.5), (9.2, 11.4, 13.0, 17.5)]
    yield from ashlar_wall(
        (cx - h, cz - h), (cx + h, cz - h), 0.2, 21.6, 1.45, 1.35, course_h=0.72, block_len=1.65,
        role='tuff', openings=s_ops, stringcourse_ys=(6.4, 12.2, 20.8), string_role='trim',
    )
    # Molded marble/stone doorway arch into the Hall of the Barons (y=6.5)
    yield from transform_parts(
        pointed_arch_ring(3.8, 2.2, 1.55, 0.42, n_voussoirs=11, role='marble_trim', key_role='marble', pointed=True),
        angle=pi * 0.5, tx=cx - h, ty=9.2, tz=cz,
    )
    # Ceremonial stone floor of the Hall of the Barons (y = 6.35) over vaulted undercroft storage
    yield 'flagstone', box(cx - h + 0.6, cx + h - 0.6, 5.95, 6.35, cz - h + 0.6, cz + h - 0.6)
    for kx in (-3.3, 3.3):
        for kz in (-3.3, 3.3):
            yield from transform_parts(
                rib_vault_bay(6.4, 6.4, 2.6, 3.1, role='vault', rib_role='rib', boss_role='keystone'),
                tx=cx + kx, ty=0.0, tz=cz + kz,
            )

    # 2. Iconic Catalan-Gothic 8-Pointed Star Ribbed Octagonal Vault (`Volta a Stella`, y = 12.2 .. 20.6)!
    # Four corner squinch arches converting the square hall into an octagon
    r_oct = h - 0.85
    for k in range(4):
        ang = (k + 0.5) * pi * 0.5
        ca, sa = cos(ang), sin(ang)
        sx = cx + (h - 2.1) * ca
        sz = cz + (h - 2.1) * sa
        yield from transform_parts(
            pointed_arch_ring(5.2, 3.4, 1.25, 0.48, n_voussoirs=11, role='rib', key_role='keystone', pointed=True),
            angle=-(ang + pi * 0.5), tx=sx, ty=BARONS_SPRING_Y - 0.5, tz=sz,
        )
    # Eight crossed full-span pointed stone star arches (16 radiating ribs) creating silky-smooth Gothic star geometry!
    r_oculus = 1.65
    for i in range(8):
        ang = i * pi / 8.0
        yield from transform_parts(
            pointed_arch_ring(2.0 * r_oct, BARONS_OCULUS_Y - BARONS_SPRING_Y, 0.38, 0.46, n_voussoirs=19, role='rib', key_role='keystone', pointed=True),
            angle=ang, tx=cx, ty=BARONS_SPRING_Y, tz=cz,
        )
    # Smooth curved stone masonry vault web shells spanning the 16 octagonal star gores
    for i in range(16):
        a0, a1 = i * tau / 16.0, (i + 1) * tau / 16.0
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for s in range(7):
            t0, t1 = s / 7.0, (s + 1) / 7.0
            r0 = r_oct + (r_oculus - r_oct) * t0
            r1 = r_oct + (r_oculus - r_oct) * t1
            y0 = BARONS_SPRING_Y + 0.35 + (BARONS_OCULUS_Y - BARONS_SPRING_Y) * sin(t0 * pi * 0.5)
            y1 = BARONS_SPRING_Y + 0.35 + (BARONS_OCULUS_Y - BARONS_SPRING_Y) * sin(t1 * pi * 0.5)
            yield 'vault', tapered_quad_prism(
                (cx + r0 * ca0, cz + r0 * sa0), (cx + r0 * ca1, cz + r0 * sa1),
                (cx + r1 * ca1, cz + r1 * sa1), (cx + r1 * ca0, cz + r1 * sa0),
                (cx + r0 * ca0, cz + r0 * sa0), (cx + r0 * ca1, cz + r0 * sa1),
                (cx + r1 * ca1, cz + r1 * sa1), (cx + r1 * ca0, cz + r1 * sa0),
                min(y0, y1), max(y0, y1) + 0.24,
            )
    # Pierced central stone oculus ring & terracotta-capped octagonal lantern turret atop the Barons Hall!
    yield from round_tower(
        cx, cz, r_oculus + 0.45, r_oculus + 0.45, BARONS_OCULUS_Y - 0.2, BARONS_OCULUS_Y + 2.4, wall_t=0.45,
        segs=16, course_h=0.65, role='trim',
        openings=[(k * tau / 8.0 - 0.14, k * tau / 8.0 + 0.14, BARONS_OCULUS_Y + 0.6, BARONS_OCULUS_Y + 2.0) for k in range(8)],
    )
    yield from conical_spire(cx, cz, r_oculus + 0.65, BARONS_OCULUS_Y + 2.4, 2.6, segs=16, tiers=5, role='terracotta', trim_role='gold', finial_h=1.1)

    # 3. Palatine Chapel (`Cappella Palatina`, Santa Barbara) on the East Courtyard Flank (x in [5.5, 14.2], z in [-7.8, -0.4])
    # Tall Gothic West Facade facing courtyard (x = 5.5) with marble portal & carved Gothic Rose Window!
    yield from ashlar_wall(
        (5.5, -0.4), (5.5, -7.8), 0.2, 17.5, 1.15, 1.05, course_h=0.68, block_len=1.45,
        role='tuff', openings=[(2.3, 5.1, 0.2, 5.2), (2.2, 5.2, 9.2, 12.4)],
        stringcourse_ys=(6.8, 14.8), string_role='marble_trim',
    )
    # Marble Renaissance-Gothic Portal Frame & Circular Tracery Rose Window
    yield from transform_parts(
        pointed_arch_ring(2.8, 1.75, 1.30, 0.36, n_voussoirs=9, role='marble', key_role='marble_trim', pointed=True),
        angle=pi * 0.5, tx=5.5, ty=3.5, tz=-4.1,
    )
    # Carved circular marble Rose Window ring & 8 radial spokes at (x=5.5, y=10.8, z=-4.1)
    for k in range(12):
        a0, a1 = k * tau / 12.0, (k + 1) * tau / 12.0
        y0, z0 = 10.8 + 1.48 * sin(a0), -4.1 + 1.48 * cos(a0)
        y1, z1 = 10.8 + 1.48 * sin(a1), -4.1 + 1.48 * cos(a1)
        yield 'marble_trim', box(5.1, 5.9, min(y0, y1) - 0.14, max(y0, y1) + 0.14, min(z0, z1) - 0.14, max(z0, z1) + 0.14)
    # Rib-vaulted Chapel Nave Bays
    for kx in (7.8, 11.8):
        yield from transform_parts(
            rib_vault_bay(3.9, 6.8, 9.2, 4.2, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=-4.1,
        )
    # Pitched terracotta nave roof over Palatine Chapel
    for t in range(5):
        f0, f1 = t / 5.0, (t + 1) / 5.0
        za0, zb0 = -7.8 + f0 * 3.4, -0.4 - f0 * 3.4
        za1, zb1 = -7.8 + f1 * 3.4, -0.4 - f1 * 3.4
        yield 'terracotta', tapered_quad_prism(
            (5.2, za0), (14.4, za0), (14.4, zb0), (5.2, zb0),
            (5.2, za1), (14.4, za1), (14.4, zb1), (5.2, zb1),
            16.6 + f0 * 2.6, 16.6 + f1 * 2.6 + 0.04,
        )


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Castel Nuovo (Maschio Angioino, Naples)."""
    yield from _moat_quay_and_plinth()
    yield from _five_aragonese_towers()
    yield from _triumphal_arch_of_alfonso()
    yield from _curtain_wings_and_courtyard()
    yield from _hall_of_the_barons_and_palatine_chapel()
