"""Monumental architectural geometry for Dubrovnik Citadel (Fort Minčeta, Fort Bokar & Pile Gate).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Coastal Adriatic Sea (`water`) & tiered white-grey karst limestone cliff (`cliff`, `bedrock`)
- Fort Minčeta (NE summit bastion, Michelozzo & Juraj Dalmatinac): heavily battered cylindrical
  artillery drum, radial vaulted cannon casemate ring, iconic cantilevered Gothic machicolation
  crown, recessed upper cylindrical watch turret with spiral stair & bronze banner mast
- Fort Bokar (SW sea-cliff casemate bastion): cylindrical two-storey sea tower rooted in the
  Adriatic karst shelf, vaulted cannon embrasures, bronze culverins, and sea-curtain connector
- Pile Gate (`Vrata od Pila`): multi-arch limestone viaduct crossing the dry moat, timber
  drawbridge with iron hoist chains, pointed-arch outer & inner gatehouses, vaulted bent passage
- Double concentric Dalmatian ramparts (outer sloped antemurale forewall + massive battered
  main curtain with wall-walk flagstones, cannon embrasures & vaulted garrison casemates)
- Inner Ragusan Old Town courtyard: Onofrio's Great 16-sided Domed Fountain & terracotta-roofed
  limestone Stradun palace arcade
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
MINCETA_CX, MINCETA_CZ = 15.0, 14.0
MINCETA_R_BOT, MINCETA_R_TOP = 10.8, 9.0
MINCETA_DECK_Y = 16.4
MINCETA_TURRET_TOP_Y = 24.4

BOKAR_CX, BOKAR_CZ = -17.5, -13.5
BOKAR_R_BOT, BOKAR_R_TOP = 7.8, 7.1
BOKAR_DECK_Y = 12.6

PILE_Z = 9.5
PILE_GATE_X = -10.5
BRIDGE_X0, BRIDGE_X1 = -28.0, -13.2
BRIDGE_Y = 4.6

ONOFRIO_CX, ONOFRIO_CZ = 4.0, -1.5
ONOFRIO_R = 4.2


def _terracotta_hip_roof(
    x0: float, x1: float, z0: float, z1: float, y_eave: float, ridge_h: float, *,
    role: str = 'terracotta', trim_role: str = 'coping', overhang: float = 0.42,
):
    """Coursed Dalmatian barrel-tile hipped/gabled terracotta roof with limestone eaves."""
    xa, xb = x0 - overhang, x1 + overhang
    za, zb = z0 - overhang, z1 + overhang
    dx, dz = xb - xa, zb - za
    tiers = 7
    if dx >= dz:
        # Ridge runs along X
        for t in range(tiers):
            f0, f1 = t / tiers, (t + 1) / tiers
            y0 = y_eave + f0 * ridge_h
            y1 = y_eave + f1 * ridge_h + 0.04
            rx0 = xa + f0 * (0.42 * dz)
            rx1 = xb - f0 * (0.42 * dz)
            rx0_t = xa + f1 * (0.42 * dz)
            rx1_t = xb - f1 * (0.42 * dz)
            if rx1_t <= rx0_t + 0.25:
                midx = 0.5 * (xa + xb)
                rx0_t, rx1_t = midx - 0.14, midx + 0.14
            rz0 = za + f0 * (0.48 * dz)
            rz1 = zb - f0 * (0.48 * dz)
            rz0_t = za + f1 * (0.48 * dz)
            rz1_t = zb - f1 * (0.48 * dz)
            if rz1_t <= rz0_t + 0.18:
                midz = 0.5 * (za + zb)
                rz0_t, rz1_t = midz - 0.09, midz + 0.09
            yield role, tapered_quad_prism(
                (rx0, rz0), (rx1, rz0), (rx1, rz1), (rx0, rz1),
                (rx0_t, rz0_t), (rx1_t, rz0_t), (rx1_t, rz1_t), (rx0_t, rz1_t),
                y0, y1,
            )
        # Limestone ridge tiles
        midz = 0.5 * (za + zb)
        ra, rb = xa + 0.42 * dz, xb - 0.42 * dz
        if rb > ra + 0.3:
            yield trim_role, box(ra, rb, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.22, midz - 0.18, midz + 0.18)
    else:
        for t in range(tiers):
            f0, f1 = t / tiers, (t + 1) / tiers
            y0 = y_eave + f0 * ridge_h
            y1 = y_eave + f1 * ridge_h + 0.04
            rx0 = xa + f0 * (0.48 * dx)
            rx1 = xb - f0 * (0.48 * dx)
            rx0_t = xa + f1 * (0.48 * dx)
            rx1_t = xb - f1 * (0.48 * dx)
            if rx1_t <= rx0_t + 0.18:
                midx = 0.5 * (xa + xb)
                rx0_t, rx1_t = midx - 0.09, midx + 0.09
            rz0 = za + f0 * (0.42 * dx)
            rz1 = zb - f0 * (0.42 * dx)
            rz0_t = za + f1 * (0.42 * dx)
            rz1_t = zb - f1 * (0.42 * dx)
            if rz1_t <= rz0_t + 0.25:
                midz = 0.5 * (za + zb)
                rz0_t, rz1_t = midz - 0.14, midz + 0.14
            yield role, tapered_quad_prism(
                (rx0, rz0), (rx1, rz0), (rx1, rz1), (rx0, rz1),
                (rx0_t, rz0_t), (rx1_t, rz0_t), (rx1_t, rz1_t), (rx0_t, rz1_t),
                y0, y1,
            )
        midx = 0.5 * (xa + xb)
        ra, rb = za + 0.42 * dx, zb - 0.42 * dx
        if rb > ra + 0.3:
            yield trim_role, box(midx - 0.18, midx + 0.18, y_eave + ridge_h - 0.04, y_eave + ridge_h + 0.22, ra, rb)


def _cannon(cx: float, y: float, cz: float, angle: float):
    """Bronze Ragusan culverin cannon on a stepped oak naval/fortress carriage."""
    parts = [
        # Oak carriage cheeks & transoms
        ('oak', box(-0.42, 0.42, 0.20, 0.72, -0.78, -0.50)),
        ('oak', box(-0.42, 0.42, 0.20, 0.72, 0.50, 0.78)),
        ('oak', box(-0.46, 0.46, 0.18, 0.50, -0.50, 0.50)),
        # Four iron-rimmed wooden truck wheels
        ('timber', cylinder_y(0.22, -0.62, -0.44, -0.30, 0.0, sections=10)),
        ('timber', cylinder_y(0.22, 0.44, 0.62, -0.30, 0.0, sections=10)),
        # Barrel lying along +X (rotate cylinder_y by 90 deg around Z -> build as tapered prism)
        ('bronze', tapered_quad_prism(
            (-0.75, -0.22), (1.35, -0.14), (1.35, 0.14), (-0.75, 0.22),
            (-0.75, -0.19), (1.35, -0.12), (1.35, 0.12), (-0.75, 0.19),
            0.54, 0.88,
        )),
        ('bronze', box(-0.92, -0.72, 0.62, 0.80, -0.12, 0.12)),  # cascabel breech knob
        ('bronze', box(1.22, 1.40, 0.52, 0.92, -0.18, 0.18)),  # flared muzzle ring
    ]
    # Replace vertical wheel placeholders with clean upright axle + wheel blocks
    clean_parts = [p for p in parts if p[0] != 'timber']
    for wx in (-0.32, 0.34):
        for wz in (-0.64, 0.64):
            clean_parts.append(('iron', box(wx - 0.18, wx + 0.18, 0.0, 0.36, wz - 0.08, wz + 0.08)))
    yield from transform_parts(clean_parts, angle=angle, tx=cx, ty=y, tz=cz)


def _adriatic_sea_and_karst_cliff():
    """Adriatic sea surface & rugged terraced Dalmatian karst limestone headland."""
    # Deep Adriatic sea basin around SW/S/W sides
    yield 'water', box(-44.0, 36.0, -5.6, -4.0, -34.0, 34.0)
    # Seafoam shoal rocks around Fort Bokar and the southern cliff foot
    shoals = [
        (-25.5, -18.5, -4.4, -2.5, 4.2, 3.2),
        (-16.0, -22.5, -4.4, -2.1, 5.0, 3.6),
        (-8.0, -20.5, -4.4, -2.3, 4.6, 3.4),
        (3.5, -19.0, -4.4, -2.6, 5.2, 3.2),
        (-26.5, -9.5, -4.4, -2.7, 3.8, 3.5),
    ]
    for sx, sz, sy0, sy1, rx, rz in shoals:
        yield 'bedrock', tapered_quad_prism(
            (sx - rx, sz - rz), (sx + rx, sz - rz), (sx + rx, sz + rz), (sx - rx, sz + rz),
            (sx - rx * 0.65, sz - rz * 0.65), (sx + rx * 0.65, sz - rz * 0.65),
            (sx + rx * 0.65, sz + rz * 0.65), (sx - rx * 0.65, sz + rz * 0.65),
            sy0, sy1,
        )

    # Tiered karst headland supporting the city walls & dry moat
    # Lower submerged-to-cliff karst slab (excludes the western Pile dry moat x in [-26, -13], z > 1)
    yield 'bedrock', tapered_quad_prism(
        (-20.0, -18.5), (27.5, -17.0), (28.5, 25.5), (-13.5, 24.5),
        (-18.5, -16.5), (26.0, -15.2), (27.0, 24.0), (-12.5, 23.2),
        -4.8, -0.4,
    )
    # Upper fortified limestone plateau (y = -0.4 .. 0.0 inside city walls)
    yield 'cliff', box(-12.5, 26.2, -0.4, 0.0, -14.5, 23.5)
    # Seaward cliff spur extending SW under Fort Bokar
    yield 'cliff', tapered_quad_prism(
        (-25.5, -20.5), (-9.5, -19.5), (-9.0, -6.5), (-24.5, -7.0),
        (-24.0, -19.2), (-10.5, -18.2), (-10.0, -7.5), (-23.2, -8.0),
        -4.5, -0.2,
    )
    # Western mainland escarpment beyond the dry moat (supporting Pile Bridge west abutment with dressed retaining quay)
    yield 'cliff', tapered_quad_prism(
        (-36.5, 2.8), (-26.8, 2.8), (-26.8, 18.5), (-36.5, 18.5),
        (-36.0, 3.6), (-27.2, 3.6), (-27.2, 17.8), (-36.0, 17.8),
        -4.5, 4.4,
    )
    yield 'flagstone', box(-35.8, -27.3, 4.4, 4.72, 3.8, 17.6)
    # Dressed limestone quay retaining parapet along the Pile approach plaza
    yield from ashlar_wall((-27.4, 3.8), (-27.4, 17.6), 0.2, 4.65, 1.1, 0.9, course_h=0.68, role='limestone', openings=[(3.4, 8.0, 4.2, 4.7)])
    yield 'coping', box(-35.8, -27.2, 4.72, 5.45, 3.8, 4.22)
    yield 'coping', box(-35.8, -27.2, 4.72, 5.45, 17.18, 17.6)
    # Dry moat floor between mainland escarpment and Pile forewall
    yield 'earth', box(-27.8, -11.8, -3.6, -2.8, 1.5, 23.5)
    # Karst cliff rock ribs along southern sea drop
    for i in range(9):
        rx = -10.0 + i * 4.2
        yield 'bedrock', tapered_quad_prism(
            (rx - 2.4, -18.8), (rx + 2.4, -18.8), (rx + 2.0, -14.2), (rx - 2.0, -14.2),
            (rx - 1.5, -17.0), (rx + 1.5, -17.0), (rx + 1.4, -14.2), (rx - 1.4, -14.2),
            -4.4, -0.2,
        )


def _fort_minceta():
    """Iconic Fort Minčeta: battered circular artillery drum, vaulted casemate ring,
    cantilevered Gothic machicolation crown, recessed upper watch turret & spiral stair."""
    cx, cz = MINCETA_CX, MINCETA_CZ
    # 1. Lower battered artillery drum (y = 0.0 .. 16.4) with radial gun embrasures
    openings = []
    # 7 radially spaced artillery casemate ports at y = 5.4..7.8 and 10.8..13.0
    for k in range(7):
        ang = -0.3 + k * (tau / 7.0)
        openings.append((ang - 0.08, ang + 0.08, 5.4, 7.6))
        openings.append((ang - 0.07, ang + 0.07, 10.8, 12.8))
    # Courtyard entrance portal facing SW toward the city (angle ~ 3.85 rad)
    openings.append((3.65, 4.05, 0.0, 4.0))

    yield from round_tower(
        cx, cz, MINCETA_R_BOT, MINCETA_R_TOP, 0.0, MINCETA_DECK_Y, wall_t=2.45,
        segs=28, course_h=0.68, role='limestone', band_role='trim', band_every=6,
        openings=openings, stringcourse_ys=(4.6, 10.2, 15.2), string_role='trim',
    )

    # 2. Interior vaulted gun casemate floors & central cylindrical stair core
    # Ground floor paving + middle artillery gallery floor (y=5.0) + upper casemate floor (y=10.4)
    yield from floor_disk(cx, cz, 2.5, MINCETA_R_TOP - 2.35, -0.04, 0.18, segs=24, role='flagstone')
    yield from floor_disk(cx, cz, 2.5, MINCETA_R_TOP - 2.35, 4.72, 5.10, segs=24, role='flagstone')
    yield from floor_disk(cx, cz, 2.5, MINCETA_R_TOP - 2.35, 10.02, 10.40, segs=24, role='flagstone')

    # Radial masonry casemate barrel-arch ribs inside both gun tiers (visible in Section & Interior!)
    for tier_y in (5.2, 10.5):
        for k in range(8):
            ang = k * (tau / 8.0)
            ca, sa = cos(ang), sin(ang)
            r0, r1 = 2.6, MINCETA_R_TOP - 2.35
            # Radial stone pier & pointed transverse arch rib supporting the upper vault
            nx, nz = -sa, ca
            yield 'limestone', prism_quad(
                (cx + r0 * ca - 0.28 * nx, cz + r0 * sa - 0.28 * nz),
                (cx + r1 * ca - 0.28 * nx, cz + r1 * sa - 0.28 * nz),
                (cx + r1 * ca + 0.28 * nx, cz + r1 * sa + 0.28 * nz),
                (cx + r0 * ca + 0.28 * nx, cz + r0 * sa + 0.28 * nz),
                tier_y, tier_y + 2.6,
            )
            yield from transform_parts(
                pointed_arch_ring(r1 - r0, 1.9, 0.50, 0.36, n_voussoirs=9, role='rib', key_role='keystone', pointed=False),
                angle=-ang,
                tx=cx + 0.5 * (r0 + r1) * ca,
                ty=tier_y + 2.6,
                tz=cz + 0.5 * (r0 + r1) * sa,
            )
        # Annular vaulted stone ceiling segments spanning between radial piers
        for i in range(16):
            a0, a1 = i * tau / 16.0, (i + 1) * tau / 16.0
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            for s in range(3):
                ra = 2.7 + s * 1.25
                rb = ra + 1.25
                yv = tier_y + 4.35 + (0.28 if s == 1 else 0.0)
                yield 'vault', prism_quad(
                    (cx + ra * ca0, cz + ra * sa0), (cx + ra * ca1, cz + ra * sa1),
                    (cx + rb * ca1, cz + rb * sa1), (cx + rb * ca0, cz + rb * sa0),
                    yv, yv + 0.34,
                )

    # Central helical stone staircase climbing from ground (y=0.2) up to turret top (y=24.0)
    yield from spiral_stair(
        cx, cz, 0.52, 2.45, 0.2, MINCETA_TURRET_TOP_Y - 0.3, n_steps=84,
        turns=4.2, role='stair', newel_role='trim',
    )
    # Cylindrical stair-well enclosure inside main drum
    yield from round_tower(
        cx, cz, 2.75, 2.75, 0.2, MINCETA_DECK_Y, wall_t=0.35,
        segs=16, course_h=0.85, role='trim',
        openings=[(3.6, 4.2, 0.2, 2.8), (3.6, 4.2, 5.1, 7.6), (3.6, 4.2, 10.4, 12.9)],
    )

    # 3. Iconic Cantilevered Gothic-Renaissance Machicolated Crown of Minčeta (y = 16.4)
    yield from round_tower_crown(
        cx, cz, MINCETA_R_TOP, MINCETA_DECK_Y, segs=28,
        corbel_proj=0.88, breast_h=1.05, merlon_h=1.45, parapet_t=0.58,
        role='limestone', cap_role='coping', corbel_role='corbel',
        machicolation=True, deck_role='flagstone', deck_r_inner=5.0,
    )
    # Carved pointed Gothic trefoil arches between every pair of machicolation corbels (Minčeta signature!)
    for i in range(28):
        a = (i + 0.5) * tau / 28.0
        rm = MINCETA_R_TOP + 0.62
        yield from transform_parts(
            pointed_arch_ring(1.9, 0.68, 0.36, 0.24, n_voussoirs=7, role='voussoir', key_role='keystone', pointed=True),
            angle=-(a + pi * 0.5),
            tx=cx + rm * cos(a),
            ty=MINCETA_DECK_Y - 0.72,
            tz=cz + rm * sin(a),
        )

    # 4. Recessed Upper Cylindrical Watch Turret / Belvedere (y = 16.4 .. 24.4)
    yield from round_tower(
        cx, cz, 5.15, 5.0, MINCETA_DECK_Y, MINCETA_TURRET_TOP_Y, wall_t=1.25,
        segs=20, course_h=0.68, role='limestone', band_role='trim', band_every=5,
        openings=[(3.5, 4.1, MINCETA_DECK_Y, MINCETA_DECK_Y + 2.6)]
        + [(k * tau / 6.0 - 0.12, k * tau / 6.0 + 0.12, MINCETA_DECK_Y + 4.0, MINCETA_DECK_Y + 5.8) for k in range(6)],
        stringcourse_ys=(MINCETA_DECK_Y + 3.4, MINCETA_TURRET_TOP_Y - 1.2), string_role='trim',
    )
    yield from round_tower_crown(
        cx, cz, 5.0, MINCETA_TURRET_TOP_Y, segs=20,
        corbel_proj=0.62, breast_h=0.85, merlon_h=1.18, parapet_t=0.48,
        role='limestone', cap_role='coping', corbel_role='corbel',
        machicolation=True, deck_role='flagstone', deck_r_inner=0.4,
    )

    # Central bronze flagstaff & Ragusan St. Blaise banner finial atop Minčeta
    yield 'trim', cylinder_y(1.25, MINCETA_TURRET_TOP_Y, MINCETA_TURRET_TOP_Y + 1.25, cx, cz, sections=12)
    yield 'iron', cylinder_y(0.11, MINCETA_TURRET_TOP_Y + 1.0, MINCETA_TURRET_TOP_Y + 6.4, cx, cz, sections=10)
    yield 'gold', cone_y(0.24, MINCETA_TURRET_TOP_Y + 6.3, 0.55, cx, cz, sections=10)
    yield 'gold', box(cx + 0.10, cx + 2.55, MINCETA_TURRET_TOP_Y + 4.4, MINCETA_TURRET_TOP_Y + 5.85, cz - 0.06, cz + 0.06)

    # Four bronze fortress cannons mounted on Minčeta's main parapet deck
    for ang in (0.35, 1.35, 2.35, 5.55):
        yield from _cannon(cx + 6.7 * cos(ang), MINCETA_DECK_Y + 0.02, cz + 6.7 * sin(ang), -ang)


def _fort_bokar():
    """Iconic Fort Bokar (SW sea casemate bastion) projecting into the Adriatic waves."""
    cx, cz = BOKAR_CX, BOKAR_CZ
    openings = []
    # Lower & upper seaward gun embrasures facing South/West/Northwest
    for ang in (pi * 0.85, pi * 1.15, pi * 1.45, pi * 1.75, pi * 2.02):
        openings.append((ang - 0.11, ang + 0.11, 2.2, 4.4))
        openings.append((ang - 0.10, ang + 0.10, 7.2, 9.4))
    # Rear bridge doorway facing NE (angle ~ 0.65 rad)
    openings.append((0.42, 0.88, 6.2, 9.4))

    yield from round_tower(
        cx, cz, BOKAR_R_BOT, BOKAR_R_TOP, -4.0, BOKAR_DECK_Y, wall_t=2.15,
        segs=24, course_h=0.68, role='limestone', band_role='trim', band_every=5,
        openings=openings, stringcourse_ys=(1.4, 6.4, 11.8), string_role='trim',
    )
    # Interior two-tier stone artillery decks & central circular vault column
    yield from floor_disk(cx, cz, 1.3, BOKAR_R_TOP - 2.05, 1.46, 1.80, segs=20, role='flagstone')
    yield from floor_disk(cx, cz, 1.3, BOKAR_R_TOP - 2.05, 6.44, 6.80, segs=20, role='flagstone')
    yield 'trim', cylinder_y(1.35, -3.5, BOKAR_DECK_Y - 0.2, cx, cz, sections=14)
    # Radial vault ribs inside Bokar's two sea casemate tiers
    for ty in (2.0, 7.0):
        for k in range(6):
            ang = k * tau / 6.0
            ca, sa = cos(ang), sin(ang)
            yield from transform_parts(
                pointed_arch_ring(3.6, 1.8, 0.42, 0.30, n_voussoirs=7, role='rib', key_role='keystone', pointed=False),
                angle=-ang,
                tx=cx + 3.1 * ca,
                ty=ty + 2.4,
                tz=cz + 3.1 * sa,
            )
    # Crenellated gun deck crown with stone cannon embrasures
    yield from round_tower_crown(
        cx, cz, BOKAR_R_TOP, BOKAR_DECK_Y, segs=24,
        corbel_proj=0.45, breast_h=0.95, merlon_h=1.28, parapet_t=0.56,
        role='limestone', cap_role='coping', corbel_role='corbel',
        machicolation=False, deck_role='flagstone', deck_r_inner=0.35,
    )
    # Three bronze sea-defense culverins on Bokar's upper platform
    for ang in (pi * 1.05, pi * 1.48, pi * 1.88):
        yield from _cannon(cx + 4.3 * cos(ang), BOKAR_DECK_Y + 0.02, cz + 4.3 * sin(ang), -ang)

    # Vaulted stone curtain-bridge linking Fort Bokar NE back to the main sea curtain corner (-10.5, -10.5)
    p0 = (-13.2, -9.8)
    p1 = (-9.2, -6.2)
    yield from ashlar_wall(p0, p1, -3.5, 11.4, 3.8, 3.2, course_h=0.70, role='limestone', stringcourse_ys=(4.8, 10.4))
    yield from wall_walk_paving(p0, p1, 11.4, 3.2, role='flagstone')
    yield from crenellated_parapet(p0, p1, 11.4, 3.2, role='limestone', cap_role='coping', inner_parapet=True)


def _curtain_ramparts():
    """Main battered Dalmatian curtain walls + lower outer antemurale forewall around the citadel."""
    # Main high rampart vertices (CCW in XZ so outward normal points OUTWARD!)
    # Starts at SW sea corner (-10.5, -10.5) -> S sea wall -> SE corner (22.0, -10.5)
    # -> E flank -> Fort Minčeta (15.0, 14.0) -> N land wall -> NW Pile Bastion (-10.5, 15.5)
    # -> W Pile Gate wall -> SW sea corner (-10.5, -10.5)
    main_pts = [
        (-10.5, -10.5),
        (22.0, -10.5),
        (23.5, 8.5),
        (15.0, 14.0),
        (-10.5, 15.5),
        (-10.5, -10.5),
    ]
    h_main = 13.8
    for idx in range(len(main_pts) - 1):
        p0, p1 = main_pts[idx], main_pts[idx + 1]
        # Skip overlap deep inside Minčeta drum by trimming segments adjacent to (15, 14)
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        L = hypot(dx, dz)
        ux, uz = dx / L, dz / L
        s0, s1 = 0.0, L
        if idx == 2:  # ending at Minčeta
            s1 = max(2.0, L - 8.2)
        elif idx == 3:  # starting at Minčeta
            s0 = 8.2
        q0 = (p0[0] + ux * s0, p0[1] + uz * s0)
        q1 = (p0[0] + ux * s1, p0[1] + uz * s1)

        openings = []
        if idx == 4:
            # West curtain wall runs from (-10.5, 15.5) to (-10.5, -10.5): Pile Gate portal at z = PILE_Z (9.5)
            # s along segment = 15.5 - z -> s_gate = 6.0
            openings.append((4.1, 7.9, 0.0, 5.8))
            # Casemate embrasures along West wall
            for sg in (12.5, 17.5, 22.0):
                openings.append((sg - 0.55, sg + 0.55, 6.2, 8.4))
        elif idx == 0:
            # South sea wall casemate gun ports overlooking the Adriatic
            for sg in (5.0, 11.5, 18.0, 24.5):
                openings.append((sg - 0.65, sg + 0.65, 5.8, 8.2))
        elif idx == 3:
            # North land curtain between Minčeta and Pile Bastion
            for sg in (4.5, 9.5, 14.0):
                openings.append((sg - 0.60, sg + 0.60, 6.4, 8.6))

        yield from ashlar_wall(
            q0, q1, 0.0, h_main, 4.0, 3.0, course_h=0.68, block_len=1.75,
            role='limestone', band_role='trim', band_every=6,
            openings=openings, stringcourse_ys=(5.2, 12.6), string_role='trim',
        )
        yield from wall_walk_paving(q0, q1, h_main, 3.0, role='flagstone')
        yield from crenellated_parapet(
            q0, q1, h_main, 3.0, breast_h=0.95, merlon_w=1.45, embrasure_w=0.75, merlon_h=1.35,
            role='limestone', cap_role='coping', corbel_role='corbel',
            machicolation=(idx in (3, 4)), inner_parapet=True,
        )

    # Corner polygonal/round flanking bastions at SE (22.0, -10.5), E (23.5, 8.5), NW Pile Bastion (-10.5, 15.5)
    for bx, bz, rb, rt, bh in (
        (22.0, -10.5, 5.2, 4.6, 15.2),
        (23.5, 8.5, 4.8, 4.3, 15.0),
        (-10.5, 15.5, 5.6, 5.0, 15.6),
    ):
        yield from round_tower(
            bx, bz, rb, rt, -0.4, bh, wall_t=1.6, segs=18, course_h=0.70,
            role='limestone', stringcourse_ys=(5.2, 13.8),
        )
        yield from round_tower_crown(
            bx, bz, rt, bh, segs=18, machicolation=True,
            role='limestone', cap_role='coping', corbel_role='corbel', deck_role='flagstone',
        )

    # Outer Lower Antemurale Forewall along the West & North landward fronts (separated by outer lists/zwinger!)
    ante_pts = [
        (22.0, 21.8),
        (-14.6, 21.8),
        (-14.6, -4.5),
    ]
    for idx in range(len(ante_pts) - 1):
        p0, p1 = ante_pts[idx], ante_pts[idx + 1]
        openings = []
        if idx == 1:
            # West forewall runs from z=21.8 down to z=-4.5; Pile Gate outer arch at z=PILE_Z (9.5) => s = 12.3
            openings.append((10.3, 14.3, -2.5, 8.2))
        yield from ashlar_wall(
            p0, p1, -3.2, 7.6, 3.2, 2.2, course_h=0.68, block_len=1.70,
            role='limestone', openings=openings, stringcourse_ys=(6.4,), string_role='trim',
        )
        yield from wall_walk_paving(p0, p1, 7.6, 2.2, role='flagstone')
        yield from crenellated_parapet(
            p0, p1, 7.6, 2.2, breast_h=0.80, merlon_w=1.30, embrasure_w=0.68, merlon_h=1.10,
            role='limestone', cap_role='coping', loopholes=True,
        )

    # Vaulted garrison casemate arcade backing the South sea curtain inside the city (visible in Section & Interior)
    for b in range(5):
        bx = -5.0 + b * 4.8
        yield from transform_parts(
            barrel_vault(4.0, 4.1, 2.4, 0.32, bays=2, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
            tx=bx, ty=3.6, tz=-9.2,
        )
        # Massive stone piers separating casemate bays
        yield 'limestone', box(bx - 2.45, bx - 2.00, 0.0, 6.4, -9.2, -5.2)
    yield 'limestone', box(16.6, 17.05, 0.0, 6.4, -9.2, -5.2)
    # Rampart stone stair climbing from courtyard up to the South wall-walk
    for st in range(18):
        sy = 0.2 + st * 0.42
        sx = 17.5 - st * 0.45
        yield 'stair', box(sx - 0.50, sx + 0.05, sy - 0.35, sy, -5.0, -3.4)


def _pile_gate_and_stone_viaduct():
    """Iconic Pile Gate (`Vrata od Pila`): multi-arch limestone viaduct over the dry moat,
    working timber drawbridge with iron hoist chains, Gothic outer portal & vaulted bent barbican."""
    z0, z1 = PILE_Z - 2.3, PILE_Z + 2.3
    # 1. Three-arch limestone viaduct bridge from mainland (x = -28.0) to drawbridge gap (x = -17.6)
    pier_xs = (-27.8, -24.4, -21.0, -17.6)
    for px in pier_xs:
        yield 'limestone', tapered_quad_prism(
            (px - 0.72, z0 - 0.18), (px + 0.72, z0 - 0.18), (px + 0.72, z1 + 0.18), (px - 0.72, z1 + 0.18),
            (px - 0.56, z0), (px + 0.56, z0), (px + 0.56, z1), (px - 0.56, z1),
            -3.4, BRIDGE_Y - 1.5,
        )
    for k in range(len(pier_xs) - 1):
        midx = 0.5 * (pier_xs[k] + pier_xs[k + 1])
        span = pier_xs[k + 1] - pier_xs[k] - 1.12
        yield from transform_parts(
            pointed_arch_ring(span, 1.35, z1 - z0, 0.44, n_voussoirs=9, role='voussoir', key_role='keystone', pointed=False),
            tx=midx, ty=BRIDGE_Y - 1.55, tz=PILE_Z,
        )
        # Spandrel ashlar masonry above arch haunches up to bridge deck
        yield 'limestone', box(pier_xs[k] + 0.2, pier_xs[k + 1] - 0.2, BRIDGE_Y - 0.45, BRIDGE_Y, z0, z1)
    # Bridge flagstone paving & stone side parapets with coping
    yield 'flagstone', box(BRIDGE_X0, -17.3, BRIDGE_Y, BRIDGE_Y + 0.18, z0 + 0.35, z1 - 0.35)
    for zs in (z0, z1 - 0.38):
        yield 'limestone', box(BRIDGE_X0, -17.3, BRIDGE_Y, BRIDGE_Y + 1.18, zs, zs + 0.38)
        yield 'coping', box(BRIDGE_X0 - 0.05, -17.25, BRIDGE_Y + 1.18, BRIDGE_Y + 1.34, zs - 0.05, zs + 0.43)

    # 2. Timber Drawbridge spanning the final moat chasm (x = -17.4 .. -13.2) with oak planks & iron chains
    n_planks = 12
    dx_p = (-13.2 - (-17.4)) / n_planks
    for i in range(n_planks):
        px0 = -17.4 + i * dx_p
        yield 'oak', box(px0 + 0.02, px0 + dx_p - 0.02, BRIDGE_Y - 0.16, BRIDGE_Y + 0.06, z0 + 0.48, z1 - 0.48)
    for zs in (z0 + 0.55, z1 - 0.75):
        yield 'timber', box(-17.4, -13.2, BRIDGE_Y - 0.42, BRIDGE_Y - 0.16, zs, zs + 0.20)
        # Diagonal iron hoist chains up to the outer Pile Gatehouse slots
        for s in range(7):
            t0, t1 = s / 7.0, (s + 1) / 7.0
            cx0 = -16.8 + t0 * 2.5
            cx1 = -16.8 + t1 * 2.5
            cy0 = BRIDGE_Y + 0.12 + t0 * 4.1
            cy1 = BRIDGE_Y + 0.12 + t1 * 4.1
            yield 'iron', tapered_quad_prism(
                (cx0 - 0.07, zs + 0.04), (cx0 + 0.07, zs + 0.04), (cx0 + 0.07, zs + 0.16), (cx0 - 0.07, zs + 0.16),
                (cx1 - 0.07, zs + 0.04), (cx1 + 0.07, zs + 0.04), (cx1 + 0.07, zs + 0.16), (cx1 - 0.07, zs + 0.16),
                cy0, cy1,
            )

    # 3. Outer Renaissance Pile Gatehouse Tower (straddling antemurale at x = -14.6, z = PILE_Z)
    gx0, gx1 = -15.8, -12.6
    gz0, gz1 = PILE_Z - 3.6, PILE_Z + 3.6
    # Flanking piers leaving clear arched portal (z in [PILE_Z - 1.9, PILE_Z + 1.9], y in [4.5, 8.6])
    yield 'limestone', box(gx0, gx1, -3.2, 11.4, gz0, PILE_Z - 1.9)
    yield 'limestone', box(gx0, gx1, -3.2, 11.4, PILE_Z + 1.9, gz1)
    yield 'limestone', box(gx0, gx1, -3.2, BRIDGE_Y, PILE_Z - 1.9, PILE_Z + 1.9)  # solid threshold podium
    yield 'limestone', box(gx0, gx1, 8.5, 11.4, PILE_Z - 1.9, PILE_Z + 1.9)  # spandrel attic
    # Renaissance moulded cornice & St. Blaise limestone niche above the outer arch
    yield 'trim', box(gx0 - 0.25, gx1 + 0.18, 11.2, 11.65, gz0 - 0.22, gz1 + 0.22)
    yield 'trim', box(gx0 - 0.22, gx0 + 0.25, 9.2, 11.0, PILE_Z - 0.65, PILE_Z + 0.65)
    yield 'gold', cylinder_y(0.28, 9.35, 10.65, gx0 - 0.15, PILE_Z, sections=10)  # St. Blaise statue
    # Pointed/semi-circular outer gate arch voussoirs facing West (-X)
    yield from transform_parts(
        pointed_arch_ring(3.8, 1.9, 1.2, 0.45, n_voussoirs=11, role='voussoir', key_role='keystone', pointed=False),
        angle=pi * 0.5, tx=gx0 + 0.45, ty=6.6, tz=PILE_Z,
    )
    # Vaulted barbican tunnel descending from outer gate (y=4.6) to inner Pile Gate (y=0.2)
    yield from transform_parts(
        barrel_vault(4.4, 3.6, 1.85, 0.34, bays=3, n_voussoirs=9, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
        angle=-pi * 0.5, tx=-13.2, ty=6.4, tz=PILE_Z,
    )
    # Stepped limestone descent stairs inside the barbican passage down to the Stradun courtyard
    for st in range(12):
        sx0 = -13.2 + st * 0.36
        sy = BRIDGE_Y - st * 0.36
        yield 'stair', box(sx0, sx0 + 0.40, 0.0, max(0.25, sy), PILE_Z - 1.75, PILE_Z + 1.75)

    # Inner Gothic Pile Gate Arch set into the main West Curtain (x = -10.5, z = PILE_Z)
    yield from transform_parts(
        pointed_arch_ring(3.8, 2.2, 3.4, 0.48, n_voussoirs=11, role='voussoir', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=PILE_GATE_X, ty=3.6, tz=PILE_Z,
    )


def _ragusan_old_town_and_onofrio_fountain():
    """Inner Dubrovnik Stradun courtyard: Onofrio's Great 16-sided Domed Fountain
    & terracotta-roofed limestone Dalmatian palaces with vaulted cloister arcade."""
    # Polished white limestone Stradun courtyard flagstones (raised +0.08m above cliff y=0 to avoid Z-fighting!)
    for ix in range(-9, 19, 4):
        for iz in range(-4, 13, 4):
            if hypot(ix - MINCETA_CX, iz - MINCETA_CZ) < 11.2:
                continue
            yield 'flagstone', box(ix, min(19.5, ix + 3.92), -0.06, 0.08, iz, min(13.2, iz + 3.92))

    # 1. Onofrio's Great Fountain (`Velika Onofrijeva česma`, 1438) — 16-sided domed stone pavilion
    fx, fz, fr = ONOFRIO_CX, ONOFRIO_CZ, ONOFRIO_R
    # Stepped circular limestone podium & water trough basin
    yield from floor_disk(fx, fz, 0.05, fr + 1.15, 0.04, 0.32, segs=16, role='trim')
    yield from floor_disk(fx, fz, 0.05, fr + 0.65, 0.32, 0.64, segs=16, role='trim')
    # 16-sided carved limestone drum with blind arcades & bronze spout masks
    yield from round_tower(
        fx, fz, fr, fr, 0.64, 4.1, wall_t=0.65, segs=16, course_h=0.68,
        role='limestone', stringcourse_ys=(1.5, 3.85), string_role='trim',
    )
    for k in range(16):
        a = (k + 0.5) * tau / 16.0
        # Carved water spout boss + pilaster colonnette
        yield 'bronze', box(
            fx + (fr + 0.04) * cos(a) - 0.10, fx + (fr + 0.04) * cos(a) + 0.10,
            1.45, 1.72,
            fz + (fr + 0.04) * sin(a) - 0.10, fz + (fr + 0.04) * sin(a) + 0.10,
        )
        ap = k * tau / 16.0
        yield 'trim', cylinder_y(0.14, 0.64, 3.95, fx + (fr + 0.08) * cos(ap), fz + (fr + 0.08) * sin(ap), sections=8)
    # Iconic hemispherical stone ribbed cupola dome + lantern finial (terracotta-warm Dalmatian dome)
    dome_tiers = 8
    for j in range(dome_tiers):
        th0 = (j / dome_tiers) * (pi * 0.48)
        th1 = ((j + 1) / dome_tiers) * (pi * 0.48)
        r0, r1 = fr * 0.96 * cos(th0), max(0.35, fr * 0.96 * cos(th1))
        y0, y1 = 4.1 + fr * 0.85 * sin(th0), 4.1 + fr * 0.85 * sin(th1)
        for i in range(16):
            a0, a1 = i * tau / 16.0, (i + 1) * tau / 16.0
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            ri0, ri1 = max(0.15, r0 - 0.22), max(0.12, r1 - 0.22)
            yield 'terracotta', tapered_quad_prism(
                (fx + ri0 * ca0, fz + ri0 * sa0), (fx + ri0 * ca1, fz + ri0 * sa1),
                (fx + r0 * ca1, fz + r0 * sa1), (fx + r0 * ca0, fz + r0 * sa0),
                (fx + ri1 * ca0, fz + ri1 * sa0), (fx + ri1 * ca1, fz + ri1 * sa1),
                (fx + r1 * ca1, fz + r1 * sa1), (fx + r1 * ca0, fz + r1 * sa0),
                y0, y1 + 0.03,
            )
    yield 'trim', cylinder_y(0.62, 7.55, 8.65, fx, fz, sections=10)
    yield 'copper', cone_y(0.72, 8.65, 1.15, fx, fz, sections=10)
    # Shimmering circular fountain pool ring around the base
    yield from floor_disk(fx, fz, fr - 0.05, fr + 0.56, 0.68, 0.82, segs=16, role='water')

    # 2. Franciscan Cloister, Bell Tower & Stradun Limestone Palace Row (rising gracefully in terracotta above the walls!)
    palaces = [
        # (x0, x1, z0, z1, h_wall, ridge_h, n_windows)
        (11.2, 19.6, -4.4, 4.2, 11.4, 3.4, 4),   # Eastern 3-storey Ragusan Rector's Palace Annex
        (-6.8, 2.2, 4.4, 11.8, 11.0, 3.3, 4),    # Northern Stradun Franciscan Monastery Wing
        (-6.8, -1.0, -4.6, 2.4, 9.6, 2.9, 3),    # Western Guardhouse / Armoury
    ]
    for px0, px1, pz0, pz1, ph, rh, nw in palaces:
        # Four coursed limestone exterior walls with two upper storeys of arched windows
        w_len_x = px1 - px0
        win_x = (
            [(w_len_x * (k + 0.35) / nw, w_len_x * (k + 0.65) / nw, 4.2, 6.4) for k in range(nw)]
            + [(w_len_x * (k + 0.35) / nw, w_len_x * (k + 0.65) / nw, 7.6, 9.6) for k in range(nw) if ph > 10.2]
        )
        # Ground-floor Renaissance loggia arches on front facade
        arc_x = [(w_len_x * (k + 0.18) / nw, w_len_x * (k + 0.82) / nw, 0.2, 3.2) for k in range(nw)]
        segs = [
            ((px0, pz0), (px1, pz0), win_x + arc_x),
            ((px1, pz0), (px1, pz1), []),
            ((px1, pz1), (px0, pz1), win_x),
            ((px0, pz1), (px0, pz0), []),
        ]
        for q0, q1, ops in segs:
            yield from ashlar_wall(
                q0, q1, 0.08, ph, 0.65, 0.62, course_h=0.66, block_len=1.50,
                role='limestone', openings=ops, stringcourse_ys=(3.7, 7.1, ph - 0.25), string_role='trim',
            )
        # Front arcade voussoir arches & upper floor slabs
        for k in range(nw):
            ax = px0 + w_len_x * (k + 0.5) / nw
            span = w_len_x * 0.62 / nw
            yield from transform_parts(
                pointed_arch_ring(span, 0.85, 0.70, 0.26, n_voussoirs=7, role='voussoir', key_role='keystone', pointed=False),
                tx=ax, ty=2.5, tz=pz0,
            )
            # Venetian green-painted shutters flanking upper windows
            for wy0, wy1 in ((4.2, 6.4), (7.6, 9.6)):
                if wy1 > ph - 0.5:
                    continue
                for sx_off in (-span * 0.36, span * 0.36):
                    yield 'copper', box(ax + sx_off - 0.14, ax + sx_off + 0.14, wy0, wy1, pz0 - 0.42, pz0 - 0.30)
        yield 'flagstone', box(px0 + 0.3, px1 - 0.3, 3.55, 3.85, pz0 + 0.3, pz1 - 0.3)
        if ph > 10.2:
            yield 'flagstone', box(px0 + 0.3, px1 - 0.3, 6.95, 7.25, pz0 + 0.3, pz1 - 0.3)
        # Quadripartite rib-vaulted ground loggia inside the Eastern & Northern Ragusan Palaces
        if px0 > 10.0:
            for k in range(2):
                yield from transform_parts(
                    rib_vault_bay(3.4, 3.4, 2.3, 1.25, role='vault', rib_role='rib', boss_role='keystone'),
                    tx=px0 + 1.9 + k * 3.8, ty=0.0, tz=0.0,
                )
        # Signature bright Dalmatian terracotta barrel-tile hipped roof!
        yield from _terracotta_hip_roof(px0, px1, pz0, pz1, ph, rh)

    # 3. Slender Dalmatian Franciscan Bell Tower (Campanile) rising beside Stradun & Onofrio's Fountain
    bx, bz = 3.2, 8.2
    hw = 1.85
    b_segs = [
        ((bx - hw, bz - hw), (bx + hw, bz - hw)),
        ((bx + hw, bz - hw), (bx + hw, bz + hw)),
        ((bx + hw, bz + hw), (bx - hw, bz + hw)),
        ((bx - hw, bz + hw), (bx - hw, bz - hw)),
    ]
    for q0, q1 in b_segs:
        yield from ashlar_wall(
            q0, q1, 0.08, 17.2, 0.55, 0.50, course_h=0.68, block_len=1.2,
            role='limestone', openings=[(1.15, 2.55, 14.0, 16.4)], stringcourse_ys=(7.2, 13.6, 17.0), string_role='trim',
        )
    # Octagonal cupola & copper finial atop the Franciscan Campanile
    yield from _terracotta_hip_roof(bx - hw, bx + hw, bz - hw, bz + hw, 17.2, 3.2, overhang=0.25)
    yield 'gold', cylinder_y(0.08, 20.3, 21.8, bx, bz, sections=8)


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Dubrovnik Citadel."""
    yield from _adriatic_sea_and_karst_cliff()
    yield from _fort_minceta()
    yield from _fort_bokar()
    yield from _curtain_ramparts()
    yield from _pile_gate_and_stone_viaduct()
    yield from _ragusan_old_town_and_onofrio_fountain()
