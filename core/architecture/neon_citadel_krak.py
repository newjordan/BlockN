"""Krak des Chevaliers — Concentric Crusader Hill-Fortress (Knights Hospitaller).

Architectural layout (Y-up metres, centered at origin):
- Stepped basalt hilltop bedrock spur (y = -5.5..0.0)
- Outer concentric curtain ring (~62m x 52m) with 10 projecting semicircular/round
  bastion towers, battered lower plinth, crenellations, and eastern bent-entry gate
- Flooded southern Birket moat reservoir (y = 0.0..1.4) crossed by a 5-arch
  vaulted stone aqueduct feeding the inner citadel
- Inner citadel anchored on a monumental battered limestone talus ("The Mountain",
  y = 0.0..10.2) with 3 huge southern round donjon towers and 4 northern/eastern towers
- Subterranean vaulted garrison stables & cistern beneath the inner esplanade (y = 0.2..5.4)
- Upper inner courtyard (y = 6.0) with the 7-bay Gothic Great Hall & pierced traceried
  loggia on the west and barrel-vaulted Crusader Chapel on the east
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
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Outer curtain ring polygon (increasing theta around origin => outward normal points out)
OUTER_PTS = [
    (28.0, 0.0),
    (25.5, 16.0),
    (12.5, 25.5),
    (-11.0, 26.0),
    (-25.5, 17.5),
    (-30.5, 1.5),
    (-27.0, -16.5),
    (-14.0, -25.5),
    (11.5, -25.5),
    (26.0, -15.5),
]

# Inner concentric citadel polygon (elevated on the great talus, tighter to the north/south)
INNER_PTS = [
    (17.5, -1.0),
    (15.5, 11.5),
    (6.5, 17.0),
    (-7.5, 17.0),
    (-16.5, 11.0),
    (-18.5, -1.0),
    (-16.0, -13.5),
    (-6.0, -17.0),
    (6.5, -16.5),
    (16.0, -12.5),
]

# Three monumental southern inner keep towers (indices 6, 7, 8 + corner 9) and northern inner towers
INNER_TOWERS = [
    # (cx, cz, r_bot, r_top, y_top, is_donjon)
    (-16.0, -13.5, 6.2, 4.7, 24.5, True),   # SW Tower of the Master (Great Keep)
    (0.2, -17.5, 6.5, 5.0, 26.2, True),     # South-Central Tower (Warden's Keep)
    (15.8, -12.8, 5.8, 4.4, 23.6, True),    # SE Tower of the Sultan
    (17.5, 0.0, 4.3, 3.6, 20.5, False),     # East Guard Tower
    (15.2, 11.5, 4.6, 3.8, 21.0, False),    # NE Chapel Bastion
    (-7.5, 17.0, 4.4, 3.7, 20.8, False),    # North Gate Tower
    (-16.5, 11.0, 4.6, 3.8, 21.2, False),   # NW Hall Tower
]

# Aqueduct pier positions bridging the southern Birket moat (x = -4.5, z = -25.2 -> -17.0)
AQUEDUCT_X = -4.8
AQUEDUCT_Z_SOUTH = -25.0
AQUEDUCT_Z_NORTH = -16.6
AQUEDUCT_ARCH_SPAN = 1.85
AQUEDUCT_N_ARCHES = 4

# Great Hall & Gothic Loggia (west side of inner courtyard, y = 6.0)
HALL_X0 = -14.2
HALL_X1 = -6.4
HALL_Z0 = -9.5
HALL_Z1 = 11.5
LOGGIA_BAYS = 7


def _bedrock_plinth():
    """Stepped basalt hilltop spur supporting outer ward and sloped outer embankment."""
    # Three stepped polygonal basalt skirts
    for tier, (scale, y0, y1) in enumerate([(1.20, -5.4, -3.4), (1.11, -3.4, -1.6), (1.03, -1.6, 0.0)]):
        n = len(OUTER_PTS)
        for i in range(n):
            p0 = np.array(OUTER_PTS[i]) * scale
            p1 = np.array(OUTER_PTS[(i + 1) % n]) * scale
            # Subdivide skirt radially into 3 facets so bedrock reads as quarried basalt ledges
            in0 = np.array(OUTER_PTS[i]) * (scale - 0.14)
            in1 = np.array(OUTER_PTS[(i + 1) % n]) * (scale - 0.14)
            yield 'bedrock', tapered_quad_prism(
                in0, in1, p1 * 1.04, p0 * 1.04,
                in0, in1, p1, p0,
                y0, y1,
            )
    # Central solid bedrock plateau under the whole fortress
    n = len(OUTER_PTS)
    for i in range(n):
        p0 = OUTER_PTS[i]
        p1 = OUTER_PTS[(i + 1) % n]
        yield 'bedrock', prism_quad((0.0, 0.0), (0.01, 0.01), p1, p0, -5.4, 0.0)


def _outer_curtain():
    """Outer concentric curtain wall, 10 projecting bastion towers, eastern bent gate & moat."""
    n = len(OUTER_PTS)
    for i in range(n):
        p0 = OUTER_PTS[i]
        p1 = OUTER_PTS[(i + 1) % n]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Eastern entrance gate on segment 9 (from (26,-15.5) to (28,0))
        openings = []
        if i == 9:
            mid = 0.5 * L
            openings = [(mid - 1.9, mid + 1.9, 0.0, 4.6)]
        # Lower battered talus plinth (y = 0..2.5)
        yield from ashlar_wall(
            p0, p1, 0.0, 2.5, thick_bot=3.1, thick_top=2.2,
            course_h=0.68, block_len=1.85, role='talus', openings=openings,
        )
        # Main vertical outer curtain (lower than inner citadel so great talus & Birket shine!)
        outer_h = 7.4 if i in (6, 7, 8) else 8.4
        yield from ashlar_wall(
            p0, p1, 2.5, outer_h, thick_bot=2.2, thick_top=2.0,
            course_h=0.72, block_len=1.80, role='ashlar',
            openings=openings, stringcourse_ys=(outer_h - 0.35,),
        )
        yield from wall_walk_paving(p0, p1, outer_h, 2.0)
        yield from crenellated_parapet(
            p0, p1, outer_h, 2.0, breast_h=0.75, merlon_w=1.25, embrasure_w=0.72,
            merlon_h=1.10, machicolation=(i in (7, 8, 9)), corbel_proj=0.46,
        )
        if i == 9:
            # Pointed Crusader gate arch + projecting box machicolation (bretèche) over entry
            mid = 0.5 * L
            arch = list(pointed_arch_ring(3.8, 2.1, 2.5, 0.42, n_voussoirs=11))
            yield from place_on_segment(
                transform_parts(arch, tx=mid, ty=2.5), p0, p1, 0.0,
            )
            # Stone approach ramp outside east gate
            ramp = [
                ('flagstone', box(mid - 2.2, mid + 2.2, -0.3, 0.15, 0.8, 6.2)),
                ('ashlar', box(mid - 2.6, mid - 2.15, -1.6, 1.0, 0.8, 6.2)),
                ('ashlar', box(mid + 2.15, mid + 2.6, -1.6, 1.0, 0.8, 6.2)),
            ]
            yield from place_on_segment(ramp, p0, p1, 0.0)

    # 10 projecting outer bastion towers at polygon vertices
    for idx, (cx, cz) in enumerate(OUTER_PTS):
        r_bot = 4.1 if idx in (7, 8, 9) else 3.6
        r_top = 3.4 if idx in (7, 8, 9) else 3.0
        y_top = 10.6 if idx in (7, 8, 9) else 10.2
        # Arrow-slit openings facing outward
        ang_out = atan2(cz, cx)
        slits = [
            (ang_out + da - 0.08, ang_out + da + 0.08, 4.4, 6.6)
            for da in (-0.85, 0.0, 0.85)
        ] + [
            (ang_out + da - 0.08, ang_out + da + 0.08, 8.2, 10.2)
            for da in (-0.65, 0.65)
        ]
        # Base battered skirt
        yield from round_tower(
            cx, cz, r_bot, r_top, 0.0, 3.2, wall_t=1.05,
            segs=16, course_h=0.80, role='talus',
        )
        # Upper bastion drum
        yield from round_tower(
            cx, cz, r_top, r_top, 3.2, y_top, wall_t=0.95,
            segs=16, course_h=0.78, role='ashlar', openings=slits,
            stringcourse_ys=(y_top - 0.5,),
        )
        yield from floor_disk(cx, cz, 0.4, r_top - 0.85, 6.8, 7.1, segs=12, role='flagstone')
        yield from round_tower_crown(
            cx, cz, r_top, y_top, segs=16, corbel_proj=0.45,
            machicolation=(idx in (7, 8, 9, 0)),
        )


def _birket_moat_and_aqueduct():
    """Flooded southern Birket water reservoir & vaulted 4-arch Crusader stone aqueduct."""
    # Southern moat basin between inner talus (z ~ -16..-18) and outer curtain (z ~ -24.5)
    # Recessed water sheet spanning x in [-22, 20], z in [-24.5, -16.8]
    for ix in range(8):
        x0 = -20.5 + ix * 5.0
        x1 = x0 + 5.0
        yield 'moat', box(x0, x1, 0.05, 0.85, -24.2, -17.2)
    # Western extension of Birket moat
    for iz in range(4):
        z0 = -17.2 + iz * 4.0
        yield 'moat', box(-26.8, -19.0, 0.05, 0.85, z0, z0 + 4.0)
    # Retaining stone weir walls bordering the Birket reservoir
    yield from ashlar_wall((-21.0, -24.2), (19.5, -24.2), 0.0, 1.55, 0.85, role='darkstone', course_h=0.52, block_len=1.8)
    yield from ashlar_wall((-21.0, -17.2), (19.5, -17.2), 0.0, 1.45, 0.85, role='darkstone', course_h=0.52, block_len=1.8)

    # Vaulted Stone Aqueduct bridging south-to-north across the Birket into the inner talus
    ax = AQUEDUCT_X
    z_start = AQUEDUCT_Z_SOUTH
    z_end = AQUEDUCT_Z_NORTH
    span_z = (z_end - z_start) / AQUEDUCT_N_ARCHES  # ~2.1 m per bay
    pier_w = 0.52
    arch_span = span_z - pier_w
    deck_y = 6.2
    spring_y = 3.8
    aq_w = 1.45

    for k in range(AQUEDUCT_N_ARCHES + 1):
        pz = z_start + k * span_z
        # Cutwater pier standing in the moat water
        yield 'ashlar', box(ax - aq_w * 0.55, ax + aq_w * 0.55, 0.0, 1.35, pz - pier_w * 0.65, pz + pier_w * 0.65)
        yield 'ashlar', box(ax - aq_w * 0.5, ax + aq_w * 0.5, 1.35, spring_y, pz - pier_w * 0.5, pz + pier_w * 0.5)
        yield 'trim', box(ax - aq_w * 0.58, ax + aq_w * 0.58, spring_y - 0.18, spring_y + 0.08, pz - pier_w * 0.62, pz + pier_w * 0.62)
        if k < AQUEDUCT_N_ARCHES:
            zc = pz + 0.5 * span_z
            # Pointed aqueduct arch oriented along Z (rotate local X-arch by 90 deg around Y)
            arch = list(pointed_arch_ring(arch_span, 1.45, aq_w, 0.34, n_voussoirs=9))
            yield from transform_parts(arch, angle=pi * 0.5, tx=ax, ty=spring_y, tz=zc)
            # Spandrel masonry filling above arch up to water channel bed
            yield 'ashlar', box(ax - aq_w * 0.5, ax + aq_w * 0.5, spring_y + 1.45, deck_y, pz + pier_w * 0.25, pz + span_z - pier_w * 0.25)
            # Open stone water channel trough + flowing blue water ribbon atop the aqueduct!
            yield 'coping', box(ax - aq_w * 0.52, ax - aq_w * 0.28, deck_y, deck_y + 0.62, pz, pz + span_z)
            yield 'coping', box(ax + aq_w * 0.28, ax + aq_w * 0.52, deck_y, deck_y + 0.62, pz, pz + span_z)
            yield 'water', box(ax - aq_w * 0.28, ax + aq_w * 0.28, deck_y, deck_y + 0.32, pz, pz + span_z)


def _inner_citadel_and_talus():
    """Massive battered limestone glacis/talus ("The Mountain"), inner curtain walls, and 7 inner towers."""
    n = len(INNER_PTS)
    for i in range(n):
        p0 = INNER_PTS[i]
        p1 = INNER_PTS[(i + 1) % n]
        # Southern & western faces have the immense steep battered talus ("The Mountain")
        heavy_talus = i in (5, 6, 7, 8)
        talus_h = 10.2 if heavy_talus else 6.8
        t_bot = 5.6 if heavy_talus else 3.6
        t_top = 2.6 if heavy_talus else 2.2
        yield from ashlar_wall(
            p0, p1, 0.0, talus_h, thick_bot=t_bot, thick_top=t_top,
            course_h=0.72, block_len=1.75, role='talus', batter_outer_only=True,
            stringcourse_ys=(talus_h,),
        )
        # Upper inner curtain wall rising to y = 17.6
        y_top = 18.2 if heavy_talus else 16.8
        yield from ashlar_wall(
            p0, p1, talus_h, y_top, thick_bot=t_top, thick_top=2.2,
            course_h=0.74, block_len=1.70, role='ashlar',
            stringcourse_ys=(y_top - 0.5,),
        )
        yield from wall_walk_paving(p0, p1, y_top, 2.2)
        yield from crenellated_parapet(
            p0, p1, y_top, 2.2, breast_h=0.90, merlon_w=1.30, embrasure_w=0.72,
            merlon_h=1.35, machicolation=True, corbel_proj=0.52, inner_parapet=True,
        )

    # 7 monumental inner towers (3 massive southern keeps + 4 flankers)
    for idx, (cx, cz, r_bot, r_top, y_top, is_donjon) in enumerate(INNER_TOWERS):
        talus_h = 10.2 if is_donjon else 6.8
        segs = 20 if is_donjon else 16
        # Massive battered conical-drum base welded into the talus
        yield from round_tower(
            cx, cz, r_bot, r_top, 0.0, talus_h, wall_t=1.45 if is_donjon else 1.15,
            segs=segs, course_h=0.78, role='talus',
        )
        # Arrow-slits and upper chamber windows
        ang_out = atan2(cz, cx)
        openings = []
        for level_y in (talus_h + 2.0, talus_h + 6.5, y_top - 4.0):
            if level_y + 1.8 < y_top - 1.2:
                for k in range(5 if is_donjon else 4):
                    a = ang_out + (k - 2) * 0.72
                    openings.append((a - 0.09, a + 0.09, level_y, level_y + 1.9))
        # Vertical drum shaft
        yield from round_tower(
            cx, cz, r_top, r_top, talus_h, y_top, wall_t=1.25 if is_donjon else 1.05,
            segs=segs, course_h=0.76, role='ashlar', openings=openings,
            stringcourse_ys=(talus_h + 0.15, y_top - 0.6),
        )
        # Interior masonry floors & spiral staircase inside the great southern keeps
        r_in = r_top - (1.25 if is_donjon else 1.05)
        for fy in (6.0, 11.4, 16.8):
            if fy < y_top - 2.0:
                yield from floor_disk(cx, cz, 0.9 if is_donjon else 0.35, r_in + 0.08, fy - 0.32, fy, segs=12, role='flagstone')
        if is_donjon:
            # Internal helical vis stair climbing from courtyard level to fighting deck
            yield from spiral_stair(
                cx + r_in * 0.45, cz, 0.32, 1.35, 6.0, y_top - 0.4,
                n_steps=44, turns=2.5, role='stair', newel_role='limestone',
            )
            # Crowned turret watch-box on the great central keep
            if idx == 1:
                yield from round_tower(cx, cz, 2.3, 2.3, y_top, y_top + 3.4, 0.55, segs=12, course_h=0.68, role='limestone')
                yield from round_tower_crown(cx, cz, 2.3, y_top + 3.4, segs=12, corbel_proj=0.32, machicolation=False)
        yield from round_tower_crown(
            cx, cz, r_top, y_top, segs=segs, corbel_proj=0.58 if is_donjon else 0.48,
            breast_h=0.92, merlon_h=1.35, machicolation=True,
            deck_r_inner=1.2 if idx == 1 else 0.0,
        )


def _subterranean_vaults_and_esplanade():
    """Subterranean vaulted garrison stables, cistern, and upper inner courtyard esplanade (y = 6.0)."""
    # Three parallel subterranean pointed barrel-vaulted halls running north-south beneath the courtyard
    # Spanning x in [-13.5, 13.5], z in [-12.0, 12.0], y = 0.0..5.6
    vault_xs = (-8.6, 0.0, 8.6)
    hall_len = 22.0
    z0 = -11.0
    pier_y_top = 2.6
    # Heavy subterranean arcade piers separating the three vaulted halls
    for px in (-12.9, -4.3, 4.3, 12.9):
        for b in range(6):
            pz = z0 + b * (hall_len / 5.0)
            yield 'darkstone', box(px - 0.72, px + 0.72, 0.0, 0.45, pz - 0.72, pz + 0.72)
            yield 'ashlar', box(px - 0.58, px + 0.58, 0.45, pier_y_top, pz - 0.58, pz + 0.58)
            yield 'trim', box(px - 0.68, px + 0.68, pier_y_top, pier_y_top + 0.24, pz - 0.68, pz + 0.68)
            # Longitudinal pointed arcade arches linking piers between the halls
            if b < 5 and px in (-4.3, 4.3):
                zc = pz + 0.5 * (hall_len / 5.0)
                arch = list(pointed_arch_ring(hall_len / 5.0 - 1.16, 1.85, 0.95, 0.34, n_voussoirs=9, role='voussoir'))
                yield from transform_parts(arch, angle=pi * 0.5, tx=px, ty=pier_y_top + 0.24, tz=zc)

    # Pointed barrel vaults over all three subterranean aisles
    for idx, vx in enumerate(vault_xs):
        vault = list(barrel_vault(
            hall_len, span=7.4, rise=2.65, thick=0.42, bays=5, n_voussoirs=11,
            pointed=True, role='vault', rib_role='rib', key_role='keystone',
        ))
        yield from transform_parts(vault, tx=vx, ty=pier_y_top + 0.24, tz=z0)
        # Subterranean cistern water pool in the southern bays of the middle aisle
        if idx == 1:
            yield 'water', box(vx - 3.4, vx + 3.4, 0.12, 0.95, z0 + 0.5, z0 + 8.5)
            yield 'darkstone', box(vx - 3.6, vx + 3.6, 0.0, 1.25, z0 + 8.5, z0 + 9.0)
        # Subterranean stable floor paving
        for b in range(5):
            bz0 = z0 + b * (hall_len / 5.0)
            yield 'flagstone', box(vx - 3.7, vx + 3.7, 0.0, 0.14, bz0, bz0 + hall_len / 5.0 - 0.04)

    # Upper inner courtyard esplanade flagstone deck (y = 5.65..6.0)
    for ix in range(10):
        for iz in range(10):
            x0 = -14.5 + ix * 2.9
            z_a = -13.0 + iz * 2.6
            yield 'flagstone', box(x0, x0 + 2.86, 5.68, 6.0, z_a, z_a + 2.56)


def _great_hall_and_gothic_loggia():
    """Crusader Great Hall of the Knights with quadripartite rib vaults & 7-bay Gothic traceried loggia."""
    x0, x1 = HALL_X0, HALL_X1
    z0, z1 = HALL_Z0, HALL_Z1
    y_floor = 6.0
    y_spring = 10.6
    vault_rise = 2.95
    y_roof = y_spring + vault_rise + 0.55
    bay_z = (z1 - z0) / LOGGIA_BAYS  # 3.0m per bay
    hall_w = x1 - x0  # 7.8m wide

    # Back (west) wall & north/south gable walls of the Great Hall
    yield from ashlar_wall((x0, z1), (x0, z0), y_floor, y_roof, 1.15, role='limestone', course_h=0.68, block_len=1.6)
    yield from ashlar_wall((x0, z0), (x1, z0), y_floor, y_roof, 1.05, role='limestone', course_h=0.68, block_len=1.5)
    yield from ashlar_wall((x1, z1), (x0, z1), y_floor, y_roof, 1.05, role='limestone', course_h=0.68, block_len=1.5)

    # Quadripartite Gothic rib-vaulted bays inside the Great Hall (7 bays along Z)
    for b in range(LOGGIA_BAYS):
        zc = z0 + (b + 0.5) * bay_z
        yield from transform_parts(
            rib_vault_bay(hall_w - 1.1, bay_z - 0.08, y_spring, vault_rise, rib_t=0.22, web_t=0.18),
            tx=0.5 * (x0 + x1),
            tz=zc,
        )
        # Wall responds (engaged shafts) on back wall
        yield 'trim', cylinder_y(0.22, y_floor, y_spring, x0 + 0.62, z0 + b * bay_z, sections=10)

    # Iconic 7-Bay Gothic Traceried Loggia Arcade along the east courtyard face (x = x1)
    loggia_x = x1 + 1.85  # Loggia gallery projects 1.85m into the courtyard
    for b in range(LOGGIA_BAYS + 1):
        pz = z0 + b * bay_z
        # Main hall wall piers separating hall from loggia gallery
        yield 'limestone', box(x1 - 0.45, x1 + 0.45, y_floor, y_spring, pz - 0.34, pz + 0.34)
        # Outer loggia buttress pier with plinth and carved Gothic capital
        yield 'limestone', box(loggia_x - 0.42, loggia_x + 0.42, y_floor, y_floor + 0.55, pz - 0.38, pz + 0.38)
        yield 'trim', box(loggia_x - 0.32, loggia_x + 0.32, y_floor + 0.55, y_floor + 3.45, pz - 0.28, pz + 0.28)
        # Coupled colonnettes framing each Gothic loggia bay
        for dz in (-0.34, 0.34):
            if (b == 0 and dz < 0) or (b == LOGGIA_BAYS and dz > 0):
                continue
            yield 'quoin', cylinder_y(0.11, y_floor + 0.55, y_floor + 3.35, loggia_x + 0.16, pz + dz, sections=10)
        yield 'keystone', box(loggia_x - 0.42, loggia_x + 0.46, y_floor + 3.35, y_floor + 3.68, pz - 0.42, pz + 0.42)

        if b < LOGGIA_BAYS:
            zc = pz + 0.5 * bay_z
            # Main pointed outer loggia arch (oriented along Z -> rotate 90 deg)
            arch_span = bay_z - 0.68
            outer_arch = list(pointed_arch_ring(arch_span, 1.55, 0.56, 0.26, n_voussoirs=11, role='voussoir', key_role='keystone'))
            yield from transform_parts(outer_arch, angle=pi * 0.5, tx=loggia_x, ty=y_floor + 3.68, tz=zc)

            # Sub-tracery inside the Gothic loggia bay: central slender mullion + twin sub-arches + pierced oculus!
            yield 'trim', cylinder_y(0.085, y_floor + 0.95, y_floor + 3.45, loggia_x, zc, sections=10)
            # Low carved balustrade sill on bays (skip central entry bay b == 3)
            if b != 3:
                yield 'limestone', box(loggia_x - 0.24, loggia_x + 0.24, y_floor, y_floor + 0.95, pz + 0.30, pz + bay_z - 0.30)
                yield 'coping', box(loggia_x - 0.30, loggia_x + 0.30, y_floor + 0.95, y_floor + 1.08, pz + 0.28, pz + bay_z - 0.28)
            for sgn in (-1, 1):
                sub_arch = list(pointed_arch_ring(arch_span * 0.46, 0.72, 0.28, 0.13, n_voussoirs=7, role='trim', key_role='trim'))
                yield from transform_parts(sub_arch, angle=pi * 0.5, tx=loggia_x, ty=y_floor + 3.45, tz=zc + sgn * arch_span * 0.24)
            # Pierced circular Gothic oculus (rose ring) in the spandrel head!
            oc_r_out, oc_r_in = 0.42, 0.28
            oc_y = y_floor + 4.48
            for k in range(12):
                a0, a1 = k * tau / 12, (k + 1) * tau / 12
                y_i0, z_i0 = oc_y + oc_r_in * sin(a0), zc + oc_r_in * cos(a0)
                y_i1, z_i1 = oc_y + oc_r_in * sin(a1), zc + oc_r_in * cos(a1)
                y_o0, z_o0 = oc_y + oc_r_out * sin(a0), zc + oc_r_out * cos(a0)
                y_o1, z_o1 = oc_y + oc_r_out * sin(a1), zc + oc_r_out * cos(a1)
                # Build ring voussoir directly in world coords
                from .neon_citadel_masonry import _U, _V, _W, hex_solid
                px = loggia_x - 0.16 + 0.32 * _W
                py = (1 - _U) * ((1 - _V) * y_i0 + _V * y_o0) + _U * ((1 - _V) * y_i1 + _V * y_o1)
                pz_v = (1 - _U) * ((1 - _V) * z_i0 + _V * z_o0) + _U * ((1 - _V) * z_i1 + _V * z_o1)
                yield 'keystone', hex_solid(np.column_stack((px, py, pz_v)))

            # Loggia gallery cross-rib vault overhead
            yield from transform_parts(
                rib_vault_bay(1.75, bay_z - 0.08, y_floor + 3.68, 1.45, rib_t=0.16, web_t=0.14),
                tx=0.5 * (x1 + loggia_x),
                tz=zc,
            )
            # Inner doorway/arcade connecting loggia into the Great Hall
            inner_arch = list(pointed_arch_ring(bay_z - 0.72, 1.45, 0.88, 0.28, n_voussoirs=9, role='voussoir'))
            yield from transform_parts(inner_arch, angle=pi * 0.5, tx=x1, ty=y_floor + 3.55, tz=zc)

    # Spandrel cornice & crenellated frieze topping the Gothic loggia
    yield 'limestone', box(loggia_x - 0.34, loggia_x + 0.34, y_floor + 5.20, y_floor + 6.05, z0 - 0.3, z1 + 0.3)
    yield 'coping', box(loggia_x - 0.42, loggia_x + 0.48, y_floor + 6.05, y_floor + 6.28, z0 - 0.35, z1 + 0.35)
    # Flat stone terrace roof over Great Hall + Loggia
    for b in range(LOGGIA_BAYS):
        bz0 = z0 + b * bay_z
        yield 'flagstone', box(x0 + 0.2, x1 + 0.2, y_roof - 0.35, y_roof, bz0, bz0 + bay_z - 0.04)
        yield 'flagstone', box(x1, loggia_x + 0.25, y_floor + 5.75, y_floor + 6.05, bz0, bz0 + bay_z - 0.04)


def _crusader_chapel():
    """Barrel-vaulted Hospitaller Chapel with semicircular apse on the northeast courtyard edge."""
    cx0, cx1 = 4.2, 13.6
    cz0, cz1 = 2.0, 9.2
    y0 = 6.0
    spring_y = 10.2
    rise = 2.8
    y_top = spring_y + rise + 0.55

    # North & south chapel walls with pointed lancet windows
    yield from ashlar_wall((cx0, cz0), (cx1, cz0), y0, y_top, 1.0, role='limestone', course_h=0.68, block_len=1.5,
                           openings=[(2.2, 3.2, y0 + 1.8, y0 + 4.1), (5.8, 6.8, y0 + 1.8, y0 + 4.1)])
    yield from ashlar_wall((cx1, cz1), (cx0, cz1), y0, y_top, 1.0, role='limestone', course_h=0.68, block_len=1.5,
                           openings=[(2.6, 3.6, y0 + 1.8, y0 + 4.1), (6.2, 7.2, y0 + 1.8, y0 + 4.1)])
    # West facade with pointed chapel portal
    yield from ashlar_wall((cx0, cz1), (cx0, cz0), y0, y_top, 1.05, role='limestone', course_h=0.68, block_len=1.5,
                           openings=[(2.4, 4.8, y0, y0 + 3.6)])
    portal = list(pointed_arch_ring(2.4, 1.45, 1.15, 0.32, n_voussoirs=9))
    yield from transform_parts(portal, angle=pi * 0.5, tx=cx0, ty=y0 + 2.35, tz=0.5 * (cz0 + cz1))

    # Pointed barrel vault over the chapel nave (oriented along +X from cx0 to cx1)
    nave_vault = list(barrel_vault(cx1 - cx0, span=(cz1 - cz0) - 1.1, rise=rise, thick=0.36, bays=3, n_voussoirs=11, pointed=True))
    yield from transform_parts(nave_vault, angle=-pi * 0.5, tx=cx0, ty=spring_y, tz=0.5 * (cz0 + cz1))
    # Roof terrace over chapel
    yield 'flagstone', box(cx0 + 0.1, cx1 - 0.1, y_top - 0.32, y_top, cz0 + 0.1, cz1 - 0.1)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid stone members of Krak des Chevaliers."""
    yield from _bedrock_plinth()
    yield from _outer_curtain()
    yield from _birket_moat_and_aqueduct()
    yield from _inner_citadel_and_talus()
    yield from _subterranean_vaults_and_esplanade()
    yield from _great_hall_and_gothic_loggia()
    yield from _crusader_chapel()
