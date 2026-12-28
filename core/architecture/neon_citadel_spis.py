"""Monumental architectural geometry for Spiš Castle (`Spišský hrad`, Slovakia).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Colossal white-travertine Carpathian crag ridge rising above green foothills
- Tiered Upper Acropolis (`Horný hrad`, y=3.6) and Middle Fortified Bailey (`Stredné nádvorie`, y=0.0)
- Iconic Romanesque Cylindrical Donjon Keep (`Veľká veža`) with battered travertine drum,
  interior vaulted chambers, helical stone staircase, cantilevered lookout crown & shingle roof
- Three-storey Romanesque Royal Palace perched along the sheer northern travertine cliff
  with paired Romanesque bifora/trifora colonnette windows and vaulted ceremonial hall
- Gothic Chapel of St. Elizabeth (`Kaplnka sv. Alžbety`) with exterior stepped buttresses,
  polygonal sanctuary apse, tall lancet windows, quadripartite Gothic rib vaults & flèche
- Middle Bailey Gatehouse Tower (`Zápoľský Gate`) with iron portcullis grate, rock-cut moat
  chasm, timber drawbridge, vaulted garrison arcades & outer artillery bastion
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
DONJON_CX, DONJON_CZ = -10.0, 0.5
DONJON_R_BOT, DONJON_R_TOP = 5.6, 5.0
DONJON_TOP_Y = 25.4

UPPER_Y = 3.6
PALACE_X0, PALACE_X1 = -18.5, 0.5
PALACE_Z0, PALACE_Z1 = 6.2, 12.2

CHAPEL_X0, CHAPEL_X1 = -5.8, 3.8
CHAPEL_Z0, CHAPEL_Z1 = -8.2, -2.4

GATE_X = 24.5
GATE_Z = 0.0
MOAT_BRIDGE_X0, MOAT_BRIDGE_X1 = 26.2, 33.8


def _shingle_gable_roof(
    x0: float, x1: float, z0: float, z1: float, y_eave: float, ridge_h: float, *,
    role: str = 'shingle', trim_role: str = 'coping', gable_role: str = 'travertine', overhang: float = 0.44,
):
    """Steep Carpathian timber-shingle gabled roof along X with travertine gable end walls."""
    xa, xb = x0 - overhang, x1 + overhang
    za, zb = z0 - overhang, z1 + overhang
    midz = 0.5 * (za + zb)
    hz = 0.5 * (zb - za)
    tiers = 7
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
            dz0 = max(0.18, (0.5 * (z1 - z0)) * (1.0 - f0))
            dz1 = max(0.10, (0.5 * (z1 - z0)) * (1.0 - f1))
            yield gable_role, tapered_quad_prism(
                (gx, midz - dz0), (gx + 0.50, midz - dz0), (gx + 0.50, midz + dz0), (gx, midz + dz0),
                (gx, midz - dz1), (gx + 0.50, midz - dz1), (gx + 0.50, midz + dz1), (gx, midz + dz1),
                y0, y1,
            )
    yield trim_role, box(xa, xb, y_eave + ridge_h - 0.05, y_eave + ridge_h + 0.24, midz - 0.16, midz + 0.16)


def _travertine_crag_ridge():
    """Colossal white-travertine Carpathian crag ridge rising above green grassy foothills."""
    # Green Carpathian meadow base skirt
    yield 'earth', tapered_quad_prism(
        (-34.0, -25.0), (42.0, -22.5), (42.0, 22.5), (-34.0, 25.0),
        (-29.0, -19.5), (37.5, -17.0), (37.5, 17.0), (-29.0, 19.5),
        -10.5, -4.6,
    )
    # Pale-white Carpathian travertine bedrock cliff rising sharply on all sides (split around East rock-cut moat!)
    yield 'bedrock', tapered_quad_prism(
        (-28.0, -18.5), (27.8, -15.2), (27.8, 15.2), (-28.0, 18.5),
        (-24.2, -14.8), (25.6, -12.0), (25.6, 12.0), (-24.2, 14.8),
        -4.8, -0.35,
    )
    # Eastern approach promontory across the rock-cut moat trench (x = 32.2 .. 40.5)
    yield 'bedrock', tapered_quad_prism(
        (32.0, -10.5), (40.5, -11.5), (40.5, 11.5), (32.0, 10.5),
        (32.6, -7.2), (39.5, -8.2), (39.5, 8.2), (32.6, 7.2),
        -4.8, 0.0,
    )
    yield 'earth', box(33.2, 39.2, 0.0, 0.24, -6.8, 6.8)
    # Middle Bailey plateau (y = 0.0) & Upper Acropolis summit platform (y = UPPER_Y = 3.6)
    yield 'cliff', box(4.2, 25.2, -0.35, 0.0, -11.8, 11.8)
    yield 'cliff', tapered_quad_prism(
        (-23.5, -14.2), (7.5, -13.2), (7.5, 13.8), (-23.5, 14.2),
        (-22.2, -13.0), (6.0, -12.0), (6.0, 12.6), (-22.2, 13.0),
        -0.4, UPPER_Y,
    )
    # Jagged travertine rock ribs framing the summit ridge
    for i in range(11):
        rx = -22.5 + i * 4.7
        for sz in (-1.0, 1.0):
            yield 'bedrock', tapered_quad_prism(
                (rx - 2.1, sz * 18.2), (rx + 2.1, sz * 18.2), (rx + 1.8, sz * 12.5), (rx - 1.8, sz * 12.5),
                (rx - 1.3, sz * 14.8), (rx + 1.3, sz * 14.8), (rx + 1.2, sz * 11.8), (rx - 1.2, sz * 11.8),
                -9.8, -0.4,
            )


def _upper_acropolis_donjon_palace_and_chapel():
    """Upper Acropolis: Romanesque Cylindrical Donjon Keep, 3-Storey Romanesque Palace,
    Gothic Chapel of St. Elizabeth with rib vaults & summit travertine ring-curtain."""
    # Raised Upper Acropolis courtyard flagstones (y = UPPER_Y + 0.08 to avoid Z-fighting)
    for ix in range(-20, 5, 4):
        for iz in range(-10, 8, 4):
            yield 'flagstone', box(ix, min(5.2, ix + 3.92), UPPER_Y - 0.04, UPPER_Y + 0.14, iz, min(6.2, iz + 3.92))

    # --- 1. Iconic Romanesque Cylindrical Donjon Keep (`Veľká veža`) ---
    cx, cz = DONJON_CX, DONJON_CZ
    openings = [
        (0.0 - 0.18, 0.0 + 0.18, UPPER_Y + 0.1, UPPER_Y + 3.2),   # East portal facing Upper Courtyard
        (pi * 0.5 - 0.10, pi * 0.5 + 0.10, 10.5, 12.8),
        (pi * 1.5 - 0.10, pi * 1.5 + 0.10, 10.5, 12.8),
        (0.0 - 0.10, 0.0 + 0.10, 16.2, 18.6),
        (pi - 0.10, pi + 0.10, 16.2, 18.6),
    ]
    yield from round_tower(
        cx, cz, DONJON_R_BOT, DONJON_R_TOP, UPPER_Y, DONJON_TOP_Y, wall_t=1.65,
        segs=22, course_h=0.68, role='travertine', band_role='trim', band_every=6,
        openings=openings, stringcourse_ys=(9.6, 15.6, 21.4, DONJON_TOP_Y - 0.9), string_role='trim',
    )
    # Interior vaulted Donjon floors & helical stone staircase climbing to the lookout deck!
    yield from floor_disk(cx, cz, 1.4, DONJON_R_TOP - 1.55, 9.6, 10.0, segs=18, role='flagstone')
    yield from floor_disk(cx, cz, 1.4, DONJON_R_TOP - 1.55, 15.6, 16.0, segs=18, role='flagstone')
    yield from floor_disk(cx, cz, 1.4, DONJON_R_TOP - 1.55, 21.2, 21.6, segs=18, role='flagstone')
    # Domed stone rib vault ceiling inside Donjon main chamber (y = 16.0 .. 21.2)
    for k in range(6):
        ang = k * pi / 6.0
        yield from transform_parts(
            pointed_arch_ring(2.0 * (DONJON_R_TOP - 1.6), 2.4, 0.32, 0.30, n_voussoirs=9, role='rib', key_role='keystone', pointed=True),
            angle=ang, tx=cx, ty=18.6, tz=cz,
        )
    yield from spiral_stair(
        cx, cz, 0.42, 1.75, UPPER_Y + 0.2, DONJON_TOP_Y - 0.3, n_steps=68,
        turns=3.8, role='stair', newel_role='trim',
    )
    # Corbeled watch crown + steep Carpathian conical timber-shingle roof cap!
    yield from round_tower_crown(
        cx, cz, DONJON_R_TOP, DONJON_TOP_Y, segs=22,
        corbel_proj=0.58, breast_h=0.85, merlon_h=1.15, parapet_t=0.48,
        role='travertine', cap_role='coping', corbel_role='corbel',
        machicolation=True, deck_role='flagstone', deck_r_inner=0.4,
    )
    yield from conical_spire(
        cx, cz, DONJON_R_TOP + 0.35, DONJON_TOP_Y + 2.15, 6.2,
        segs=22, tiers=8, role='shingle', trim_role='gold', finial_h=1.6, bell_flare=0.14,
    )

    # --- 2. Three-Storey Romanesque Royal Palace (`Románsky palác`, North summit cliff edge) ---
    px0, px1, pz0, pz1 = PALACE_X0, PALACE_X1, PALACE_Z0, PALACE_Z1
    p_top = UPPER_Y + 13.8  # 17.4m
    # Paired Romanesque bifora/trifora arched windows on South courtyard facade & North cliff facade!
    p_ops = []
    for wy0, wy1 in ((UPPER_Y + 4.8, UPPER_Y + 7.4), (UPPER_Y + 9.4, UPPER_Y + 12.0)):
        for k in range(5):
            sa = 1.6 + k * 3.45
            p_ops.append((sa, sa + 2.0, wy0, wy1))
    door_ops = [(7.8, 10.6, UPPER_Y, UPPER_Y + 3.8)]
    yield from ashlar_wall(
        (px1, pz0), (px0, pz0), UPPER_Y, p_top, 1.15, 1.05, course_h=0.68, block_len=1.55,
        role='travertine', quoin_ends=True, quoin_role='trim', openings=p_ops + door_ops,
        stringcourse_ys=(UPPER_Y + 4.4, UPPER_Y + 9.0, p_top - 0.3), string_role='trim',
    )
    yield from ashlar_wall(
        (px0, pz1), (px1, pz1), UPPER_Y - 1.5, p_top, 1.45, 1.15, course_h=0.68, block_len=1.55,
        role='travertine', quoin_ends=True, quoin_role='trim', openings=p_ops,
        stringcourse_ys=(UPPER_Y + 4.4, UPPER_Y + 9.0, p_top - 0.3), string_role='trim',
    )
    yield from ashlar_wall((px0, pz0), (px0, pz1), UPPER_Y, p_top, 1.15, 1.05, course_h=0.68, role='travertine')
    yield from ashlar_wall((px1, pz1), (px1, pz0), UPPER_Y, p_top, 1.15, 1.05, course_h=0.68, role='travertine')
    # Carved Romanesque bifora double-arches & central marble mullions!
    for sz_w in (pz0, pz1):
        for wy1 in (UPPER_Y + 7.4, UPPER_Y + 12.0):
            for k in range(5):
                wx_c = (px1 - (2.6 + k * 3.45)) if sz_w == pz0 else (px0 + 2.6 + k * 3.45)
                yield from transform_parts(
                    pointed_arch_ring(1.95, 0.72, 1.15, 0.24, n_voussoirs=7, role='trim', key_role='keystone', pointed=False),
                    tx=wx_c, ty=wy1 - 0.72, tz=sz_w,
                )
                yield 'trim', cylinder_y(0.11, wy1 - 2.6, wy1 - 0.72, wx_c, sz_w, sections=8)
    # Vaulted Romanesque ground hall + timber upper palace floor + steep Carpathian shingle roof!
    for k in range(3):
        yield from transform_parts(
            rib_vault_bay(5.8, 4.8, UPPER_Y + 2.2, 2.0, role='vault', rib_role='rib', boss_role='keystone'),
            tx=px0 + 3.2 + k * 6.2, ty=0.0, tz=0.5 * (pz0 + pz1),
        )
    yield 'flagstone', box(px0 + 0.6, px1 - 0.6, UPPER_Y + 4.3, UPPER_Y + 4.65, pz0 + 0.6, pz1 - 0.6)
    yield 'oak', box(px0 + 0.6, px1 - 0.6, UPPER_Y + 8.9, UPPER_Y + 9.25, pz0 + 0.6, pz1 - 0.6)
    yield from _shingle_gable_roof(px0, px1, pz0, pz1, p_top, 4.4, role='shingle', gable_role='travertine')

    # --- 3. Gothic Chapel of St. Elizabeth (`Kaplnka sv. Alžbety`, South Acropolis) ---
    cx0, cx1, cz0, cz1 = CHAPEL_X0, CHAPEL_X1, CHAPEL_Z0, CHAPEL_Z1
    ch_top = UPPER_Y + 11.4  # 15.0m
    # Tall Gothic lancet windows along South & North nave walls + stepped exterior buttresses!
    ch_ops = [(1.6 + k * 2.8, 2.8 + k * 2.8, UPPER_Y + 2.8, UPPER_Y + 8.6) for k in range(3)]
    yield from ashlar_wall(
        (cx0, cz0), (cx1, cz0), UPPER_Y, ch_top, 0.95, 0.90, course_h=0.66,
        role='travertine', openings=ch_ops, stringcourse_ys=(UPPER_Y + 2.5, ch_top - 0.25), string_role='trim',
    )
    yield from ashlar_wall(
        (cx1, cz1), (cx0, cz1), UPPER_Y, ch_top, 0.95, 0.90, course_h=0.66,
        role='travertine', openings=ch_ops, stringcourse_ys=(UPPER_Y + 2.5, ch_top - 0.25), string_role='trim',
    )
    # West portal gable wall facing Donjon courtyard
    yield from ashlar_wall(
        (cx0, cz1), (cx0, cz0), UPPER_Y, ch_top, 0.95, 0.90, course_h=0.66,
        role='travertine', openings=[(1.7, 4.1, UPPER_Y, UPPER_Y + 4.2)],
    )
    yield from transform_parts(
        pointed_arch_ring(2.4, 1.55, 1.10, 0.30, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=cx0, ty=UPPER_Y + 2.65, tz=0.5 * (cz0 + cz1),
    )
    # Stepped Gothic exterior stone buttresses along nave bays
    for k in range(4):
        bx = cx0 + 0.4 + k * 2.9
        for sz_b in (cz0 - 0.65, cz1 + 0.65):
            yield 'trim', tapered_quad_prism(
                (bx - 0.34, sz_b - 0.45), (bx + 0.34, sz_b - 0.45), (bx + 0.34, sz_b + 0.45), (bx - 0.34, sz_b + 0.45),
                (bx - 0.26, sz_b - 0.26), (bx + 0.26, sz_b - 0.26), (bx + 0.26, sz_b + 0.26), (bx - 0.26, sz_b + 0.26),
                UPPER_Y, ch_top - 1.2,
            )
    # Polygonal East Sanctuary Apse (3 facets) + Carved Stone Altar
    cz_mid = 0.5 * (cz0 + cz1)
    apse_pts = [
        (cx1, cz0),
        (cx1 + 2.2, cz0 + 0.9),
        (cx1 + 2.2, cz1 - 0.9),
        (cx1, cz1),
    ]
    for k in range(3):
        yield from ashlar_wall(
            apse_pts[k], apse_pts[k + 1], UPPER_Y, ch_top, 0.85, 0.80, course_h=0.66,
            role='travertine', openings=[(0.8, 1.9, UPPER_Y + 3.0, UPPER_Y + 8.4)] if k == 1 else [],
        )
    yield 'trim', box(cx1 + 0.2, cx1 + 1.4, UPPER_Y + 0.1, UPPER_Y + 1.35, cz_mid - 1.0, cz_mid + 1.0)
    yield 'gold', box(cx1 + 0.65, cx1 + 0.95, UPPER_Y + 1.35, UPPER_Y + 2.35, cz_mid - 0.12, cz_mid + 0.12)
    # Soaring Quadripartite Gothic Rib Vaults spanning the Chapel Nave!
    for k in range(3):
        yield from transform_parts(
            rib_vault_bay(3.0, 4.9, UPPER_Y + 6.4, 3.6, role='vault', rib_role='rib', boss_role='keystone'),
            tx=cx0 + 1.6 + k * 3.1, ty=0.0, tz=cz_mid,
        )
    # Steep Chapel Shingle Roof & Slender Copper-and-Gold Gothic Belfry Flèche!
    yield from _shingle_gable_roof(cx0, cx1 + 1.8, cz0, cz1, ch_top, 4.0, role='shingle', gable_role='travertine')
    yield from conical_spire(0.5 * (cx0 + cx1), cz_mid, 0.85, ch_top + 3.6, 4.4, segs=10, tiers=5, role='copper', trim_role='gold', finial_h=1.2)

    # --- 4. Upper Acropolis Perimeter Travertine Ring-Curtain & Semi-Circular West Bastion ---
    # CCW polygon around the Upper Acropolis summit (skipping North Palace wall & East step wall)
    ring_pts = [
        (-21.2, -10.8),
        (5.5, -10.8),
        (5.5, 11.4),
        (0.5, 11.8),
    ]
    ring_pts_west = [
        (-18.5, 11.8),
        (-21.8, 6.2),
        (-21.8, -4.5),
        (-21.2, -10.8),
    ]
    for path in (ring_pts, ring_pts_west):
        for k in range(len(path) - 1):
            p0, p1 = path[k], path[k + 1]
            ops = []
            if path is ring_pts and k == 1:
                # East Acropolis cross-wall between Upper Acropolis and Middle Bailey: Gothic inner gate portal!
                ops.append((9.2, 12.6, UPPER_Y, UPPER_Y + 4.4))
            yield from ashlar_wall(
                p0, p1, UPPER_Y - 1.5, UPPER_Y + 9.2, 2.2, 1.75, course_h=0.68, block_len=1.65,
                role='travertine', openings=ops, stringcourse_ys=(UPPER_Y + 8.4,), string_role='trim',
            )
            yield from wall_walk_paving(p0, p1, UPPER_Y + 9.2, 1.75, role='flagstone')
            yield from crenellated_parapet(p0, p1, UPPER_Y + 9.2, 1.75, role='travertine', cap_role='coping', inner_parapet=True)

    # Semicircular Western Cliff Bastion Tower flanking the Upper Acropolis cliff prow (-22.0, 0.5)
    yield from round_tower(-22.0, 0.5, 4.4, 3.9, -0.5, UPPER_Y + 12.2, wall_t=1.25, segs=18, course_h=0.68, role='travertine', stringcourse_ys=(UPPER_Y + 6.0, UPPER_Y + 11.2), string_role='trim')
    yield from round_tower_crown(-22.0, 0.5, 3.9, UPPER_Y + 12.2, segs=18, machicolation=True, role='travertine', cap_role='coping', corbel_role='corbel', deck_role='flagstone')

    # Grand stone ramp & stepped stair climbing from Middle Bailey (x=11.5, y=0.0) up into the Upper Acropolis Gate (x=5.5, y=3.6)
    for st in range(14):
        sx = 11.4 - st * 0.44
        sy = 0.2 + st * 0.26
        yield 'stair', box(sx - 0.48, sx + 0.04, 0.0, sy, -1.6, 1.8)
    yield from transform_parts(
        pointed_arch_ring(3.4, 1.85, 2.0, 0.42, n_voussoirs=11, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=5.5, ty=UPPER_Y + 2.55, tz=0.1,
    )


def _middle_bailey_and_gatehouse():
    """Middle Bailey (`Stredné nádvorie`): vaulted garrison arcades, fortified Eastern Gatehouse Tower
    (`Zápoľský Gate`) with portcullis grate, rock-cut moat & timber drawbridge."""
    # Middle Bailey cobblestone/flagstone terrace (y = 0.0 .. 0.14)
    for ix in range(7, 24, 4):
        for iz in range(-10, 10, 4):
            yield 'flagstone', box(ix, min(24.0, ix + 3.92), -0.04, 0.14, iz, min(10.2, iz + 3.92))

    # Perimeter Middle Bailey curtains (CCW in XZ: S wall -> E Gate wall -> N wall)
    m_pts = [
        (5.5, -10.8),
        (24.5, -9.8),
        (24.5, 9.8),
        (5.5, 11.4),
    ]
    for k in range(3):
        p0, p1 = m_pts[k], m_pts[k + 1]
        ops = []
        if k == 1:
            # East curtain wall around Gatehouse portal (z = 0.0 => s = 9.8)
            ops.append((7.8, 11.8, 0.0, 4.8))
        yield from ashlar_wall(
            p0, p1, -1.5, 9.4, 2.4, 1.85, course_h=0.68, block_len=1.70,
            role='travertine', openings=ops, stringcourse_ys=(8.6,), string_role='trim',
        )
        yield from wall_walk_paving(p0, p1, 9.4, 1.85, role='flagstone')
        yield from crenellated_parapet(p0, p1, 9.4, 1.85, role='travertine', cap_role='coping', inner_parapet=True)

    # Two semicircular flanking artillery bastions at SE (24.5, -9.8) & NE (24.5, 9.8)
    for bx, bz in ((24.5, -9.8), (24.5, 9.8)):
        yield from round_tower(bx, bz, 4.2, 3.7, -2.0, 12.0, wall_t=1.25, segs=16, course_h=0.68, role='travertine', stringcourse_ys=(6.2, 11.0), string_role='trim')
        yield from round_tower_crown(bx, bz, 3.7, 12.0, segs=16, machicolation=False, role='travertine', cap_role='coping', deck_role='flagstone')

    # Vaulted Garrison Barracks & Stables along the North Bailey Wall (x in [8.0, 21.5], z in [5.5, 10.2])
    for k in range(3):
        bx = 10.2 + k * 4.4
        yield from transform_parts(
            barrel_vault(4.2, 3.9, 2.1, 0.30, bays=2, n_voussoirs=9, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
            tx=bx, ty=3.2, tz=5.6,
        )
        yield 'travertine', box(bx - 2.25, bx - 1.85, 0.1, 5.8, 5.6, 9.8)
    yield 'travertine', box(21.1, 21.5, 0.1, 5.8, 5.6, 9.8)
    yield from _shingle_gable_roof(7.8, 21.6, 5.4, 10.4, 5.8, 3.0, role='shingle', gable_role='travertine')

    # Fortified Rectangular Eastern Gatehouse Tower (`Zápoľský Gate`, straddling x = GATE_X = 24.5, z = 0.0)
    gx0, gx1 = GATE_X - 2.6, GATE_X + 2.4
    gz0, gz1 = -3.6, 3.6
    # Coursed travertine Gatehouse walls with deep vaulted carriage portal (z in [-1.8, 1.8], y in [0.0, 4.6]) & upper windows!
    g_ops_ew = [(1.8, 5.4, 0.0, 4.6), (2.5, 4.7, 7.4, 9.8), (2.7, 4.5, 11.2, 13.0)]
    yield from ashlar_wall((gx1, gz0), (gx1, gz1), -1.5, 14.2, 1.15, 1.05, course_h=0.68, block_len=1.40, role='travertine', quoin_ends=True, quoin_role='trim', openings=g_ops_ew, stringcourse_ys=(6.4, 10.6, 13.8), string_role='trim')
    yield from ashlar_wall((gx0, gz1), (gx0, gz0), -1.5, 14.2, 1.15, 1.05, course_h=0.68, block_len=1.40, role='travertine', quoin_ends=True, quoin_role='trim', openings=g_ops_ew, stringcourse_ys=(6.4, 10.6, 13.8), string_role='trim')
    yield from ashlar_wall((gx0, gz0), (gx1, gz0), -1.5, 14.2, 1.10, 1.00, course_h=0.68, block_len=1.40, role='travertine', stringcourse_ys=(6.4, 10.6, 13.8), string_role='trim')
    yield from ashlar_wall((gx1, gz1), (gx0, gz1), -1.5, 14.2, 1.10, 1.00, course_h=0.68, block_len=1.40, role='travertine', stringcourse_ys=(6.4, 10.6, 13.8), string_role='trim')
    # Solid lower interior flanking piers along the carriage tunnel
    yield 'travertine', box(gx0 + 0.5, gx1 - 0.5, -1.5, 6.2, gz0 + 0.5, -1.8)
    yield 'travertine', box(gx0 + 0.5, gx1 - 0.5, -1.5, 6.2, 1.8, gz1 - 0.5)
    yield 'flagstone', box(gx0 + 0.5, gx1 - 0.5, 6.2, 6.55, gz0 + 0.5, gz1 - 0.5)
    yield 'flagstone', box(gx0 + 0.5, gx1 - 0.5, 10.3, 10.65, gz0 + 0.5, gz1 - 0.5)
    # Carved pointed arch over East portal & upper Gothic window mullion
    yield from transform_parts(
        pointed_arch_ring(3.6, 1.8, 1.30, 0.44, n_voussoirs=11, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=gx1, ty=2.8, tz=0.0,
    )
    yield from transform_parts(
        pointed_arch_ring(2.2, 0.95, 1.15, 0.28, n_voussoirs=9, role='trim', key_role='keystone', pointed=True),
        angle=pi * 0.5, tx=gx1, ty=8.9, tz=0.0,
    )
    yield 'trim', cylinder_y(0.11, 7.4, 8.95, gx1, 0.0, sections=8)
    yield from transform_parts(
        barrel_vault(4.8, 3.5, 1.75, 0.30, bays=3, n_voussoirs=9, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
        angle=-pi * 0.5, tx=gx0 + 0.1, ty=2.8, tz=0.0,
    )
    # Iron-shod Portcullis Grate poised in the Gatehouse archway!
    yield from transform_parts(
        portcullis_grate(3.3, 3.6, n_bars=6, n_rails=4, role='iron'),
        angle=pi * 0.5, tx=gx1 - 0.65, ty=1.0, tz=0.0,
    )
    # Gatehouse overhanging machicolation crown & steep shingle pyramid roof
    for p0, p1 in (
        ((gx0, gz0), (gx1, gz0)),
        ((gx1, gz0), (gx1, gz1)),
        ((gx1, gz1), (gx0, gz1)),
        ((gx0, gz1), (gx0, gz0)),
    ):
        yield from crenellated_parapet(p0, p1, 14.2, 0.9, machicolation=True, breast_h=0.65, merlon_h=0.55, role='travertine', cap_role='coping', corbel_role='corbel')
    yield from _shingle_gable_roof(gx0 - 0.35, gx1 + 0.35, gz0 - 0.35, gz1 + 0.35, 15.6, 4.2, role='shingle', gable_role='travertine')

    # Timber Drawbridge spanning the deep rock-cut East moat trench (x = MOAT_BRIDGE_X0 .. MOAT_BRIDGE_X1)
    n_planks = 14
    dx_p = (MOAT_BRIDGE_X1 - MOAT_BRIDGE_X0) / n_planks
    for i in range(n_planks):
        px = MOAT_BRIDGE_X0 + i * dx_p
        yield 'oak', box(px + 0.02, px + dx_p - 0.02, -0.10, 0.16, -1.75, 1.75)
    for zs in (-1.65, 1.45):
        yield 'timber', box(MOAT_BRIDGE_X0, MOAT_BRIDGE_X1, -0.45, -0.10, zs, zs + 0.22)
        # Timber bridge handrail posts & stringer beams
        for px_post in (27.2, 29.8, 32.4):
            yield 'timber', box(px_post - 0.10, px_post + 0.10, 0.16, 1.25, zs, zs + 0.18)
        yield 'timber', box(MOAT_BRIDGE_X0, MOAT_BRIDGE_X1, 1.15, 1.32, zs, zs + 0.18)
    # Central stone bridge pier rooted in the rock-cut moat floor
    yield 'travertine', tapered_quad_prism(
        (29.3, -2.1), (30.7, -2.1), (30.7, 2.1), (29.3, 2.1),
        (29.5, -1.85), (30.5, -1.85), (30.5, 1.85), (29.5, 1.85),
        -4.6, -0.42,
    )


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Spiš Castle (`Spišský hrad`)."""
    yield from _travertine_crag_ridge()
    yield from _upper_acropolis_donjon_palace_and_chapel()
    yield from _middle_bailey_and_gatehouse()
