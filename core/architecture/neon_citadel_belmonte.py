"""Monumental architectural geometry for Castillo de Belmonte (Cuenca, La Mancha, Spain).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Golden La Mancha limestone hilltop (`Cerro de San Cristóbal`) & outer polygonal zigzag
  star-curtain (`Barrera Exterior`) with cylindrical turrets & arched Pilgrims' Gate
- Unmistakable 1456 Hanequín de Bruselas star-plan inner citadel (`Planta Estrellada`):
  two massive angled palace wings + third closing curtain forming a triangular Patio de Armas,
  anchored by SIX massive cylindrical Castilian drum towers with cantilevered machicolations
  and projecting sculpted Gothic-Mudéjar oriel mirador balconies
- Iconic triangular Patio de Armas enclosed by 2-storey Mudéjar red-brick & limestone arched
  cloister galleries, helical stone stair tower & central stone cistern wellhead
- Authentic vaulted interiors: rib-vaulted Gothic Chapel & Armoury undercroft, upper State
  Salons crowned with ornate coffered Mudéjar timber Artesonado ceilings & gilded bosses
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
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
# Six iconic cylindrical towers defining Belmonte's star-plan citadel (cx, cz, r_bot, r_top, top_y)
# Arranged as an outer equilateral star-hexagon around the triangular Patio de Armas!
STAR_TOWERS = [
    (  0.0,  16.5, 4.4, 4.0, 21.6),  # North Keep Apex Tower (Torre del Homenaje)
    (-14.2,   8.2, 4.1, 3.7, 19.6),  # NW Palace Wing Corner Tower
    (-14.2,  -8.2, 4.1, 3.7, 19.6),  # SW Gate Wing Corner Tower
    (  0.0, -16.5, 4.3, 3.9, 20.4),  # South Entrance Bastion Tower
    ( 14.2,  -8.2, 4.1, 3.7, 19.6),  # SE Palace Wing Corner Tower
    ( 14.2,   8.2, 4.1, 3.7, 19.6),  # NE Palace Wing Corner Tower
]

# Outer Zigzag Curtain (`Barrera Exterior`) radius & Gate
BARRERA_R = 26.5
BARRERA_Y = 7.4
GATE_Z = -26.2

PATIO_Y = 0.22


def _la_mancha_hilltop():
    """Terraced golden-ochre La Mancha limestone hilltop (`Cerro de San Cristóbal`)."""
    # Warm dry Spanish hilltop base skirt
    yield 'earth', tapered_quad_prism(
        (-36.0, -36.0), (36.0, -36.0), (36.0, 36.0), (-36.0, 36.0),
        (-31.0, -31.0), (31.0, -31.0), (31.0, 31.0), (-31.0, 31.0),
        -9.0, -4.2,
    )
    # Polygonal limestone bedrock hill crown supporting the outer Barrera curtain & inner star castle
    segs = 12
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'bedrock', tapered_quad_prism(
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (31.2 * ca1, 31.2 * sa1), (31.2 * ca0, 31.2 * sa0),
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (28.0 * ca1, 28.0 * sa1), (28.0 * ca0, 28.0 * sa0),
            -4.4, -0.35,
        )
    # Flat dressed hilltop plateau (y = -0.35 .. 0.0)
    yield from floor_disk(0.0, 0.0, 0.1, 27.6, -0.35, 0.0, segs=18, role='cliff')
    # Raised inner Patio de Armas limestone flagstones (y = 0.08 .. PATIO_Y to avoid Z-fighting!)
    yield from floor_disk(0.0, 0.0, 0.1, 14.2, 0.06, PATIO_Y, segs=18, role='flagstone')
    # Central octagonal stone cistern wellhead in the Patio de Armas
    yield from round_tower(0.0, 0.0, 1.45, 1.45, PATIO_Y, PATIO_Y + 1.15, wall_t=0.32, segs=8, course_h=0.55, role='trim')
    yield 'water', cylinder_y(1.10, PATIO_Y + 0.05, PATIO_Y + 0.72, 0.0, 0.0, sections=8)
    # Iron wellhead pulley arch
    for sx in (-1.25, 1.25):
        yield 'iron', box(sx - 0.08, sx + 0.08, PATIO_Y + 1.15, PATIO_Y + 2.85, -0.08, 0.08)
    yield 'iron', box(-1.32, 1.32, PATIO_Y + 2.75, PATIO_Y + 2.92, -0.08, 0.08)


def _outer_barrera_zigzag_curtain():
    """Iconic Belmonte Outer Zigzag Curtain Wall (`Barrera Exterior`) with cylindrical corner turrets,
    arched Pilgrims' Gate & stone access causeway."""
    # 12-vertex outer star-bastion ring (CCW in XZ so outward normal points OUTWARD!)
    # Alternating radii (26.2m salients & 23.2m re-entrants) matching Belmonte's unique zigzag barrera!
    pts = []
    for i in range(12):
        # Start at South (-pi/2) and walk CCW (+angle)
        ang = -pi * 0.5 + i * tau / 12.0
        r = 26.2 if (i % 2 == 0) else 23.8
        pts.append((r * cos(ang), r * sin(ang)))

    for i in range(12):
        p0 = pts[i]
        p1 = pts[(i + 1) % 12]
        ops = []
        if i == 0:
            # Main South Pilgrims' Gate (`Puerta de los Peregrinos`) in first SE-facing segment near South salient
            ops.append((3.2, 6.4, 0.0, 4.4))
        yield from ashlar_wall(
            p0, p1, -0.4, BARRERA_Y, 1.85, 1.45, course_h=0.58, block_len=1.50,
            role='limestone', band_role='brick', band_every=7, openings=ops,
            stringcourse_ys=(BARRERA_Y - 0.5,), string_role='trim',
        )
        yield from wall_walk_paving(p0, p1, BARRERA_Y, 1.45, role='flagstone')
        yield from crenellated_parapet(
            p0, p1, BARRERA_Y, 1.45, breast_h=0.78, merlon_w=1.25, embrasure_w=0.68, merlon_h=1.10,
            role='limestone', cap_role='coping', loopholes=True,
        )
        # Cylindrical Castilian corner turret at every outer salient vertex!
        if i % 2 == 0:
            tx, tz = p0
            yield from round_tower(tx, tz, 2.55, 2.35, -0.6, BARRERA_Y + 2.4, wall_t=0.78, segs=14, course_h=0.58, role='limestone', stringcourse_ys=(BARRERA_Y + 1.8,), string_role='trim')
            yield from round_tower_crown(tx, tz, 2.35, BARRERA_Y + 2.4, segs=14, machicolation=False, role='limestone', cap_role='coping', deck_role='flagstone')

    # Arched Pilgrims' Gate Portal & Iron Portcullis on outer Barrera segment 0
    p0, p1 = pts[0], pts[1]
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    L = hypot(dx, dz)
    ux, uz = dx / L, dz / L
    gx, gz = p0[0] + ux * 4.8, p0[1] + uz * 4.8
    ang_g = atan2(dz, dx)
    yield from transform_parts(
        pointed_arch_ring(3.2, 1.75, 1.95, 0.40, n_voussoirs=11, role='trim', key_role='keystone', pointed=True),
        angle=-ang_g, tx=gx, ty=2.7, tz=gz,
    )
    yield from transform_parts(
        portcullis_grate(2.9, 3.2, n_bars=5, n_rails=3, role='iron'),
        angle=-ang_g, tx=gx, ty=0.8, tz=gz,
    )
    # Stone approach ramp climbing from the outer hilltop up to the Pilgrims' Gate
    nx, nz = uz, -ux
    for st in range(10):
        dist = 1.2 + st * 0.72
        sy = 0.12 - st * 0.36
        yield 'flagstone', prism_quad(
            (gx - 2.1 * ux + dist * nx, gz - 2.1 * uz + dist * nz),
            (gx + 2.1 * ux + dist * nx, gz + 2.1 * uz + dist * nz),
            (gx + 2.1 * ux + (dist + 0.76) * nx, gz + 2.1 * uz + (dist + 0.76) * nz),
            (gx - 2.1 * ux + (dist + 0.76) * nx, gz - 2.1 * uz + (dist + 0.76) * nz),
            sy - 0.45, sy,
        )


def _star_plan_inner_citadel_and_mudejar_patio():
    """Belmonte's iconic 6-tower Star-Plan Inner Citadel (`Planta Estrellada`),
    triangular Mudéjar brick-and-stone Patio de Armas, Gothic Mirador Oriels & Artesonado ceilings."""
    # --- 1. Six Massive Cylindrical Castilian Drum Towers with Cantilevered Machicolations ---
    for idx, (cx, cz, rb, rt, top_y) in enumerate(STAR_TOWERS):
        ang_out = atan2(cz, cx)
        ang_in = ang_out + pi
        ops = [
            (ang_out - 0.12, ang_out + 0.12, 6.2, 8.8),
            (ang_out - 0.12, ang_out + 0.12, 12.2, 14.8),
            (ang_in - 0.24, ang_in + 0.24, 0.2, 3.6),
        ]
        yield from round_tower(
            cx, cz, rb, rt, 0.0, top_y, wall_t=1.35, segs=20, course_h=0.58,
            role='limestone', band_role='trim', band_every=6, openings=ops,
            stringcourse_ys=(6.0, 12.0, top_y - 1.1), string_role='trim',
        )
        yield from round_tower_crown(
            cx, cz, rt, top_y, segs=20, corbel_proj=0.62, breast_h=0.88, merlon_h=1.28, parapet_t=0.48,
            role='limestone', cap_role='coping', corbel_role='corbel',
            machicolation=True, deck_role='flagstone', deck_r_inner=1.2 if idx == 0 else 0.35,
        )
        # Interior vaulted stone floors inside all 6 towers + helical stair in North Keep Tower (idx=0)
        yield from floor_disk(cx, cz, 0.4, rt - 1.25, 5.8, 6.15, segs=16, role='flagstone')
        yield from floor_disk(cx, cz, 0.4, rt - 1.25, 11.8, 12.15, segs=16, role='flagstone')
        if idx in (0, 3):
            yield from spiral_stair(
                cx, cz, 0.40, 2.05, 0.25, top_y - 0.3, n_steps=64,
                turns=3.6, role='stair', newel_role='trim',
            )

    # --- 2. Six Perimeter High Palace & Curtain Walls Connecting the 6 Star Towers (CCW in XZ!) ---
    # Order CCW in XZ: South(3) -> SE(4) -> NE(5) -> North(0) -> NW(1) -> SW(2) -> South(3)
    ring_idx = [3, 4, 5, 0, 1, 2]
    h_palace = 17.6
    for k in range(6):
        c0 = STAR_TOWERS[ring_idx[k]]
        c1 = STAR_TOWERS[ring_idx[(k + 1) % 6]]
        p0, p1 = (c0[0], c0[1]), (c1[0], c1[1])
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        L = hypot(dx, dz)
        ux, uz = dx / L, dz / L
        # Trim endpoints slightly inside cylinder radius
        q0 = (p0[0] + ux * 3.1, p0[1] + uz * 3.1)
        q1 = (p1[0] - ux * 3.1, p1[1] - uz * 3.1)
        Lq = hypot(q1[0] - q0[0], q1[1] - q0[1])

        ops = []
        if k == 0:
            # Main Inner Citadel Portal on the South-SE front (between South & SE towers)
            ops.append((0.5 * Lq - 1.7, 0.5 * Lq + 1.7, 0.2, 4.6))
            ops.append((0.5 * Lq - 1.2, 0.5 * Lq + 1.2, 8.2, 11.4))
        else:
            # Signature tall Gothic palace lancet/mirador windows on all palace wings!
            ops.append((0.30 * Lq - 0.95, 0.30 * Lq + 0.95, 6.8, 10.6))
            ops.append((0.70 * Lq - 0.95, 0.70 * Lq + 0.95, 6.8, 10.6))
            ops.append((0.30 * Lq - 0.95, 0.30 * Lq + 0.95, 12.2, 15.2))
            ops.append((0.70 * Lq - 0.95, 0.70 * Lq + 0.95, 12.2, 15.2))

        yield from ashlar_wall(
            q0, q1, 0.0, h_palace, 2.35, 1.95, course_h=0.58, block_len=1.45,
            role='limestone', band_role='trim', band_every=6, openings=ops,
            stringcourse_ys=(6.0, 11.8, h_palace - 0.6), string_role='trim',
        )
        yield from wall_walk_paving(q0, q1, h_palace, 1.95, role='flagstone')
        yield from crenellated_parapet(
            q0, q1, h_palace, 1.95, breast_h=0.88, merlon_w=1.35, embrasure_w=0.70, merlon_h=1.22,
            role='limestone', cap_role='coping', corbel_role='corbel', machicolation=True, inner_parapet=True,
        )

        # Carved Gothic Window Arches & Projecting Sculpted Oriel Mirador Balcony on East & West flanks (k in (1, 4))!
        midx, midz = 0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1])
        nx, nz = uz, -ux  # outward normal
        ang_w = atan2(dz, dx)
        if k == 0:
            yield from transform_parts(
                pointed_arch_ring(3.4, 1.85, 2.35, 0.44, n_voussoirs=11, role='trim', key_role='keystone', pointed=True),
                angle=-ang_w, tx=midx, ty=2.8, tz=midz,
            )
            # Sculpted Marquis of Villena Heraldic Shield above Inner Portal!
            yield 'gold', prism_quad(
                (midx - 0.85 * ux + 1.05 * nx, midz - 0.85 * uz + 1.05 * nz),
                (midx + 0.85 * ux + 1.05 * nx, midz + 0.85 * uz + 1.05 * nz),
                (midx + 0.85 * ux + 1.38 * nx, midz + 0.85 * uz + 1.38 * nz),
                (midx - 0.85 * ux + 1.38 * nx, midz - 0.85 * uz + 1.38 * nz),
                5.4, 7.2,
            )
        elif k in (1, 4):
            # Iconic projecting carved-stone Belmonte Gothic Oriel Mirador overlooking La Mancha!
            mx, mz = midx + 1.45 * nx, midz + 1.45 * nz
            yield from bartizan_turret(
                mx, mz, y_corbel=11.4, body_h=4.4, radius=1.45, spire_h=3.4,
                segs=12, role='trim', corbel_role='corbel', roof_role='terracotta', trim_role='gold',
            )

    # --- 3. Iconic Inner Mudéjar Brick-and-Limestone Courtyard Cloister Galleries & Vaulted Palace Halls ---
    # Inner hexagonal-to-triangular courtyard arcade ring at r_court = 8.4m (enclosing the Patio de Armas!)
    c_pts = []
    for k in range(6):
        c_t = STAR_TOWERS[ring_idx[k]]
        # Scaled inward to radius ~8.6m around Patio de Armas
        c_pts.append((c_t[0] * 0.54, c_t[1] * 0.54))

    for k in range(6):
        p0 = c_pts[(k + 1) % 6]
        p1 = c_pts[k]  # Reversed so outward normal points INWARD into the Patio de Armas!
        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
        L = hypot(dx, dz)
        ux, uz = dx / L, dz / L
        ang_c = atan2(dz, dx)

        # Warm Mudéjar red-brick cloister facade with limestone quoins & 2 tiers of arched gallery openings!
        c_ops = []
        for bay in range(3):
            sa = 0.65 + bay * (L - 1.3) / 3.0
            sb = sa + (L - 1.3) / 3.0 - 0.55
            c_ops.append((sa, sb, PATIO_Y, 4.4))
            c_ops.append((sa, sb, 6.4, 10.2))
            c_ops.append((sa + 0.15, sb - 0.15, 12.2, 15.0))
        yield from ashlar_wall(
            p0, p1, PATIO_Y, 16.4, 0.85, 0.80, course_h=0.52, block_len=1.25,
            role='brick', quoin_ends=True, quoin_role='trim', openings=c_ops,
            stringcourse_ys=(5.8, 11.4, 16.0), string_role='trim',
        )
        # Carved limestone pointed Mudéjar gallery arches & stone colonnettes along both cloister tiers!
        for bay in range(3):
            smid = 0.65 + (bay + 0.5) * (L - 1.3) / 3.0 - 0.25
            span = (L - 1.3) / 3.0 - 0.58
            bx, bz = p0[0] + ux * smid, p0[1] + uz * smid
            for ay in (3.1, 8.9):
                yield from transform_parts(
                    pointed_arch_ring(span, 1.25, 0.90, 0.28, n_voussoirs=7, role='trim', key_role='keystone', pointed=True),
                    angle=-ang_c, tx=bx, ty=ay, tz=bz,
                )

        # Radial Palace Floor Slabs, Ground Gothic Rib Vaults & Upper Mudéjar Coffered Artesonado Ceilings!
        # Between outer curtain segment (STAR_TOWERS) and inner courtyard arcade (c_pts)
        o0 = (STAR_TOWERS[ring_idx[k]][0] * 0.86, STAR_TOWERS[ring_idx[k]][1] * 0.86)
        o1 = (STAR_TOWERS[ring_idx[(k + 1) % 6]][0] * 0.86, STAR_TOWERS[ring_idx[(k + 1) % 6]][1] * 0.86)
        i0 = c_pts[k]
        i1 = c_pts[(k + 1) % 6]
        # Floor slabs at y = 5.8 (Piano Nobile), y = 11.4 (Upper State Salons) & Terracotta pitched palace roof!
        yield 'flagstone', prism_quad(i0, i1, o1, o0, 5.55, 5.90)
        yield 'oak', prism_quad(i0, i1, o1, o0, 11.15, 11.50)
        # Ground-floor Quadripartite Gothic Rib Vaults in all 5 residential palace bays (skipping entrance bay k=0)!
        mx_h = 0.25 * (o0[0] + o1[0] + i0[0] + i1[0])
        mz_h = 0.25 * (o0[1] + o1[1] + i0[1] + i1[1])
        if k != 0:
            yield from transform_parts(
                rib_vault_bay(5.4, 4.8, 2.6, 2.6, role='vault', rib_role='rib', boss_role='keystone'),
                angle=-ang_c, tx=mx_h, ty=0.0, tz=mz_h,
            )
            # Iconic Carved Coffered Mudéjar Timber Artesonado Ceiling Beams & Gilded Rosettes (y = 15.2 .. 16.0)!
            for b in range(4):
                t_b = 0.18 + 0.64 * b / 3.0
                pa = (i0[0] + (i1[0] - i0[0]) * t_b, i0[1] + (i1[1] - i0[1]) * t_b)
                pb = (o0[0] + (o1[0] - o0[0]) * t_b, o0[1] + (o1[1] - o0[1]) * t_b)
                dx_b, dz_b = pb[0] - pa[0], pb[1] - pa[1]
                Lb = hypot(dx_b, dz_b)
                ux_b, uz_b = dx_b / Lb, dz_b / Lb
                nx_b, nz_b = uz_b * 0.18, -ux_b * 0.18
                yield 'timber', prism_quad(
                    (pa[0] - nx_b, pa[1] - nz_b), (pb[0] - nx_b, pb[1] - nz_b),
                    (pb[0] + nx_b, pb[1] + nz_b), (pa[0] + nx_b, pa[1] + nz_b),
                    15.35, 15.78,
                )
            yield 'gold', cylinder_y(0.55, 15.15, 15.65, mx_h, mz_h, sections=8)  # Gilded Artesonado centerpiece boss!
        # Warm Castilian terracotta sloped palace roofs draining inward into the Patio de Armas!
        for t in range(5):
            f0, f1 = t / 5.0, (t + 1) / 5.0
            a0 = (i0[0] + (o0[0] - i0[0]) * f0, i0[1] + (o0[1] - i0[1]) * f0)
            b0 = (i1[0] + (o1[0] - i1[0]) * f0, i1[1] + (o1[1] - i1[1]) * f0)
            a1 = (i0[0] + (o0[0] - i0[0]) * f1, i0[1] + (o0[1] - i0[1]) * f1)
            b1 = (i1[0] + (o1[0] - i1[0]) * f1, i1[1] + (o1[1] - i1[1]) * f1)
            y0_r = 16.0 + f0 * 1.4
            y1_r = 16.0 + f1 * 1.4
            yield 'terracotta', prism_quad(a0, b0, b1, a1, y0_r, y1_r + 0.24)


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Castillo de Belmonte (Cuenca, Spain)."""
    yield from _la_mancha_hilltop()
    yield from _outer_barrera_zigzag_curtain()
    yield from _star_plan_inner_citadel_and_mudejar_patio()
