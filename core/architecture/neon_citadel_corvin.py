"""Corvin Castle (Hunyadi Citadel) — Transylvanian Gothic-Renaissance Gorge Fortress.

Architectural layout (Y-up metres, centered on the Inner Courtyard):
- Sheer rocky limestone gorge plunging 12m to the Zlaști River on the west & south
- Iconic soaring 4-pier Gothic stone-and-oak viaduct bridge (x = -37..-15m) entering
  the New Gate Tower across the river canyon
- Monumental Transylvanian Gothic Palace & Curtain Ring crowned with steep crimson-tile
  conical spires & gilded Hunyadi finials:
  - Mace Tower (Turnul Buzdugan, SW) with cantilevered machicolated gallery & gilded mace
  - Capistrano Tower (NW) with projecting corbeled bay-window & tall needle spire
  - New Gate Tower (W), Drummer's Tower (N), White Bastion (SE) & Gothic Chapel Apse (E)
- Two-aisle vaulted Gothic Knights' Hall (Sala Cavalerilor) divided by 5 octagonal marble
  columns beneath quadripartite rib vaults + overhanging cliffside Gothic oriel bays
- Iconic detached Ne Boisa ("Fear Not") 5-storey defensive keep (x = +29m) linked to the
  main fortress across the eastern chasm by a soaring 4-arch covered defensive gallery
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    conical_spire,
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
)

# Signature structural coordinates (verified by pytest)
BRIDGE_X0 = -36.5
BRIDGE_X1 = -15.5
BRIDGE_Z = -3.0
BRIDGE_N_PIERS = 4

NE_BOISA_CX = 28.5
NE_BOISA_CZ = 2.0
NE_BOISA_Y_TOP = 24.5
GALLERY_X0 = 15.0
GALLERY_X1 = 25.0
GALLERY_N_ARCHES = 4

KNIGHTS_HALL_X0 = -15.5
KNIGHTS_HALL_X1 = -6.5
KNIGHTS_HALL_Z0 = -10.5
KNIGHTS_HALL_Z1 = 11.5
N_HALL_COLS = 5

MACE_TOWER_CENTER = (-15.0, -14.5)
CAPISTRANO_CENTER = (-15.0, 14.5)


def _zlasti_gorge_and_cliff():
    """Sheer limestone canyon crag rising 12m above the Zlaști River + eastern Ne Boisa rock spur."""
    # Gorge floor & rushing turquoise Zlaști River curving along west & south foot of cliff!
    yield 'bedrock', box(-44.0, 40.0, -13.0, -12.0, -30.0, 30.0)
    yield 'water', box(-43.5, -16.0, -12.0, -10.6, -29.5, 29.5)
    yield 'water', box(-16.0, 39.5, -12.0, -10.6, -29.5, -15.5)

    # Main castle limestone crag (x in [-16.5, 16.5], z in [-16.0, 16.5]) stepping outward toward y = -12
    main_hull = [
        (-16.5, -15.5),
        (16.0, -15.0),
        (17.5, 2.0),
        (15.5, 16.0),
        (-16.5, 16.0),
    ]
    for y_top, y_bot, s_top, s_bot, role in [
        (0.0, -4.0, 1.00, 1.08, 'cliff'),
        (-4.0, -8.2, 1.08, 1.18, 'cliff'),
        (-8.2, -12.0, 1.18, 1.30, 'bedrock'),
    ]:
        n = len(main_hull)
        for i in range(n):
            p0, p1 = main_hull[i], main_hull[(i + 1) % n]
            yield role, tapered_quad_prism(
                (0.0, 0.0), (0.04, 0.02), (p1[0] * s_bot, p1[1] * s_bot), (p0[0] * s_bot, p0[1] * s_bot),
                (0.0, 0.0), (0.04, 0.02), (p1[0] * s_top, p1[1] * s_top), (p0[0] * s_top, p0[1] * s_top),
                y_bot, y_top,
            )

    # Western canyon bank (bridgehead at x = -43.5..-35.5) & detached eastern Ne Boisa crag (x = 24.5..34.0)!
    yield 'cliff', box(-43.5, -35.5, -12.0, -0.25, -14.0, 12.0)
    yield 'flagstone', box(-43.2, -35.5, -0.25, 0.05, -13.5, 11.5)
    yield 'cliff', tapered_quad_prism(
        (23.5, -4.0), (34.0, -4.0), (34.0, 8.0), (23.5, 8.0),
        (24.8, -2.5), (32.5, -2.5), (32.5, 6.5), (24.8, 6.5),
        -12.0, 0.0,
    )
    # Inner Castle Courtyard cobbled pavement (y = -0.2..0.06)
    yield 'flagstone', box(-15.8, 15.8, -0.25, 0.06, -15.0, 15.2)


def _soaring_gothic_viaduct_bridge():
    """Iconic 4-pier soaring Gothic stone viaduct & oak drawbridge spanning the Zlaști River canyon!"""
    x0, x1 = BRIDGE_X0, BRIDGE_X1
    bz = BRIDGE_Z
    n_p = BRIDGE_N_PIERS
    bay = (x1 - x0) / (n_p + 1)  # 5 spans across 4 tall canyon piers!
    bw = 1.95

    for k in range(1, n_p + 1):
        px = x0 + k * bay
        # Colossal battered limestone canyon pier plunging 12m straight into the Zlaști River!
        yield 'darkstone', tapered_quad_prism(
            (px - 1.15, bz - bw - 0.55), (px + 1.15, bz - bw - 0.55),
            (px + 1.15, bz + bw + 0.55), (px - 1.15, bz + bw + 0.55),
            (px - 0.72, bz - bw - 0.15), (px + 0.72, bz - bw - 0.15),
            (px + 0.72, bz + bw + 0.15), (px - 0.72, bz + bw + 0.15),
            -12.0, -0.35,
        )
        # Projecting triangular stone refuge alcove (balcony) crowning each bridge pier!
        for sgn in (-1, 1):
            yield 'trim', box(px - 0.85, px + 0.85, -0.35, 1.05, bz + sgn * (bw - 0.1), bz + sgn * (bw + 0.65))

    # Oak timber viaduct deck, angled oak knee-braces under every span & heavy timber railings!
    for k in range(n_p + 1):
        xa = x0 + k * bay
        xb = xa + bay
        is_drawbridge = (k == n_p)
        # Plank deck
        for p_i in range(6):
            px0 = xa + p_i * bay / 6.0
            yield 'oak', box(px0 + 0.02, px0 + bay / 6.0 - 0.02, -0.25, 0.05, bz - bw, bz + bw)
        # Heavy twin longitudinal oak girders & diagonal strut braces leaping from canyon piers
        for sgn in (-1, 1):
            gz = bz + sgn * (bw - 0.35)
            yield 'timber', box(xa, xb, -0.62, -0.25, gz - 0.18, gz + 0.18)
            yield 'timber', box(xa, xb, 0.92, 1.12, bz + sgn * (bw - 0.08), bz + sgn * (bw + 0.08))
            for post_x in (xa + 0.25 * bay, xa + 0.75 * bay):
                yield 'timber', box(post_x - 0.09, post_x + 0.09, 0.05, 1.12, bz + sgn * (bw - 0.09), bz + sgn * (bw + 0.09))
            if not is_drawbridge:
                # Angled timber knee struts supporting the bridge deck from the tall piers!
                yield 'timber', tapered_quad_prism(
                    (xa + 0.3, gz - 0.14), (xa + 0.65, gz - 0.14), (xa + 0.65, gz + 0.14), (xa + 0.3, gz + 0.14),
                    (xa + 1.35, gz - 0.14), (xa + 1.70, gz - 0.14), (xa + 1.70, gz + 0.14), (xa + 1.35, gz + 0.14),
                    -2.8, -0.55,
                )
        if is_drawbridge:
            # Diagonal iron drawbridge chains rising up into the New Gate Tower!
            for sgn in (-1, 1):
                sz = bz + sgn * 1.45
                for seg in range(9):
                    t0, t1 = seg / 9.0, (seg + 1) / 9.0
                    cx0, cy0 = xa + 0.4 + (bay - 0.5) * t0, 0.08 + 6.4 * t0
                    cx1, cy1 = xa + 0.4 + (bay - 0.5) * t1, 0.08 + 6.4 * t1
                    yield 'iron', tapered_quad_prism(
                        (cx0 - 0.05, sz - 0.05), (cx0 + 0.05, sz - 0.05), (cx0 + 0.05, sz + 0.05), (cx0 - 0.05, sz + 0.05),
                        (cx1 - 0.05, sz - 0.05), (cx1 + 0.05, sz - 0.05), (cx1 + 0.05, sz + 0.05), (cx1 - 0.05, sz + 0.05),
                        cy0, cy1,
                    )


def _knights_hall_and_palace_wings():
    """Two-aisle Gothic vaulted Knights' Hall (5 marble columns), Diet Hall, Chapel & Matthias Loggia."""
    # 1. WEST PALACE WING — KNIGHTS' HALL (y = 0..7.2) & DIET HALL (y = 7.2..15.2) overlooking the Zlaști River!
    hx0, hx1 = KNIGHTS_HALL_X0, KNIGHTS_HALL_X1  # x in [-15.5, -6.5], width = 9.0m
    hz0, hz1 = KNIGHTS_HALL_Z0, KNIGHTS_HALL_Z1  # z in [-10.5, +11.5], length = 22.0m
    y_f2 = 7.2
    y_eave = 15.2

    # Outer cliffside west wall pierced with tall Gothic windows & 3 overhanging Gothic Oriel Bay Windows!
    w_openings = [
        (2.8, 4.4, 1.8, 5.4), (10.2, 11.8, 1.8, 5.4), (17.2, 18.8, 1.8, 5.4),
        (2.8, 4.4, 8.8, 13.0), (10.2, 11.8, 8.8, 13.0), (17.2, 18.8, 8.8, 13.0),
        (6.0, 9.2, 0.0, 4.0),  # Bridge gate portal at z ~ -3.0!
    ]
    yield from ashlar_wall((hx0, hz1), (hx0, hz0), 0.0, y_eave, 1.45, 1.20, course_h=0.68, block_len=1.6,
                           role='limestone', openings=w_openings, stringcourse_ys=(y_f2, y_eave - 0.3), quoin_ends=True)
    # Inner courtyard facade of Knights' Hall / Diet Hall with pointed Gothic portals & windows
    yield from ashlar_wall((hx1, hz0), (hx1, hz1), 0.0, y_eave, 1.10, 1.0, course_h=0.68, block_len=1.55,
                           role='limestone', openings=[(3.0, 4.8, 0.0, 3.8), (9.5, 11.5, 0.0, 4.0), (16.5, 18.5, 0.0, 3.8),
                                                       (3.0, 4.8, 8.8, 12.8), (10.0, 11.8, 8.8, 12.8), (16.5, 18.5, 8.8, 12.8)],
                           stringcourse_ys=(y_f2, y_eave - 0.3))
    # End walls
    yield from ashlar_wall((hx0, hz0), (hx1, hz0), 0.0, y_eave, 1.1, course_h=0.68, block_len=1.5, role='limestone')
    yield from ashlar_wall((hx1, hz1), (hx0, hz1), 0.0, y_eave, 1.1, course_h=0.68, block_len=1.5, role='limestone')

    # FIVE CENTRAL OCTAGONAL MARBLE COLUMNS dividing the Knights' Hall into two soaring rib-vaulted aisles!
    xc_mid = 0.5 * (hx0 + hx1)
    bay_z = (hz1 - hz0) / (N_HALL_COLS + 1)  # 6 vaulted double-aisle bays!
    for k in range(N_HALL_COLS):
        cz = hz0 + (k + 1) * bay_z
        yield 'marble', cylinder_y(0.34, 0.06, 4.25, xc_mid, cz, sections=8)
        yield 'trim', cylinder_y(0.50, 0.06, 0.45, xc_mid, cz, sections=8)
        yield 'trim', cylinder_y(0.52, 4.10, 4.45, xc_mid, cz, sections=8)
        # Upper Diet Hall marble column directly above!
        yield 'marble', cylinder_y(0.30, y_f2, y_f2 + 4.45, xc_mid, cz, sections=8)
        yield 'trim', cylinder_y(0.46, y_f2 + 4.30, y_f2 + 4.65, xc_mid, cz, sections=8)

    # 24 Quadripartite Gothic Rib-Vault Bays (2 aisles x 6 bays x 2 storeys = 24 vaulted bays!)
    for b in range(N_HALL_COLS + 1):
        zc = hz0 + (b + 0.5) * bay_z
        for ax in (0.5 * (hx0 + xc_mid), 0.5 * (xc_mid + hx1)):
            yield from transform_parts(
                rib_vault_bay(4.1, bay_z - 0.08, 4.35, 2.35, rib_t=0.18, web_t=0.15, role='plaster', rib_role='trim', boss_role='gold'),
                tx=ax, tz=zc,
            )
            yield from transform_parts(
                rib_vault_bay(4.1, bay_z - 0.08, y_f2 + 4.55, 2.55, rib_t=0.18, web_t=0.15, role='plaster', rib_role='trim', boss_role='gold'),
                tx=ax, tz=zc,
            )
    # Second-floor slab between Knights' Hall and Diet Hall
    yield 'flagstone', box(hx0 + 0.7, hx1 - 0.5, y_f2 - 0.34, y_f2, hz0 + 0.5, hz1 - 0.5)

    # Three cantilevered Gothic Oriel Bay Windows projecting from the Diet Hall wall over the Zlaști River!
    for oz in (-6.8, 0.5, 7.6):
        yield from bartizan_turret(hx0 - 0.95, oz, y_corbel=8.6, body_h=4.6, radius=1.25, spire_h=3.8, segs=8, role='limestone', corbel_role='corbel', roof_role='terracotta', trim_role='copper')

    # Steep Crimson-Tile Pitched Gothic Roof crowning the Knights' & Diet Hall Wing (y = 15.2..22.6)!
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = 4.9 * (1.0 - 0.92 * t0), 4.9 * (1.0 - 0.92 * t1)
        ry0, ry1 = y_eave + 7.2 * t0, y_eave + 7.2 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (xc_mid - w0, hz0 - 0.2), (xc_mid + w0, hz0 - 0.2), (xc_mid + w0, hz1 + 0.2), (xc_mid - w0, hz1 + 0.2),
            (xc_mid - w1, hz0 - 0.2), (xc_mid + w1, hz0 - 0.2), (xc_mid + w1, hz1 + 0.2), (xc_mid - w1, hz1 + 0.2),
            ry0, ry1,
        )
    yield 'copper', box(xc_mid - 0.16, xc_mid + 0.16, y_eave + 7.15, y_eave + 7.75, hz0, hz1)

    # 2. NORTH WING — MATTHIAS CORVINUS RENAISSANCE LOGGIA & EAST GOTHIC CHAPEL + SOUTH CURTAIN!
    # North Wing with two-tier Renaissance arcaded courtyard loggia (x in [-6.5, 14.0], z in [8.5, 14.5])
    yield from ashlar_wall((14.2, 14.5), (-6.5, 14.5), 0.0, 13.8, 1.35, 1.15, course_h=0.68, block_len=1.6, role='limestone',
                           openings=[(3.5 + k * 4.5, 5.0 + k * 4.5, 7.6, 11.2) for k in range(4)])
    # Courtyard Matthias Loggia (2 storeys x 6 semicircular arches!)
    n_la = 6
    l_dx = 19.2 / n_la
    for lvl, fy in enumerate((0.0, 4.8)):
        for k in range(n_la + 1):
            ax = -5.6 + k * l_dx
            yield 'marble', cylinder_y(0.22, fy, fy + 3.2, ax, 8.8, sections=10)
            yield 'trim', box(ax - 0.30, ax + 0.30, fy + 3.1, fy + 3.38, 8.5, 9.1)
            if k < n_la:
                arc = list(pointed_arch_ring(l_dx - 0.44, 1.15, 0.45, 0.22, n_voussoirs=7, pointed=False, role='trim', key_role='keystone'))
                yield from transform_parts(arc, tx=ax + 0.5 * l_dx, ty=fy + 3.32, tz=8.8)
        yield 'flagstone', box(-6.0, 14.0, fy + 4.45, fy + 4.8, 8.6, 14.2)
    # Steep terracotta roof over North Matthias Wing
    for j in range(5):
        t0, t1 = j / 5.0, (j + 1) / 5.0
        w0, w1 = 3.2 * (1.0 - 0.90 * t0), 3.2 * (1.0 - 0.90 * t1)
        ry0, ry1 = 13.8 + 5.0 * t0, 13.8 + 5.0 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (-6.5, 11.5 - w0), (14.4, 11.5 - w0), (14.4, 11.5 + w0), (-6.5, 11.5 + w0),
            (-6.5, 11.5 - w1), (14.4, 11.5 - w1), (14.4, 11.5 + w1), (-6.5, 11.5 + w1),
            ry0, ry1,
        )

    # East Gothic Chapel Wing & South Crenellated Curtain enclosing the Inner Courtyard!
    yield from ashlar_wall((14.6, -13.5), (14.6, 14.2), 0.0, 13.4, 1.45, 1.25, course_h=0.70, block_len=1.65, role='limestone',
                           openings=[(13.5, 16.5, 7.6, 11.4)], stringcourse_ys=(13.0,))
    yield from crenellated_parapet((14.6, -13.5), (14.6, 14.2), 13.4, 1.25, role='limestone', machicolation=True, corbel_proj=0.45)
    yield from ashlar_wall((-13.5, -14.2), (14.6, -13.8), 0.0, 12.6, 1.65, 1.35, course_h=0.70, block_len=1.7, role='limestone', stringcourse_ys=(12.2,))
    yield from crenellated_parapet((-13.5, -14.2), (14.6, -13.8), 12.6, 1.35, role='limestone', machicolation=True, corbel_proj=0.48)


def _gothic_spired_towers_and_ne_boisa():
    """Mace Tower, Capistrano Tower, New Gate Tower, White Bastion & detached Ne Boisa Keep + 4-arch Gallery!"""
    # 1. MACE TOWER (Turnul Buzdugan, SW corner) — massive cylindrical drum, cantilevered gallery & gilded mace spire!
    mx, mz = MACE_TOWER_CENTER
    yield from round_tower(mx, mz, 5.1, 4.4, 0.0, 4.2, 1.2, segs=18, course_h=0.72, role='talus')
    yield from round_tower(mx, mz, 4.4, 4.4, 4.2, 20.6, 1.1, segs=18, course_h=0.70, role='limestone',
                           openings=[(a - 0.10, a + 0.10, ys, ys + 2.2) for ys in (9.5, 15.2) for a in (-2.4, -1.6, -0.8)],
                           stringcourse_ys=(13.5, 20.2))
    yield from round_tower_crown(mx, mz, 4.4, 20.6, segs=18, corbel_proj=0.58, role='limestone', machicolation=True)
    yield from conical_spire(mx, mz, 5.25, 22.8, height=11.4, segs=18, tiers=10, role='terracotta', trim_role='gold', finial_h=2.4, bell_flare=0.20)
    # 4 corner spirelet bartizans ornamenting the Mace Tower eaves!
    for k in range(4):
        a = k * pi * 0.5 + pi * 0.25
        yield from bartizan_turret(mx + 4.7 * cos(a), mz + 4.7 * sin(a), y_corbel=21.2, body_h=2.4, radius=0.82, spire_h=3.6, segs=8, role='limestone', roof_role='terracotta', trim_role='copper')

    # 2. CAPISTRANO TOWER (NW corner) — slender cylindrical Gothic tower with tall crimson needle spire!
    cx, cz = CAPISTRANO_CENTER
    yield from round_tower(cx, cz, 4.2, 3.7, 0.0, 3.8, 1.0, segs=16, course_h=0.72, role='talus')
    yield from round_tower(cx, cz, 3.7, 3.7, 3.8, 22.4, 0.95, segs=16, course_h=0.70, role='limestone', stringcourse_ys=(14.0, 22.0))
    yield from round_tower_crown(cx, cz, 3.7, 22.4, segs=16, corbel_proj=0.48, role='limestone', machicolation=True)
    yield from conical_spire(cx, cz, 4.4, 24.6, height=11.8, segs=16, tiers=10, role='terracotta', trim_role='gold', finial_h=2.2, bell_flare=0.22)

    # 3. NEW GATE TOWER (West Bridge Entrance at (-15.5, -3.0)) + DRUMMER'S TOWER (NE) + WHITE BASTION (SE)!
    # Rectangular New Gate Tower with iron portcullis & steep crimson hipped roof
    gx, gz = -15.5, BRIDGE_Z
    ghw = 3.2
    g_pts = [(gx - ghw, gz - ghw), (gx + ghw, gz - ghw), (gx + ghw, gz + ghw), (gx - ghw, gz + ghw)]
    for side in range(4):
        p0, p1 = g_pts[side], g_pts[(side + 1) % 4]
        op = [(1.5, 4.9, 0.0, 4.0)] if side in (1, 3) else []
        yield from ashlar_wall(p0, p1, 0.0, 19.6, 1.15, 1.0, course_h=0.68, block_len=1.45, role='limestone', openings=op, quoin_ends=True)
        yield from crenellated_parapet(p0, p1, 19.6, 1.0, role='limestone', machicolation=True, corbel_proj=0.48)
    yield from transform_parts(portcullis_grate(3.2, 3.8, n_bars=6, n_rails=4), angle=pi * 0.5, tx=gx - ghw + 0.3, ty=1.4, tz=gz)
    yield from conical_spire(gx, gz, 4.2, 21.8, height=8.4, segs=4, tiers=7, role='terracotta', trim_role='copper', finial_h=1.6, bell_flare=0.14)

    # Drummer's Tower (NE) & Painted Tower (SE)
    for tx, tz, tr, yt, sh in [(14.8, 14.2, 3.8, 18.6, 8.8), (14.8, -13.8, 4.3, 17.8, 8.2)]:
        yield from round_tower(tx, tz, tr + 0.5, tr, 0.0, yt, 0.95, segs=16, course_h=0.72, role='limestone', stringcourse_ys=(yt - 0.4,))
        yield from round_tower_crown(tx, tz, tr, yt, segs=16, corbel_proj=0.45, role='limestone', machicolation=True)
        yield from conical_spire(tx, tz, tr + 0.55, yt + 2.0, height=sh, segs=16, tiers=8, role='terracotta', trim_role='copper', finial_h=1.5, bell_flare=0.18)

    # 4. DETACHED NE BOISA ("FEAR NOT") 5-STOREY DEFENSIVE KEEP (x = 28.5, z = 2.0) + SOARING 4-ARCH COVERED GALLERY!
    nx, nz = NE_BOISA_CX, NE_BOISA_CZ
    nhw = 3.6
    n_pts = [(nx - nhw, nz - nhw), (nx + nhw, nz - nhw), (nx + nhw, nz + nhw), (nx - nhw, nz + nhw)]
    for side in range(4):
        p0, p1 = n_pts[side], n_pts[(side + 1) % 4]
        # West face (side == 3) opens to receive the elevated covered defensive gallery at y = 7.6..11.2!
        op = [(2.2, 5.0, 7.6, 11.2)] if side == 3 else [(3.0, 4.2, yw, yw + 2.2) for yw in (8.5, 14.5, 19.5)]
        yield from ashlar_wall(p0, p1, 0.0, NE_BOISA_Y_TOP, 1.35, 1.15, course_h=0.70, block_len=1.5, role='limestone',
                               openings=op, stringcourse_ys=(13.5, 20.5, NE_BOISA_Y_TOP - 0.35), quoin_ends=True)
        # Cantilevered timber-and-stone hoarding defence gallery crowning Ne Boisa!
        yield from crenellated_parapet(p0, p1, NE_BOISA_Y_TOP, 1.15, role='limestone', machicolation=True, corbel_proj=0.55)
    # Interior floors & spiral stair inside Ne Boisa + steep crimson pyramid spire!
    yield from spiral_stair(nx, nz, 0.30, 1.28, 0.0, NE_BOISA_Y_TOP - 0.2, n_steps=64, turns=3.5, role='stair', newel_role='limestone')
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = (nhw + 0.65) * (1.0 - 0.90 * t0), (nhw + 0.65) * (1.0 - 0.90 * t1)
        ry0, ry1 = NE_BOISA_Y_TOP + 2.2 + 7.2 * t0, NE_BOISA_Y_TOP + 2.2 + 7.2 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (nx - w0, nz - w0), (nx + w0, nz - w0), (nx + w0, nz + w0), (nx - w0, nz + w0),
            (nx - w1, nz - w1), (nx + w1, nz - w1), (nx + w1, nz + w1), (nx - w1, nz + w1),
            ry0, ry1,
        )
    yield 'gold', cylinder_y(0.14, NE_BOISA_Y_TOP + 9.3, NE_BOISA_Y_TOP + 11.4, nx, nz, sections=8)

    # SOARING 4-ARCH COVERED STONE GALLERY BRIDGE (Galeria Ne Boisa) leaping across the eastern chasm (x = 15..25)!
    gx0, gx1 = GALLERY_X0, GALLERY_X1
    n_ga = GALLERY_N_ARCHES
    gbay = (gx1 - gx0) / n_ga
    gbw = 1.55
    spring_y = 5.2
    deck_y = 7.6
    gal_top = 11.2
    for k in range(n_ga + 1):
        px = gx0 + k * gbay
        yield 'limestone', box(px - 0.42, px + 0.42, -12.0, spring_y, nz - gbw, nz + gbw)
        if k < n_ga:
            xc = px + 0.5 * gbay
            arc = list(pointed_arch_ring(gbay - 0.84, 1.75, 2 * gbw - 0.1, 0.34, n_voussoirs=7, role='voussoir'))
            yield from transform_parts(arc, tx=xc, ty=spring_y, tz=nz)
            yield 'limestone', box(px + 0.2, px + gbay - 0.2, spring_y + 1.6, deck_y, nz - gbw, nz + gbw)
            yield 'flagstone', box(px, px + gbay, deck_y - 0.25, deck_y, nz - gbw + 0.2, nz + gbw - 0.2)
            for sgn in (-1, 1):
                wz = nz + sgn * (gbw - 0.22)
                yield 'limestone', box(px + 0.04, xc - 0.22, deck_y, gal_top, wz - 0.22, wz + 0.22)
                yield 'limestone', box(xc + 0.22, px + gbay - 0.04, deck_y, gal_top, wz - 0.22, wz + 0.22)
                yield 'limestone', box(xc - 0.22, xc + 0.22, deck_y, deck_y + 1.15, wz - 0.22, wz + 0.22)
                yield 'limestone', box(xc - 0.22, xc + 0.22, gal_top - 0.75, gal_top, wz - 0.22, wz + 0.22)
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = (gbw + 0.32) * (1.0 - 0.90 * t0), (gbw + 0.32) * (1.0 - 0.90 * t1)
        ry0, ry1 = gal_top + 2.3 * t0, gal_top + 2.3 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (gx0, nz - w0), (gx1, nz - w0), (gx1, nz + w0), (gx0, nz + w0),
            (gx0, nz - w1), (gx1, nz - w1), (gx1, nz + w1), (gx0, nz + w1),
            ry0, ry1,
        )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Corvin Castle."""
    yield from _zlasti_gorge_and_cliff()
    yield from _soaring_gothic_viaduct_bridge()
    yield from _knights_hall_and_palace_wings()
    yield from _gothic_spired_towers_and_ne_boisa()
