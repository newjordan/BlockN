"""Château de Chillon — Savoyard Lakeside Rock-Islet Castle & Vaulted Dungeons (Lake Geneva).

Architectural layout (Y-up metres, elongated oval islet oriented East-West along Lake Geneva):
- Cobalt Lake Geneva waters (z > -20) & mainland Alpine shore (z < -20) separated by a
  natural rock-cut lake moat spanned by the iconic Covered Timber Approach Bridge
- Oval limestone islet rising straight from Lake Geneva (60m x 22m)
- Landward South Defensive Curtain fortified by 3 semicircular Savoyard drum towers with
  cantilevered oak hoarding walks (chemin de ronde) & steep conical terracotta spires
- Towering central rectangular Savoyard Donjon Keep (y = 0..28.5m) with steep Alpine roof
- ICONIC LAKESIDE VAULTED SUBTERRANEAN DUNGEONS (Souterrains / Prison of Bonivard,
  y = 0.0..5.4, x = -18..+17): 7 bays of soaring quadripartite Gothic rib vaults carried
  on 6 monumental cylindrical stone columns right beside Lake Geneva!
- Upper Aula Nova (Grand Hall of the Counts of Savoy) & twin inner courtyards crowned
  with steep terracotta Alpine roofs & copper finials
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    conical_spire,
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
    timber_hoarding,
    transform_parts,
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
DONJON_CX = 0.0
DONJON_CZ = -2.0
DONJON_HX = 5.4
DONJON_HZ = 4.2
DONJON_Y_TOP = 21.8
DONJON_APEX_Y = 29.2

LAND_TOWERS = [
    (-19.5, -10.5, 4.0, 14.8),  # West Semicircular Land Tower
    (0.0, -12.0, 4.3, 15.8),    # Central Semicircular Land Tower
    (19.5, -10.5, 4.0, 14.8),   # East Semicircular Land Tower
]

DUNGEON_X0 = -17.5
DUNGEON_X1 = 17.5
DUNGEON_Z_MID = 6.2
DUNGEON_N_BAYS = 7
DUNGEON_N_COLS = 6  # Six monumental stone piers (including Bonivard's 5th pillar!)

BRIDGE_X = -10.0
BRIDGE_Z0 = -21.5
BRIDGE_Z1 = -11.5


def _lake_geneva_islet_and_covered_bridge():
    """Cobalt Lake Geneva, oval limestone rock islet, mainland bank & iconic Covered Timber Approach Bridge."""
    # Deep lake bed & Lake Geneva waters surrounding the islet on North, West, East & South moat channel!
    yield 'bedrock', box(-42.0, 42.0, -4.4, -3.2, -32.0, 26.0)
    yield 'water', box(-41.5, 41.5, -3.2, -1.25, -21.5, 25.5)
    # Mainland Alpine shore bank along South (z = -32..-21.5)
    yield 'cliff', box(-41.5, 41.5, -3.2, 0.2, -32.0, -21.5)
    yield 'earth', box(-41.5, 41.5, 0.2, 0.75, -32.0, -21.5)
    yield 'flagstone', box(BRIDGE_X - 3.0, BRIDGE_X + 3.0, 0.2, 0.78, -31.5, -21.5)

    # Oval Limestone Rock Islet emerging straight out of Lake Geneva (x in [-29, 29], z in [-11.5, 11.5])
    n_seg = 22
    for yt, yb, sx, sz in [(0.0, -1.5, 29.5, 11.8), (-1.5, -3.4, 31.8, 13.4)]:
        for i in range(n_seg):
            a0, a1 = i * tau / n_seg, (i + 1) * tau / n_seg
            yield 'cliff', tapered_quad_prism(
                (0.0, 0.0), (0.04, 0.02), (sx * 1.04 * cos(a1), sz * 1.04 * sin(a1)), (sx * 1.04 * cos(a0), sz * 1.04 * sin(a0)),
                (0.0, 0.0), (0.04, 0.02), (sx * cos(a1), sz * sin(a1)), (sx * cos(a0), sz * sin(a0)),
                yb, yt,
            )
    # Cobblestone Inner Courtyards & Dungeon Floor Pavement (y = -0.2..0.08)
    yield 'flagstone', box(-26.0, 26.0, -0.25, 0.08, -9.8, 9.8)

    # ICONIC COVERED TIMBER APPROACH BRIDGE (Pont Couvert, z = -21.5..-11.5 at x = -10.0)!
    bx = BRIDGE_X
    bw = 2.05
    z0, z1 = BRIDGE_Z0, BRIDGE_Z1
    # Stone mid-moat support pier + oak deck + timber trusses + pitched shingle roof!
    yield 'darkstone', box(bx - bw, bx + bw, -3.2, -0.2, -17.2, -15.8)
    for k in range(12):
        za = z0 + k * ((z1 - z0) / 12.0)
        yield 'oak', box(bx - bw, bx + bw, -0.20, 0.08, za + 0.02, za + (z1 - z0) / 12.0 - 0.02)
    for sgn in (-1, 1):
        wx = bx + sgn * (bw - 0.14)
        # Side plank parapet & timber roof posts
        yield 'hoard', box(wx - 0.10, wx + 0.10, 0.08, 1.35, z0, z1)
        for pz in np.linspace(z0 + 0.4, z1 - 0.4, 6):
            yield 'timber', box(wx - 0.12, wx + 0.12, 0.08, 3.65, pz - 0.12, pz + 0.12)
        yield 'timber', box(wx - 0.14, wx + 0.14, 3.55, 3.82, z0, z1)
    # Steep pitched terracotta-shingle bridge roof
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = (bw + 0.45) * (1.0 - 0.90 * t0), (bw + 0.45) * (1.0 - 0.90 * t1)
        ry0, ry1 = 3.75 + 2.35 * t0, 3.75 + 2.35 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (bx - w0, z0 - 0.2), (bx + w0, z0 - 0.2), (bx + w0, z1 + 0.2), (bx - w0, z1 + 0.2),
            (bx - w1, z0 - 0.2), (bx + w1, z0 - 0.2), (bx + w1, z1 + 0.2), (bx - w1, z1 + 0.2),
            ry0, ry1,
        )


def _landward_curtains_and_savoyard_towers():
    """South landward curtain wall with timber hourds, 3 semicircular conical-spired towers & end bastions."""
    # Oval perimeter curtain waypoints (South landward wall + East & West prow bastions)
    land_segs = [
        ((-27.5, -4.5), (-19.5, -10.5), False),
        ((-19.5, -10.5), (0.0, -12.0), True),    # Main entrance gate receiving Covered Timber Bridge at x = -10!
        ((0.0, -12.0), (19.5, -10.5), False),
        ((19.5, -10.5), (27.5, -4.5), False),
    ]
    for p0, p1, has_gate in land_segs:
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        op = [(0.5 * L - 1.85, 0.5 * L + 1.85, 0.0, 4.2)] if has_gate else []
        yield from ashlar_wall(p0, p1, -1.6, 2.2, 2.5, 1.85, course_h=0.72, block_len=1.7, role='darkstone', openings=op)
        yield from ashlar_wall(p0, p1, 2.2, 11.4, 1.85, 1.65, course_h=0.70, block_len=1.65, role='limestone', openings=op, stringcourse_ys=(11.0,))
        yield from wall_walk_paving(p0, p1, 11.4, 1.65)
        yield from crenellated_parapet(p0, p1, 11.4, 1.65, role='limestone', cap_role='coping', machicolation=False)
        # Signature Savoyard Covered Timber Hoarding Rampart Walk (Chemin de Ronde / Hourds)!
        yield from timber_hoarding(p0, p1, 11.4, 1.65, proj=0.95, height=2.2, bay_w=1.85, roof_role='terracotta')
        if has_gate:
            arc = list(pointed_arch_ring(3.7, 1.9, 2.0, 0.36, n_voussoirs=9, role='voussoir', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=2.35), p0, p1, 0.0)

    # Three Iconic Semicircular Savoyard Landward Drum Towers with Conical Alpine Terracotta Spires!
    for cx, cz, r, yt in LAND_TOWERS:
        slits = [(-0.5 * pi + da - 0.09, -0.5 * pi + da + 0.09, ys, ys + 2.0) for ys in (5.0, 9.8) for da in (-0.75, 0.0, 0.75)]
        yield from round_tower(cx, cz, r + 0.5, r, -1.8, 2.4, 1.15, segs=18, course_h=0.72, role='darkstone')
        yield from round_tower(cx, cz, r, r, 2.4, yt, 1.05, segs=18, course_h=0.70, role='limestone', openings=slits, stringcourse_ys=(yt - 0.4,))
        yield from round_tower_crown(cx, cz, r, yt, segs=18, corbel_proj=0.42, role='limestone', machicolation=True)
        yield from conical_spire(cx, cz, r + 0.55, yt + 2.1, height=7.6, segs=18, tiers=8, role='terracotta', trim_role='copper', finial_h=1.5, bell_flare=0.18)

    # West & East Lake-Proving End Bastion Towers (Tour de l'Horloge / Watch Prows at x = +/-27.5)!
    for sgn in (-1, 1):
        cx, cz = sgn * 27.2, 0.5
        yield from round_tower(cx, cz, 4.8, 4.4, -2.0, 14.2, 1.15, segs=18, course_h=0.72, role='limestone', stringcourse_ys=(13.8,))
        yield from round_tower_crown(cx, cz, 4.4, 14.2, segs=18, corbel_proj=0.45, role='limestone', machicolation=True)
        yield from conical_spire(cx, cz, 5.0, 16.3, height=8.2, segs=18, tiers=9, role='terracotta', trim_role='copper', finial_h=1.6, bell_flare=0.18)


def _central_savoyard_donjon():
    """Towering central rectangular Savoyard Keep (Le Donjon, y = 0..29.2m) with steep Alpine hipped roof!"""
    cx, cz = DONJON_CX, DONJON_CZ
    hx, hz = DONJON_HX, DONJON_HZ
    yt = DONJON_Y_TOP
    pts = [(cx - hx, cz - hz), (cx + hx, cz - hz), (cx + hx, cz + hz), (cx - hx, cz + hz)]
    for side in range(4):
        p0, p1 = pts[side], pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        op = [(0.5 * L - 0.72, 0.5 * L + 0.72, yw, yw + 2.2) for yw in (8.5, 14.8, 19.2)]
        yield from ashlar_wall(p0, p1, 0.0, yt, 1.45, 1.25, course_h=0.70, block_len=1.55, role='limestone',
                               openings=op, stringcourse_ys=(14.0, yt - 0.35), quoin_ends=True)
    for fy in (6.5, 13.0, 18.8, yt):
        yield 'flagstone', box(cx - hx + 1.0, cx + hx - 1.0, fy - 0.30, fy, cz - hz + 1.0, cz + hz - 1.0)
    yield from spiral_stair(cx - 2.2, cz, 0.30, 1.35, 0.0, yt - 0.2, n_steps=60, turns=3.5, role='stair', newel_role='limestone')
    # Steep Alpine Terracotta-Shingle Hipped Roof + Copper Finials rising to y = 29.2m!
    for j in range(7):
        t0, t1 = j / 7.0, (j + 1) / 7.0
        rx0, rx1 = (hx + 0.65) * (1.0 - 0.72 * t0), (hx + 0.65) * (1.0 - 0.72 * t1)
        rz0, rz1 = (hz + 0.65) * (1.0 - 0.90 * t0), (hz + 0.65) * (1.0 - 0.90 * t1)
        ry0, ry1 = yt + 6.4 * t0, yt + 6.4 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (cx - rx0, cz - rz0), (cx + rx0, cz - rz0), (cx + rx0, cz + rz0), (cx - rx0, cz + rz0),
            (cx - rx1, cz - rz1), (cx + rx1, cz - rz1), (cx + rx1, cz + rz1), (cx - rx1, cz + rz1),
            ry0, ry1,
        )
    for sx in (-1.4, 1.4):
        yield 'gold', cylinder_y(0.11, yt + 6.3, DONJON_APEX_Y, cx + sx, cz, sections=8)


def _lakeside_dungeons_and_aula_nova():
    """ICONIC 7-Bay Rib-Vaulted Subterranean Dungeons (Prison of Bonivard) + Upper Aula Nova Palace Wing!"""
    x0, x1 = DUNGEON_X0, DUNGEON_X1  # -17.5 .. +17.5 (35m long lakeside wing!)
    z_in = 1.8
    z_lake = 10.6
    z_mid = DUNGEON_Z_MID            # 6.2
    y_f2 = 6.2                       # Aula Nova Grand Hall floor above the Dungeon vaults!
    y_eave = 13.8
    n_bays = DUNGEON_N_BAYS          # 7 bays!
    bay_x = (x1 - x0) / n_bays       # 5.0m per bay!

    # 1. Lakeside North Facade Wall rising straight out of Lake Geneva (z = z_lake, y = -2.2..y_eave)!
    # Pierced with deeply splayed Gothic dungeon lake-slits & tall upper Aula Nova mullioned lake windows!
    n_op = []
    for b in range(n_bays):
        sc = (b + 0.5) * bay_x
        n_op.append((sc - 0.42, sc + 0.42, 1.8, 4.2))          # Lake-level dungeon Gothic arrow-window
        n_op.append((sc - 1.05, sc + 1.05, y_f2 + 1.6, y_f2 + 5.4))  # Tall Aula Nova Gothic lake window
    # Outward normal must point +Z (Lake Geneva) -> walk (x1, z_lake) -> (x0, z_lake)!
    yield from ashlar_wall((x1, z_lake), (x0, z_lake), -2.2, 1.8, 2.2, 1.5, course_h=0.72, block_len=1.7, role='darkstone')
    yield from ashlar_wall((x1, z_lake), (x0, z_lake), 1.8, y_eave, 1.5, 1.25, course_h=0.70, block_len=1.6, role='limestone',
                           openings=n_op, stringcourse_ys=(y_f2, y_eave - 0.3), quoin_ends=True)
    # Inner Courtyard South Facade of the Palace Wing (z = z_in)
    s_op = [((b + 0.5) * bay_x - 1.05, (b + 0.5) * bay_x + 1.05, y_f2 + 1.6, y_f2 + 5.2) for b in range(n_bays)]
    s_op += [(6.5, 8.9, 0.0, 3.6), (25.5, 27.9, 0.0, 3.6)]
    yield from ashlar_wall((x0, z_in), (x1, z_in), 0.0, y_eave, 1.15, course_h=0.70, block_len=1.55, role='limestone',
                           openings=s_op, stringcourse_ys=(y_f2, y_eave - 0.3))
    # End gable walls of the Lakeside Wing
    yield from ashlar_wall((x0, z_lake), (x0, z_in), 0.0, y_eave, 1.15, course_h=0.70, block_len=1.5, role='limestone')
    yield from ashlar_wall((x1, z_in), (x1, z_lake), 0.0, y_eave, 1.15, course_h=0.70, block_len=1.5, role='limestone')

    # 2. THE FAMOUS PRISON OF BONIVARD — 6 MONUMENTAL CYLINDRICAL STONE PIERS & 14 RIB-VAULTED DUNGEON BAYS!
    for k in range(DUNGEON_N_COLS):
        px = x0 + (k + 1) * bay_x
        # Heavy carved octagonal base, tall cylindrical stone dungeon column & sculpted Romanesque-Gothic capital!
        yield 'darkstone', cylinder_y(0.62, 0.06, 0.55, px, z_mid, sections=8)
        yield 'trim', cylinder_y(0.46, 0.55, 3.15, px, z_mid, sections=12)
        yield 'keystone', box(px - 0.60, px + 0.60, 3.05, 3.45, z_mid - 0.60, z_mid + 0.60)
        # Iron chain ring mounted on the famous 5th pillar (Bonivard's Pillar, k == 4)!
        if k == 4:
            yield 'iron', box(px - 0.52, px + 0.52, 1.65, 1.82, z_mid - 0.52, z_mid + 0.52)

    # 14 Pointed Quadripartite Gothic Rib-Vault Bays spanning the twin-aisle Lakeside Dungeons (y = 3.4..5.9)!
    for b in range(n_bays):
        xc = x0 + (b + 0.5) * bay_x
        for za in (0.5 * (z_in + z_mid), 0.5 * (z_mid + z_lake)):
            yield from transform_parts(
                rib_vault_bay(bay_x - 0.08, 0.5 * (z_lake - z_in) - 0.55, 3.35, 2.35, rib_t=0.22, web_t=0.18, role='vault', rib_role='rib', boss_role='keystone'),
                tx=xc, tz=za,
            )

    # 3. UPPER AULA NOVA (Grand Hall of the Counts of Savoy, y = 6.2..13.8) + Oak Ceiling Beams & Steep Terracotta Roof!
    yield 'flagstone', box(x0 + 0.8, x1 - 0.8, y_f2 - 0.34, y_f2 + 0.04, z_in + 0.6, z_lake - 0.6)
    # Coffered oak timber beams spanning the Aula Nova banquet hall
    for b in range(n_bays + 1):
        bx = x0 + b * bay_x
        yield 'timber', box(bx - 0.18, bx + 0.18, y_eave - 0.85, y_eave - 0.35, z_in + 0.5, z_lake - 0.5)
    # Steep Alpine Terracotta-Tile Pitched Roof crowning the entire 35m Lakeside Palace Wing!
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = (0.5 * (z_lake - z_in) + 0.55) * (1.0 - 0.90 * t0), (0.5 * (z_lake - z_in) + 0.55) * (1.0 - 0.90 * t1)
        ry0, ry1 = y_eave + 5.8 * t0, y_eave + 5.8 * t1 + 0.04
        yield 'terracotta', tapered_quad_prism(
            (x0 - 0.3, z_mid - w0), (x1 + 0.3, z_mid - w0), (x1 + 0.3, z_mid + w0), (x0 - 0.3, z_mid + w0),
            (x0 - 0.3, z_mid - w1), (x1 + 0.3, z_mid - w1), (x1 + 0.3, z_mid + w1), (x0 - 0.3, z_mid + w1),
            ry0, ry1,
        )
    yield 'copper', box(x0, x1, y_eave + 5.75, y_eave + 6.3, z_mid - 0.16, z_mid + 0.16)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Château de Chillon."""
    yield from _lake_geneva_islet_and_covered_bridge()
    yield from _landward_curtains_and_savoyard_towers()
    yield from _central_savoyard_donjon()
    yield from _lakeside_dungeons_and_aula_nova()
