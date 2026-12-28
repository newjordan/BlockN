"""Monumental architectural geometry for Fortezza di San Leo (Francesco di Giorgio Martini, Italy).

Pure-Python watertight (`is_volume == True`) trimesh generator in Y-up metres:
- Sheer vertical Montefeltro sandstone/limestone rock mesa soaring above Apennine slopes
- Twin colossal battered Renaissance cylindrical artillery towers (`Torrioni di Federico`)
  with flared talus scarps, torus cordons, stepped Italian machicolations (`beccatelli`),
  radial vaulted cannon casemates & conical terracotta roofs
- Massive battered Renaissance curtain ramparts with stone casemate embrasures, bronze
  Renaissance bombard cannons, vaulted Ducal Residence & subterranean rib-vaulted
  Cagliostro Prison Chamber (`Cella del Pozzetto`)
- Steep cliff-hugging stone approach viaduct & fortified Porta di San Leo drawbridge gatehouse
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
# Twin colossal battered Renaissance Torrioni anchoring the South-East & South-West cliff prow
TORRIONE_W = (-11.5, -10.5, 7.6, 5.6, 21.8)   # cx, cz, r_bot, r_top, top_y
TORRIONE_E = ( 11.5, -10.5, 7.6, 5.6, 21.8)

# Upper Gothic-Renaissance Mastio Keep crowning the northern summit cliff
MASTIO_X0, MASTIO_X1 = -8.5, 8.5
MASTIO_Z0, MASTIO_Z1 = 5.5, 13.5
MASTIO_TOP_Y = 21.2

# Subterranean vaulted Cagliostro Prison Cell beneath the Mastio Keep
CELL_Y0, CELL_Y1 = 0.2, 5.0

GATE_X = 0.0
GATE_Z = -11.2
BRIDGE_Z0, BRIDGE_Z1 = -22.5, -13.2


def _cannon(cx: float, y: float, cz: float, angle: float):
    """Bronze Italian Renaissance Montefeltro bombard on oak fortress carriage."""
    parts = [
        ('oak', box(-0.38, 0.38, 0.18, 0.66, -0.68, -0.44)),
        ('oak', box(-0.38, 0.38, 0.18, 0.66, 0.44, 0.68)),
        ('oak', box(-0.42, 0.42, 0.16, 0.44, -0.44, 0.44)),
        ('bronze', tapered_quad_prism(
            (-0.68, -0.20), (1.22, -0.13), (1.22, 0.13), (-0.68, 0.20),
            (-0.68, -0.17), (1.22, -0.11), (1.22, 0.11), (-0.68, 0.17),
            0.50, 0.82,
        )),
        ('bronze', box(-0.84, -0.66, 0.58, 0.74, -0.11, 0.11)),
    ]
    for wx in (-0.28, 0.30):
        for wz in (-0.56, 0.56):
            parts.append(('iron', box(wx - 0.16, wx + 0.16, 0.0, 0.32, wz - 0.07, wz + 0.07)))
    yield from transform_parts(parts, angle=angle, tx=cx, ty=y, tz=cz)


def _montefeltro_rock_mesa():
    """Sheer vertical Montefeltro limestone rock mesa plunging down to Apennine foothills."""
    # Green Apennine mountain skirt
    segs = 20
    for i in range(segs):
        a0, a1 = i * tau / segs, (i + 1) * tau / segs
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'earth', tapered_quad_prism(
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (31.0 * ca1, 31.0 * sa1), (31.0 * ca0, 31.0 * sa0),
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (23.5 * ca1, 23.5 * sa1), (23.5 * ca0, 23.5 * sa0),
            -16.0, -9.2,
        )
        # Sheer vertical striated limestone mesa cliff wall (y = -9.4 .. -0.35)!
        r_m0 = 21.8 + 1.2 * sin(i * 1.7)
        r_m1 = 19.6 + 0.8 * sin(i * 1.7)
        yield ('bedrock' if i % 3 == 0 else 'cliff'), tapered_quad_prism(
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (r_m0 * ca1, r_m0 * sa1), (r_m0 * ca0, r_m0 * sa0),
            (0.05 * ca0, 0.05 * sa0), (0.05 * ca1, 0.05 * sa1),
            (r_m1 * ca1, r_m1 * sa1), (r_m1 * ca0, r_m1 * sa0),
            -9.4, -0.35,
        )
    # Flat mesa summit platform + raised Piazza d'Armi courtyard flagstones (y = 0.06 .. 0.22)
    yield from floor_disk(0.0, 0.0, 0.1, 19.4, -0.35, 0.0, segs=20, role='cliff')
    for ix in range(-12, 12, 4):
        for iz in range(-9, 6, 4):
            yield 'flagstone', box(ix, min(12.2, ix + 3.92), 0.04, 0.20, iz, min(6.2, iz + 3.92))
    # Southern cliff approach promontory receiving the Porta di San Leo drawbridge viaduct
    yield 'bedrock', tapered_quad_prism(
        (-6.2, -29.5), (6.2, -29.5), (5.5, -21.5), (-5.5, -21.5),
        (-4.8, -28.0), (4.8, -28.0), (4.5, -22.0), (-4.5, -22.0),
        -12.5, 0.0,
    )
    yield 'flagstone', box(-4.4, 4.4, 0.0, 0.22, -27.5, -22.2)


def _twin_torrioni_and_battered_curtains():
    """Twin colossal battered Francesco di Giorgio Martini cylindrical artillery towers (`Torrioni`),
    battered Montefeltro sandstone curtains, vaulted casemates & Porta di San Leo drawbridge."""
    # --- 1. Twin Colossal Battered Renaissance Torrioni (SW & SE Prow) ---
    for idx, (cx, cz, rb, rt, top_y) in enumerate((TORRIONE_W, TORRIONE_E)):
        # Massive flared lower sandstone scarp (y = -2.0 .. 9.6) + torus cordon
        yield from round_tower(
            cx, cz, rb, rt + 0.15, -2.0, 9.6, wall_t=2.25, segs=22, course_h=0.60,
            role='sandstone', band_role='trim', band_every=6,
            openings=[(pi * 1.2 + k * 0.48 - 0.10, pi * 1.2 + k * 0.48 + 0.10, 4.4, 6.8) for k in range(4)],
            stringcourse_ys=(9.35,), string_role='trim',
        )
        # Upper vertical Montefeltro artillery drum (y = 9.6 .. top_y = 21.8)
        yield from round_tower(
            cx, cz, rt + 0.12, rt, 9.6, top_y, wall_t=1.75, segs=22, course_h=0.60,
            role='sandstone', band_role='brick', band_every=7,
            openings=[(pi * 1.2 + k * 0.48 - 0.10, pi * 1.2 + k * 0.48 + 0.10, 13.8, 16.2) for k in range(4)]
            + [(pi * 0.5 - 0.22, pi * 0.5 + 0.22, 0.2, 3.6)],
            stringcourse_ys=(15.6, top_y - 1.1), string_role='trim',
        )
        # Iconic Italian Renaissance Machicolated Crown (`Beccatelli`) + Fighting Platform
        yield from round_tower_crown(
            cx, cz, rt, top_y, segs=22, corbel_proj=0.72, breast_h=0.95, merlon_h=1.25, parapet_t=0.52,
            role='brick', cap_role='coping', corbel_role='corbel',
            machicolation=True, deck_role='flagstone', deck_r_inner=1.4,
        )
        # Low-pitched Italian terracotta conical artillery-cap roof perched slightly inside the gun deck!
        yield from conical_spire(
            cx, cz, rt - 0.45, top_y + 2.1, 3.6,
            segs=22, tiers=6, role='terracotta', trim_role='gold', finial_h=1.1, bell_flare=0.06,
        )
        # Interior vaulted gun decks + helical stone staircase inside both Torrioni!
        yield from floor_disk(cx, cz, 1.5, rt - 1.65, 9.4, 9.75, segs=18, role='flagstone')
        yield from floor_disk(cx, cz, 1.5, rt - 1.65, 15.6, 15.95, segs=18, role='flagstone')
        yield from spiral_stair(cx, cz, 0.38, 1.75, 0.25, top_y - 0.2, n_steps=64, turns=3.6, role='stair', newel_role='trim')

    # --- 2. Monumental Battered Renaissance Perimeter Curtain Walls (CCW in XZ!) ---
    # South Entrance Curtain (Torrione W -> Torrione E), East Cliff Curtain, West Cliff Curtain
    # South Curtain: (-6.0, -11.2) -> (6.0, -11.2) with central Porta di San Leo portal
    yield from ashlar_wall(
        (-6.0, GATE_Z), (6.0, GATE_Z), -1.5, 9.6, 3.4, 2.4, course_h=0.60, block_len=1.50,
        role='sandstone', openings=[(4.1, 7.9, 0.0, 4.8)], stringcourse_ys=(9.35,), string_role='trim',
    )
    yield from ashlar_wall(
        (-6.0, GATE_Z), (6.0, GATE_Z), 9.6, 17.6, 2.4, 2.1, course_h=0.60, block_len=1.50,
        role='sandstone', band_role='brick', band_every=6,
        openings=[(2.2, 4.0, 12.2, 14.8), (8.0, 9.8, 12.2, 14.8)],
        stringcourse_ys=(16.8,), string_role='trim',
    )
    yield from wall_walk_paving((-6.0, GATE_Z), (6.0, GATE_Z), 17.6, 2.1, role='flagstone')
    yield from crenellated_parapet(
        (-6.0, GATE_Z), (6.0, GATE_Z), 17.6, 2.1,
        role='brick', cap_role='coping', corbel_role='corbel', machicolation=True, inner_parapet=True,
    )
    # East & West Flanking Battered Cliff Curtains connecting the Twin Torrioni up to the Northern Mastio Keep!
    for p0, p1 in (
        ((14.2, -5.8), (14.2, 10.5)),
        ((14.2, 10.5), (8.5, 13.5)),
        ((-8.5, 13.5), (-14.2, 10.5)),
        ((-14.2, 10.5), (-14.2, -5.8)),
    ):
        yield from ashlar_wall(p0, p1, -1.5, 9.6, 3.2, 2.2, course_h=0.60, block_len=1.55, role='sandstone', stringcourse_ys=(9.35,), string_role='trim')
        yield from ashlar_wall(p0, p1, 9.6, 15.8, 2.2, 1.9, course_h=0.60, block_len=1.55, role='sandstone', band_role='brick', band_every=6, stringcourse_ys=(15.0,), string_role='trim')
        yield from wall_walk_paving(p0, p1, 15.8, 1.9, role='flagstone')
        yield from crenellated_parapet(p0, p1, 15.8, 1.9, role='brick', cap_role='coping', corbel_role='corbel', machicolation=True, inner_parapet=True)

    # Bronze Renaissance Montefeltro bombards mounted along the East & West curtain wall-walks!
    yield from _cannon(13.4, 15.82, 2.0, 0.0)
    yield from _cannon(-13.4, 15.82, 2.0, pi)

    # --- 3. Porta di San Leo Arched Portal, Portcullis & Cliff-Chasm Drawbridge Viaduct ---
    yield from transform_parts(
        pointed_arch_ring(3.8, 2.0, 2.6, 0.44, n_voussoirs=11, role='trim', key_role='keystone', pointed=False),
        tx=GATE_X, ty=2.8, tz=GATE_Z,
    )
    yield from transform_parts(
        barrel_vault(3.4, 3.6, 1.9, 0.30, bays=2, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
        tx=GATE_X, ty=2.8, tz=GATE_Z - 1.4,
    )
    yield from transform_parts(
        portcullis_grate(3.5, 3.4, n_bars=6, n_rails=4, role='iron'),
        tx=GATE_X, ty=0.8, tz=GATE_Z - 0.6,
    )
    # Sculpted Montefeltro Eagle Coat-of-Arms relief above Porta di San Leo!
    yield 'gold', box(-0.95, 0.95, 6.2, 8.2, GATE_Z - 1.65, GATE_Z - 1.25)

    # Multi-arch stone viaduct & timber drawbridge spanning the southern cliff chasm (z = BRIDGE_Z0 .. BRIDGE_Z1)
    n_p = 14
    dz_p = (BRIDGE_Z1 - BRIDGE_Z0) / n_p
    for i in range(n_p):
        pz = BRIDGE_Z0 + i * dz_p
        yield 'oak', box(-1.85, 1.85, -0.10, 0.16, pz + 0.02, pz + dz_p - 0.02)
    for xs in (-1.82, 1.64):
        yield 'timber', box(xs, xs + 0.18, -0.42, -0.10, BRIDGE_Z0, BRIDGE_Z1)
        yield 'timber', box(xs, xs + 0.16, 0.92, 1.08, BRIDGE_Z0, BRIDGE_Z1)
    # Massive central masonry viaduct pier plunging down the mesa chasm
    yield 'sandstone', tapered_quad_prism(
        (-2.2, -18.8), (2.2, -18.8), (2.2, -16.8), (-2.2, -16.8),
        (-1.95, -18.5), (1.95, -18.5), (1.95, -17.1), (-1.95, -17.1),
        -10.5, -0.42,
    )


def _mastio_ducal_residence_and_cagliostro_cell():
    """Northern Summit Mastio Keep, vaulted Ducal Residence (`Residenza`), Renaissance Courtyard
    Loggia & subterranean rib-vaulted Cagliostro Prison Cell (`Cella del Pozzetto`)."""
    x0, x1, z0, z1 = MASTIO_X0, MASTIO_X1, MASTIO_Z0, MASTIO_Z1
    mtop = MASTIO_TOP_Y  # 21.2m
    # 4-Storey Coursed Sandstone & Brick Mastio Keep crowning the northern summit cliff!
    m_ops = (
        [(1.8 + k * 3.8, 3.4 + k * 3.8, 6.4, 9.6) for k in range(4)]
        + [(1.8 + k * 3.8, 3.4 + k * 3.8, 12.2, 15.4) for k in range(4)]
    )
    # South Courtyard Facade (z0, facing Piazza d'Armi) & North Cliff Facade (z1)
    yield from ashlar_wall(
        (x1, z0), (x0, z0), 0.2, mtop, 1.35, 1.15, course_h=0.58, block_len=1.45,
        role='sandstone', band_role='brick', band_every=7,
        openings=m_ops + [(6.8, 10.2, 0.2, 4.4)],
        stringcourse_ys=(5.6, 11.4, 17.2, mtop - 0.35), string_role='trim',
    )
    yield from ashlar_wall(
        (x0, z1), (x1, z1), -1.5, mtop, 1.65, 1.25, course_h=0.58, block_len=1.45,
        role='sandstone', band_role='brick', band_every=7, openings=m_ops,
        stringcourse_ys=(5.6, 11.4, 17.2, mtop - 0.35), string_role='trim',
    )
    yield from ashlar_wall((x0, z0), (x0, z1), 0.2, mtop, 1.30, 1.15, course_h=0.58, role='sandstone')
    yield from ashlar_wall((x1, z1), (x1, z0), 0.2, mtop, 1.30, 1.15, course_h=0.58, role='sandstone')
    # Machicolated brick-and-stone battlement parapet + low-pitched terracotta hip roof crowning the Mastio!
    for p0, p1 in (((x1, z0), (x0, z0)), ((x0, z1), (x1, z1))):
        yield from crenellated_parapet(p0, p1, mtop, 1.15, role='brick', cap_role='coping', corbel_role='corbel', machicolation=True)
    # Low-pitched Italian terracotta hipped roof tucked cleanly behind the Mastio parapet
    for t in range(6):
        f0, f1 = t / 6.0, (t + 1) / 6.0
        xa0, xb0 = x0 + 0.4 + f0 * 3.4, x1 - 0.4 - f0 * 3.4
        xa1, xb1 = x0 + 0.4 + f1 * 3.4, x1 - 0.4 - f1 * 3.4
        za0, zb0 = z0 + 0.4 + f0 * 3.2, z1 - 0.4 - f0 * 3.2
        za1, zb1 = z0 + 0.4 + f1 * 3.2, z1 - 0.4 - f1 * 3.2
        yield 'terracotta', tapered_quad_prism(
            (xa0, za0), (xb0, za0), (xb0, zb0), (xa0, zb0),
            (xa1, za1), (xb1, za1), (xb1, zb1), (xa1, zb1),
            mtop + 1.0 + f0 * 2.8, mtop + 1.0 + f1 * 2.8 + 0.04,
        )

    # Interior 3-Tier Vaulted Ducal Residence & Cagliostro's Famous Vaulted Prison Cell (`Cella del Pozzetto`)!
    yield 'flagstone', box(x0 + 0.6, x1 - 0.6, 5.2, 5.60, z0 + 0.6, z1 - 0.6)
    yield 'oak', box(x0 + 0.6, x1 - 0.6, 11.1, 11.45, z0 + 0.6, z1 - 0.6)
    yield 'oak', box(x0 + 0.6, x1 - 0.6, 16.9, 17.25, z0 + 0.6, z1 - 0.6)
    # Ground-floor rib-vaulted Cagliostro Prison Cells (y = 0.2 .. 5.2) + Piano Nobile Ducal Hall vaults (y = 5.6 .. 11.1)!
    for kx in (-5.4, 0.0, 5.4):
        yield from transform_parts(
            rib_vault_bay(5.1, 6.4, 2.4, 2.5, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=9.5,
        )
        yield from transform_parts(
            rib_vault_bay(5.1, 6.4, 8.2, 2.6, role='vault', rib_role='rib', boss_role='keystone'),
            tx=kx, ty=0.0, tz=9.5,
        )
    # Vaulted Renaissance Courtyard Garrison Arcade along the East inner wall (x in [7.8, 13.0], z in [-5.2, 4.8])
    for kz in (-3.2, 0.2, 3.4):
        yield from transform_parts(
            barrel_vault(4.6, 3.0, 1.65, 0.28, bays=2, n_voussoirs=9, pointed=False, role='vault', rib_role='rib', key_role='keystone'),
            angle=-pi * 0.5, tx=8.2, ty=3.4, tz=kz,
        )
        yield 'sandstone', box(8.2, 12.8, 0.2, 5.4, kz - 1.72, kz - 1.42)
    yield 'terracotta', box(8.0, 13.2, 5.4, 5.75, -5.2, 5.0)


def members(**_options):
    """Yield `(role, trimesh.Trimesh)` pairs for Fortezza di San Leo (Italy)."""
    yield from _montefeltro_rock_mesa()
    yield from _twin_torrioni_and_battered_curtains()
    yield from _mastio_ducal_residence_and_cagliostro_cell()
