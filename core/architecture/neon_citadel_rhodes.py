"""Palace of the Grand Master & Fortifications of Rhodes — Knights Hospitaller Citadel.

Architectural layout (Y-up metres, centered on the Palace Arcaded Courtyard):
- Deep rock-cut Mediterranean dry siege moat (fossé, y = -6.0..0.0) with outer stone
  counterscarp, low battered artillery boulevard & bronze siege bombards
- Twin monumental horseshoe Entrance Gate Towers (South front, z = -19.5m, r = 5.2m)
  approached by a soaring 3-arch honey-sandstone stone viaduct across the dry foss
- Massive quadrangular Palace of the Grand Master (42m x 36m, y = 0..19.2m) built in
  warm Aegean poros limestone with 4 heavy square corner keeps & stepped machicolations
- Grand sun-drenched Rhodian Arcaded Courtyard (24m x 18m) paved in geometric black-and-
  white marble checkerboard mosaic, lined by broad semicircular stone cloister arcades
  and a monumental outdoor ceremonial stone staircase
- Subterranean bomb-proof barrel-vaulted Hospitaller supply magazines beneath the wings
  (y = -5.0..0.0) & upper rib-vaulted Grand Master's Audience Hall (y = 7.2..15.2)
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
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

# Signature structural coordinates (verified by pytest)
PALACE_HX = 21.0
PALACE_HZ = 18.0
COURT_HX = 12.2
COURT_HZ = 9.4
PALACE_Y_TOP = 18.8

GATE_TOWER_X = 5.2
GATE_TOWER_Z = -PALACE_HZ - 1.2
GATE_TOWER_R = 4.9
GATE_Y_TOP = 21.6

BRIDGE_Z0 = -35.5
BRIDGE_Z1 = -21.0
BRIDGE_N_ARCHES = 3
FOSS_FLOOR_Y = -6.0


def _dry_foss_and_outer_boulevard():
    """Deep rock-cut Hospitaller dry siege moat (fossé), outer artillery boulevard & 3-arch viaduct bridge."""
    # Deep dry foss bedrock floor (-6.0m) surrounding the palace island & outer counterscarp banks!
    yield 'bedrock', box(-42.0, 42.0, -7.2, FOSS_FLOOR_Y, -42.0, 34.0)
    # Outer counterscarp stone banks encircling the wide dry siege moat (x outside [-34, 34] or z < -34 or z > 28)
    for x0, x1, z0, z1 in [
        (-42.0, 42.0, -42.0, -34.5),
        (-42.0, 42.0, 27.5, 34.0),
        (-42.0, -33.5, -34.5, 27.5),
        (33.5, 42.0, -34.5, 27.5),
    ]:
        yield 'bedrock', box(x0, x1, FOSS_FLOOR_Y, -0.3, z0, z1)
        yield 'flagstone', box(x0, x1, -0.3, 0.0, z0, z1)
    # Counterscarp retaining walls lining the dry moat
    yield from ashlar_wall((33.5, -34.5), (-33.5, -34.5), FOSS_FLOOR_Y, 0.6, 1.3, role='darkstone', course_h=0.75, block_len=2.0,
                           openings=[(30.5, 36.5, -0.5, 1.0)])
    yield from ashlar_wall((-33.5, 27.5), (33.5, 27.5), FOSS_FLOOR_Y, 0.6, 1.3, role='darkstone', course_h=0.75, block_len=2.0)

    # Low battered Hospitaller Outer Artillery Boulevard (Tenaille / False-Braye) ringing the palace foot in the foss!
    b_pts = [(-26.5, -23.5), (26.5, -23.5), (26.5, 22.5), (-26.5, 22.5)]
    for i in range(4):
        p0, p1 = b_pts[i], b_pts[(i + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        op = [(0.5 * L - 2.6, 0.5 * L + 2.6, -0.5, 4.5)] if i == 0 else []
        yield from ashlar_wall(p0, p1, FOSS_FLOOR_Y, 1.2, thick_bot=3.2, thick_top=2.2, course_h=0.80, block_len=1.9, role='talus', openings=op)
        yield from ashlar_wall(p0, p1, 1.2, 4.4, thick_bot=2.2, thick_top=2.0, course_h=0.78, block_len=1.85, role='sandstone', openings=op, stringcourse_ys=(4.0,))
        yield from crenellated_parapet(p0, p1, 4.4, 2.0, role='sandstone', cap_role='coping', merlon_w=1.8, embrasure_w=0.95, merlon_h=1.25)
    # Four low squat cylindrical artillery bulwarks (bastionetti) at the corners of the outer boulevard!
    for cx, cz in b_pts:
        yield from round_tower(cx, cz, 4.6, 4.0, FOSS_FLOOR_Y, 4.6, 1.25, segs=16, course_h=0.82, role='talus')
        yield from round_tower_crown(cx, cz, 4.0, 4.6, segs=16, role='sandstone', cap_role='coping', machicolation=False)
    # Solid rock foundation plateau inside the boulevard (leaving subterranean magazine bays open under east & west wings!)
    yield 'bedrock', box(-25.5, 25.5, FOSS_FLOOR_Y, -4.6, -22.5, 21.5)
    yield 'bedrock', box(-COURT_HX - 1.0, COURT_HX + 1.0, -4.6, -0.25, -COURT_HZ - 1.0, COURT_HZ + 1.0)
    yield 'flagstone', box(-25.5, 25.5, -0.25, 0.0, -22.5, -PALACE_HZ)
    yield 'flagstone', box(-25.5, 25.5, -0.25, 0.0, PALACE_HZ, 21.5)
    yield 'flagstone', box(-25.5, -PALACE_HX, -0.25, 0.0, -PALACE_HZ, PALACE_HZ)
    yield 'flagstone', box(PALACE_HX, 25.5, -0.25, 0.0, -PALACE_HZ, PALACE_HZ)

    # SOARING 3-ARCH HONEY-SANDSTONE VIADUCT BRIDGE crossing the deep dry foss to the Grand Master's Gate (z = -35.5..-21.0)!
    z0, z1 = BRIDGE_Z0, BRIDGE_Z1
    n_ar = BRIDGE_N_ARCHES
    bay = (z1 - z0) / n_ar  # 4.83m per arch
    bw = 2.65
    pier_t = 1.05
    spring_y = -2.4
    for k in range(n_ar + 1):
        pz = z0 + k * bay
        yield 'sandstone', box(-bw - 0.2, bw + 0.2, FOSS_FLOOR_Y, spring_y, pz - pier_t * 0.55, pz + pier_t * 0.55)
        yield 'trim', box(-bw - 0.3, bw + 0.3, spring_y - 0.2, spring_y + 0.08, pz - pier_t * 0.62, pz + pier_t * 0.62)
        if k < n_ar:
            zc = pz + 0.5 * bay
            arc = list(pointed_arch_ring(bay - pier_t, 2.0, 2 * bw - 0.1, 0.38, n_voussoirs=9, pointed=True, role='voussoir', key_role='keystone'))
            yield from transform_parts(arc, angle=pi * 0.5, ty=spring_y, tz=zc)
            yield 'sandstone', box(-bw, bw, spring_y + 1.85, -0.25, pz + pier_t * 0.25, pz + bay - pier_t * 0.25)
            yield 'flagstone', box(-bw, bw, -0.25, 0.06, pz, pz + bay)
            for sgn in (-1, 1):
                yield 'sandstone', box(sgn * (bw - 0.42), sgn * bw, 0.06, 1.15, pz, pz + bay)
                yield 'coping', box(sgn * (bw - 0.48), sgn * (bw + 0.05), 1.15, 1.32, pz, pz + bay)


def _grand_masters_palace_fortress():
    """Massive quadrangular Palace of the Grand Master, twin horseshoe gate towers, 4 corner keeps & machicolations."""
    HX, HZ = PALACE_HX, PALACE_HZ
    # 1. TWIN MONUMENTAL HORSESHOE GATE TOWERS (South entrance at x = +/-5.2, z = -19.2, r = 4.9, y = 21.6m!)
    for sgn in (-1, 1):
        cx = sgn * GATE_TOWER_X
        cz = GATE_TOWER_Z
        slits = [(-0.5 * pi + da - 0.09, -0.5 * pi + da + 0.09, ys, ys + 2.2) for ys in (5.0, 11.2, 16.4) for da in (-0.8, 0.0, 0.8)]
        yield from round_tower(cx, cz, GATE_TOWER_R + 0.85, GATE_TOWER_R, FOSS_FLOOR_Y * 0.25, 3.2, 1.35, segs=20, course_h=0.76, role='talus')
        yield from round_tower(cx, cz, GATE_TOWER_R, GATE_TOWER_R, 3.2, GATE_Y_TOP, 1.25, segs=20, course_h=0.74, role='sandstone',
                               openings=slits, stringcourse_ys=(10.2, 16.0, GATE_Y_TOP - 0.45))
        yield from round_tower_crown(cx, cz, GATE_TOWER_R, GATE_Y_TOP, segs=20, corbel_proj=0.62, role='sandstone', cap_role='coping', corbel_role='corbel', machicolation=True)
        for fy in (7.2, 13.8, GATE_Y_TOP):
            yield from floor_disk(cx, cz, 0.5, GATE_TOWER_R - 1.15, fy - 0.30, fy, segs=14, role='flagstone')

    # Grand Gatehouse Portal, Vaulted Passage, Portcullis & Hospitaller Heraldic Plaque between the twin towers!
    gw = 2.35
    for pz in (-HZ - 2.6, -COURT_HZ + 0.3):
        arc = list(pointed_arch_ring(2 * gw, 2.35, 1.15, 0.42, n_voussoirs=11, role='voussoir', key_role='keystone'))
        yield from transform_parts(arc, ty=3.0, tz=pz)
    yield from transform_parts(
        barrel_vault(HZ - COURT_HZ + 2.4, span=2 * gw, rise=2.25, thick=0.38, bays=4, n_voussoirs=9, pointed=True),
        ty=3.0, tz=-HZ - 2.4,
    )
    yield from transform_parts(portcullis_grate(2 * gw - 0.16, 4.3, n_bars=6, n_rails=5), ty=1.45, tz=-HZ - 1.6)
    # Heraldic Grand Master sculpted marble coat-of-arms plaque above outer gate arch!
    yield 'marble', box(-1.35, 1.35, 6.8, 9.2, -HZ - 1.15, -HZ - 0.65)
    yield 'gold', box(-0.22, 0.22, 7.2, 8.8, -HZ - 1.24, -HZ - 1.12)
    yield 'gold', box(-0.85, 0.85, 7.82, 8.18, -HZ - 1.24, -HZ - 1.12)

    # 2. FOUR MASSIVE SQUARE CORNER KEEPS clasping all 4 corners of the Palace quadrangle!
    khw = 4.4
    for sx in (-1, 1):
        for sz in (-1, 1):
            kx, kz = sx * (HX - 1.4), sz * (HZ - 1.4)
            kyt = PALACE_Y_TOP + 2.2
            k_pts = [(kx - khw, kz - khw), (kx + khw, kz - khw), (kx + khw, kz + khw), (kx - khw, kz + khw)]
            for side in range(4):
                p0, p1 = k_pts[side], k_pts[(side + 1) % 4]
                op = [(3.8, 5.0, yw, yw + 2.4) for yw in (8.8, 14.5)]
                yield from ashlar_wall(p0, p1, 0.0, 3.2, 1.85, 1.35, course_h=0.76, block_len=1.6, role='talus')
                yield from ashlar_wall(p0, p1, 3.2, kyt, 1.35, 1.25, course_h=0.72, block_len=1.55, role='sandstone',
                                       openings=op, stringcourse_ys=(10.2, kyt - 0.4), quoin_ends=True)
                yield from crenellated_parapet(p0, p1, kyt, 1.25, role='sandstone', cap_role='coping', corbel_role='corbel', machicolation=True, corbel_proj=0.55)
            yield 'flagstone', box(kx - khw + 0.9, kx + khw - 0.9, kyt - 0.35, kyt, kz - khw + 0.9, kz + khw - 0.9)
            if sx < 0 and sz > 0:
                yield from spiral_stair(kx, kz, 0.32, 1.4, 0.0, kyt - 0.3, n_steps=56, turns=3.0, role='stair', newel_role='limestone')

    # 3. FOUR OUTER PALACE FORTIFIED CURTAIN FACADES (between corner keeps, y = 0..PALACE_Y_TOP)!
    outer_segs = [
        ((-HX + 3.0, -HZ), (HX - 3.0, -HZ), True),     # South Gate Facade
        ((HX, -HZ + 3.0), (HX, HZ - 3.0), False),      # East Seaward Facade
        ((HX - 3.0, HZ), (-HX + 3.0, HZ), False),      # North Facade
        ((-HX, HZ - 3.0), (-HX, -HZ + 3.0), False),    # West Facade
    ]
    for p0, p1, is_south in outer_segs:
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        openings = []
        if is_south:
            openings.append((mid - gw, mid + gw, 0.0, 5.4))
            for off in (-11.5, 11.5):
                openings.append((mid + off - 1.1, mid + off + 1.1, 8.8, 13.4))
        else:
            n_w = 5
            step = L / (n_w + 1)
            for k in range(1, n_w + 1):
                sc = k * step
                openings.append((sc - 1.05, sc + 1.05, 8.8, 13.4))  # Tall Piano Nobile Gothic-Renaissance windows
        yield from ashlar_wall(p0, p1, 0.0, 3.4, 2.25, 1.65, course_h=0.76, block_len=1.75, role='talus', openings=openings)
        yield from ashlar_wall(p0, p1, 3.4, PALACE_Y_TOP, 1.65, 1.45, course_h=0.72, block_len=1.70, role='sandstone',
                               openings=openings, stringcourse_ys=(7.2, 14.8, PALACE_Y_TOP - 0.4))
        yield from wall_walk_paving(p0, p1, PALACE_Y_TOP, 1.45)
        yield from crenellated_parapet(p0, p1, PALACE_Y_TOP, 1.45, role='sandstone', cap_role='coping', corbel_role='corbel', machicolation=True, corbel_proj=0.55)


def _rhodian_courtyard_magazines_and_halls():
    """Geometric mosaic courtyard, semicircular cloister arcades, subterranean magazines & Grand Master's vaulted Hall."""
    CHX, CHZ = COURT_HX, COURT_HZ
    # 1. ICONIC GEOMETRIC BLACK-AND-WHITE RHODIAN MARBLE CHECKERBOARD COURTYARD MOSAIC (y = -0.15..0.08)!
    nx, nz = 12, 9
    dx, dz = (2 * CHX) / nx, (2 * CHZ) / nz
    for ix in range(nx):
        for iz in range(nz):
            xa = -CHX + ix * dx
            za = -CHZ + iz * dz
            role = 'marble' if (ix + iz) % 2 == 0 else 'darkstone'
            yield role, box(xa + 0.02, xa + dx - 0.02, -0.18, 0.08, za + 0.02, za + dz - 0.02)

    # 2. GRAND SEMICIRCULAR STONE CLOISTER ARCADES RINGING ALL FOUR SIDES OF THE COURTYARD!
    c_corners = [(-CHX, -CHZ), (CHX, -CHZ), (CHX, CHZ), (-CHX, CHZ)]
    for side in range(4):
        # Reverse order so outward normal points INWARD into the open courtyard!
        p0, p1 = c_corners[(side + 1) % 4], c_corners[side]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_bays = 7 if side in (0, 2) else 5
        bw = L / n_bays
        # Ground-floor wide semicircular cloister arcade + Piano Nobile Palace Facade with Gothic-Renaissance windows!
        openings = []
        for b in range(n_bays):
            sc = (b + 0.5) * bw
            openings.append((sc - 0.36 * bw, sc + 0.36 * bw, 0.0, 5.2))     # Ground arcade arch bay
            openings.append((sc - 0.95, sc + 0.95, 8.8, 13.2))              # Upper Grand Master suite window
        yield from ashlar_wall(p0, p1, 0.0, PALACE_Y_TOP - 1.2, 1.15, 1.05, course_h=0.72, block_len=1.55,
                               role='limestone', openings=openings, stringcourse_ys=(7.0, 14.6, PALACE_Y_TOP - 1.5))
        yield from crenellated_parapet(p0, p1, PALACE_Y_TOP - 1.2, 1.05, role='limestone', cap_role='coping', machicolation=False, merlon_w=1.2, embrasure_w=0.68)

        # Semicircular stone arcade voussoirs, sculpted impost capitals & upper window mullions!
        a_parts = []
        for b in range(n_bays):
            sc = (b + 0.5) * bw
            span_a = 0.72 * bw
            arc = list(pointed_arch_ring(span_a, 1.55, 1.22, 0.34, n_voussoirs=9, pointed=False, role='voussoir', key_role='keystone'))
            a_parts.extend(transform_parts(arc, tx=sc, ty=3.75, tz=0.0))
            # Classical stone impost cornice blocks on piers
            a_parts.append(('trim', box(b * bw - 0.45, b * bw + 0.45, 3.55, 3.82, -0.68, 0.68)))
            # Upper Gothic-Renaissance mullion & arch hood
            u_arc = list(pointed_arch_ring(1.9, 0.95, 0.85, 0.24, n_voussoirs=7, pointed=True, role='trim', key_role='keystone'))
            a_parts.extend(transform_parts(u_arc, tx=sc, ty=12.3, tz=0.28))
            a_parts.append(('marble', cylinder_y(0.085, 8.8, 12.5, sc, 0.32, sections=8)))
        yield from place_on_segment(a_parts, p0, p1, 0.0)

    # Monumental Open-Air Ceremonial Stone Staircase along the North Courtyard Arcade ascending from y = 0.0 -> y = 7.2!
    n_st = 22
    st_x0, st_x1 = -6.5, 4.5
    st_dx = (st_x1 - st_x0) / n_st
    for k in range(n_st):
        xa = st_x0 + k * st_dx
        hy = 0.08 + (k + 1) * (7.12 / n_st)
        yield 'stair', box(xa, xa + st_dx + 0.02, 0.05, hy, CHZ - 2.6, CHZ - 0.55)
    # Carved stone balustrade parapet climbing the ceremonial staircase
    yield 'limestone', tapered_quad_prism(
        (st_x0, CHZ - 2.8), (st_x1, CHZ - 2.8), (st_x1, CHZ - 2.52), (st_x0, CHZ - 2.52),
        (st_x0, CHZ - 2.8), (st_x1, CHZ - 2.8), (st_x1, CHZ - 2.52), (st_x0, CHZ - 2.52),
        0.08, 1.35,
    )
    yield 'flagstone', box(st_x1, st_x1 + 3.2, 6.85, 7.2, CHZ - 2.8, CHZ - 0.4)

    # 3. SUBTERRANEAN BOMB-PROOF VAULTED HOSPITALLER MAGAZINES (y = -4.6..-0.3) beneath West & East Palace Wings!
    for sgn in (-1, 1):
        wx = sgn * 16.4
        yield from transform_parts(
            barrel_vault(28.0, span=6.8, rise=2.6, thick=0.52, bays=6, n_voussoirs=11, pointed=True, role='vault', rib_role='rib'),
            tx=wx, ty=-3.2, tz=-14.0,
        )
        yield 'flagstone', box(wx - 3.8, wx + 3.8, -4.6, -4.2, -14.2, 14.2)

    # 4. PALACE FLOORS & PIANO NOBILE RIB-VAULTED GRAND MASTER'S HALLS (West, East & North Wings, y = 7.2..16.2)!
    for fy in (7.2, 16.2):
        # West & East wings
        yield 'flagstone', box(-PALACE_HX + 0.8, -CHX - 0.4, fy - 0.34, fy, -PALACE_HZ + 0.8, PALACE_HZ - 0.8)
        yield 'flagstone', box(CHX + 0.4, PALACE_HX - 0.8, fy - 0.34, fy, -PALACE_HZ + 0.8, PALACE_HZ - 0.8)
        # North & South wings
        yield 'flagstone', box(-CHX - 0.4, CHX + 0.4, fy - 0.34, fy, CHZ + 0.4, PALACE_HZ - 0.8)
        yield 'flagstone', box(-CHX - 0.4, CHX + 0.4, fy - 0.34, fy, -PALACE_HZ + 0.8, -CHZ - 0.4)

    # Quadripartite Gothic Rib Vaults spanning the West, East & North Piano Nobile State Halls!
    for sgn in (-1, 1):
        wx = sgn * 16.6
        for b in range(5):
            zc = -12.0 + b * 6.0
            yield from transform_parts(
                rib_vault_bay(7.2, 5.8, 12.2, 3.2, rib_t=0.22, web_t=0.18, role='vault', rib_role='rib', boss_role='gold'),
                tx=wx, tz=zc,
            )
    # North Wing Grand Master's Audience Hall (Sala del Gran Maestro) rib vaults!
    for b in range(4):
        xc = -9.0 + b * 6.0
        yield from transform_parts(
            rib_vault_bay(5.8, 7.2, 12.2, 3.2, rib_t=0.22, web_t=0.18, role='vault', rib_role='rib', boss_role='gold'),
            tx=xc, tz=13.7,
        )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of the Palace of the Grand Master of Rhodes."""
    yield from _dry_foss_and_outer_boulevard()
    yield from _grand_masters_palace_fortress()
    yield from _rhodian_courtyard_magazines_and_halls()
