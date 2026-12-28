"""Peñíscola Castle — Knights Templar & Papal Mediterranean Sea Citadel (Valencia, 1294).

Architectural layout (Y-up metres, centered on the Upper Templar Patio de Armas):
- Sheer golden-limestone Mediterranean sea-peninsula crag plunging 12m into cobalt waves
- Lower Renaissance coastal artillery bastions (Philip II's ramparts & bronze cannons)
  and stepped exterior stone entrance ramp ascending to the Templar Portal
- Severe quadrangular Knights Templar Fortress-Monastery (30m x 26m, summit y = 20.5m)
  with battered golden-ochre ashlar walls, bold quoins, flat crenellated Mediterranean
  roof terrace & tall square Torre del Homenaje with maritime beacon lantern (y = 28.5m)
- Two stacked levels of monumental pointed limestone barrel-vaulted Templar halls:
  - Lower Templar Stables (Caballerizas) & Vaulted Guardroom (y = 4.2..10.5)
  - Upper Templar Knights' Church (Iglesia Templaria) with pointed barrel vault, altar
    & rose oculus + Papal Conclave Hall (Salón del Cónclave of Papa Luna)
"""
from __future__ import annotations

from math import cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    crenellated_parapet,
    cylinder_y,
    hex_solid,
    place_on_segment,
    pointed_arch_ring,
    prism_quad,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
    _U,
    _V,
    _W,
)

# Signature structural coordinates (verified by pytest)
KEEP_BASE_Y = 4.2
UPPER_HALL_Y = 11.4
ROOF_TERRACE_Y = 20.2

KEEP_HX = 14.8
KEEP_HZ = 12.6
HOMENAJE_CX = -11.8
HOMENAJE_CZ = 9.8
HOMENAJE_Y_TOP = 26.8
BEACON_APEX_Y = 30.8

CHURCH_Z = 7.4
CONCLAVE_Z = -7.6


def _sea_peninsula_and_coastal_bastions():
    """Cobalt Mediterranean sea headland, sheer golden-limestone cliff & Philip II coastal artillery bastions."""
    # Deep Mediterranean seabed & cobalt waves surrounding the headland on 3 sides (South, East, West!)
    yield 'bedrock', box(-44.0, 44.0, -13.2, -12.0, -38.0, 34.0)
    yield 'water', box(-43.5, 43.5, -12.0, -10.5, -37.5, 33.5)

    # Stepped sheer Mediterranean limestone headland rising 16.2m from seabed (-12.0) to Templar plateau (+4.2)!
    hull = [
        (-25.5, -19.5),
        (23.5, -20.5),
        (28.0, -4.0),
        (24.0, 17.5),
        (4.0, 22.0),
        (-24.0, 18.5),
        (-28.0, 2.0),
    ]
    tiers = [
        (KEEP_BASE_Y, 0.0, 1.00, 1.06, 'cliff'),
        (0.0, -4.2, 1.06, 1.15, 'cliff'),
        (-4.2, -8.2, 1.15, 1.26, 'cliff'),
        (-8.2, -12.0, 1.26, 1.40, 'bedrock'),
    ]
    for yt, yb, st, sb, role in tiers:
        n = len(hull)
        for i in range(n):
            p0, p1 = hull[i], hull[(i + 1) % n]
            yield role, tapered_quad_prism(
                (0.0, 0.0), (0.04, 0.02), (p1[0] * sb, p1[1] * sb), (p0[0] * sb, p0[1] * sb),
                (0.0, 0.0), (0.04, 0.02), (p1[0] * st, p1[1] * st), (p0[0] * st, p0[1] * st),
                yb, yt,
            )

    # Philip II's Angled Renaissance Coastal Artillery Bastions ringing the headland ledge (y = 0.0..8.8)!
    bast_pts = [
        (-23.5, -17.5),
        (0.0, -20.5),
        (22.5, -17.5),
        (25.5, -2.0),
        (21.5, 15.5),
        (4.0, 19.5),
        (-21.5, 16.5),
        (-25.5, 2.0),
    ]
    n_b = len(bast_pts)
    for i in range(n_b):
        p0, p1 = bast_pts[i], bast_pts[(i + 1) % n_b]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Portal Fosc entrance gate on SW rampart (i == 0)
        op = [(0.5 * L - 1.9, 0.5 * L + 1.9, 1.2, 5.4)] if i == 0 else []
        yield from ashlar_wall(p0, p1, -1.5, 4.2, thick_bot=2.8, thick_top=1.9, course_h=0.76, block_len=1.85, role='talus', openings=op)
        yield from ashlar_wall(p0, p1, 4.2, 8.6, thick_bot=1.9, thick_top=1.7, course_h=0.72, block_len=1.80, role='sandstone', openings=op, stringcourse_ys=(8.2,))
        yield from wall_walk_paving(p0, p1, 8.6, 1.7)
        yield from crenellated_parapet(p0, p1, 8.6, 1.7, role='sandstone', cap_role='coping', merlon_w=1.85, embrasure_w=0.95, merlon_h=1.25)
        if i == 0:
            arc = list(pointed_arch_ring(3.8, 1.9, 2.1, 0.36, n_voussoirs=9, pointed=False, role='voussoir'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=3.5), p0, p1, 0.0)
        # Coastal bronze/iron artillery cannons perched on the seaward bastions!
        if i in (1, 2, 3, 4):
            mid = 0.5 * L
            gun = [
                ('timber', box(mid - 0.35, mid + 0.35, 8.6, 9.1, -0.8, 0.4)),
                ('iron', tapered_quad_prism((mid - 0.16, -0.85), (mid + 0.16, -0.85), (mid + 0.11, 1.25), (mid - 0.11, 1.25),
                                            (mid - 0.16, -0.85), (mid + 0.16, -0.85), (mid + 0.11, 1.25), (mid - 0.11, 1.25), 9.0, 9.28)),
            ]
            yield from place_on_segment(gun, p0, p1, 0.0)

    # Corner Renaissance Sentry Échauguettes perched on the coastal bastions!
    for bx, bz in [(0.0, -20.5), (25.5, -2.0), (-25.5, 2.0)]:
        yield from bartizan_turret(bx, bz, y_corbel=8.8, body_h=2.5, radius=0.92, spire_h=1.8, segs=10, role='limestone', corbel_role='trim', roof_role='sandstone', trim_role='copper')

    # Stepped Exterior Stone Approach Ramp (Rampa del Castillo) climbing up from Portal Fosc to the Templar Citadel!
    for k in range(14):
        xa = -15.5 + k * 0.95
        hy = 1.4 + k * 0.22
        yield 'stair', box(xa, xa + 0.97, 0.0, hy, -16.8, -13.6)


def _templar_fortress_monastery():
    """Severe quadrangular Knights Templar Fortress-Monastery with stacked pointed stone barrel vaults & Papal halls."""
    HX, HZ = KEEP_HX, KEEP_HZ  # 29.6m x 25.2m monumental stone massif!
    yb = KEEP_BASE_Y           # 4.2m ground floor
    y2 = UPPER_HALL_Y          # 11.4m upper floor (Templar Church & Conclave Hall)
    yt = ROOF_TERRACE_Y        # 20.2m flat Mediterranean roof terrace

    # 1. Four Monumental Battered Golden-Ochre Templar Ashlar Outer Walls (y = 4.2..20.2m)!
    k_pts = [(-HX, -HZ), (HX, -HZ), (HX, HZ), (-HX, HZ)]
    for side in range(4):
        p0, p1 = k_pts[side], k_pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        openings = []
        if side == 0:
            # Main South Templar Citadel Entrance Portal & upper Papal Conclave lancets
            openings = [(mid - 1.85, mid + 1.85, yb, yb + 4.4)] + [(4.8 + k * 5.0, 6.2 + k * 5.0, y2 + 2.2, y2 + 5.8) for k in range(5)]
        else:
            openings = [(4.2 + k * 5.2, 5.6 + k * 5.2, y2 + 2.2, y2 + 5.8) for k in range(4)]
            openings += [(5.0 + k * 6.0, 6.0 + k * 6.0, yb + 2.4, yb + 4.6) for k in range(3)]
        # Heavy battered Templar plinth (yb..yb+4.2) + sheer golden ashlar upper wall!
        yield from ashlar_wall(p0, p1, yb - 1.0, yb + 4.2, thick_bot=3.0, thick_top=2.2, course_h=0.74, block_len=1.75, role='talus', openings=openings, quoin_ends=True)
        yield from ashlar_wall(p0, p1, yb + 4.2, yt, thick_bot=2.2, thick_top=2.0, course_h=0.72, block_len=1.65, role='sandstone',
                               openings=openings, stringcourse_ys=(y2, yt - 0.35), string_role='trim', quoin_ends=True)
        yield from wall_walk_paving(p0, p1, yt, 2.0)
        yield from crenellated_parapet(p0, p1, yt, 2.0, role='sandstone', cap_role='coping', machicolation=(side == 0), corbel_proj=0.50, inner_parapet=True)
        if side == 0:
            arc = list(pointed_arch_ring(3.7, 2.0, 2.3, 0.40, n_voussoirs=11, role='voussoir', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=mid, ty=yb + 2.5), p0, p1, 0.0)

    # 2. TWO STACKED MONUMENTAL POINTED BARREL-VAULTED TEMPLAR WINGS (North Church Wing & South Conclave Wing)!
    # Leaving a sunlit central Mediterranean Patio de Armas (x in [-11.5, 11.5], z in [-3.4, 3.4])!
    # Interior courtyard dividing walls with pointed Templar Gothic portals & cloister arches!
    for sz in (-3.6, 3.6):
        p0, p1 = ((-12.8, sz), (12.8, sz)) if sz < 0 else ((12.8, sz), (-12.8, sz))
        op_c = [(3.4 + k * 4.8, 5.8 + k * 4.8, yb, yb + 4.0) for k in range(4)]
        op_c += [(3.4 + k * 4.8, 5.8 + k * 4.8, y2, y2 + 4.2) for k in range(4)]
        yield from ashlar_wall(p0, p1, yb, yt, 1.25, course_h=0.72, block_len=1.55, role='limestone', openings=op_c, stringcourse_ys=(y2,))
        a_parts = []
        for k in range(4):
            sc = 4.6 + k * 4.8
            for fy in (yb, y2):
                arc = list(pointed_arch_ring(2.4, 1.25, 1.32, 0.28, n_voussoirs=9, role='voussoir', key_role='keystone'))
                a_parts.extend(transform_parts(arc, tx=sc, ty=fy + 2.85, tz=0.0))
        yield from place_on_segment(a_parts, p0, p1, 0.0)

    # Ground-floor paved patio + Templar Stables & Guardroom (y = 4.2..11.0): TWO LONG POINTED STONE BARREL VAULTS!
    yield 'flagstone', box(-HX + 1.5, HX - 1.5, yb - 0.30, yb + 0.08, -HZ + 1.5, HZ - 1.5)
    for vz in (CONCLAVE_Z, CHURCH_Z):
        yield from transform_parts(
            barrel_vault(25.2, span=6.8, rise=3.1, thick=0.45, bays=6, n_voussoirs=11, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
            angle=-pi * 0.5, tx=-12.6, ty=yb + 3.4, tz=vz,
        )
        # Upper floor flagstone slab (y = UPPER_HALL_Y) above the ground-floor barrel vaults!
        yield 'flagstone', box(-HX + 1.6, HX - 1.6, y2 - 0.36, y2, vz - 4.0, vz + 4.0)

    # Upper-floor TEMPLAR KNIGHTS' CHURCH (North, z = +7.4) & PAPAL CONCLAVE HALL (South, z = -7.6) (y = 11.4..19.6)!
    for vz in (CONCLAVE_Z, CHURCH_Z):
        yield from transform_parts(
            barrel_vault(25.2, span=6.8, rise=3.6, thick=0.48, bays=6, n_voussoirs=11, pointed=True, role='vault', rib_role='rib', key_role='keystone'),
            angle=-pi * 0.5, tx=-12.6, ty=y2 + 4.2, tz=vz,
        )
        # Engaged stone wall pilasters carrying the heavy transverse vault ribs!
        for b in range(7):
            px = -12.6 + b * (25.2 / 6.0)
            for sgn in (-1, 1):
                yield 'trim', box(px - 0.28, px + 0.28, y2, y2 + 4.25, vz + sgn * 3.35 - 0.24, vz + sgn * 3.35 + 0.24)
        # Flat Mediterranean crenellated limestone roof terrace deck over both vaulted wings (y = ROOF_TERRACE_Y)!
        yield 'flagstone', box(-HX + 1.4, HX - 1.4, yt - 0.38, yt, vz - 4.2, vz + 4.2)

    # Carved Stone Templar Altar & Cross in the East Sanctuary of the Templar Church (z = CHURCH_Z, x = 11.2)!
    yield 'marble', box(9.8, 12.2, y2, y2 + 0.45, CHURCH_Z - 2.4, CHURCH_Z + 2.4)
    yield 'trim', box(10.6, 11.8, y2 + 0.45, y2 + 1.55, CHURCH_Z - 1.4, CHURCH_Z + 1.4)
    yield 'gold', box(11.1, 11.35, y2 + 1.55, y2 + 3.05, CHURCH_Z - 0.12, CHURCH_Z + 0.12)
    yield 'gold', box(11.1, 11.35, y2 + 2.35, y2 + 2.60, CHURCH_Z - 0.58, CHURCH_Z + 0.58)
    # Papal Throne Dais of Pope Benedict XIII (Papa Luna) inside the South Conclave Hall (z = CONCLAVE_Z, x = 10.8)!
    yield 'marble', box(9.8, 12.2, y2, y2 + 0.55, CONCLAVE_Z - 2.2, CONCLAVE_Z + 2.2)
    yield 'gold', box(10.6, 11.6, y2 + 0.55, y2 + 2.25, CONCLAVE_Z - 0.65, CONCLAVE_Z + 0.65)

    # Open-Air Monumental Courtyard Stone Staircase ascending from Patio (y = 4.2) -> Upper Cloister Deck (y = 11.4)!
    n_st = 20
    for k in range(n_st):
        xa = -8.5 + k * (12.0 / n_st)
        hy = yb + (k + 1) * ((y2 - yb) / n_st)
        yield 'stair', box(xa, xa + 12.0 / n_st + 0.02, yb, hy, 1.35, 3.25)
    yield 'flagstone', box(3.5, 11.8, y2 - 0.32, y2, 1.25, 3.45)

    # 3. TOWERING SQUARE TORRE DEL HOMENAJE & MEDITERRANEAN BEACON LANTERN (NW Corner, y = 4.2..30.8m)!
    hx_t, hz_t = HOMENAJE_CX, HOMENAJE_CZ
    thw = 4.0
    t_pts = [(hx_t - thw, hz_t - thw), (hx_t + thw, hz_t - thw), (hx_t + thw, hz_t + thw), (hx_t - thw, hz_t + thw)]
    for side in range(4):
        p0, p1 = t_pts[side], t_pts[(side + 1) % 4]
        yield from ashlar_wall(p0, p1, yt - 1.0, HOMENAJE_Y_TOP, 1.15, 1.05, course_h=0.70, block_len=1.5, role='sandstone',
                               openings=[(3.2, 4.8, yt + 1.8, yt + 4.4)], stringcourse_ys=(HOMENAJE_Y_TOP - 0.3,), quoin_ends=True)
        yield from crenellated_parapet(p0, p1, HOMENAJE_Y_TOP, 1.05, role='sandstone', cap_role='coping', machicolation=True, corbel_proj=0.45)
    yield 'flagstone', box(hx_t - thw + 0.8, hx_t + thw - 0.8, HOMENAJE_Y_TOP - 0.32, HOMENAJE_Y_TOP, hz_t - thw + 0.8, hz_t + thw - 0.8)
    yield from spiral_stair(hx_t, hz_t, 0.30, 1.35, yb, HOMENAJE_Y_TOP - 0.2, n_steps=64, turns=4.0, role='stair', newel_role='limestone')
    # Octagonal Maritime Lighthouse / Beacon Watch Cupola crowning Torre del Homenaje (y = 26.8..30.8m)!
    yield from round_tower(hx_t, hz_t, 1.65, 1.55, HOMENAJE_Y_TOP, HOMENAJE_Y_TOP + 2.4, 0.38, segs=8, course_h=0.60, role='limestone',
                           openings=[(k * pi * 0.5 - 0.2, k * pi * 0.5 + 0.2, HOMENAJE_Y_TOP + 0.6, HOMENAJE_Y_TOP + 2.0) for k in range(4)])
    yield 'gold', cylinder_y(0.55, HOMENAJE_Y_TOP + 0.8, HOMENAJE_Y_TOP + 1.8, hx_t, hz_t, sections=10)  # Glowing beacon brazier!
    yield 'copper', cylinder_y(1.75, HOMENAJE_Y_TOP + 2.4, HOMENAJE_Y_TOP + 2.95, hx_t, hz_t, sections=8)
    yield 'gold', cylinder_y(0.14, HOMENAJE_Y_TOP + 2.95, BEACON_APEX_Y, hx_t, hz_t, sections=8)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Peñíscola Templar Sea Citadel."""
    yield from _sea_peninsula_and_coastal_bastions()
    yield from _templar_fortress_monastery()
