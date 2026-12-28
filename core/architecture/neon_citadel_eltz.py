"""Burg Eltz — Rhineland Fairytale Ganerbenburg Hilltop Spire-Cluster Castle (Germany).

Architectural layout (Y-up metres, clustered tightly around the narrow inner courtyard):
- Steep oval Rhineland slate crag rising 12m above the curving Elzbach river gorge
- Soaring 4-arch stone viaduct bridge (z = -34..-15) ascending straight into the
  fortified southern Gatehouse Bastion
- Eight soaring stacked stone-and-half-timbered (Fachwerk) noble residential towers
  (Rübenach, Rodendorf & Kempenich Houses) encircling a tiny sunlit inner courtyard:
  - Fortified grey slate-ashlar lower walls (y = 0..14m) hugging the oval rock crag
  - Cantilevered pale-plaster & dark-oak Fachwerk upper storeys (y = 14..26m)
  - Six dramatic corbeled Gothic bay-window oriels (Erker) & witch-hat bartizans
  - Fairytale crown of 10 steep blue-slate spires, pitched roofs & gilded finials (y = 39m)
- Vaulted Rübenach Knights' Hall & Treasury beneath the western noble house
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
    place_on_segment,
    pointed_arch_ring,
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
)

# Signature structural coordinates (verified by pytest)
BRIDGE_Z0 = -34.0
BRIDGE_Z1 = -15.5
BRIDGE_N_ARCHES = 4

# Noble residential tower-houses ringing the tiny central courtyard (0, 0)
# (name, cx, cz, hx, hz, y_stone, y_fachwerk, roof_h, has_spire_turret)
HOUSES = [
    ('kempenich_n', 0.0, 10.5, 6.4, 4.4, 14.5, 25.5, 9.8, True),    # Tallest Great Kempenich House (North peak!)
    ('rubenach_w', -10.2, 1.5, 4.6, 6.8, 13.8, 23.6, 8.8, True),    # Rübenach House (West — houses Knights' Hall!)
    ('rodendorf_e', 10.2, 2.0, 4.6, 6.6, 14.0, 24.2, 9.2, True),    # Rodendorf House (East!)
    ('platt_eltz_nw', -9.2, 9.8, 3.8, 4.0, 13.5, 22.8, 8.4, False), # Platt-Eltz corner tower-house (NW)
    ('rodendorf_ne', 9.2, 10.0, 3.8, 4.0, 13.5, 23.2, 8.6, False),  # Rodendorf corner tower-house (NE)
    ('south_gate_w', -7.2, -9.2, 3.8, 3.6, 12.6, 20.5, 7.6, True),  # SW Gatehouse residential tower
    ('south_gate_e', 7.2, -9.2, 3.8, 3.6, 12.6, 20.8, 7.8, True),   # SE Gatehouse residential tower
]

ORIELS = [
    (-14.8, 1.5, 13.5, 1.35, 5.2),    # Famous Rübenach West Oriel (Erker)
    (14.8, 2.0, 14.0, 1.35, 5.4),     # Rodendorf East Oriel
    (0.0, 15.0, 15.2, 1.45, 5.8),     # Kempenich North Oriel overlooking Elzbach
    (-13.2, 9.8, 14.2, 1.15, 4.6),    # NW Spirelet Bartizan
    (13.2, 10.0, 14.2, 1.15, 4.6),    # NE Spirelet Bartizan
    (-11.2, -9.2, 13.0, 1.15, 4.4),   # SW Gate Bartizan
]

PEAK_APEX_Y = 38.0


def _elzbach_crag_and_viaduct():
    """Oval Rhineland slate crag surrounded on 3 sides by the Elzbach river + soaring 4-arch stone bridge!"""
    # Deep forested valley floor & curving turquoise Elzbach stream looping around West, North & East!
    yield 'bedrock', box(-36.0, 36.0, -13.2, -12.2, -38.0, 30.0)
    yield 'water', box(-35.5, 35.5, -12.2, -10.8, -24.0, 29.5)
    # Southern forested ridge approach (z = -38..-31) where the 4-arch stone bridge springs!
    yield 'earth', box(-35.5, 35.5, -12.2, -0.25, -38.0, -32.0)
    yield 'flagstone', box(-6.0, 6.0, -0.25, 0.08, -37.5, -32.0)

    # Steep Oval Slate Crag rising 12m sheer out of the Elzbach loop (r_x ~ 16.5m, r_z ~ 16.5m)!
    n_seg = 18
    tiers = [
        (0.0, -4.0, 1.00, 1.12, 'cliff'),
        (-4.0, -8.2, 1.12, 1.24, 'cliff'),
        (-8.2, -12.2, 1.24, 1.38, 'bedrock'),
    ]
    for yt, yb, st, sb, role in tiers:
        for i in range(n_seg):
            a0, a1 = i * tau / n_seg, (i + 1) * tau / n_seg
            rx, rz = 16.8, 16.2
            yield role, tapered_quad_prism(
                (0.0, 0.0), (0.04, 0.02), (rx * sb * cos(a1), rz * sb * sin(a1)), (rx * sb * cos(a0), rz * sb * sin(a0)),
                (0.0, 0.0), (0.04, 0.02), (rx * st * cos(a1), rz * st * sin(a1)), (rx * st * cos(a0), rz * st * sin(a0)),
                yb, yt,
            )
    # Tiny cobbled Inner Courtyard pavement (y = -0.2..0.08)
    yield 'flagstone', box(-14.5, 14.5, -0.25, 0.08, -13.5, 13.5)

    # SOARING 4-ARCH STONE VIADUCT BRIDGE leaping from South Ridge (z = -34) to Gatehouse (z = -15.5)!
    z0, z1 = BRIDGE_Z0, BRIDGE_Z1
    n_ar = BRIDGE_N_ARCHES
    bay = (z1 - z0) / n_ar
    bw = 2.05
    pier_t = 0.85
    spring_y = -2.4
    for k in range(n_ar + 1):
        pz = z0 + k * bay
        yield 'ashlar', box(-bw - 0.15, bw + 0.15, -12.2, spring_y, pz - pier_t * 0.55, pz + pier_t * 0.55)
        if k < n_ar:
            zc = pz + 0.5 * bay
            arc = list(pointed_arch_ring(bay - pier_t, 2.0, 2 * bw - 0.08, 0.36, n_voussoirs=9, pointed=False, role='voussoir', key_role='keystone'))
            yield from transform_parts(arc, angle=pi * 0.5, ty=spring_y, tz=zc)
            yield 'ashlar', box(-bw, bw, spring_y + 1.85, -0.25, pz + pier_t * 0.22, pz + bay - pier_t * 0.22)
            yield 'flagstone', box(-bw, bw, -0.25, 0.08, pz, pz + bay)
            for sgn in (-1, 1):
                yield 'ashlar', box(sgn * (bw - 0.35), sgn * bw, 0.08, 1.15, pz, pz + bay)
                yield 'coping', box(sgn * (bw - 0.40), sgn * (bw + 0.04), 1.15, 1.30, pz, pz + bay)


def _fachwerk_house(cx: float, cz: float, hx: float, hz: float, y_stone: float, y_fach: float, roof_h: float, *, has_turret: bool = True, vaulted_interior: bool = False):
    """Single soaring Rhineland stone-and-Fachwerk residential tower-house with cantilevered timber upper storeys!"""
    # 1. Fortified Grey Slate-Ashlar Lower Stone Body (y = 0..y_stone)
    pts = [(cx - hx, cz - hz), (cx + hx, cz - hz), (cx + hx, cz + hz), (cx - hx, cz + hz)]
    for side in range(4):
        p0, p1 = pts[side], pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        op = [(mid - 0.72, mid + 0.72, yw, yw + 2.2) for yw in (4.2, 9.2)]
        yield from ashlar_wall(p0, p1, -0.4, y_stone, 1.05, 0.95, course_h=0.72, block_len=1.55, role='ashlar',
                               openings=op, stringcourse_ys=(y_stone - 0.25,), quoin_ends=True)

    # 2. Cantilevered Upper Half-Timbered (Fachwerk) Residential Storeys (projecting 0.45m outward on oak corbels!)
    fhx, fhz = hx + 0.42, hz + 0.42
    # Projecting oak jetted floor beam collar at y_stone
    yield 'timber', box(cx - fhx - 0.08, cx + fhx + 0.08, y_stone - 0.28, y_stone + 0.16, cz - fhz - 0.08, cz + fhz + 0.08)
    f_pts = [(cx - fhx, cz - fhz), (cx + fhx, cz - fhz), (cx + fhx, cz + fhz), (cx - fhx, cz + fhz)]
    n_floors = 2
    fh = (y_fach - y_stone) / n_floors
    for side in range(4):
        p0, p1 = f_pts[side], f_pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Pale-plaster Fachwerk infill walls with casement window openings
        n_bays = max(2, round(L / 2.6))
        bw = L / n_bays
        op_f = [((b + 0.5) * bw - 0.58, (b + 0.5) * bw + 0.58, y_stone + lv * fh + 1.0, y_stone + lv * fh + 3.1)
                for lv in range(n_floors) for b in range(n_bays)]
        yield from ashlar_wall(p0, p1, y_stone + 0.16, y_fach, 0.65, course_h=0.80, block_len=1.8, role='plaster', openings=op_f)
        # Signature Rhineland Dark-Oak Fachwerk Timber Frame Grid (vertical studs, horizontal plates & sills)!
        fw = []
        for lv in range(n_floors + 1):
            ty = y_stone + lv * fh
            fw.append(('timber', box(0.0, L, ty - 0.14, ty + 0.14, 0.26, 0.42)))
        for b in range(n_bays + 1):
            sx = b * bw
            fw.append(('timber', box(sx - 0.12, sx + 0.12, y_stone, y_fach, 0.26, 0.42)))
        yield from place_on_segment(fw, p0, p1, 0.0)

    # Interior Floors (and vaulted Gothic Knights' Hall inside Rübenach House!)
    for fy in (5.2, 10.2, y_stone, y_stone + fh):
        yield 'flagstone', box(cx - hx + 0.8, cx + hx - 0.8, fy - 0.28, fy, cz - hz + 0.8, cz + hz - 0.8)
    if vaulted_interior:
        # Vaulted Gothic Rübenach Knights' Hall (Rittersaal) with central stone column & quadripartite rib vaults!
        for b in range(3):
            zc = cz - hz + 2.2 + b * ((2 * hz - 4.4) / 2.0)
            yield from transform_parts(
                rib_vault_bay(2 * hx - 2.2, 4.2, 6.2, 2.6, rib_t=0.18, web_t=0.15, role='plaster', rib_role='trim', boss_role='gold'),
                tx=cx, tz=zc,
            )

    # 3. Steep Pitched Rhineland Blue-Slate Hipped Roof + Gilded Finials & Slender Corner Spirelet!
    n_r = 7
    for j in range(n_r):
        t0, t1 = j / n_r, (j + 1) / n_r
        # Slight ridge elongation along the longer axis
        sx_t = 0.88 if hx <= hz else 0.62
        sz_t = 0.62 if hx <= hz else 0.88
        rx0, rx1 = (fhx + 0.45) * (1.0 - sx_t * t0), (fhx + 0.45) * (1.0 - sx_t * t1)
        rz0, rz1 = (fhz + 0.45) * (1.0 - sz_t * t0), (fhz + 0.45) * (1.0 - sz_t * t1)
        ry0, ry1 = y_fach + roof_h * t0, y_fach + roof_h * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (cx - rx0, cz - rz0), (cx + rx0, cz - rz0), (cx + rx0, cz + rz0), (cx - rx0, cz + rz0),
            (cx - rx1, cz - rz1), (cx + rx1, cz - rz1), (cx + rx1, cz + rz1), (cx - rx1, cz + rz1),
            ry0, ry1,
        )
    # Gilded Rhineland copper-and-gold roof ridge & tall banner weathervanes!
    yield 'gold', cylinder_y(0.11, y_fach + roof_h - 0.2, y_fach + roof_h + 2.6, cx, cz, sections=8)
    yield 'gold', box(cx - 0.05, cx + 0.65, y_fach + roof_h + 1.65, y_fach + roof_h + 2.25, cz - 0.04, cz + 0.04)

    # Tall slender round slate-spired staircase turret clinging to the courtyard face!
    if has_turret:
        ang_c = np.arctan2(-cz, -cx)
        tx = cx + (min(hx, hz) + 0.35) * cos(ang_c)
        tz = cz + (min(hx, hz) + 0.35) * sin(ang_c)
        yield from round_tower(tx, tz, 1.55, 1.55, 0.0, y_fach + 1.4, 0.42, segs=12, course_h=0.72, role='plaster')
        yield from conical_spire(tx, tz, 1.85, y_fach + 1.4, height=6.8, segs=12, tiers=7, role='blueslate', trim_role='gold', finial_h=1.6, bell_flare=0.20)
        yield from spiral_stair(tx, tz, 0.24, 1.08, 0.0, y_fach, n_steps=54, turns=3.5, role='stair', newel_role='ashlar')


def _south_gatehouse_and_oriels():
    """Fortified South Gatehouse arch linking SW & SE houses + 6 iconic overhanging Gothic Oriels (Erker)!"""
    # South Gatehouse Curtain Bridge linking SW (-7.2,-9.2) and SE (+7.2,-9.2) houses over the viaduct entrance!
    yield from ashlar_wall((-4.0, -10.8), (4.0, -10.8), 0.0, 12.8, 1.35, course_h=0.68, block_len=1.4, role='ashlar',
                           openings=[(2.1, 5.9, 0.0, 4.2), (3.1, 4.9, 6.8, 9.6)])
    yield from crenellated_parapet((-4.0, -10.8), (4.0, -10.8), 12.8, 1.35, role='ashlar', cap_role='coping', machicolation=True, corbel_proj=0.45)
    arc = list(pointed_arch_ring(3.8, 1.95, 1.55, 0.36, n_voussoirs=9, role='voussoir', key_role='keystone'))
    yield from transform_parts(arc, tx=0.0, ty=2.3, tz=-10.8)

    # Six dramatic cantilevered Gothic Bay-Window Oriels (Erker) & Witch-Hat Bartizans jutting over the abyss!
    for ox, oz, y_c, r_o, sp_h in ORIELS:
        yield from bartizan_turret(
            ox, oz, y_corbel=y_c, body_h=4.8, radius=r_o, spire_h=sp_h,
            segs=8, role='plaster', corbel_role='ashlar', roof_role='blueslate', trim_role='gold',
        )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Burg Eltz."""
    yield from _elzbach_crag_and_viaduct()
    for name, cx, cz, hx, hz, ys, yf, rh, has_t in HOUSES:
        yield from _fachwerk_house(cx, cz, hx, hz, ys, yf, rh, has_turret=has_t, vaulted_interior=(name == 'rubenach_w'))
    yield from _south_gatehouse_and_oriels()
