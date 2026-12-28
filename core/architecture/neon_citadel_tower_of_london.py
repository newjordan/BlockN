"""Tower of London — White Tower Norman Keep, Concentric Curtains & Traitors' Gate.

Architectural layout (Y-up metres, centered on the White Tower & Inner Ward):
- River Thames waterfront along the south wharf (z = -40..-29) feeding a broad
  rectangular flooded Royal Moat around the West, North & East flanks
- Outer Concentric Curtain Wall (y = -2.0..8.2) with round corner mounts and the
  iconic Traitors' Gate (St. Thomas's Tower, z = -26.5): wide low 11m water-arch
  opening directly onto a tidal Thames barge basin under an iron water-portcullis
- Inner High Concentric Curtain (44m x 36m, y = 0..13.2) with Bloody Tower gatehouse,
  Wakefield Tower, Bell Tower, Beauchamp Tower, Salt Tower & corner bastions
- William the Conqueror's 1078 White Tower Norman Keep (24m x 20m, y = 0..24.8m) in
  pale Caen limestone with pilaster buttresses, 3 square + 1 cylindrical NE corner
  turrets crowned by iconic ogee lead-blue cupolas & gilded weathervanes (y = 33.5m)
- Projecting semicircular SE Apse & full interior Romanesque arcade + tunnel vault
  of the Chapel of St. John the Evangelist inside the White Tower
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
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
    portcullis_grate,
    prism_quad,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
WHITE_CX = 0.0
WHITE_CZ = 2.0
WHITE_HX = 11.8
WHITE_HZ = 9.8
WHITE_Y_TOP = 24.4
WHITE_CUPOLA_APEX_Y = 33.4

TRAITORS_GATE_Z = -26.5
TRAITORS_SPAN = 10.6
BLOODY_TOWER_Z = -17.5

# White Tower 4 corner turrets: SW(sq), SE(sq), NW(sq), NE(round!)
WHITE_TURRETS = [
    (-WHITE_HX, WHITE_CZ - WHITE_HZ, False),
    (WHITE_HX, WHITE_CZ - WHITE_HZ, False),
    (-WHITE_HX, WHITE_CZ + WHITE_HZ, False),
    (WHITE_HX, WHITE_CZ + WHITE_HZ, True),   # Iconic cylindrical NE turret!
]


def _thames_and_royal_moat():
    """River Thames waterfront, Traitors' Gate barge basin & broad rectangular flooded Royal Moat."""
    yield 'bedrock', box(-44.0, 44.0, -3.8, -2.8, -42.0, 38.0)
    # River Thames & broad encircling Royal Moat water (y = -2.8..-1.25)
    yield 'water', box(-43.5, 43.5, -2.8, -1.25, -41.5, 36.5)
    # Outer London city quay banks framing West, North & East edges of the Royal Moat
    yield 'earth', box(-44.0, 44.0, -2.8, 0.25, 32.5, 38.0)
    yield 'earth', box(-44.0, -37.5, -2.8, 0.25, -29.0, 32.5)
    yield 'earth', box(37.5, 44.0, -2.8, 0.25, -29.0, 32.5)

    # Outer Ward Island Plateau (x in [-30, 30], z in [-26.5, 25.5]) — leave Traitors' Gate tidal water basin open!
    yield 'darkstone', box(-30.2, 30.2, -2.8, -0.25, -18.0, 25.8)
    yield 'darkstone', box(-30.2, -6.2, -2.8, -0.25, -26.8, -18.0)
    yield 'darkstone', box(6.2, 30.2, -2.8, -0.25, -26.8, -18.0)
    yield 'flagstone', box(-29.8, 29.8, -0.25, 0.06, -18.0, 25.4)
    yield 'flagstone', box(-29.8, -6.2, -0.25, 0.06, -26.4, -18.0)
    yield 'flagstone', box(6.2, 29.8, -0.25, 0.06, -26.4, -18.0)
    # Stone Thames Wharf Promenade flanking Traitors' Gate water entry (z = -29.5..-26.5)
    yield 'flagstone', box(-31.5, -6.2, -0.4, 0.05, -29.5, -26.5)
    yield 'flagstone', box(6.2, 31.5, -0.4, 0.05, -29.5, -26.5)
    yield 'darkstone', box(-31.5, -6.2, -2.8, -0.4, -29.5, -26.5)
    yield 'darkstone', box(6.2, 31.5, -2.8, -0.4, -29.5, -26.5)


def _concentric_curtains_and_traitors_gate():
    """Outer Concentric Curtain with Traitors' Gate water-arch + Inner High Curtain with Bloody & Wakefield Towers."""
    # 1. OUTER CONCENTRIC CURTAIN WALL (x = +/-29.8, z = -26.4..+25.4, y = -1.6..7.8m)
    out_segs = [
        ((-29.8, -26.4), (-6.2, -26.4), False),     # South-West River Wharf Wall
        ((6.2, -26.4), (29.8, -26.4), False),       # South-East River Wharf Wall
        ((29.8, -26.4), (29.8, 25.4), False),       # East Moat Curtain
        ((29.8, 25.4), (-29.8, 25.4), False),       # North Moat Curtain
        ((-29.8, 25.4), (-29.8, -26.4), True),      # West Moat Curtain (Byward Gate Bridge entry!)
    ]
    for p0, p1, is_west in out_segs:
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        op = [(L - 10.5, L - 6.5, 0.0, 4.0)] if is_west else []
        yield from ashlar_wall(p0, p1, -2.0, 1.4, 2.4, 1.75, course_h=0.74, block_len=1.85, role='darkstone', openings=op)
        yield from ashlar_wall(p0, p1, 1.4, 7.6, 1.75, 1.55, course_h=0.72, block_len=1.80, role='ashlar', openings=op, stringcourse_ys=(7.2,))
        yield from wall_walk_paving(p0, p1, 7.6, 1.55)
        yield from crenellated_parapet(p0, p1, 7.6, 1.55, role='ashlar', cap_role='coping')
        if is_west:
            # West Moat Stone Causeway entering Byward Tower!
            yield 'flagstone', box(-38.5, -29.5, -0.3, 0.08, -19.5, -15.5)
            yield 'darkstone', box(-38.5, -29.5, -2.8, -0.3, -19.6, -15.4)

    # Four Outer Corner Bastion Mounts (Legge's Mount NW, Brass Mount NE, Develin SE, Byward SW)
    for cx, cz, r, yt in [
        (-29.8, 25.4, 5.2, 9.6),    # Legge's Mount
        (29.8, 25.4, 5.2, 9.6),     # Brass Mount
        (29.8, -26.4, 3.8, 9.8),    # Develin Tower
        (-29.8, -26.4, 4.0, 10.2),  # Middle/Byward SW Bastion
    ]:
        yield from round_tower(cx, cz, r + 0.5, r, -2.2, yt, 1.15, segs=18, course_h=0.74, role='ashlar')
        yield from round_tower_crown(cx, cz, r, yt, segs=18, role='ashlar', machicolation=False)

    # ICONIC TRAITORS' GATE (ST. THOMAS'S TOWER, x in [-6.2, 6.2], z = -26.5)!
    # Daring wide 10.6m low water-arch spanning straight over the tidal Thames barge basin under an iron water-portcullis!
    tz = TRAITORS_GATE_Z
    # Twin flanking circular river turrets clasping Traitors' Gate (x = +/-6.8, z = -26.5)
    for sgn in (-1, 1):
        yield from round_tower(sgn * 6.8, tz, 3.2, 3.0, -2.4, 11.4, 0.85, segs=16, course_h=0.68, role='ashlar', stringcourse_ys=(11.0,))
        yield from round_tower_crown(sgn * 6.8, tz, 3.0, 11.4, segs=16, role='ashlar', machicolation=False)
        yield from conical_spire(sgn * 6.8, tz, 3.2, 13.3, height=4.4, segs=16, tiers=5, role='blueslate', trim_role='copper', finial_h=0.8)
    # Wide low Tudor/Edwardian Traitors' Gate Water Arch (span = 10.6m, springing right at water level y = -1.2 -> crown y = 2.8!)
    t_arch = list(pointed_arch_ring(TRAITORS_SPAN, 3.8, 4.6, 0.65, n_voussoirs=17, pointed=False, role='voussoir', key_role='keystone'))
    yield from transform_parts(t_arch, ty=-1.1, tz=tz)
    # Iron water-portcullis suspended directly above the dark tidal barge entrance!
    yield from transform_parts(portcullis_grate(TRAITORS_SPAN - 0.8, 3.6, n_bars=11, n_rails=4), ty=0.45, tz=tz - 1.6)
    # Upper St. Thomas's Tower stone & half-timbered residential hall riding right atop the wide water arch (y = 3.2..10.8)!
    yield from ashlar_wall((-5.8, tz - 2.2), (5.8, tz - 2.2), 3.0, 9.8, 1.0, course_h=0.68, block_len=1.5, role='ashlar',
                           openings=[(2.2, 3.8, 5.2, 8.2), (5.0, 6.6, 5.2, 8.2), (7.8, 9.4, 5.2, 8.2)])
    yield from ashlar_wall((5.8, tz + 2.2), (-5.8, tz + 2.2), 3.0, 9.8, 1.0, course_h=0.68, block_len=1.5, role='ashlar',
                           openings=[(2.2, 3.8, 5.2, 8.2), (7.8, 9.4, 5.2, 8.2)])
    yield 'flagstone', box(-5.6, 5.6, 2.95, 3.3, tz - 2.0, tz + 2.0)
    # Pitched blue-slate roof over St. Thomas's Tower
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = 2.5 * (1.0 - 0.88 * t0), 2.5 * (1.0 - 0.88 * t1)
        ry0, ry1 = 9.8 + 3.2 * t0, 9.8 + 3.2 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (-5.9, tz - w0), (5.9, tz - w0), (5.9, tz + w0), (-5.9, tz + w0),
            (-5.9, tz - w1), (5.9, tz - w1), (5.9, tz + w1), (-5.9, tz + w1),
            ry0, ry1,
        )

    # 2. INNER HIGH CONCENTRIC CURTAIN WALL (x = +/-21.5, z = -17.5..+18.5, y = 0..12.8m) & 8 MURAL TOWERS!
    IX, IZ0, IZ1 = 21.5, -17.5, 18.5
    in_pts = [(-IX, IZ0), (IX, IZ0), (IX, IZ1), (-IX, IZ1)]
    for i in range(4):
        p0, p1 = in_pts[i], in_pts[(i + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Bloody Tower gateway breach on South Inner Curtain (i == 0, centered at x = 0)!
        op = [(0.5 * L - 2.1, 0.5 * L + 2.1, 0.0, 4.4)] if i == 0 else []
        yield from ashlar_wall(p0, p1, 0.0, 2.4, 2.6, 2.0, course_h=0.72, block_len=1.75, role='darkstone', openings=op)
        yield from ashlar_wall(p0, p1, 2.4, 12.6, 2.0, 1.8, course_h=0.72, block_len=1.70, role='ashlar', openings=op, stringcourse_ys=(12.2,))
        yield from wall_walk_paving(p0, p1, 12.6, 1.8)
        yield from crenellated_parapet(p0, p1, 12.6, 1.8, role='ashlar', cap_role='coping', inner_parapet=True)

    # Square Bloody Tower Gatehouse (0, -17.5) facing Traitors' Gate across Water Lane + Cylindrical Wakefield Tower beside it!
    bt_hw = 3.8
    bt_pts = [(-bt_hw, BLOODY_TOWER_Z - 3.2), (bt_hw, BLOODY_TOWER_Z - 3.2), (bt_hw, BLOODY_TOWER_Z + 3.2), (-bt_hw, BLOODY_TOWER_Z + 3.2)]
    for s in range(4):
        qa, qb = bt_pts[s], bt_pts[(s + 1) % 4]
        op_b = [(bt_hw - 2.0, bt_hw + 2.0, 0.0, 4.2)] if s in (0, 2) else []
        yield from ashlar_wall(qa, qb, 0.0, 16.4, 1.15, course_h=0.68, block_len=1.5, role='ashlar', openings=op_b, quoin_ends=True)
        yield from crenellated_parapet(qa, qb, 16.4, 1.15, role='ashlar', cap_role='coping')
    yield from transform_parts(pointed_arch_ring(4.0, 2.0, 1.35, 0.36, n_voussoirs=9, role='voussoir'), ty=2.3, tz=BLOODY_TOWER_Z - 3.0)
    yield from transform_parts(portcullis_grate(3.8, 3.8, n_bars=6, n_rails=4), ty=1.4, tz=BLOODY_TOWER_Z - 2.4)

    # Inner Mural Drum Towers (Wakefield, Bell, Beauchamp, Devereux, Bowyer, Martin, Salt, Lanthorn)!
    inner_towers = [
        (7.8, IZ0, 4.4, 16.8),      # Wakefield Tower (massive cylindrical keep beside Bloody Tower!)
        (-IX, IZ0, 4.3, 16.2),      # Bell Tower (SW)
        (-IX, 0.5, 4.2, 16.4),      # Beauchamp Tower (West D-tower)
        (-IX, IZ1, 4.1, 15.8),      # Devereux Tower (NW)
        (0.0, IZ1, 4.0, 15.6),      # Bowyer Tower (North)
        (IX, IZ1, 4.2, 16.0),       # Martin Tower (NE)
        (IX, 0.5, 4.0, 15.6),       # Broad Arrow Tower (East)
        (IX, IZ0, 4.3, 16.2),       # Salt Tower (SE)
    ]
    for cx, cz, r, yt in inner_towers:
        yield from round_tower(cx, cz, r + 0.45, r, 0.0, yt, 1.05, segs=16, course_h=0.72, role='ashlar', stringcourse_ys=(yt - 0.4,))
        yield from round_tower_crown(cx, cz, r, yt, segs=16, role='ashlar', cap_role='coping', machicolation=False)


def _ogee_cupola(cx: float, cz: float, r_base: float, y_base: float, height: float, segs: int = 12):
    """Iconic Tudor/Stuart black-lead/blue-slate ogee onion-dome cupola & gilded royal weathervane!"""
    tiers = 8
    # Classic bell-swelled ogee profile: widens slightly then tapers cleanly to an elegant needle tip!
    radii_frac = [1.02, 1.12, 1.04, 0.84, 0.56, 0.34, 0.18, 0.08, 0.03]
    for j in range(tiers):
        r0 = r_base * radii_frac[j]
        r1 = r_base * radii_frac[j + 1]
        y0 = y_base + height * j / tiers
        y1 = y_base + height * (j + 1) / tiers + 0.03
        for i in range(segs):
            a0, a1 = i * tau / segs, (i + 1) * tau / segs
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            yield 'blueslate', tapered_quad_prism(
                (cx + 0.04 * ca0, cz + 0.04 * sa0), (cx + 0.04 * ca1, cz + 0.04 * sa1),
                (cx + r0 * ca1, cz + r0 * sa1), (cx + r0 * ca0, cz + r0 * sa0),
                (cx + 0.03 * ca0, cz + 0.03 * sa0), (cx + 0.03 * ca1, cz + 0.03 * sa1),
                (cx + r1 * ca1, cz + r1 * sa1), (cx + r1 * ca0, cz + r1 * sa0),
                y0, y1,
            )
    # Gilded Royal Crown & Weathervane Banner at the cupola apex!
    yt = y_base + height
    yield 'gold', cylinder_y(0.11, yt - 0.1, yt + 2.35, cx, cz, sections=8)
    yield 'gold', cylinder_y(0.28, yt + 0.35, yt + 0.72, cx, cz, sections=8)
    yield 'gold', box(cx - 0.04, cx + 0.75, yt + 1.45, yt + 2.05, cz - 0.04, cz + 0.04)


def _white_tower_and_st_johns_chapel():
    """William the Conqueror's 1078 White Tower in pale Caen Limestone + vaulted Romanesque Chapel of St. John!"""
    cx, cz = WHITE_CX, WHITE_CZ
    hx, hz = WHITE_HX, WHITE_HZ  # 23.6m x 19.6m Norman Great Keep!
    yt = WHITE_Y_TOP             # 24.4m parapet level

    # 1. Four Pale Caen-Limestone Norman Keep Walls with Classic Pilaster Buttresses & Round-Headed Windows!
    w_pts = [(cx - hx, cz - hz), (cx + hx, cz - hz), (cx + hx, cz + hz), (cx - hx, cz + hz)]
    for side in range(4):
        p0, p1 = w_pts[side], w_pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_bays = 4 if side in (0, 2) else 3
        bw = L / n_bays
        openings = []
        for b in range(n_bays):
            sc = (b + 0.5) * bw
            # Three monumental storeys of Norman round-headed arched windows (skip SE apse zone on side 0/1)
            for wy in (5.2, 11.4, 17.8):
                openings.append((sc - 0.85, sc + 0.85, wy, wy + 3.2))
        # Battered Norman stone plinth (y = 0..3.6) + pale Caen limestone main keep shaft!
        yield from ashlar_wall(p0, p1, 0.0, 3.6, thick_bot=3.1, thick_top=2.3, course_h=0.72, block_len=1.65, role='limestone', quoin_ends=True)
        yield from ashlar_wall(p0, p1, 3.6, yt, thick_bot=2.3, thick_top=2.1, course_h=0.70, block_len=1.60, role='limestone',
                               openings=openings, stringcourse_ys=(10.4, 16.8, yt - 0.35), string_role='trim', quoin_ends=True)
        yield from crenellated_parapet(p0, p1, yt, 2.1, role='limestone', cap_role='trim', merlon_w=1.25, embrasure_w=0.68, merlon_h=1.25)

        # Classic Norman Shallow Vertical Pilaster Buttresses & Round-Headed Window Archivolts!
        p_parts = []
        for b in range(1, n_bays):
            sx = b * bw
            p_parts.append(('trim', box(sx - 0.55, sx + 0.55, 0.0, yt, 0.95, 1.38)))
        for b in range(n_bays):
            sc = (b + 0.5) * bw
            for wy in (5.2, 11.4, 17.8):
                arc = list(pointed_arch_ring(1.7, 0.82, 0.95, 0.22, n_voussoirs=7, pointed=False, role='trim', key_role='keystone'))
                p_parts.extend(transform_parts(arc, tx=sc, ty=wy + 2.45, tz=0.75))
                p_parts.append(('trim', cylinder_y(0.08, wy, wy + 2.55, sc, 0.92, sections=8)))
        yield from place_on_segment(p_parts, p0, p1, 0.0)

    # 2. FOUR ICONIC CORNER TURRETS (3 Square + 1 Cylindrical NE Turret) WITH OGEE LEAD CUPOLAS & GOLD WEATHERVANES!
    for tx, tz, is_round in WHITE_TURRETS:
        t_top = yt + 4.4  # 28.8m turret cornice
        if is_round:
            yield from round_tower(tx, tz, 3.25, 3.15, 0.0, t_top, 0.85, segs=18, course_h=0.70, role='limestone', stringcourse_ys=(yt, t_top - 0.3))
            yield from round_tower_crown(tx, tz, 3.15, t_top, segs=18, role='limestone', cap_role='trim', machicolation=False)
            yield from spiral_stair(tx, tz, 0.34, 1.95, 0.0, t_top - 0.4, n_steps=72, turns=4.5, role='stair', newel_role='trim')
            yield from _ogee_cupola(tx, tz, 3.0, t_top + 1.4, height=4.4, segs=14)
        else:
            thw = 2.75
            t_pts = [(tx - thw, tz - thw), (tx + thw, tz - thw), (tx + thw, tz + thw), (tx - thw, tz + thw)]
            for s in range(4):
                qa, qb = t_pts[s], t_pts[(s + 1) % 4]
                yield from ashlar_wall(qa, qb, yt - 0.5, t_top, 0.85, course_h=0.70, block_len=1.4, role='limestone', quoin_ends=True)
                yield from crenellated_parapet(qa, qb, t_top, 0.85, role='limestone', cap_role='trim', merlon_w=1.0, embrasure_w=0.55)
            yield from _ogee_cupola(tx, tz, 2.55, t_top + 1.4, height=4.2, segs=12)

    # 3. PROJECTING SEMICIRCULAR SE APSE & FULL ROMANESQUE INTERIOR OF ST. JOHN'S CHAPEL (y = 9.8..18.8)!
    # Semicircular apse projecting proudly out of the East wall's southern half (x = WHITE_HX, z = WHITE_CZ - 4.2)!
    ax, az = WHITE_HX, WHITE_CZ - 4.2
    ar = 4.6
    yield from round_tower(ax, az, ar + 0.4, ar, 0.0, yt - 1.2, 1.25, segs=18, course_h=0.70, role='limestone',
                           openings=[(a - 0.14, a + 0.14, 11.4, 14.8) for a in (-0.95, -0.45, 0.0, 0.45, 0.95)],
                           stringcourse_ys=(10.4, 16.8, yt - 1.5))
    yield from round_tower_crown(ax, az, ar, yt - 1.2, segs=18, role='limestone', cap_role='trim', machicolation=False)

    # Interior Floors of the White Tower (Basement, Main Floor y=9.8, Upper Gallery y=16.8, Roof Deck y=24.0)
    # Central massive Norman spine wall running North-South (x = 0) dividing the Great Hall from St. John's Chapel!
    yield from ashlar_wall((0.0, cz - hz + 2.0), (0.0, cz + hz - 2.0), 0.0, yt - 0.6, 1.35, course_h=0.74, block_len=1.6, role='limestone',
                           openings=[(4.5, 7.5, 0.0, 3.8), (4.5, 7.5, 9.8, 13.6), (11.5, 14.5, 9.8, 13.6)])
    for fy in (4.8, 9.8, 16.8, yt - 0.4):
        # Leave double-height St. John's Chapel nave (x > 1.2, z < 1.5) open between y=9.8 and y=18.2!
        yield 'flagstone', box(cx - hx + 1.8, 0.0, fy - 0.32, fy, cz - hz + 1.8, cz + hz - 1.8)
        if fy != 16.8:
            yield 'flagstone', box(0.0, cx + hx - 1.8, fy - 0.32, fy, cz - hz + 1.8, cz + hz - 1.8)
        else:
            yield 'flagstone', box(0.0, cx + hx - 1.8, fy - 0.32, fy, cz + 1.5, cz + hz - 1.8)

    # ST. JOHN'S CHAPEL ROMANESQUE COLONNADE & TUNNEL VAULT (x in [1.8, 13.5], z = -2.2, y = 9.8..18.2)!
    # Twelve stout cylindrical Norman piers with cushion capitals + semicircular Romanesque arcade + barrel vault!
    for sgn in (-1, 1):
        pz = az + sgn * 2.5
        for k in range(4):
            px = 2.4 + k * 2.5
            yield 'trim', cylinder_y(0.36, 9.8, 13.4, px, pz, sections=12)
            yield 'keystone', box(px - 0.48, px + 0.48, 13.3, 13.75, pz - 0.48, pz + 0.48)  # Norman cushion capital!
            if k < 3:
                arc = list(pointed_arch_ring(1.78, 0.88, 0.65, 0.28, n_voussoirs=7, pointed=False, role='voussoir'))
                yield from transform_parts(arc, tx=px + 1.25, ty=13.75, tz=pz)
    # Semicircular Stone Tunnel Barrel Vault crowning the Chapel of St. John the Evangelist!
    yield from transform_parts(
        barrel_vault(10.2, span=5.0, rise=2.45, thick=0.42, bays=4, n_voussoirs=11, pointed=False, role='vault', rib_role='trim'),
        angle=-pi * 0.5, tx=1.8, ty=15.0, tz=az,
    )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of the Tower of London."""
    yield from _thames_and_royal_moat()
    yield from _concentric_curtains_and_traitors_gate()
    yield from _white_tower_and_st_johns_chapel()
