"""Castel Sant'Angelo & Ponte Sant'Angelo — Hadrian's Mausoleum & Papal Citadel (Rome).

Architectural layout (Y-up metres, centered on Hadrian's cylindrical drum):
- Tiber River waterfront & iconic 5-arch Roman travertine Ponte Sant'Angelo bridge
  (z = -56..-26) lined with 10 marble angel statue pedestals approaching the South Gate
- Four-corner Papal Renaissance star-bastion enceinte (brick & travertine battered walls,
  sentry échauguettes, encircling ditch) + elevated Passetto di Borgo escape wall (West)
- Square Roman travertine podium (36m x 36m, y = 0..7.5) with 4 corner round torrioni
- Hadrian's colossal Cylindrical Roman Drum (r = 17.5m, y = 7.5..21.5) featuring:
  - Internal Helical Roman Spiral Ramp (Rampa Elicoidale) ascending 360° inside the drum
    from the entrance atrium (y = 1.0) straight up to the central vaulted Urn Chamber (y = 13.5)
  - Projecting Renaissance Papal Loggia of Julius II overlooking the Tiber River
- Stepped Renaissance Papal Apartments, arched Cortile dell'Angelo, Terrace of the Angel
  (y = 29.0) & crowning winged bronze Archangel Michael statue at y = 35.2m
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    crenellated_parapet,
    cylinder_y,
    floor_disk,
    place_on_segment,
    pointed_arch_ring,
    prism_quad,
    round_tower,
    round_tower_crown,
    tapered_quad_prism,
    transform_parts,
)

# Signature structural coordinates (verified by pytest)
DRUM_R = 17.4
DRUM_Y0 = 7.4
DRUM_Y1 = 21.4

RAMP_R_IN = 10.6
RAMP_R_OUT = 14.2
RAMP_Y0 = 1.2
RAMP_Y1 = 13.2
RAMP_SEGS = 48

BRIDGE_Z0 = -54.0
BRIDGE_Z1 = -26.0
BRIDGE_N_ARCHES = 5
ANGEL_STATUE_ZS = (-50.5, -45.0, -39.5, -34.0, -28.5)  # 5 pairs = 10 Bernini angels!

ANGEL_APEX_Y = 35.2


def _tiber_and_ponte_sant_angelo():
    """Tiber River channel, northern embankment & iconic 5-arch Roman Ponte Sant'Angelo with 10 angels."""
    # Tiber River flowing E-W across south front (z in [-56, -24])
    yield 'bedrock', box(-44.0, 44.0, -5.2, -3.8, -58.0, 36.0)
    yield 'water', box(-43.5, 43.5, -3.8, -2.0, -56.0, -24.5)
    # Stone Tiber embankment quays (Lungotevere) on north (z = -24.5) & south (z = -56.0) banks
    yield 'travertine', box(-43.5, 43.5, -3.8, 0.0, -24.5, 35.5)
    yield 'travertine', box(-43.5, 43.5, -3.8, 0.0, -58.0, -54.0)
    yield from ashlar_wall((-43.0, -24.5), (43.0, -24.5), -3.8, 0.35, 1.4, role='travertine', course_h=0.72, block_len=2.0)

    # FIVE-ARCH ROMAN TRAVERTINE PONTE SANT'ANGELO BRIDGE (z = -54..-26)
    z0, z1 = BRIDGE_Z0, BRIDGE_Z1
    n_ar = BRIDGE_N_ARCHES
    bay = (z1 - z0) / n_ar  # 5.6m per arch
    bw = 4.2                # Half-width of bridge roadway
    pier_t = 1.25
    spring_y = -2.2
    deck_y = 0.0

    for k in range(n_ar + 1):
        pz = z0 + k * bay
        # Heavy Roman travertine cutwater pier with triangular upstream/downstream starlings!
        yield 'travertine', box(-bw - 0.5, bw + 0.5, -4.4, spring_y + 0.3, pz - pier_t * 0.65, pz + pier_t * 0.65)
        yield 'travertine', box(-bw, bw, spring_y, deck_y - 0.25, pz - pier_t * 0.5, pz + pier_t * 0.5)
        if k < n_ar:
            zc = pz + 0.5 * bay
            # Semicircular Roman travertine voussoir arch!
            arc = list(pointed_arch_ring(bay - pier_t, 2.05, 2 * bw - 0.1, 0.42, n_voussoirs=11, pointed=False, role='voussoir', key_role='keystone'))
            yield from transform_parts(arc, angle=pi * 0.5, ty=spring_y, tz=zc)
            # Spandrel masonry + travertine roadway deck + classical bridge parapets!
            yield 'travertine', box(-bw, bw, spring_y + 1.85, deck_y - 0.22, pz + pier_t * 0.25, pz + bay - pier_t * 0.25)
            yield 'flagstone', box(-bw, bw, deck_y - 0.22, deck_y + 0.08, pz, pz + bay)
            for sgn in (-1, 1):
                yield 'travertine', box(sgn * (bw - 0.45), sgn * bw, deck_y + 0.08, deck_y + 1.15, pz, pz + bay)
                yield 'trim', box(sgn * (bw - 0.52), sgn * (bw + 0.05), deck_y + 1.15, deck_y + 1.32, pz, pz + bay)

    # TEN BERNINI MARBLE ANGEL STATUES ON CLASSICAL PEDESTALS (5 on West parapet, 5 on East parapet)!
    for az in ANGEL_STATUE_ZS:
        for sgn in (-1, 1):
            ax = sgn * (bw - 0.22)
            # Classical travertine pedestal + white marble angel figure & raised wings!
            yield 'trim', box(ax - 0.45, ax + 0.45, deck_y + 0.08, deck_y + 1.95, az - 0.45, az + 0.45)
            yield 'marble', cylinder_y(0.22, deck_y + 1.95, deck_y + 3.25, ax, az, sections=8)
            yield 'marble', box(ax - 0.14, ax + 0.14, deck_y + 2.45, deck_y + 3.45, az - 0.48, az + 0.48)  # Angel wings
            yield 'marble', cylinder_y(0.14, deck_y + 3.25, deck_y + 3.55, ax, az, sections=8)            # Head


def _papal_star_bastions_and_passetto():
    """Four-corner Papal Renaissance star-bastion enceinte & western elevated Passetto di Borgo corridor."""
    # Four pointed corner Renaissance artillery bastions ringing the square podium (at NE, NW, SE, SW!)
    # Walk CCW around the 4-pointed Papal star bastion perimeter!
    r_curt = 23.8
    r_shld = 27.5
    r_tip = 34.5
    star_pts = []
    for k in range(4):
        ak = 0.25 * pi + k * 0.5 * pi  # 45°, 135°, 225°, 315° (diagonal corners!)
        star_pts.append((r_curt * cos(ak - 0.14 * pi), r_curt * sin(ak - 0.14 * pi)))
        star_pts.append((r_shld * cos(ak - 0.08 * pi), r_shld * sin(ak - 0.08 * pi)))
        star_pts.append((r_tip * cos(ak), r_tip * sin(ak)))
        star_pts.append((r_shld * cos(ak + 0.08 * pi), r_shld * sin(ak + 0.08 * pi)))
        star_pts.append((r_curt * cos(ak + 0.14 * pi), r_curt * sin(ak + 0.14 * pi)))

    n = len(star_pts)
    for i in range(n):
        p0, p1 = star_pts[i], star_pts[(i + 1) % n]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Southern curtain facing Ponte Sant'Angelo (connects SW corner to SE corner -> index 14: from (-x, -y) to (+x, -y))
        is_south_gate = (p0[1] < -19.0 and p1[1] < -19.0 and p0[0] < 0 and p1[0] > 0)
        openings = [(0.5 * L - 2.3, 0.5 * L + 2.3, 0.0, 4.4)] if is_south_gate else []
        yield from ashlar_wall(
            p0, p1, -1.5, 6.2, thick_bot=2.8, thick_top=1.7,
            course_h=0.78, block_len=1.9, role='brick', openings=openings,
            stringcourse_ys=(5.85,), string_role='travertine',
        )
        # Turf/brick artillery parapet atop the star ramparts
        yield from ashlar_wall(p0, p1, 6.2, 7.3, 1.35, 1.15, course_h=0.55, block_len=1.8, role='travertine', openings=openings)
        if is_south_gate:
            arc = list(pointed_arch_ring(4.6, 2.2, 2.2, 0.42, n_voussoirs=11, pointed=False, role='travertine', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=2.3), p0, p1, 0.0)
            # Classical Papal gateway pediment over the South Entrance!
            ped = [
                ('travertine', box(0.5 * L - 3.4, 0.5 * L - 2.3, 0.0, 6.6, 0.5, 1.15)),
                ('travertine', box(0.5 * L + 2.3, 0.5 * L + 3.4, 0.0, 6.6, 0.5, 1.15)),
                ('trim', box(0.5 * L - 3.6, 0.5 * L + 3.6, 6.6, 7.25, 0.45, 1.25)),
                ('travertine', box(0.5 * L - 2.6, 0.5 * L + 2.6, 7.25, 7.95, 0.5, 1.15)),
            ]
            yield from place_on_segment(ped, p0, p1, 0.0)

    # Corner sentry échauguettes at all 4 Renaissance star bastion tips!
    for k in range(4):
        ak = 0.25 * pi + k * 0.5 * pi
        bx, bz = r_tip * cos(ak), r_tip * sin(ak)
        yield from bartizan_turret(bx, bz, y_corbel=6.6, body_h=2.4, radius=0.95, spire_h=2.1, segs=10, role='travertine', corbel_role='trim', roof_role='terracotta', trim_role='copper')

    # Elevated fortified Papal Escape Wall — Passetto di Borgo extending West (x = -43..-24, z = 6.0) toward the Vatican!
    yield from ashlar_wall((-43.0, 6.0), (-23.5, 6.0), 0.0, 7.2, 2.0, 1.75, course_h=0.72, block_len=1.8, role='brick', stringcourse_ys=(6.8,), string_role='travertine')
    yield from crenellated_parapet((-43.0, 6.0), (-23.5, 6.0), 7.2, 1.75, role='brick', cap_role='travertine', merlon_w=1.15, embrasure_w=0.65)


def _hadrians_podium_drum_and_helical_ramp():
    """Square Roman podium with 4 corner torrioni, colossal cylindrical drum & internal 360° Helical Roman Ramp!"""
    # 1. Square Hadrianic Travertine Podium (36m x 36m, y = 0..DRUM_Y0 = 7.4) with 4 corner cylindrical torrioni!
    P = 18.2
    p_pts = [(-P, -P), (P, -P), (P, P), (-P, P)]
    for side in range(4):
        p0, p1 = p_pts[side], p_pts[(side + 1) % 4]
        # South entrance atrium portal opening on side 0 (from (-P,-P) to (P,-P))
        op = [(P - 2.2, P + 2.2, 0.0, 4.6)] if side == 0 else []
        yield from ashlar_wall(p0, p1, 0.0, DRUM_Y0, thick_bot=2.4, thick_top=2.0, course_h=0.74, block_len=1.8,
                               role='travertine', openings=op, stringcourse_ys=(DRUM_Y0 - 0.3,), string_role='trim')
        yield from crenellated_parapet(p0, p1, DRUM_Y0, 2.0, role='travertine', cap_role='trim', machicolation=False, merlon_w=1.25, embrasure_w=0.7)
        if side == 0:
            arc = list(pointed_arch_ring(4.4, 2.2, 2.3, 0.42, n_voussoirs=11, pointed=False, role='trim', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=P, ty=2.4), p0, p1, 0.0)
    # Four round Renaissance corner torrioni (Bastions of Alexander VI) clasping the corners of the square podium!
    for cx, cz in p_pts:
        yield from round_tower(cx, cz, 4.2, 3.8, 0.0, 12.2, 0.95, segs=16, course_h=0.72, role='brick', stringcourse_ys=(7.4, 11.8))
        yield from round_tower_crown(cx, cz, 3.8, 12.2, segs=16, corbel_proj=0.42, role='travertine', machicolation=True)

    # 2. HADRIAN'S COLOSSAL CYLINDRICAL ROMAN MAUSOLEUM DRUM (r = 17.4m, y = 7.4..21.4)!
    # Outer thick Roman brick-and-travertine drum shell (hollow interior exposes the Helical Ramp & Urn Chamber!)
    drum_openings = [
        # Classical Papal windows & Loggia openings around the upper drum
        (k * tau / 12.0 - 0.08, k * tau / 12.0 + 0.08, 15.2, 18.2)
        for k in range(12)
    ] + [
        # Wide triple-arched Papal Loggia of Julius II facing South (-pi/2) overlooking Ponte Sant'Angelo!
        (-0.5 * pi - 0.34, -0.5 * pi + 0.34, 15.6, 19.6),
    ]
    # Lower subterranean/podium cylindrical core supporting the outer wall of the helical ramp (y = 0..DRUM_Y0)
    yield from round_tower(
        0.0, 0.0, DRUM_R - 0.8, DRUM_R - 0.8, 0.0, DRUM_Y0, wall_t=2.4,
        segs=28, course_h=0.74, role='brick',
        openings=[(-0.5 * pi - 0.16, -0.5 * pi + 0.16, 0.0, 4.4)],
    )
    # Main monumental cylindrical Roman drum (y = 7.4..21.4) with alternating travertine cornice bands!
    yield from round_tower(
        0.0, 0.0, DRUM_R, DRUM_R, DRUM_Y0, DRUM_Y1, wall_t=3.0,
        segs=28, course_h=0.74, role='brick', band_role='travertine', band_every=5,
        openings=drum_openings, stringcourse_ys=(DRUM_Y0 + 0.2, 14.4, DRUM_Y1 - 0.4),
    )
    # Renaissance corbeled machicolation & crenellated parapet ringing the entire 110-metre drum circumference!
    yield from round_tower_crown(
        0.0, 0.0, DRUM_R, DRUM_Y1, segs=28, corbel_proj=0.58,
        role='travertine', cap_role='trim', corbel_role='travertine',
        machicolation=True, breast_h=0.85, merlon_h=1.15, deck_r_inner=10.4,
    )

    # Projecting Renaissance Papal Loggia of Pope Julius II (South Drum Face at z = -DRUM_R, y = 15.2..20.2)!
    log_z = -DRUM_R - 0.4
    yield 'travertine', box(-4.8, 4.8, 14.8, 15.5, log_z - 1.2, -DRUM_R + 1.2)
    for lx in (-4.2, -1.4, 1.4, 4.2):
        yield 'marble', cylinder_y(0.24, 15.5, 18.6, lx, log_z - 0.7, sections=10)
        yield 'trim', box(lx - 0.34, lx + 0.34, 18.5, 18.8, log_z - 1.0, log_z - 0.4)
    for xc in (-2.8, 0.0, 2.8):
        l_arc = list(pointed_arch_ring(2.4, 1.15, 0.65, 0.26, n_voussoirs=7, pointed=False, role='trim', key_role='keystone'))
        yield from transform_parts(l_arc, tx=xc, ty=18.75, tz=log_z - 0.7)
    yield 'travertine', box(-4.9, 4.9, 19.9, 20.6, log_z - 1.2, -DRUM_R + 1.0)

    # 3. HADRIAN'S ICONIC HELICAL ROMAN SPIRAL RAMP (RAMPA ELICOIDALE) WINDING 360° INSIDE THE DRUM!
    # Smoothly climbing vaulted travertine & brick ramp (r = 10.6..14.2m, y = 1.2..13.2m) around the central core!
    # Inner cylindrical drum core wall enclosing the central Burial Chamber (r = 8.4..10.6m)
    yield from round_tower(
        0.0, 0.0, RAMP_R_IN, RAMP_R_IN, 0.0, DRUM_Y1 - 0.3, wall_t=2.2,
        segs=24, course_h=0.78, role='brick',
        openings=[
            (-0.5 * pi - 0.22, -0.5 * pi + 0.22, 0.0, 4.2),   # Ground entrance atrium arch
            (0.5 * pi - 0.24, 0.5 * pi + 0.24, 12.6, 16.2),   # Upper entry into Imperial Burial Chamber!
        ],
    )
    # 48 continuous sloped stone ramp wedges & overhead sloped barrel-vault roof blocks forming the 360° spiral!
    dy_r = (RAMP_Y1 - RAMP_Y0) / RAMP_SEGS
    for i in range(RAMP_SEGS):
        a0 = -0.5 * pi + i * tau / RAMP_SEGS
        a1 = -0.5 * pi + (i + 1) * tau / RAMP_SEGS
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        ry0 = RAMP_Y0 + i * dy_r
        ry1 = RAMP_Y0 + (i + 1) * dy_r
        # Sloped travertine ramp roadway slab (U along angle a0->a1, W radial in->out, V thickness)
        p00 = np.array([RAMP_R_IN * ca0, RAMP_R_IN * sa0])
        p10 = np.array([RAMP_R_IN * ca1, RAMP_R_IN * sa1])
        p11 = np.array([RAMP_R_OUT * ca1, RAMP_R_OUT * sa1])
        p01 = np.array([RAMP_R_OUT * ca0, RAMP_R_OUT * sa0])
        from .neon_citadel_masonry import _U, _V, _W, hex_solid
        xz = (1 - _U)[:, None] * ((1 - _W)[:, None] * p00 + _W[:, None] * p01) + _U[:, None] * (
            (1 - _W)[:, None] * p10 + _W[:, None] * p11
        )
        y_slope = ry0 + (ry1 - ry0) * _U
        yield 'stair', hex_solid(np.column_stack((xz[:, 0], y_slope - 0.45 + 0.45 * _V, xz[:, 1])))
        # Overhead helical Roman barrel-vault arch rib following the ramp!
        yield 'vault', hex_solid(np.column_stack((xz[:, 0], y_slope + 3.4 + 0.42 * _V, xz[:, 1])))

    # 4. CENTRAL VAULTED IMPERIAL BURIAL CHAMBER (SALA DELLE URNE, y = 13.0..18.5) & ENTRY ATRIUM!
    yield from floor_disk(0.0, 0.0, 0.2, RAMP_R_IN - 2.0, 12.6, 13.0, segs=16, role='marble')
    yield from floor_disk(0.0, 0.0, 0.2, RAMP_R_IN - 2.0, 0.0, 0.35, segs=16, role='flagstone')
    # Central Roman Imperial Porphyry Urn Pedestal inside the Burial Chamber (y = 13.0..15.2)
    yield 'marble', box(-1.6, 1.6, 13.0, 13.8, -1.6, 1.6)
    yield 'brick', box(-1.1, 1.1, 13.8, 15.1, -1.1, 1.1)
    # Coffered barrel vault ceiling over Hadrian's Burial Chamber (y_spring = 16.0 -> 19.2)
    yield from transform_parts(
        barrel_vault(11.6, span=8.4, rise=2.8, thick=0.45, bays=4, n_voussoirs=11, pointed=False, role='vault', rib_role='trim'),
        tz=-5.8, ty=15.8,
    )
    # Upper Cortile dell'Angelo paved courtyard deck above the Burial Chamber (y = 19.2..19.6)
    yield from floor_disk(0.0, 0.0, 0.2, RAMP_R_IN + 0.4, 19.2, 19.6, segs=16, role='flagstone')


def _papal_apartments_and_archangel():
    """Stepped Renaissance Papal Palace superstructure, Terrace of the Angel & crowning bronze Archangel Michael!"""
    # 1. Renaissance Papal Apartments Ring framing Cortile dell'Angelo (y = 21.4..28.8, rectangular block [-10.5, 10.5] x [-8.5, 10.5])
    px0, px1 = -10.4, 10.4
    pz0, pz1 = -8.6, 10.4
    y0, y1 = DRUM_Y1, 28.6
    # Four Renaissance classical palace facades with arched windows & cornice!
    pts = [(px0, pz0), (px1, pz0), (px1, pz1), (px0, pz1)]
    for side in range(4):
        p0, p1 = pts[side], pts[(side + 1) % 4]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_w = 5
        bw = L / n_w
        openings = [((b + 0.5) * bw - 0.72, (b + 0.5) * bw + 0.72, y0 + 1.8, y0 + 4.8) for b in range(n_w)]
        yield from ashlar_wall(p0, p1, y0, y1, 1.05, 0.95, course_h=0.72, block_len=1.6,
                               role='travertine', openings=openings, stringcourse_ys=(y1 - 0.35,), string_role='trim')
        yield from crenellated_parapet(p0, p1, y1, 0.95, role='travertine', cap_role='trim', merlon_w=1.2, embrasure_w=0.6)
    # Sloped terracotta roof wings on E & W leaving central Terrace of the Angel open at y = 28.6!
    yield 'flagstone', box(px0 + 0.8, px1 - 0.8, y1 - 0.35, y1, pz0 + 0.8, pz1 - 0.8)
    for sgn in (-1, 1):
        xc = sgn * 7.8
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            w0, w1 = 2.8 * (1.0 - 0.85 * t0), 2.8 * (1.0 - 0.85 * t1)
            ry0, ry1 = y1 + 1.4 + 2.2 * t0, y1 + 1.4 + 2.2 * t1 + 0.04
            yield 'terracotta', tapered_quad_prism(
                (xc - w0, pz0), (xc + w0, pz0), (xc + w0, pz1), (xc - w0, pz1),
                (xc - w1, pz0), (xc + w1, pz0), (xc + w1, pz1), (xc - w1, pz1),
                ry0, ry1,
            )

    # 2. CROWNING SCULPTED PEDESTAL & WINGED BRONZE ARCHANGEL MICHAEL STATUE (y = 28.6..35.2m)!
    # Stepped classical travertine summit plinth on the Terrace of the Angel
    yield 'travertine', box(-3.0, 3.0, y1, y1 + 1.35, -3.0, 3.0)
    yield 'trim', box(-2.1, 2.1, y1 + 1.35, y1 + 2.65, -2.1, 2.1)
    yield 'travertine', box(-1.35, 1.35, y1 + 2.65, y1 + 3.45, -1.35, 1.35)
    # Winged Bronze Archangel Michael sheathing his sword (copper-bronze patina + gilded sword & halo!)
    y_st = y1 + 3.45  # 32.05
    yield 'copper', cylinder_y(0.46, y_st, y_st + 2.25, 0.0, 0.0, sections=10)       # Torso & Roman cuirass
    yield 'copper', cylinder_y(0.26, y_st + 2.25, y_st + 2.85, 0.0, 0.0, sections=10) # Head
    # Sweeping sculpted bronze angel wings extending proudly left & right!
    for sgn in (-1, 1):
        yield 'copper', tapered_quad_prism(
            (sgn * 0.35, -0.18), (sgn * 0.35, 0.18), (sgn * 1.45, 0.12), (sgn * 1.45, -0.12),
            (sgn * 0.45, -0.14), (sgn * 0.45, 0.14), (sgn * 2.15, 0.08), (sgn * 2.15, -0.08),
            y_st + 1.15, y_st + 3.05,
        )
    # Gilded sheathing sword raised above the Archangel's shoulder!
    yield 'gold', box(-0.08, 0.08, y_st + 1.25, ANGEL_APEX_Y, -0.45, -0.28)
    yield 'gold', box(-0.38, 0.38, y_st + 1.65, y_st + 1.82, -0.46, -0.27)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Castel Sant'Angelo & Ponte Sant'Angelo."""
    yield from _tiber_and_ponte_sant_angelo()
    yield from _papal_star_bastions_and_passetto()
    yield from _hadrians_podium_drum_and_helical_ramp()
    yield from _papal_apartments_and_archangel()
