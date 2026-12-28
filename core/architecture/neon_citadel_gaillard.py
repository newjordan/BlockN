"""Château Gaillard — Richard the Lionheart's Scalloped-Curtain Cliff Citadel (1198).

Architectural layout (Y-up metres, oriented along the Normandy chalk cliff spur):
- Sheer bright-white Normandy chalk cliff crag plunging 12m to the Seine River on
  the north & west, split on the south landward approach by two rock-cut dry moats
- Triangular Outer Bailey (Basse-Cour, z = -34..-18) anchored by a massive southern
  salient round tower, flanking towers & drawbridge spanning the outer rock-cut ditch
- Middle Bailey (z = -18..+18) with vaulted subterranean chalk-cut garrison cellars,
  flanking round towers & vaulted royal chapel
- Richard the Lionheart's revolutionary SCALLOPED / FLUTED-CURTAIN INNER BAILEY
  (16 continuous convex semicircular stone lobes rising out of the inner rock ditch)
- Iconic Beaked Cylindrical Donjon Keep (x = -1.5, z = 4.0, y = 0..24.8m) with
  pointed landward masonry prow & 14 inverted-pyramid buttress machicolations
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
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
    prism_quad,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
INNER_CX = 0.0
INNER_CZ = 2.0
INNER_RX = 12.2
INNER_RZ = 14.0
N_SCALLOPS = 16
SCALLOP_R = 2.75
SCALLOP_Y_TOP = 12.6

DONJON_CX = -1.8
DONJON_CZ = 4.2
DONJON_R = 5.5
DONJON_Y_TOP = 22.8
N_INVERTED_BUTTRESSES = 14

OUTER_APEX = (0.0, -33.0)


def _chalk_cliff_and_seine():
    """Sheer white Normandy chalk promontory plunging to the Seine River + two rock-cut dry moats."""
    # Broad curving turquoise Seine River basin surrounding the foot of the Normandy chalk cliff (y = -12..-10.6)
    yield 'bedrock', box(-44.0, 34.0, -13.0, -12.0, -42.0, 34.0)
    yield 'water', box(-43.5, 33.5, -12.0, -10.6, -41.5, 33.5)

    # Stepped bright-chalk cliff spur rising from y = -12.0 to Middle Bailey plateau (y = 0.0)
    # Main Middle/Inner cliff block (z in [-16, 22])
    main_hull = [
        (-19.5, -15.5),
        (19.5, -15.5),
        (21.5, 4.0),
        (16.5, 20.5),
        (0.0, 24.0),
        (-16.5, 20.5),
        (-21.5, 4.0),
    ]
    for y_top, y_bot, s_top, s_bot, role in [
        (0.0, -4.0, 1.00, 1.08, 'chalk'),
        (-4.0, -8.2, 1.08, 1.18, 'chalk'),
        (-8.2, -12.0, 1.18, 1.32, 'cliff'),
    ]:
        n = len(main_hull)
        for i in range(n):
            p0, p1 = main_hull[i], main_hull[(i + 1) % n]
            # Leave sheer rock-cut south moat face vertical at z = -15.5!
            def sc(p, s):
                if p[1] <= -15.4:
                    return (p[0] * s, -15.5)
                return (p[0] * s, 2.0 + (p[1] - 2.0) * s)
            t0, t1 = sc(p0, s_top), sc(p1, s_top)
            b0, b1 = sc(p0, s_bot), sc(p1, s_bot)
            yield role, tapered_quad_prism(
                (0.0, 2.0), (0.05, 2.02), b1, b0,
                (0.0, 2.0), (0.05, 2.02), t1, t0,
                y_bot, y_top,
            )

    # Separate Triangular Outer Bailey chalk spur (z in [-36, -21]) separated by the 5.5m-wide deep rock-cut ditch!
    outer_hull = [
        (0.0, -35.5),
        (14.5, -21.0),
        (-14.5, -21.0),
    ]
    for y_top, y_bot, s_top, s_bot, role in [
        (0.0, -4.5, 1.00, 1.08, 'chalk'),
        (-4.5, -12.0, 1.08, 1.24, 'cliff'),
    ]:
        for i in range(3):
            p0, p1 = outer_hull[i], outer_hull[(i + 1) % 3]
            def sco(p, s):
                if p[1] >= -21.1:
                    return (p[0] * s, -21.0)
                return (p[0] * s, -25.0 + (p[1] + 25.0) * s)
            t0, t1 = sco(p0, s_top), sco(p1, s_top)
            b0, b1 = sco(p0, s_bot), sco(p1, s_bot)
            yield role, tapered_quad_prism(
                (0.0, -25.0), (0.05, -24.98), b1, b0,
                (0.0, -25.0), (0.05, -24.98), t1, t0,
                y_bot, y_top,
            )
    # Rock-cut dry moat floor bridging between outer and middle chalk spurs (y = -6.2)
    yield 'chalk', box(-17.0, 17.0, -12.0, -6.2, -21.2, -15.3)
    # Raised inner rocky motte plateau inside the scalloped Inner Bailey (y = 0.0..2.4)
    for k in range(16):
        a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
        yield 'flagstone', prism_quad(
            (INNER_CX, INNER_CZ), (INNER_CX + 0.03, INNER_CZ + 0.02),
            (INNER_CX + (INNER_RX - 0.5) * cos(a1), INNER_CZ + (INNER_RZ - 0.5) * sin(a1)),
            (INNER_CX + (INNER_RX - 0.5) * cos(a0), INNER_CZ + (INNER_RZ - 0.5) * sin(a0)),
            0.0, 2.4,
        )


def _outer_and_middle_baileys():
    """Triangular Outer Bailey (Basse-Cour), rock-cut chasm drawbridge, Middle Bailey curtains & vaulted cellars."""
    # 1. TRIANGULAR OUTER BAILEY (Basse-Cour, z = -33..-21.5)
    ob_pts = [
        OUTER_APEX,           # Southern salient apex tower (0, -33)
        (13.0, -22.2),        # SE corner tower
        (-13.0, -22.2),       # SW corner tower
    ]
    for i in range(3):
        p0, p1 = ob_pts[i], ob_pts[(i + 1) % 3]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # North gorge curtain (i == 1, from (13,-22.2) to (-13,-22.2)) has the central bridge gate!
        openings = [(0.5 * L - 1.75, 0.5 * L + 1.75, 0.0, 3.8)] if i == 1 else []
        yield from ashlar_wall(p0, p1, 0.0, 2.2, 2.6, 1.9, course_h=0.72, block_len=1.7, role='talus', openings=openings)
        yield from ashlar_wall(p0, p1, 2.2, 8.6, 1.9, 1.7, course_h=0.70, block_len=1.65, role='limestone', openings=openings, stringcourse_ys=(8.2,))
        yield from wall_walk_paving(p0, p1, 8.6, 1.7)
        yield from crenellated_parapet(p0, p1, 8.6, 1.7, role='limestone', merlon_w=1.2, embrasure_w=0.68)
        if i == 1:
            arc = list(pointed_arch_ring(3.5, 1.85, 1.9, 0.36, n_voussoirs=9, role='voussoir'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=2.05), p0, p1, 0.0)
    # Outer Bailey towers (giant southern salient prow tower + 2 flankers + 2 mid-face turrets)
    for cx, cz, r, yt in [
        (0.0, -33.0, 4.6, 14.2),
        (13.0, -22.2, 3.6, 11.4),
        (-13.0, -22.2, 3.6, 11.4),
        (6.5, -27.6, 2.7, 10.6),
        (-6.5, -27.6, 2.7, 10.6),
    ]:
        yield from round_tower(cx, cz, r + 0.6, r, 0.0, 2.2, 1.0, segs=16, course_h=0.72, role='talus')
        yield from round_tower(cx, cz, r, r, 2.2, yt, 0.92, segs=16, course_h=0.70, role='limestone', stringcourse_ys=(yt - 0.4,))
        yield from round_tower_crown(cx, cz, r, yt, segs=16, role='limestone', machicolation=(r > 4.0), corbel_proj=0.45)

    # Narrow fortified stone pier & oak drawbridge leaping across the 5.5m rock-cut ditch (z = -22.2..-15.5)!
    yield 'limestone', box(-1.95, 1.95, -6.2, -0.3, -19.2, -17.8)
    for k in range(10):
        za = -21.8 + k * 0.62
        yield 'oak', box(-1.75, 1.75, -0.22, 0.05, za + 0.02, za + 0.58)
    for sx in (-1.75, 1.75):
        yield 'timber', box(sx - 0.10, sx + 0.10, 0.05, 1.05, -21.8, -15.6)

    # 2. MIDDLE BAILEY CURTAIN RING (z in [-15.5, 22.0]) framing the Inner Scalloped Bailey!
    mb_pts = [
        (-18.2, -15.0),
        (18.2, -15.0),
        (20.0, 4.0),
        (15.2, 19.2),
        (0.0, 22.4),
        (-15.2, 19.2),
        (-20.0, 4.0),
    ]
    n_mb = len(mb_pts)
    for i in range(n_mb):
        p0, p1 = mb_pts[i], mb_pts[(i + 1) % n_mb]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Southern gatehouse portal receiving the drawbridge on i == 0!
        openings = [(0.5 * L - 1.85, 0.5 * L + 1.85, 0.0, 4.0)] if i == 0 else []
        yield from ashlar_wall(p0, p1, 0.0, 2.4, 2.5, 1.85, course_h=0.72, block_len=1.75, role='talus', openings=openings)
        yield from ashlar_wall(p0, p1, 2.4, 9.8, 1.85, 1.65, course_h=0.72, block_len=1.70, role='limestone', openings=openings, stringcourse_ys=(9.4,))
        yield from wall_walk_paving(p0, p1, 9.8, 1.65)
        yield from crenellated_parapet(p0, p1, 9.8, 1.65, role='limestone', machicolation=(i == 0), corbel_proj=0.45)
        if i == 0:
            arc = list(pointed_arch_ring(3.7, 1.95, 2.0, 0.38, n_voussoirs=9, role='voussoir'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=2.15), p0, p1, 0.0)
    for cx, cz in mb_pts:
        yield from round_tower(cx, cz, 3.8, 3.3, 0.0, 2.4, 0.95, segs=16, course_h=0.72, role='talus')
        yield from round_tower(cx, cz, 3.3, 3.3, 2.4, 12.6, 0.88, segs=16, course_h=0.72, role='limestone')
        yield from round_tower_crown(cx, cz, 3.3, 12.6, segs=16, role='limestone', machicolation=False)

    # Middle Bailey Barrel-Vaulted Garrison Chapel & Undercroft Cellar along the east edge (x = 13..18.5, z = -9..+6)!
    yield from transform_parts(
        barrel_vault(12.0, span=4.6, rise=2.1, thick=0.34, bays=4, n_voussoirs=9, pointed=True),
        tx=15.8, ty=2.4, tz=-7.0,
    )
    yield 'limestone', box(13.2, 13.9, 0.0, 5.2, -7.2, 5.2)
    yield 'flagstone', box(13.2, 18.6, 4.75, 5.1, -7.2, 5.2)


def _scalloped_inner_bailey():
    """Richard the Lionheart's iconic 16-lobe convex SCALLOPED / FLUTED CURTAIN WALL (Enceinte Festonnée)!"""
    # Place 16 intersecting convex semicircular battered stone lobes continuously around the elliptical Inner Bailey!
    for k in range(N_SCALLOPS):
        ang = -0.5 * pi + k * tau / N_SCALLOPS
        # Center of each convex scallop lobe sits right on the inner ellipse!
        sx = INNER_CX + INNER_RX * cos(ang)
        sz = INNER_CZ + INNER_RZ * sin(ang)
        # Skip small arched inner gateway notch on scallop k == 0 (facing south -Z)
        openings = []
        if k == 0:
            openings = [(-0.5 * pi - 0.35, -0.5 * pi + 0.35, 2.4, 6.2)]
        else:
            # High narrow flanking arrow-slits on every convex scallop lobe!
            openings = [(ang - 0.09, ang + 0.09, 6.2, 8.6)]

        # Steeply battered talus skirt of each scallop rising from y = 0.0..4.2
        yield from round_tower(
            sx, sz, SCALLOP_R + 0.95, SCALLOP_R, 0.0, 4.2, wall_t=1.25,
            segs=14, course_h=0.70, role='talus',
        )
        # Vertical fluted ashlar drum of each scallop rising y = 4.2..SCALLOP_Y_TOP
        yield from round_tower(
            sx, sz, SCALLOP_R, SCALLOP_R, 4.2, SCALLOP_Y_TOP, wall_t=1.15,
            segs=14, course_h=0.70, role='limestone', openings=openings,
            stringcourse_ys=(SCALLOP_Y_TOP - 0.45,),
        )
        # Continuous crenellated scalloped battlement crown ringing every convex lobe!
        yield from round_tower_crown(
            sx, sz, SCALLOP_R, SCALLOP_Y_TOP, segs=14, role='limestone', cap_role='coping',
            machicolation=False, breast_h=0.80, merlon_h=1.15,
        )


def _beaked_donjon_with_inverted_pyramid_machicolations():
    """Iconic Beaked Cylindrical Donjon Keep with 14 inverted-pyramid stone machicolation buttresses!"""
    cx, cz = DONJON_CX, DONJON_CZ
    r = DONJON_R
    y0 = 2.4
    y_butt0 = 15.8  # Base of the 14 inverted-pyramid buttress ribs!
    y_butt1 = 20.6  # Top where the buttresses fan out to carry the overhanging stone machicolation arches!
    y_top = DONJON_Y_TOP

    # Helper: beaked cylindrical contour pointing a razor-sharp solid masonry prow toward SE (-0.35*pi)!
    beak_ang = -0.35 * pi
    beak_ext = 2.65
    segs = 22

    def contour(rad: float, b_ext: float):
        pts = []
        a_start = beak_ang + 0.28 * pi
        a_end = beak_ang + tau - 0.28 * pi
        n_arc = segs - 2
        for k in range(n_arc + 1):
            a = a_start + (a_end - a_start) * k / n_arc
            pts.append((rad * cos(a), rad * sin(a)))
        pts.append(((rad + b_ext) * cos(beak_ang), (rad + b_ext) * sin(beak_ang)))
        return pts

    # 1. Massive battered plinth (y = 2.4..6.2) & tall vertical beaked keep drum (y = 6.2..y_top)
    n_c = round((y_top - y0) / 0.72)
    dy = (y_top - y0) / n_c
    ri = r - 1.45
    for c in range(n_c):
        cy0 = y0 + c * dy
        cy1 = y0 + (c + 1) * dy
        # Battered lower skirt up to y = 6.2
        def r_at(yv):
            if yv < 6.2:
                return r + 1.15 * (6.2 - yv) / (6.2 - y0)
            return r

        poly0 = contour(r_at(cy0), beak_ext)
        poly1 = contour(r_at(cy1), beak_ext)
        n = len(poly0)
        for i in range(n):
            p0, p1 = poly0[i], poly0[(i + 1) % n]
            q0, q1 = poly1[i], poly1[(i + 1) % n]
            a0, a1 = atan2(p0[1], p0[0]), atan2(p1[1], p1[0])
            amid = atan2(0.5 * (p0[1] + p1[1]), 0.5 * (p0[0] + p1[0]))
            # Elevated royal entrance doorway on north-west side at y = 6.8..10.0 & upper royal windows at y = 13.0..15.2
            is_door = (6.8 <= cy0 < 9.8) and (abs(((amid - (beak_ang + pi) + pi) % tau) - pi) < 0.26)
            is_win = (12.8 <= cy0 < 15.0) and (i % 6 == 2)
            if is_door or is_win:
                continue
            role = 'talus' if cy0 < 6.2 else ('quoin' if (i >= n - 2 and c % 2 == 0) else 'limestone')
            yield role, tapered_quad_prism(
                (cx + ri * cos(a0), cz + ri * sin(a0)), (cx + ri * cos(a1), cz + ri * sin(a1)),
                (cx + p1[0], cz + p1[1]), (cx + p0[0], cz + p0[1]),
                (cx + ri * cos(a0), cz + ri * sin(a0)), (cx + ri * cos(a1), cz + ri * sin(a1)),
                (cx + q1[0], cz + q1[1]), (cx + q0[0], cz + q0[1]),
                cy0, cy1,
            )

    # 2. FOURTEEN ICONIC INVERTED-PYRAMID STONE MACHICOLATION BUTTRESSES (y = 15.8..20.6) + ARCHED MACHICOLATION RING!
    # Signature architectural hallmark of Richard the Lionheart's Donjon at Château Gaillard!
    for k in range(N_INVERTED_BUTTRESSES):
        ang = beak_ang + 0.25 * pi + (tau - 0.50 * pi) * k / (N_INVERTED_BUTTRESSES - 1)
        ca, sa = cos(ang), sin(ang)
        tx, tz = -sa, ca
        # Narrow pointed buttress tail at bottom (y_butt0, proj=0.05m) flaring dramatically outward to broad bracket head (y_butt1, proj=1.18m)!
        w_bot, w_top = 0.14, 0.34
        p_bot, p_top = 0.08, 1.18
        yield 'corbel', tapered_quad_prism(
            (cx + (r - 0.2) * ca - tx * w_bot, cz + (r - 0.2) * sa - tz * w_bot),
            (cx + (r - 0.2) * ca + tx * w_bot, cz + (r - 0.2) * sa + tz * w_bot),
            (cx + (r + p_bot) * ca + tx * w_bot, cz + (r + p_bot) * sa + tz * w_bot),
            (cx + (r + p_bot) * ca - tx * w_bot, cz + (r + p_bot) * sa - tz * w_bot),
            (cx + (r - 0.2) * ca - tx * w_top, cz + (r - 0.2) * sa - tz * w_top),
            (cx + (r - 0.2) * ca + tx * w_top, cz + (r - 0.2) * sa + tz * w_top),
            (cx + (r + p_top) * ca + tx * w_top, cz + (r + p_top) * sa + tz * w_top),
            (cx + (r + p_top) * ca - tx * w_top, cz + (r + p_top) * sa - tz * w_top),
            y_butt0, y_butt1,
        )
        # Machicolation stone arch bridging between adjacent inverted-pyramid buttress heads (leaving murder-hole slots behind!)
        if k < N_INVERTED_BUTTRESSES - 1:
            ang_next = beak_ang + 0.25 * pi + (tau - 0.50 * pi) * (k + 1) / (N_INVERTED_BUTTRESSES - 1)
            am = 0.5 * (ang + ang_next)
            r_arch = r + p_top - 0.28
            chord = 2.0 * r_arch * sin(0.5 * (ang_next - ang)) - 0.45
            m_arc = list(pointed_arch_ring(max(0.6, chord), 0.72, 0.56, 0.26, n_voussoirs=5, pointed=False, role='voussoir', key_role='keystone'))
            yield from transform_parts(m_arc, angle=-am + pi * 0.5, tx=cx + r_arch * cos(am), ty=y_butt1 - 0.12, tz=cz + r_arch * sin(am))

    # Overhanging crenellated battlement crown seated on the 14 inverted-pyramid buttresses!
    yield from round_tower_crown(
        cx, cz, r + 0.85, y_butt1 + 0.72, segs=20, corbel_proj=0.0, machicolation=False,
        role='limestone', cap_role='coping', breast_h=0.95, merlon_h=1.35, deck_r_inner=0.5,
    )

    # Interior vaulted basement, royal chamber floors & helical staircase inside the Donjon!
    for fy in (7.0, 12.4, 17.6):
        yield from floor_disk(cx, cz, 0.75, ri + 0.08, fy - 0.34, fy, segs=16, role='flagstone')
    yield from spiral_stair(cx + 1.8, cz - 1.2, 0.30, 1.32, y0, y_butt1 + 0.4, n_steps=54, turns=3.0, role='stair', newel_role='trim')


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Château Gaillard."""
    yield from _chalk_cliff_and_seine()
    yield from _outer_and_middle_baileys()
    yield from _scalloped_inner_bailey()
    yield from _beaked_donjon_with_inverted_pyramid_machicolations()
