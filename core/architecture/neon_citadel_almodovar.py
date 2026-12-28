"""Castillo de Almodóvar del Río — Andalusian Moorish-Castilian Citadel & Detached Albarrana Tower.

Architectural layout (Y-up metres, crowning the conical Guadalquivir hill spur):
- Stepped conical Mediterranean limestone-and-olive hill rising 11.5m above the valley
- Irregular polygonal hilltop curtain ring (34m x 28m) fortified by 7 square & round
  Moorish-Castilian towers with stepped machicolations and pyramidal-capped merlons
- ICONIC DETACHED OCTAGONAL ALBARRANA TOWER (x = +24.5, z = -6.5, rising to y = 27.5m)
  standing isolated 8m outside the eastern curtain, linked ONLY by a soaring elevated
  single-arch stone bridge (y = 8.8m) with removable oak drawbridge span!
- Towering NW Royal Keep (Torre del Homenaje, y = 26.5m) with twin-arched Gothic windows
- Sunlit inner Patio de Armas housing a subterranean barrel-vaulted Moorish Aljibe
  cistern beneath the flagstones, central carved stone wellhead, and vaulted Gothic
  Chapel & Royal Hall along the north ward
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
ALBARRANA_CENTER = (24.5, -5.0)
ALBARRANA_R = 4.6
ALBARRANA_Y_TOP = 26.8
ALBARRANA_BRIDGE_X0 = 14.5
ALBARRANA_BRIDGE_X1 = 20.5
ALBARRANA_BRIDGE_Y = 8.8

HOMENAJE_CENTER = (-11.5, 11.5)
HOMENAJE_Y_TOP = 25.4

CURTAIN_PTS = [
    (-16.5, -9.0),
    (-2.0, -14.5),
    (14.5, -10.5),
    (15.2, 4.5),
    (8.5, 14.2),
    (-11.5, 13.5),
    (-17.8, 3.5),
]


def _guadalquivir_hill_spur():
    """Conical terraced Andalusian hill spur + detached eastern rocky outcrop for the Albarrana Tower."""
    yield 'earth', box(-38.0, 40.0, -12.8, -11.5, -34.0, 34.0)
    # Four conical stepped hill tiers beneath the main castle ring (y = -11.5..0.0)
    tiers = [
        (0.0, -3.2, 1.04, 1.18, 'cliff'),
        (-3.2, -6.4, 1.18, 1.34, 'cliff'),
        (-6.4, -9.2, 1.34, 1.52, 'earth'),
        (-9.2, -11.5, 1.52, 1.72, 'earth'),
    ]
    n = len(CURTAIN_PTS)
    for yt, yb, st, sb, role in tiers:
        for i in range(n):
            p0, p1 = CURTAIN_PTS[i], CURTAIN_PTS[(i + 1) % n]
            yield role, tapered_quad_prism(
                (0.0, 0.0), (0.04, 0.02), (p1[0] * sb, p1[1] * sb), (p0[0] * sb, p0[1] * sb),
                (0.0, 0.0), (0.04, 0.02), (p1[0] * st, p1[1] * st), (p0[0] * st, p0[1] * st),
                yb, yt,
            )
    # Separate rocky outcrop carrying the DETACHED Albarrana Tower (at (24.5, -5.0), separated by sheer chasm!)
    ax, az = ALBARRANA_CENTER
    for yt, yb, r_t, r_b, role in [(0.0, -4.5, 5.8, 7.2, 'cliff'), (-4.5, -11.5, 7.2, 9.5, 'earth')]:
        for k in range(10):
            a0, a1 = k * tau / 10.0, (k + 1) * tau / 10.0
            yield role, tapered_quad_prism(
                (ax, az), (ax + 0.03, az + 0.02), (ax + r_b * cos(a1), az + r_b * sin(a1)), (ax + r_b * cos(a0), az + r_b * sin(a0)),
                (ax, az), (ax + 0.03, az + 0.02), (ax + r_t * cos(a1), az + r_t * sin(a1)), (ax + r_t * cos(a0), az + r_t * sin(a0)),
                yb, yt,
            )


def _detached_albarrana_and_soaring_bridge():
    """Iconic detached octagonal Moorish Albarrana Keep & soaring single-arch stone bridge across the chasm!"""
    ax, az = ALBARRANA_CENTER
    r = ALBARRANA_R
    y0, y1 = -1.5, ALBARRANA_Y_TOP
    wall_t = 1.25
    sides = 8
    n_c = round((y1 - y0) / 0.72)
    dy = (y1 - y0) / n_c
    ri = r - wall_t

    # 1. Detached 8-Sided Octagonal Albarrana Keep (battered lower plinth -> vertical golden sandstone shaft!)
    for s in range(sides):
        a0, a1 = s * tau / sides + pi / 8.0, (s + 1) * tau / sides + pi / 8.0
        am = 0.5 * (a0 + a1)
        for c in range(n_c):
            cy0, cy1 = y0 + c * dy, y0 + (c + 1) * dy
            ro0 = r + (0.85 * (3.5 - cy0) / 5.0 if cy0 < 3.5 else 0.0)
            ro1 = r + (0.85 * (3.5 - cy1) / 5.0 if cy1 < 3.5 else 0.0)
            # West face (cos(am) < -0.8) receives the soaring elevated bridge portal at y = 8.8..12.2!
            is_bridge_door = (cos(am) < -0.8) and (ALBARRANA_BRIDGE_Y <= cy0 < ALBARRANA_BRIDGE_Y + 3.4)
            is_win = (not is_bridge_door) and (s % 2 == 0) and any(yw <= cy0 < yw + 2.2 for yw in (15.0, 20.5))
            if is_bridge_door:
                spans = [(0.0, 0.22), (0.78, 1.0)]
            elif is_win:
                spans = [(0.0, 0.40), (0.60, 1.0)]
            else:
                spans = [(0.0, 0.5), (0.5, 1.0)] if c % 2 == 0 else [(0.0, 0.36), (0.36, 1.0)]

            p0a, p1a = (ax + ro0 * cos(a0), az + ro0 * sin(a0)), (ax + ro0 * cos(a1), az + ro0 * sin(a1))
            p0b, p1b = (ax + ro1 * cos(a0), az + ro1 * sin(a0)), (ax + ro1 * cos(a1), az + ro1 * sin(a1))
            i0, i1 = (ax + ri * cos(a0), az + ri * sin(a0)), (ax + ri * cos(a1), az + ri * sin(a1))

            def lerp(u, a, b):
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)

            role = 'talus' if cy0 < 3.5 else ('limestone' if c % 5 == 0 else 'sandstone')
            for u0, u1 in spans:
                yield role, tapered_quad_prism(
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, p0a, p1a), lerp(u0, p0a, p1a),
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, p0b, p1b), lerp(u0, p0b, p1b),
                    cy0, cy1,
                )
    # Machicolated octagonal Albarrana crown + internal floors & helical staircase!
    yield from round_tower_crown(ax, az, r, y1, segs=8, corbel_proj=0.52, role='sandstone', cap_role='coping', corbel_role='corbel', machicolation=True)
    for fy in (8.8, 15.2, 21.0):
        yield from floor_disk(ax, az, 0.45, ri + 0.1, fy - 0.30, fy, segs=8, role='flagstone')
    yield from spiral_stair(ax + 1.4, az, 0.28, 1.25, 8.8, y1 - 0.2, n_steps=46, turns=2.5, role='stair', newel_role='limestone')

    # 2. SOARING SINGLE-ARCH ELEVATED STONE BRIDGE + REMOVABLE OAK DRAWBRIDGE SPAN (x = 14.5..20.5, y = 8.8m)!
    bx0, bx1 = ALBARRANA_BRIDGE_X0, ALBARRANA_BRIDGE_X1
    by = ALBARRANA_BRIDGE_Y
    bw = 1.35
    # Pointed Moorish-Gothic soaring stone arch leaping clear across the 6m chasm at y = 5.4..8.6!
    arch = list(pointed_arch_ring(bx1 - bx0, 2.8, 2 * bw, 0.48, n_voussoirs=11, pointed=True, role='voussoir', key_role='keystone'))
    yield from transform_parts(arch, tx=0.5 * (bx0 + bx1), ty=by - 3.2, tz=az)
    # Spandrel cheeks & stone-and-oak bridge roadway + crenellated side parapets!
    yield 'sandstone', box(bx0, bx0 + 1.8, by - 3.2, by - 0.22, az - bw, az + bw)
    yield 'sandstone', box(bx1 - 1.8, bx1, by - 3.2, by - 0.22, az - bw, az + bw)
    yield 'flagstone', box(bx0, bx0 + 2.4, by - 0.25, by + 0.06, az - bw, az + bw)
    # Removable oak drawbridge section right in front of the Albarrana portal!
    for k in range(6):
        xa = bx0 + 2.4 + k * ((bx1 - bx0 - 2.4) / 6.0)
        yield 'oak', box(xa + 0.02, xa + (bx1 - bx0 - 2.4) / 6.0 - 0.02, by - 0.20, by + 0.06, az - bw + 0.15, az + bw - 0.15)
    for sgn in (-1, 1):
        yield 'sandstone', box(bx0, bx1, by + 0.06, by + 1.15, az + sgn * (bw - 0.30), az + sgn * bw)
        yield 'coping', box(bx0, bx1, by + 1.15, by + 1.32, az + sgn * (bw - 0.34), az + sgn * (bw + 0.04))


def _hilltop_curtain_towers_and_courtyard():
    """Polygonal curtain ring, 7 flanking towers, Torre del Homenaje, vaulted Aljibe cistern & Gothic Chapel."""
    n = len(CURTAIN_PTS)
    for i in range(n):
        p0, p1 = CURTAIN_PTS[i], CURTAIN_PTS[(i + 1) % n]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        # Main West Gatehouse Entrance on i == 6 (from (-17.8,3.5) to (-16.5,-9.0))
        op = [(0.5 * L - 1.9, 0.5 * L + 1.9, 0.0, 4.4)] if i == 6 else []
        # Elevated Albarrana bridge portal on East curtain i == 2 (from (14.5,-10.5) to (15.2,4.5))
        if i == 2:
            op = [(4.0, 6.8, ALBARRANA_BRIDGE_Y, ALBARRANA_BRIDGE_Y + 3.2)]
        yield from ashlar_wall(p0, p1, -1.2, 2.8, thick_bot=2.8, thick_top=2.0, course_h=0.74, block_len=1.75, role='talus', openings=op)
        yield from ashlar_wall(p0, p1, 2.8, 10.6, thick_bot=2.0, thick_top=1.8, course_h=0.72, block_len=1.70, role='sandstone',
                               openings=op, stringcourse_ys=(10.2,))
        yield from wall_walk_paving(p0, p1, 10.6, 1.8)
        yield from crenellated_parapet(p0, p1, 10.6, 1.8, role='sandstone', cap_role='coping', machicolation=(i in (0, 2, 6)), corbel_proj=0.48, inner_parapet=True)
        if i == 6:
            arc = list(pointed_arch_ring(3.8, 2.0, 2.2, 0.38, n_voussoirs=11, role='voussoir', key_role='keystone'))
            yield from place_on_segment(transform_parts(arc, tx=0.5 * L, ty=2.5), p0, p1, 0.0)
            # Stone approach stair outside west gate
            for st in range(8):
                yield from place_on_segment([('stair', box(0.5 * L - 2.1, 0.5 * L + 2.1, -3.0, -st * 0.35, 1.0 + st * 0.65, 1.65 + st * 0.65))], p0, p1, 0.0)

    # 7 Flanking Hilltop Towers (mix of square Andalusian keeps & cylindrical corner watchtowers!)
    for idx, (cx, cz) in enumerate(CURTAIN_PTS):
        if idx == 5:
            # TOWERING NW ROYAL KEEP (TORRE DEL HOMENAJE, y = 0..25.4m)!
            hw = 4.6
            h_pts = [(cx - hw, cz - hw), (cx + hw, cz - hw), (cx + hw, cz + hw), (cx - hw, cz + hw)]
            for s in range(4):
                qa, qb = h_pts[s], h_pts[(s + 1) % 4]
                op_h = [(3.4, 5.8, yw, yw + 3.0) for yw in (12.0, 18.6)]
                yield from ashlar_wall(qa, qb, -1.0, 3.8, 2.1, 1.45, course_h=0.74, block_len=1.55, role='talus', quoin_ends=True)
                yield from ashlar_wall(qa, qb, 3.8, HOMENAJE_Y_TOP, 1.45, 1.35, course_h=0.70, block_len=1.5, role='sandstone',
                                       band_role='limestone', band_every=5, openings=op_h, stringcourse_ys=(17.5, HOMENAJE_Y_TOP - 0.35), quoin_ends=True)
                yield from crenellated_parapet(qa, qb, HOMENAJE_Y_TOP, 1.35, role='sandstone', cap_role='coping', machicolation=True, corbel_proj=0.52)
            for fy in (7.6, 14.5, 20.8, HOMENAJE_Y_TOP):
                yield 'flagstone', box(cx - hw + 0.9, cx + hw - 0.9, fy - 0.32, fy, cz - hw + 0.9, cz + hw - 0.9)
            yield from spiral_stair(cx - 1.5, cz - 1.5, 0.30, 1.35, 0.0, HOMENAJE_Y_TOP - 0.2, n_steps=64, turns=3.5, role='stair', newel_role='limestone')
        elif idx in (1, 3):
            # Cylindrical Moorish-Castilian corner towers (Torre Redonda)
            r, yt = 3.9, 16.4
            yield from round_tower(cx, cz, r + 0.55, r, -1.2, yt, 1.05, segs=16, course_h=0.72, role='sandstone', stringcourse_ys=(yt - 0.4,))
            yield from round_tower_crown(cx, cz, r, yt, segs=16, corbel_proj=0.48, role='sandstone', machicolation=True)
        else:
            # Square Andalusian mural towers
            hw, yt = 3.2, 15.8 if idx != 0 else 17.2
            t_pts = [(cx - hw, cz - hw), (cx + hw, cz - hw), (cx + hw, cz + hw), (cx - hw, cz + hw)]
            for s in range(4):
                qa, qb = t_pts[s], t_pts[(s + 1) % 4]
                yield from ashlar_wall(qa, qb, -1.2, yt, 1.15, 1.0, course_h=0.72, block_len=1.5, role='sandstone', quoin_ends=True)
                yield from crenellated_parapet(qa, qb, yt, 1.0, role='sandstone', cap_role='coping', machicolation=(idx == 0), corbel_proj=0.45)
            yield 'flagstone', box(cx - hw + 0.6, cx + hw - 0.6, yt - 0.3, yt, cz - hw + 0.6, cz + hw - 0.6)

    # SUBTERRANEAN VAULTED MOORISH ALJIBE CISTERN beneath the central Patio de Armas (y = -4.2..-0.3)!
    yield from transform_parts(
        barrel_vault(12.0, span=6.4, rise=2.3, thick=0.42, bays=4, n_voussoirs=9, pointed=True, role='vault', rib_role='trim'),
        angle=-pi * 0.5, tx=-6.0, ty=-3.0, tz=-3.5,
    )
    yield 'water', box(-5.8, 5.8, -4.4, -3.2, -6.5, -0.5)
    # Paved Inner Patio de Armas (y = -0.25..0.08) + Central Carved Stone Courtyard Wellhead!
    yield 'flagstone', box(-15.0, 14.0, -0.25, 0.08, -11.5, 12.0)
    yield from round_tower(-1.5, -3.5, 1.35, 1.35, 0.08, 1.25, 0.34, segs=8, course_h=0.40, role='limestone')
    yield 'iron', box(-1.6, -1.4, 1.25, 3.2, -4.7, -4.55)
    yield 'iron', box(-1.6, -1.4, 1.25, 3.2, -2.45, -2.3)
    yield 'iron', box(-1.6, -1.4, 3.05, 3.2, -4.7, -2.3)

    # VAULTED GOTHIC ROYAL CHAPEL & AUDIENCE HALL along North Courtyard Wing (x in [-6.5, 10.5], z in [4.5, 12.2], y = 0..10.5)!
    yield from ashlar_wall((-6.5, 4.5), (10.5, 4.5), 0.0, 9.8, 1.0, course_h=0.68, block_len=1.5, role='limestone',
                           openings=[(2.2, 4.4, 0.0, 4.0), (7.2, 9.4, 2.0, 6.2), (12.2, 14.4, 0.0, 4.0)])
    for b in range(3):
        xc = -3.6 + b * 5.6
        yield from transform_parts(
            rib_vault_bay(5.4, 7.0, 5.6, 2.8, rib_t=0.20, web_t=0.16, role='vault', rib_role='trim', boss_role='gold'),
            tx=xc, tz=8.4,
        )
    yield 'flagstone', box(-6.4, 10.4, 9.4, 9.8, 4.6, 12.2)
    # Carved marble Gothic altar in East bay of the Royal Chapel
    yield 'marble', box(7.8, 9.8, 0.08, 1.35, 7.0, 9.8)
    yield 'gold', box(8.7, 8.92, 1.35, 2.65, 8.3, 8.5)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Castillo de Almodóvar del Río."""
    yield from _guadalquivir_hill_spur()
    yield from _detached_albarrana_and_soaring_bridge()
    yield from _hilltop_curtain_towers_and_courtyard()
