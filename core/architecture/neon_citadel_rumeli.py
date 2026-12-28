"""Rumeli Hisarı (Boğazkesen Fortress) — Sultan Mehmed II's Bosphorus Citadel (1452).

Architectural layout (Y-up metres, terraced hillside descending West -> East to Bosphorus):
- Cobalt Bosphorus Strait channel along the eastern shore (x > 21m, y = -3.0..-1.2)
  with a stone sea-level cannon quay (Hisarpeçe)
- Steep terraced Bosphorus limestone hillside climbing 11.5m from sea shore (x = +18, y = 0)
  up to the western summit ridge (x = -20, y = 11.5)
- THREE COLOSSAL MONUMENTAL KEEP TOWERS (unique geometric signatures!):
  1. Halil Pasha Tower (East Sea-Shore, x = +18, z = 0): 12-sided DODECAGONAL maritime
     cannon keep (r = 8.0m, y = 0..24.2m) with broad sea-level bombard embrasures
  2. Saruca Pasha Tower (North Summit, x = -18, z = +15): 9-storey CYLINDRICAL keep
     (r = 7.8m, y = 11.2..35.8m) with internal spiral stair & vaulted floor decks
  3. Zağanos Pasha Tower (South Summit, x = -18, z = -15): 8-storey OCTAGONAL keep
     (r = 7.6m, y = 11.2..34.4m) commanding the southern ridge
- Stepped zigzag hill-climbing curtain walls (alternating Ottoman stone & brick courses)
  with 6 intermediate flanking turrets linking the three colossal keeps
- Central terraced amphitheatre courtyard, vaulted subterranean garrison cistern & the
  slender fluted stone Minaret of Mehmed II's citadel mosque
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
    prism_quad,
    round_tower,
    round_tower_crown,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
HALIL_CENTER = (18.0, 0.0)       # 12-sided East sea-shore keep
HALIL_R = 8.0
HALIL_Y_TOP = 24.0

SARUCA_CENTER = (-18.0, 15.0)    # Cylindrical North summit keep
SARUCA_R = 7.8
SARUCA_Y_BASE = 11.2
SARUCA_Y_TOP = 35.6

ZAGANOS_CENTER = (-18.0, -15.0)  # Octagonal South summit keep
ZAGANOS_R = 7.6
ZAGANOS_Y_BASE = 11.2
ZAGANOS_Y_TOP = 34.2

MINARET_CENTER = (-3.5, 0.0)
MINARET_APEX_Y = 27.5


def _terrain_y(x: float) -> float:
    """Smoothly stepped Bosphorus hillside elevation: y=0 at shore (x>=16) climbing to y=11.2 at summit (x<=-16)."""
    t = np.clip((16.0 - x) / 32.0, 0.0, 1.0)
    return float(11.2 * t)


def _bosphorus_shore_and_hillside():
    """Cobalt Bosphorus Strait channel, sea-level quay, and stepped terraced hillside climbing West."""
    # Deep Bosphorus seabed & cobalt strait water on East (x = 18..42)
    yield 'bedrock', box(-34.0, 42.0, -4.4, -3.2, -32.0, 32.0)
    yield 'water', box(20.5, 41.5, -3.2, -1.35, -31.5, 31.5)
    # Sea-level stone quay promenade along the Bosphorus shoreline (x = 16..22.5)
    yield 'darkstone', box(15.5, 22.8, -3.2, -0.25, -31.0, 31.0)
    yield 'flagstone', box(16.0, 22.5, -0.25, 0.05, -30.5, 30.5)

    # 8 Stepped Terraced Hillside Ledges climbing from x = +16 (y = 0.0) up to x = -28 (y = 11.2)!
    n_steps = 8
    x_e, x_w = 16.0, -28.0
    dx = (x_e - x_w) / n_steps
    for k in range(n_steps):
        xa = x_e - (k + 1) * dx
        xb = x_e - k * dx
        yt = 11.2 * (k + 1) / n_steps
        # Leave central subterranean cistern vault cavity open around x in [-6, 4], z in [-5, 5], y < 4.5!
        yield 'cliff', box(xa, xb, -3.2, yt - 0.35, -30.5, 30.5)
        yield 'earth', box(xa, xb, yt - 0.35, yt, -30.5, 30.5)


def _polygonal_keep(cx: float, cz: float, r_bot: float, r_top: float, y0: float, y1: float, wall_t: float, sides: int, *, bombard_openings: bool = False):
    """Massive Ottoman-Byzantine banded polygonal keep (12-sided Halil Pasha or 8-sided Zağanos Pasha)."""
    n_c = max(1, round((y1 - y0) / 0.74))
    dy = (y1 - y0) / n_c
    ang0 = pi / sides
    ri = r_top - wall_t

    for s in range(sides):
        a0 = ang0 + s * tau / sides
        a1 = ang0 + (s + 1) * tau / sides
        am = 0.5 * (a0 + a1)
        p0b, p1b = (cx + r_bot * cos(a0), cz + r_bot * sin(a0)), (cx + r_bot * cos(a1), cz + r_bot * sin(a1))
        p0t, p1t = (cx + r_top * cos(a0), cz + r_top * sin(a0)), (cx + r_top * cos(a1), cz + r_top * sin(a1))
        i0, i1 = (cx + ri * cos(a0), cz + ri * sin(a0)), (cx + ri * cos(a1), cz + ri * sin(a1))

        for c in range(n_c):
            cy0 = y0 + c * dy
            cy1 = y0 + (c + 1) * dy
            t0 = (cy0 - y0) / (y1 - y0)
            t1 = (cy1 - y0) / (y1 - y0)
            # Signature Ottoman-Byzantine alternating pale limestone & red brick levelling bands!
            role = 'brick' if (c % 5 == 0) else 'limestone'
            o0a = (p0b[0] + (p0t[0] - p0b[0]) * t0, p0b[1] + (p0t[1] - p0b[1]) * t0)
            o1a = (p1b[0] + (p1t[0] - p1b[0]) * t0, p1b[1] + (p1t[1] - p1b[1]) * t0)
            o0b = (p0b[0] + (p0t[0] - p0b[0]) * t1, p0b[1] + (p0t[1] - p0b[1]) * t1)
            o1b = (p1b[0] + (p1t[0] - p1b[0]) * t1, p1b[1] + (p1t[1] - p1b[1]) * t1)

            # Sea-level giant bombard cannon embrasures on Halil Pasha's eastern seaward faces!
            is_bombard = bombard_openings and (cos(am) > 0.2) and (y0 + 1.5 <= cy0 < y0 + 3.8)
            is_win = (not is_bombard) and (s % 2 == 0) and any(wy <= cy0 < wy + 2.2 for wy in (y0 + 8.5, y0 + 15.5))
            if is_bombard:
                spans = [(0.0, 0.25), (0.75, 1.0)]
            elif is_win:
                spans = [(0.0, 0.40), (0.60, 1.0)]
            else:
                spans = [(0.0, 0.5), (0.5, 1.0)] if c % 2 == 0 else [(0.0, 0.36), (0.36, 1.0)]

            def lerp(u, a, b):
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)

            for u0, u1 in spans:
                yield role, tapered_quad_prism(
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, o0a, o1a), lerp(u0, o0a, o1a),
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, o0b, o1b), lerp(u0, o0b, o1b),
                    cy0, cy1,
                )

        # Stringcourse & bold polygonal crenellated Ottoman battlements (breast wall + 2 merlons per face)
        yield 'trim', prism_quad(
            (cx + (r_top - 0.1) * cos(a0), cz + (r_top - 0.1) * sin(a0)),
            (cx + (r_top - 0.1) * cos(a1), cz + (r_top - 0.1) * sin(a1)),
            (cx + (r_top + 0.20) * cos(a1), cz + (r_top + 0.20) * sin(a1)),
            (cx + (r_top + 0.20) * cos(a0), cz + (r_top + 0.20) * sin(a0)),
            y1 - 0.32, y1 - 0.04,
        )
        r_p = r_top - 0.72
        pi0, pi1 = (cx + r_p * cos(a0), cz + r_p * sin(a0)), (cx + r_p * cos(a1), cz + r_p * sin(a1))
        yield 'limestone', prism_quad(pi0, pi1, p1t, p0t, y1, y1 + 0.90)
        for k in range(2):
            u0, u1 = (k + 0.14) / 2.0, (k + 0.86) / 2.0
            m_i0 = (pi0[0] + (pi1[0] - pi0[0]) * u0, pi0[1] + (pi1[1] - pi0[1]) * u0)
            m_i1 = (pi0[0] + (pi1[0] - pi0[0]) * u1, pi0[1] + (pi1[1] - pi0[1]) * u1)
            m_o0 = (p0t[0] + (p1t[0] - p0t[0]) * u0, p0t[1] + (p1t[1] - p0t[1]) * u0)
            m_o1 = (p0t[0] + (p1t[0] - p0t[0]) * u1, p0t[1] + (p1t[1] - p0t[1]) * u1)
            yield 'limestone', prism_quad(m_i0, m_i1, m_o1, m_o0, y1 + 0.90, y1 + 2.25)
            yield 'coping', prism_quad(m_i0, m_i1, m_o1, m_o0, y1 + 2.25, y1 + 2.42)

    # Interior vaulted/timber floor decks & roof fighting platform
    for fy in (y0 + 6.0, y0 + 12.2, y0 + 18.2, y1):
        if fy <= y1 + 0.05:
            r_fl = ri + 0.15 if fy < y1 - 0.4 else r_top - 0.65
            for s in range(sides):
                a0, a1 = ang0 + s * tau / sides, ang0 + (s + 1) * tau / sides
                yield 'flagstone', prism_quad(
                    (cx + 0.5 * cos(a0), cz + 0.5 * sin(a0)), (cx + 0.5 * cos(a1), cz + 0.5 * sin(a1)),
                    (cx + r_fl * cos(a1), cz + r_fl * sin(a1)), (cx + r_fl * cos(a0), cz + r_fl * sin(a0)),
                    fy - 0.34, fy,
                )


def _three_colossal_keeps():
    """Halil Pasha (12-sided East Sea Keep), Saruca Pasha (Cylindrical North Keep) & Zağanos Pasha (Octagonal South Keep)."""
    # 1. HALIL PASHA TOWER (12-sided Dodecagonal Sea-Shore Keep at (18, 0), y = 0..24.0m) + Sea-Level Cannon Battery!
    hx, hz = HALIL_CENTER
    yield from _polygonal_keep(hx, hz, HALIL_R + 0.75, HALIL_R, 0.0, HALIL_Y_TOP, wall_t=1.75, sides=12, bombard_openings=True)
    # Giant Ottoman bronze/iron siege bombards aiming straight out into the Bosphorus from Halil Pasha's lower embrasures!
    for ang in (-0.52, 0.0, 0.52):
        bx, bz = hx + (HALIL_R - 0.2) * cos(ang), hz + (HALIL_R - 0.2) * sin(ang)
        cannon = [
            ('iron', tapered_quad_prism((-0.24, -0.6), (0.24, -0.6), (0.18, 1.8), (-0.18, 1.8),
                                        (-0.24, -0.6), (0.24, -0.6), (0.18, 1.8), (-0.18, 1.8), 1.65, 2.15)),
            ('timber', box(-0.42, 0.42, 1.35, 1.75, -0.7, 0.8)),
        ]
        yield from transform_parts(cannon, angle=-ang + pi * 0.5, tx=bx, tz=bz)
    # Hisarpeçe low semicircular Seaward Cannon Bastion hugging the front of Halil Pasha Tower (x = 22.5, y = 0..6.5)
    yield from round_tower(hx + 4.8, hz, 6.2, 5.8, -1.6, 5.8, 1.35, segs=18, course_h=0.76, role='limestone', band_role='brick', band_every=4,
                           openings=[(a - 0.14, a + 0.14, 1.2, 3.4) for a in (-0.85, -0.30, 0.30, 0.85)])
    yield from round_tower_crown(hx + 4.8, hz, 5.8, 5.8, segs=18, role='limestone', machicolation=False)

    # 2. SARUCA PASHA TOWER (Colossal 9-Storey Cylindrical North Summit Keep at (-18, +15), y = 11.2..35.6m!)
    sx, sz = SARUCA_CENTER
    yield from round_tower(sx, sz, SARUCA_R + 0.85, SARUCA_R, SARUCA_Y_BASE - 3.0, SARUCA_Y_BASE + 3.0, 1.95, segs=24, course_h=0.78, role='talus')
    yield from round_tower(sx, sz, SARUCA_R, SARUCA_R, SARUCA_Y_BASE + 3.0, SARUCA_Y_TOP, 1.85, segs=24, course_h=0.76,
                           role='limestone', band_role='brick', band_every=5,
                           openings=[(k * tau / 6.0 - 0.08, k * tau / 6.0 + 0.08, yw, yw + 2.2) for yw in (18.5, 26.5) for k in range(6)],
                           stringcourse_ys=(21.5, 29.0, SARUCA_Y_TOP - 0.45))
    yield from round_tower_crown(sx, sz, SARUCA_R, SARUCA_Y_TOP, segs=24, corbel_proj=0.52, role='limestone', machicolation=True)
    for fy in (17.2, 23.4, 29.6):
        yield from floor_disk(sx, sz, 1.2, SARUCA_R - 1.75, fy - 0.34, fy, segs=16, role='flagstone')
    yield from spiral_stair(sx + 3.2, sz, 0.35, 1.45, SARUCA_Y_BASE, SARUCA_Y_TOP - 0.3, n_steps=64, turns=3.5, role='stair', newel_role='limestone')

    # 3. ZAĞANOS PASHA TOWER (Colossal 8-Storey Octagonal South Summit Keep at (-18, -15), y = 11.2..34.2m!)
    zx, zz = ZAGANOS_CENTER
    yield from _polygonal_keep(zx, zz, ZAGANOS_R + 0.75, ZAGANOS_R, ZAGANOS_Y_BASE - 2.5, ZAGANOS_Y_TOP, wall_t=1.70, sides=8, bombard_openings=False)
    yield from spiral_stair(zx + 2.8, zz, 0.32, 1.38, ZAGANOS_Y_BASE, ZAGANOS_Y_TOP - 0.3, n_steps=60, turns=3.5, role='stair', newel_role='limestone')


def _stepped_curtain_walls_and_watch_turrets():
    """Stepped zigzag Bosphorus hill-climbing curtain walls & 6 intermediate flanking turrets."""
    # Perimeter waypoints connecting the 3 colossal keeps in CCW order around the citadel!
    # Zağanos(-18,-15) -> S-mid(-4,-20) -> SE(14,-19) -> Halil(18,0) -> NE(14,19) -> N-mid(-4,20) -> Saruca(-18,15) -> W-mid(-22,0) -> Zağanos
    ring = [
        ZAGANOS_CENTER,
        (-4.0, -21.0),
        (14.5, -19.5),
        HALIL_CENTER,
        (14.5, 19.5),
        (-4.0, 21.0),
        SARUCA_CENTER,
        (-22.5, 0.0),
    ]
    n = len(ring)
    for i in range(n):
        p0, p1 = ring[i], ring[(i + 1) % n]
        # Subdivide steep hill-climbing curtain runs into 3 stair-stepped crenellated terraces!
        n_sub = 3 if i in (0, 1, 4, 5) else 2
        for s in range(n_sub):
            t0, t1 = s / n_sub, (s + 1) / n_sub
            qa = (p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0)
            qb = (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1)
            ymid = _terrain_y(0.5 * (qa[0] + qb[0]))
            y_bot = max(-1.5, ymid - 2.6)
            y_top = ymid + 10.6
            # Mountain Gate portal on West Summit Curtain (i == 7, s == 0)
            L_s = hypot(qb[0] - qa[0], qb[1] - qa[1])
            op = [(0.5 * L_s - 1.7, 0.5 * L_s + 1.7, ymid, ymid + 4.2)] if (i == 7 and s == 0) else []
            yield from ashlar_wall(qa, qb, y_bot, y_top, thick_bot=2.5, thick_top=2.0, course_h=0.76, block_len=1.8,
                                   role='limestone', band_role='brick', band_every=5, openings=op, stringcourse_ys=(y_top - 0.4,))
            yield from wall_walk_paving(qa, qb, y_top, 2.0)
            yield from crenellated_parapet(qa, qb, y_top, 2.0, role='limestone', cap_role='coping', machicolation=False, inner_parapet=True)
            if op:
                arc = list(pointed_arch_ring(3.4, 1.85, 2.2, 0.36, n_voussoirs=9, role='voussoir', key_role='keystone'))
                yield from place_on_segment(transform_parts(arc, tx=0.5 * L_s, ty=ymid + 2.35), qa, qb, 0.0)

    # 5 Intermediate Flanking Watch Towers at the non-keep vertices (alternating square & polygonal Ottoman turrets!)
    for idx in (1, 2, 4, 5, 7):
        tx, tz = ring[idx]
        yb = _terrain_y(tx)
        yt = yb + 15.2
        if idx in (2, 4):
            # Square coastal flanker towers (SE & NE)
            hw = 3.2
            t_pts = [(tx - hw, tz - hw), (tx + hw, tz - hw), (tx + hw, tz + hw), (tx - hw, tz + hw)]
            for side in range(4):
                qa, qb = t_pts[side], t_pts[(side + 1) % 4]
                yield from ashlar_wall(qa, qb, max(-1.5, yb - 2.2), yt, 1.15, 1.0, course_h=0.74, block_len=1.55, role='limestone', band_role='brick', band_every=5)
                yield from crenellated_parapet(qa, qb, yt, 1.0, role='limestone', cap_role='coping')
            yield 'flagstone', box(tx - hw + 0.6, tx + hw - 0.6, yt - 0.3, yt, tz - hw + 0.6, tz + hw - 0.6)
        else:
            # Cylindrical/polygonal ridge watch turrets
            yield from round_tower(tx, tz, 3.6, 3.2, max(-1.5, yb - 2.2), yt, 0.95, segs=12, course_h=0.74, role='limestone', band_role='brick', band_every=5)
            yield from round_tower_crown(tx, tz, 3.2, yt, segs=12, role='limestone', machicolation=False)


def _amphitheatre_cistern_and_minaret():
    """Stepped stone courtyard amphitheatre, vaulted cistern & slender Ottoman Citadel Mosque Minaret."""
    mx, mz = MINARET_CENTER  # (-3.5, 0.0)
    y_base = _terrain_y(mx)  # ~6.8m

    # 1. Vaulted Subterranean Byzantine-Ottoman Cistern tucked beneath the lower central terrace (x in [2, 11], z in [-5, 5])!
    yield from transform_parts(
        barrel_vault(9.0, span=6.8, rise=2.4, thick=0.40, bays=3, n_voussoirs=9, pointed=False, role='vault', rib_role='trim'),
        angle=-pi * 0.5, tx=1.5, ty=0.8, tz=0.0,
    )
    yield 'water', box(1.8, 10.2, -0.1, 0.75, -3.2, 3.2)

    # 2. Stepped Semicircular Stone Amphitheatre Seating Tiers climbing the hillside behind the Cistern!
    for tier in range(6):
        r_in = 4.6 + tier * 1.15
        r_out = r_in + 1.05
        yt = 4.2 + tier * 0.65
        for k in range(8):
            a0 = 0.55 * pi + k * (0.90 * pi) / 8.0
            a1 = 0.55 * pi + (k + 1) * (0.90 * pi) / 8.0
            yield 'marble', prism_quad(
                (2.0 + r_in * cos(a0), r_in * sin(a0)), (2.0 + r_in * cos(a1), r_in * sin(a1)),
                (2.0 + r_out * cos(a1), r_out * sin(a1)), (2.0 + r_out * cos(a0), r_out * sin(a0)),
                yt - 0.55, yt,
            )

    # 3. ICONIC SLENDER STONE MINARET OF SULTAN MEHMED II'S GARRISON MOSQUE (rising from y = 6.8 to y = 27.5m!)
    # Square chamfered limestone minaret base -> fluted cylindrical shaft -> cantilevered şerefe balcony -> conical lead cap!
    yield 'limestone', box(mx - 1.55, mx + 1.55, y_base - 0.5, y_base + 3.2, mz - 1.55, mz + 1.55)
    yield 'trim', tapered_quad_prism(
        (mx - 1.45, mz - 1.45), (mx + 1.45, mz - 1.45), (mx + 1.45, mz + 1.45), (mx - 1.45, mz + 1.45),
        (mx - 1.05, mz - 1.05), (mx + 1.05, mz - 1.05), (mx + 1.05, mz + 1.05), (mx - 1.05, mz + 1.05),
        y_base + 3.2, y_base + 4.8,
    )
    yield from round_tower(mx, mz, 1.08, 0.98, y_base + 4.8, y_base + 14.2, 0.35, segs=12, course_h=0.72, role='limestone', band_role='brick', band_every=5)
    # Cantilevered stone Şerefe (muezzin balcony) with corbel collar & carved marble parapet!
    yield 'trim', cylinder_y(1.48, y_base + 14.0, y_base + 14.55, mx, mz, sections=12)
    yield from round_tower(mx, mz, 1.46, 1.46, y_base + 14.55, y_base + 15.55, 0.22, segs=12, course_h=0.50, role='marble')
    # Upper minaret drum & steep lead-blue conical Ottoman spire + gilded crescent finial!
    yield from round_tower(mx, mz, 0.88, 0.85, y_base + 14.55, y_base + 17.5, 0.30, segs=12, course_h=0.72, role='limestone')
    yield from conical_spire(mx, mz, 0.95, y_base + 17.5, height=3.4, segs=12, tiers=5, role='blueslate', trim_role='gold', finial_h=1.2)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Rumeli Hisarı Bosphorus Citadel."""
    yield from _bosphorus_shore_and_hillside()
    yield from _three_colossal_keeps()
    yield from _stepped_curtain_walls_and_watch_turrets()
    yield from _amphitheatre_cistern_and_minaret()
