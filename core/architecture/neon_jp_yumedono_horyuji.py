"""Horyu-ji Yumedono Octagonal Hall of Dreams (Nara, 739 CE): Japan's supreme
Hakkaku-endo octagonal timber sanctuary — stepped double octagonal stone podium with
four cardinal stairs, 8-sided vermilion-and-plaster colonnade with alternating paneled
doors and slatted renji windows, octagonal inner zushi canopy housing the standing
golden Guze Kannon, soaring 8-facet curved sori roof, and colossal bronze-and-gold
flaming lotus hoju crown finial.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    ensure_outward,
    rotate_y,
    solid,
    taper_cylinder_y,
    tokyo_bracket,
    turn90,
)
from .kigumi import _U, _V, _W

# Reference Octagonal 135-deg Corner Ring-Beam & Sumigi Hip-Rafter station (South-West corner k=5 -> ang = -5pi/8)
OCT_CORNER_ANGLE = -5.0 * pi / 8.0
OCT_RADIUS = 5.45
OCT_JOINERY_STATION = (OCT_RADIUS * cos(OCT_CORNER_ANGLE), 6.18, OCT_RADIUS * sin(OCT_CORNER_ANGLE))


def octagonal_corner_sumigi_joint(
    r_oct: float = OCT_RADIUS,
    y_plate: float = 6.18,
    ang_corner: float = OCT_CORNER_ANGLE,
    arm_len: float = 1.65,
    beam_h: float = 0.34,
    beam_w: float = 0.28,
):
    """Authentic Yumedono 135-degree octagonal eaves corner ring-beam half-lap + diagonal sumigi hip-rafter!

    At an octagonal vertex (`r_oct * (cos a, sin a)`):
    - Two adjacent perimeter ring-beams (`kanawa_a`, `kanawa_b`) meet at exact 135 degrees in complementary
      lower/upper half-lap cheeks (`y_plate .. y_plate + beam_h/2` and `y_plate + beam_h/2 .. y_plate + beam_h`)!
    - A vertical hardwood locking dowel (`shachi_sen`) pins both half-lapped ring-beams into the corner capital!
    - Directly atop sits a square bearing `masu` block cradling the inclined radial **`sumigi` hip-rafter (`odaruki`)**
      projecting diagonally outward toward the upturned octagonal roof corner!
    """
    cx, cz = r_oct * cos(ang_corner), r_oct * sin(ang_corner)
    # Adjacent vertices at ang_corner - pi/4 and ang_corner + pi/4
    p_c = np.array([cx, cz])
    p_prev = np.array([r_oct * cos(ang_corner - pi / 4.0), r_oct * sin(ang_corner - pi / 4.0)])
    p_next = np.array([r_oct * cos(ang_corner + pi / 4.0), r_oct * sin(ang_corner + pi / 4.0)])
    d_prev = (p_prev - p_c) / np.linalg.norm(p_prev - p_c)
    d_next = (p_next - p_c) / np.linalg.norm(p_next - p_c)
    hh = beam_h / 2.0

    def _lap_beam(direction, ya, yb, role):
        n_dir = np.array([-direction[1], direction[0]])
        # Extend slightly past corner by beam_w/2 so both halves overlap squarely over the vertex!
        u_dist = (-beam_w * 0.5) + (arm_len + beam_w * 0.5) * _U
        v_lat = (-beam_w * 0.5) + beam_w * _W
        xy = p_c[None, :] + u_dist[:, None] * direction[None, :] + v_lat[:, None] * n_dir[None, :]
        yy = ya + (yb - ya) * _V
        return role, solid(np.column_stack((xy[:, 0], yy, xy[:, 1])))

    yield _lap_beam(d_prev, y_plate, y_plate + hh, "kanawa_a")
    yield _lap_beam(d_next, y_plate + hh, y_plate + beam_h, "kanawa_b")
    # Vertical locking pin piercing through both 135-degree half-lap cheeks at the exact vertex!
    yield "shachi_sen", cylinder_y(cx, cz, y_plate - 0.14, y_plate + beam_h + 0.14, 0.065, sections=10)
    # Corner bearing daito block (masu) directly above the pinned corner
    yield "masu", block(cx - 0.22, cx + 0.22, y_plate + beam_h, y_plate + beam_h + 0.18, cz - 0.22, cz + 0.22)
    # Diagonal radial Sumigi hip-rafter sweeping upward-inward & downward-outward across the corner!
    r_dir = np.array([cos(ang_corner), sin(ang_corner)])
    t_dir = np.array([-sin(ang_corner), cos(ang_corner)])
    s_dist = -1.25 + 3.05 * _U  # -1.25 inward toward apex, +1.80 outward toward eave corner
    s_lat = -0.11 + 0.22 * _W
    s_xy = p_c[None, :] + s_dist[:, None] * r_dir[None, :] + s_lat[:, None] * t_dir[None, :]
    # Rises gently inward (-s_dist) and sweeps outward-downward along eave
    s_y = (y_plate + beam_h + 0.18) - 0.42 * s_dist + 0.22 * _V
    yield "odaruki", solid(np.column_stack((s_xy[:, 0], s_y, s_xy[:, 1])))


def _octagonal_podium_and_sanctuary():
    """Double octagonal Nara granite podium, 4 cardinal stairs, 8-sided vermilion colonnade, and Guze Kannon altar."""
    # Broad white temple gravel yard
    yield "approach", block(-15.5, 15.5, -0.45, 0.0, -15.5, 15.5)
    # Double Octagonal Dressed Stone Podium (rotated by pi/8 so flat faces face N, S, E, W!)
    p1 = taper_cylinder_y(0.0, 0.0, 0.0, 0.80, 9.4, 9.1, sections=8)
    p2 = taper_cylinder_y(0.0, 0.0, 0.80, 1.55, 8.3, 8.1, sections=8)
    for role, m in rotate_y([("ishi", p1), ("sangi", p2)], pi / 8.0):
        yield role, m
    # Four cardinal stone approach stairways
    for turn in range(4):
        st = []
        for i in range(7):
            z = -8.65 - (7 - i) * 0.34
            st.append(("approach", block(-1.65, 1.65, 0.0, 1.55 * (i + 1) / 7, z, z + 0.34)))
        for sx in SIDES:
            st.append(("sangi", block(sx * 1.85 - 0.20, sx * 1.85 + 0.20, 0.0, 1.72, -11.0, -7.6)))
        yield from turn90(st, turn)

    # 8-Sided Octagonal Sanctuary Colonnade (r = 5.45, y = 1.55..6.52)!
    r = OCT_RADIUS
    y0, y1 = 1.55, 6.52
    angles = [k * tau / 8.0 + pi / 8.0 for k in range(8)]
    verts = [np.array([r * cos(a), r * sin(a)]) for a in angles]

    # Embed our explicit verified octagonal_corner_sumigi_joint at vertex k = 5 (ang = -5pi/8 = 11pi/8)!
    yield from octagonal_corner_sumigi_joint(r_oct=r, y_plate=6.18, ang_corner=OCT_CORNER_ANGLE)

    for k in range(8):
        p0 = verts[k]
        p1 = verts[(k + 1) % 8]
        ang = angles[k]
        # Octagonal stone base + entasis vermilion corner pillar + radial tokyo bracket!
        yield "ishi", cylinder_y(p0[0], p0[1], y0, y0 + 0.24, 0.36, sections=10)
        yield "vermilion", taper_cylinder_y(p0[0], p0[1], y0 + 0.24, y1 - 0.34, 0.26, 0.21, sections=12)
        br = tokyo_bracket(0.0, y1, r, 1, scale=0.86, axis="z", role_masu="vermilion", role_hijiki="vermilion")
        yield from rotate_y(br, pi / 2.0 - ang)

        # Facet geometry between p0 and p1
        d = p1 - p0
        L = float(np.linalg.norm(d))
        u_dir = d / L
        n_dir = np.array([u_dir[1], -u_dir[0]])

        def facet_box(t0, t1, ya, yb, thick, role):
            a_xy = p0 + u_dir * (t0 * L)
            b_xy = p0 + u_dir * (t1 * L)
            xy = (a_xy[None, :] * (1.0 - _U[:, None]) + b_xy[None, :] * _U[:, None]) + n_dir[None, :] * ((_W[:, None] - 0.5) * thick)
            yy = ya + (yb - ya) * _V
            return role, solid(np.column_stack((xy[:, 0], yy, xy[:, 1])))

        # Upper perimeter octagonal eaves beam & intermediate horizontal nuki tie!
        yield facet_box(0.0, 1.0, y1 - 0.34, y1, 0.28, "vermilion")
        yield facet_box(0.04, 0.96, y0 + 3.55, y0 + 3.82, 0.20, "vermilion")
        # Mid-bay tokyo bracket on every facet!
        a_mid = ang + pi / 8.0
        r_mid = r * cos(pi / 8.0)
        br_m = tokyo_bracket(0.0, y1, r_mid, 1, scale=0.82, axis="z", role_masu="vermilion", role_hijiki="vermilion")
        yield from rotate_y(br_m, pi / 2.0 - a_mid)

        # Alternating Cardinal Doors (k even: E, N, W, S -> paneled dark-wood sanctuary doors; leave South door open!)
        # and Diagonal Slatted Renji-mado Windows (k odd: NE, NW, SW, SE -> white plaster + crimson vertical lattice)!
        if k % 2 == 1:
            # Cardinal face! Check which is South (-Z): k=5 -> ang=5pi/4+pi/8=11pi/8, k=5..6 midpoint = 3pi/2 (-Z)!
            if k == 5:
                # South main entrance bay: leave open doorway framing the gilded Guze Kannon inside!
                yield facet_box(0.06, 0.26, y0, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.74, 0.94, y0, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.24, 0.76, y1 - 1.15, y1 - 0.34, 0.18, "plaster")
                yield facet_box(0.24, 0.76, y1 - 1.25, y1 - 1.08, 0.24, "gold")
            else:
                yield facet_box(0.06, 0.24, y0, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.76, 0.94, y0, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.24, 0.76, y0, y1 - 1.10, 0.18, "dark_wood")
                yield facet_box(0.24, 0.76, y1 - 1.10, y1 - 0.34, 0.16, "plaster")
        else:
            # Diagonal face: crisp white shikkui plaster + tall vermilion slatted renji-mado window!
            yield facet_box(0.06, 0.94, y0, y0 + 1.45, 0.16, "plaster")
            yield facet_box(0.06, 0.22, y0 + 1.45, y0 + 3.55, 0.16, "plaster")
            yield facet_box(0.78, 0.94, y0 + 1.45, y0 + 3.55, 0.16, "plaster")
            yield facet_box(0.06, 0.94, y0 + 3.82, y1 - 0.34, 0.16, "plaster")
            for mf in np.linspace(0.26, 0.74, 9):
                yield facet_box(mf - 0.015, mf + 0.015, y0 + 1.45, y0 + 3.55, 0.12, "vermilion")

    # Sacred Inner Octagonal Colonnade (8 inner columns at r = 2.65) + Octagonal Altar Dais + Standing Golden Guze Kannon!
    for k in range(8):
        ang = angles[k]
        ix, iz = 2.65 * cos(ang), 2.65 * sin(ang)
        yield "vermilion", cylinder_y(ix, iz, y0, y1 + 1.4, 0.18, sections=10)
        # Radial interior tie beam connecting inner column to outer corner column
        p_in = np.array([ix, iz])
        p_out = verts[k]
        r_v = p_in[None, :] * (1.0 - _U[:, None]) + p_out[None, :] * _U[:, None]
        t_dir = np.array([-sin(ang), cos(ang)])
        r_xy = r_v + t_dir[None, :] * (-0.12 + 0.24 * _W)[:, None]
        yield "beam", solid(np.column_stack((r_xy[:, 0], y1 - 0.10 + 0.36 * _V, r_xy[:, 1])))
        # Diagonal upper roof strut rising from inner column top to central apex king-post!
        s_xy = p_in[None, :] * (1.0 - _U[:, None]) + t_dir[None, :] * (-0.10 + 0.20 * _W)[:, None]
        s_y = (y1 + 1.35) + (12.8 - (y1 + 1.35)) * _U + 0.26 * _V
        yield "truss", solid(np.column_stack((s_xy[:, 0], s_y, s_xy[:, 1])))
    yield "king", cylinder_y(0.0, 0.0, y1 + 2.2, 13.6, 0.28, sections=12)

    # Octagonal Stepped Altar Dais (Shumidan), Gilded Zushi Shrine Canopy, & Standing Golden Guze Kannon!
    yield "dais", taper_cylinder_y(0.0, 0.0, y0, y0 + 0.72, 2.25, 2.05, sections=8)
    yield "gold", taper_cylinder_y(0.0, 0.0, y0 + 0.72, y0 + 1.05, 1.85, 1.65, sections=8)
    # Standing golden Guze Kannon statue + blazing boat-shaped golden halo!
    yield "lotus", taper_cylinder_y(0.0, 0.0, y0 + 1.05, y0 + 1.40, 0.72, 0.52, sections=12)
    yield "gold", taper_cylinder_y(0.0, 0.0, y0 + 1.40, y0 + 3.25, 0.42, 0.28, sections=12)
    yield "gold", taper_cylinder_y(0.0, 0.0, y0 + 3.25, y0 + 3.95, 0.24, 0.14, sections=12)
    yield "gold", block(-0.65, 0.65, y0 + 1.65, y0 + 4.45, 0.45, 0.62)  # standing mandorla halo
    # Octagonal gilded interior shrine canopy (Tengai) floating over Guze Kannon!
    yield "black", taper_cylinder_y(0.0, 0.0, y0 + 4.75, y0 + 5.15, 1.75, 1.45, sections=8)
    yield "gold", taper_cylinder_y(0.0, 0.0, y0 + 5.15, y0 + 5.65, 1.50, 0.55, sections=8)


def _octagonal_sori_roof_and_lotus_finial():
    """Soaring 8-sided curved Hongawara tiled roof converging to the colossal golden-bronze Flaming Lotus Hoju Finial!"""
    r_outer = 8.45
    r_inner = 0.72
    y_eave = 7.05
    roof_rise = 6.15
    rows = 12

    for side in range(8):
        a0 = side * tau / 8.0 + pi / 8.0
        a1 = (side + 1) * tau / 8.0 + pi / 8.0
        p0_out = np.array([r_outer * cos(a0), r_outer * sin(a0)])
        p1_out = np.array([r_outer * cos(a1), r_outer * sin(a1)])
        p0_in = np.array([r_inner * cos(a0), r_inner * sin(a0)])
        p1_in = np.array([r_inner * cos(a1), r_inner * sin(a1)])

        cols = 18
        for i in range(cols):
            u0, u1 = i / cols, (i + 1) / cols
            u = u0 + (u1 - u0) * _U
            u_sym = 2.0 * u - 1.0
            for j in range(rows):
                t0, t1 = j / rows, (j + 1) / rows
                t = t0 + (t1 - t0) * _W
                p_out = p0_out * (1.0 - u[:, None]) + p1_out * u[:, None]
                p_in = p0_in * (1.0 - u[:, None]) + p1_in * u[:, None]
                xz = p_out * (1.0 - t[:, None]) + p_in * t[:, None]
                # Deep concave Japanese Nara sori curve with graceful 8-fold corner upsweep!
                h = y_eave + roof_rise * (0.40 * t + 0.60 * t * t) + 0.85 * (u_sym ** 6) * ((1.0 - t) ** 2)
                yield "kawara", solid(np.column_stack((xz[:, 0], h + 0.14 * _V, xz[:, 1])))
                if j == 0:
                    yield "fascia", solid(np.column_stack((xz[:, 0], h - 0.24 + 0.11 * _V, xz[:, 1])))
                if i % 2 == 0:
                    um = 0.5 * (u0 + u1)
                    ur = um + (u - um) * 0.28
                    p_ro = p0_out * (1.0 - ur[:, None]) + p1_out * ur[:, None]
                    p_ri = p0_in * (1.0 - ur[:, None]) + p1_in * ur[:, None]
                    rxz = p_ro * (1.0 - t[:, None]) + p_ri * t[:, None]
                    ur_sym = 2.0 * ur - 1.0
                    hr = y_eave + roof_rise * (0.40 * t + 0.60 * t * t) + 0.85 * (ur_sym ** 6) * ((1.0 - t) ** 2)
                    yield "taruki", solid(np.column_stack((rxz[:, 0], hr - 0.17 + 0.16 * _V, rxz[:, 1])))
                    yield "kawara_roll", solid(np.column_stack((rxz[:, 0], hr + 0.14 + 0.08 * _V, rxz[:, 1])))

    # Iconic Colossal Sculpted Yumedono Flaming-Lotus Bronze & Gold Crown Finial (y = 13.3..17.8 m!)
    yf = y_eave + roof_rise + 0.12  # 13.32
    # Octagonal bronze dew basin (roban) & lotus pedestal
    yield "copper", taper_cylinder_y(0.0, 0.0, yf, yf + 0.62, 1.15, 0.92, sections=8)
    yield "gold", taper_cylinder_y(0.0, 0.0, yf + 0.62, yf + 1.18, 0.98, 1.28, sections=16)  # flared open lotus petals!
    # Graceful ceremonial bronze-and-gold canopy umbrella (kasa) & 8 radiating lotus rays!
    yield "copper", taper_cylinder_y(0.0, 0.0, yf + 1.18, yf + 1.65, 1.38, 0.45, sections=16)
    yield "gold", taper_cylinder_y(0.0, 0.0, yf + 1.65, yf + 2.45, 0.42, 0.65, sections=16)
    for k in range(8):
        ang = k * tau / 8.0
        ray = [
            ("gold", block(0.35, 1.32, yf + 2.15, yf + 2.38, -0.06, 0.06)),
            ("gold", block(0.85, 1.45, yf + 2.38, yf + 2.95, -0.05, 0.05)),
        ]
        yield from rotate_y(ray, ang)
    # Giant crowning Sacred Wish-Fulfilling Flame Jewel (Hoju) soaring to y = 17.8 m!
    yield "gold", taper_cylinder_y(0.0, 0.0, yf + 2.45, yf + 3.45, 0.72, 0.56, sections=16)
    yield "gold", taper_cylinder_y(0.0, 0.0, yf + 3.45, yf + 4.45, 0.56, 0.04, sections=16)


def members():
    """Yield all watertight solid members of Horyu-ji Yumedono Octagonal Hall of Dreams."""
    yield from _octagonal_podium_and_sanctuary()
    yield from _octagonal_sori_roof_and_lotus_finial()
