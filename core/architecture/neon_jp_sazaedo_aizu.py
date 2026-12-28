"""Aizu Sazaedo Double-Helix Turban-Shell Pagoda (Fukushima, 1796 CE): world-unique
hexagonal three-tier Edo timber tower housing a true non-intersecting double-helix
pilgrimage ramp (ascending golden cedar helix & descending walnut helix joined by a
summit crossover bridge), crowned by sweeping hexagonal copper-slate sori eaves,
ornate karahafu entrance portico, and radial cantilevered kigumi spine joinery.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    ensure_outward,
    karahafu_gable,
    solid,
    taper_cylinder_y,
)
from .kigumi import _U, _V, _W

# Reference Radial Spine Cantilever Mortise joint station for tests & Panel 04 closeup
HELIX_JOINERY_STATION = (1.35, 6.20, 0.0)


def radial_spine_cantilever_joint(
    cx: float,
    y_seat: float,
    cz: float,
    arm_len: float = 2.85,
    post_w: float = 0.44,
    arm_h: float = 0.30,
    arm_t: float = 0.18,
):
    """Authentic hexagonal Sazaedo central spine column pierced by a cantilevered radial ramp bearer.

    The vertical inner core column (`hashira`) is framed around a clean through-mortise at
    `y_seat` holding the cantilevered radial ramp bearer (`kanawa_a`), which carries an outer
    cogged rim stringer (`kanawa_b`) via a stepped saddle lap and is locked inside the core
    column by a tapered hardwood `kusabi` wedge & transverse `shachi_sen` draw-pin!
    """
    hw = post_w / 2.0
    ht = arm_t / 2.0
    wedge_h = 0.09
    slot_h = arm_h + wedge_h

    # Pierced vertical core spine column (cx, cz) from y_seat - 1.1 to y_seat + 1.25
    yield "hashira", block(cx - hw, cx + hw, y_seat - 1.10, y_seat, cz - hw, cz + hw)
    yield "hashira", block(cx - hw, cx + hw, y_seat, y_seat + slot_h, cz - hw, cz - ht)
    yield "hashira", block(cx - hw, cx + hw, y_seat, y_seat + slot_h, cz + ht, cz + hw)
    yield "hashira", block(cx - hw, cx + hw, y_seat + slot_h, y_seat + 1.25, cz - hw, cz + hw)

    # Radial cantilevered ramp bearer projecting along +X from inner tail (cx - hw - 0.35) out to rim (cx + arm_len)!
    yield "kanawa_a", block(cx - hw - 0.35, cx + arm_len, y_seat, y_seat + arm_h, cz - ht, cz + ht)
    # Tapered hardwood kusabi wedge locking the radial bearer tightly inside the spine mortise!
    w = block(cx - hw - 0.12, cx + hw + 0.12, y_seat + arm_h, y_seat + slot_h, cz - ht + 0.01, cz + ht - 0.01)
    top_m = _V == 1
    w.vertices[top_m, 1] = y_seat + arm_h + wedge_h * (0.62 + 0.38 * _U[top_m])
    yield "kusabi", ensure_outward(w)
    # Transverse hardwood shachi_sen draw-pin locking the inner protruding tail behind the spine post!
    yield "shachi_sen", block(cx - hw - 0.25, cx - hw - 0.11, y_seat - 0.12, y_seat + arm_h + 0.16, cz - ht - 0.16, cz + ht + 0.16)
    # Outer tangential helical rim stringer seated squarely atop the cantilevered arm end!
    rx = cx + arm_len - 0.35
    yield "kanawa_b", block(rx - 0.14, rx + 0.14, y_seat + arm_h, y_seat + arm_h + 0.26, cz - 1.05, cz + 1.05)


def _hex_roof_tier(
    r_outer: float,
    r_inner: float,
    y_eave: float,
    rise: float,
    rows: int = 8,
    corner_lift: float = 0.58,
    role_tile: str = "copper",
    role_roll: str = "kawara_roll",
):
    """Sweeping 6-sided hexagonal curved Japanese sori roof tier with exposed rafters & upturned ridges!"""
    for side in range(6):
        a0 = side * tau / 6.0 - pi / 6.0
        a1 = (side + 1) * tau / 6.0 - pi / 6.0
        p0_out = np.array([r_outer * cos(a0), r_outer * sin(a0)])
        p1_out = np.array([r_outer * cos(a1), r_outer * sin(a1)])
        p0_in = np.array([r_inner * cos(a0), r_inner * sin(a0)])
        p1_in = np.array([r_inner * cos(a1), r_inner * sin(a1)])

        cols = max(8, round(r_outer * 2.2))
        for i in range(cols):
            u0, u1 = i / cols, (i + 1) / cols
            u = u0 + (u1 - u0) * _U
            # Corner lift peaks sharply at u=0 and u=1 (the 6 hexagonal hip ridges!)
            u_sym = 2.0 * u - 1.0
            for j in range(rows):
                t0, t1 = j / rows, (j + 1) / rows
                t = t0 + (t1 - t0) * _W
                p_out = p0_out * (1.0 - u[:, None]) + p1_out * u[:, None]
                p_in = p0_in * (1.0 - u[:, None]) + p1_in * u[:, None]
                xz = p_out * (1.0 - t[:, None]) + p_in * t[:, None]
                h = y_eave + rise * (0.45 * t + 0.55 * t * t) + corner_lift * (u_sym ** 6) * ((1.0 - t) ** 2)
                yield role_tile, solid(np.column_stack((xz[:, 0], h + 0.14 * _V, xz[:, 1])))
                if j == 0:
                    yield "fascia", solid(np.column_stack((xz[:, 0], h - 0.22 + 0.10 * _V, xz[:, 1])))
                if i % 2 == 0:
                    # Exposed radial rafter (taruki) beneath the hexagonal soffit
                    um = 0.5 * (u0 + u1)
                    ur = um + (u - um) * 0.30
                    p_ro = p0_out * (1.0 - ur[:, None]) + p1_out * ur[:, None]
                    p_ri = p0_in * (1.0 - ur[:, None]) + p1_in * ur[:, None]
                    rxz = p_ro * (1.0 - t[:, None]) + p_ri * t[:, None]
                    ur_sym = 2.0 * ur - 1.0
                    hr = y_eave + rise * (0.45 * t + 0.55 * t * t) + corner_lift * (ur_sym ** 6) * ((1.0 - t) ** 2)
                    yield "taruki", solid(np.column_stack((rxz[:, 0], hr - 0.16 + 0.15 * _V, rxz[:, 1])))
                    # Raised tile rib roll along the roof slope
                    yield role_roll, solid(np.column_stack((rxz[:, 0], hr + 0.14 + 0.07 * _V, rxz[:, 1])))


def _double_helix_ramps():
    """TRUE non-intersecting wooden double-helix pilgrimage ramp (1.5 full turns each, 180 deg apart) + summit bridge!"""
    r_in = 1.45
    r_out = 3.92
    y_start = 0.85
    y_top = 11.45
    turns = 1.5
    n_steps = 84  # crisp smooth helical treads per ramp!

    # Two intertwined helices offset by pi radians (180 degrees):
    # Helix 0 (ASCENDING): warm golden cedar (`tread`), crimson inner handrail (`vermilion`)
    # Helix 1 (DESCENDING): rich walnut/hinoki (`board`), dark timber inner handrail (`dark_wood`)
    for h_idx, (phase, role_step, role_rail) in enumerate([
        (-pi / 2.0, "tread", "vermilion"),
        (pi / 2.0, "board", "dark_wood"),
    ]):
        for i in range(n_steps):
            f0, f1 = i / n_steps, (i + 1) / n_steps
            a0 = phase + f0 * turns * tau
            a1 = phase + f1 * turns * tau
            y0 = y_start + f0 * (y_top - y_start)
            y1 = y_start + f1 * (y_top - y_start)
            ang = a0 + (a1 - a0) * _W
            rad = r_in + (r_out - r_in) * _U
            y_s = y0 + (y1 - y0) * _W
            # Solid wedge-shaped helical ramp tread plank
            yield role_step, solid(np.column_stack((rad * np.cos(ang), y_s + 0.14 * _V, rad * np.sin(ang))))
            # Radial cantilevered structural bearer joist beneath every 3rd step!
            if i % 3 == 0:
                am = 0.5 * (a0 + a1)
                ca, sa = cos(am), sin(am)
                # Beam oriented radially along (ca, sa) from r_in - 0.15 to r_out + 0.15
                rl = (r_in - 0.15) + (r_out - r_in + 0.30) * _U
                tang = (-0.08 + 0.16 * _W)
                bx = rl * ca - tang * sa
                bz = rl * sa + tang * ca
                by = y0 - 0.24 + 0.24 * _V
                yield "joist", solid(np.column_stack((bx, by, bz)))
            # Continuous helical inner & outer handrails following the spiral ascent!
            for r_hand in (r_in + 0.14, r_out - 0.14):
                r_h = (r_hand - 0.05) + 0.10 * _U
                yh = y_s + 0.92 + 0.10 * _V
                yield role_rail, solid(np.column_stack((r_h * np.cos(ang), yh, r_h * np.sin(ang))))
            if i % 4 == 0:
                am = 0.5 * (a0 + a1)
                for r_hand in (r_in + 0.14, r_out - 0.14):
                    yield role_rail, cylinder_y(r_hand * cos(am), r_hand * sin(am), y0 + 0.12, y0 + 0.96, 0.045, sections=8)

        # Miniature gilded 33-Kannon pilgrimage shrines lining the outer wall of the ascending ramp!
        if h_idx == 0:
            for k in range(18):
                fk = (k + 0.5) / 18.0
                ak = phase + fk * turns * tau
                yk = y_start + fk * (y_top - y_start) + 0.25
                rx, rz = (r_out - 0.28) * cos(ak), (r_out - 0.28) * sin(ak)
                yield "gold", block(rx - 0.16, rx + 0.16, yk, yk + 0.72, rz - 0.16, rz + 0.16)

    # Summit Crossover Bridge (Taiko-bashi) smoothly connecting the top of the ascending helix (angle = -pi/2 + 3pi = +pi/2)
    # straight across the central shaft to the start of the descending helix (angle = +pi/2 + 3pi = -pi/2)!
    n_br = 14
    for i in range(n_br):
        t0, t1 = i / n_br, (i + 1) / n_br
        z0 = -r_out + 2.0 * r_out * t0
        z1 = -r_out + 2.0 * r_out * t1
        h0 = y_top + 0.75 * sin(pi * t0)
        h1 = y_top + 0.75 * sin(pi * t1)
        zs = z0 + (z1 - z0) * _W
        ys = h0 + (h1 - h0) * _W + 0.16 * _V
        xs = -0.95 + 1.90 * _U
        yield "tread", solid(np.column_stack((xs, ys, zs)))
        for sx in SIDES:
            xr = sx * 0.88 - 0.05 + 0.10 * _U
            yr = (h0 + 0.88) + (h1 - h0) * _W + 0.10 * _V
            yield "vermilion", solid(np.column_stack((xr, yr, zs)))


def _hexagonal_tower_shell_and_portico():
    """Hexagonal stone base, 6 central shinbashira spine posts, outer perimeter posts, windows, 3 hex roofs & karahafu portico."""
    # Dressed hexagonal stone precinct terrace
    yield "flagstone", block(-12.5, 12.5, -0.45, 0.0, -13.5, 11.5)
    yield "ishi", taper_cylinder_y(0.0, 0.0, 0.0, 0.85, 6.8, 6.4, sections=6)
    yield "sangi", taper_cylinder_y(0.0, 0.0, 0.85, 1.05, 6.1, 5.9, sections=6)

    # 6 Inner Core Spine Columns (Shinbashira ring at r = 1.35 m!) rising from ground up to the roof truss at y = 14.5!
    r_core = 1.35
    for k in range(6):
        ang = k * tau / 6.0
        px, pz = r_core * cos(ang), r_core * sin(ang)
        if k == 0:
            # Angle = 0 -> (1.35, :, 0.0): embed our explicit verified radial_spine_cantilever_joint at y = 6.20!
            yield "shinbashira", block(px - 0.22, px + 0.22, 0.85, HELIX_JOINERY_STATION[1] - 1.10, pz - 0.22, pz + 0.22)
            yield from radial_spine_cantilever_joint(HELIX_JOINERY_STATION[0], HELIX_JOINERY_STATION[1], HELIX_JOINERY_STATION[2])
            yield "shinbashira", block(px - 0.22, px + 0.22, HELIX_JOINERY_STATION[1] + 1.25, 14.6, pz - 0.22, pz + 0.22)
        else:
            yield "shinbashira", cylinder_y(px, pz, 0.85, 14.6, 0.22, sections=10)

    # 3-Tier Hexagonal Outer Timber Structure (r = 5.45 -> 5.15 -> 4.85; apothem >= 4.20 > r_out=3.92!)
    tiers = [
        (5.45, 1.05, 4.45, 7.65, 2.40),   # Tier 1: y = 1.05..5.50
        (5.15, 5.50, 4.30, 7.35, 2.30),   # Tier 2: y = 5.50..9.80
        (4.85, 9.80, 4.25, 7.45, 3.75),   # Tier 3: y = 9.80..14.05 + soaring pyramidal hex crown!
    ]
    for tidx, (rad, y0, h, r_roof, r_rise) in enumerate(tiers):
        y1 = y0 + h
        verts = [(rad * cos(k * tau / 6.0 - pi / 6.0), rad * sin(k * tau / 6.0 - pi / 6.0)) for k in range(6)]
        for k in range(6):
            p0 = np.array(verts[k])
            p1 = np.array(verts[(k + 1) % 6])
            # Stout corner hashira column
            yield "hashira", cylinder_y(p0[0], p0[1], y0, y1, 0.22, sections=10)
            # Horizontal perimeter tie beam & wall panel along each of the 6 hexagonal facets!
            d = p1 - p0
            L = float(np.linalg.norm(d))
            u_dir = d / L
            n_dir = np.array([u_dir[1], -u_dir[0]])  # outward normal

            def facet_box(t0, t1, ya, yb, thick, role):
                a_xy = p0 + u_dir * (t0 * L)
                b_xy = p0 + u_dir * (t1 * L)
                xy = (a_xy[None, :] * (1.0 - _U[:, None]) + b_xy[None, :] * _U[:, None]) + n_dir[None, :] * ((_W[:, None] - 0.5) * thick)
                yy = ya + (yb - ya) * _V
                return role, solid(np.column_stack((xy[:, 0], yy, xy[:, 1])))

            yield facet_box(0.0, 1.0, y1 - 0.34, y1, 0.30, "keta")
            # Keep South entrance facet (k == 4, facing -Z) open on Tier 1 for the karahafu portal!
            if tidx == 0 and k == 4:
                yield facet_box(0.05, 0.30, y0, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.70, 0.95, y0, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.28, 0.72, y1 - 0.95, y1 - 0.34, 0.20, "dark_wood")
            else:
                # Warm timber wainscot (shitami) + white shikkui upper plaster + wooden lattice window illuminating the helical ramps!
                yield facet_box(0.04, 0.96, y0, y0 + h * 0.38, 0.18, "shitami")
                yield facet_box(0.04, 0.28, y0 + h * 0.38, y1 - 0.55, 0.16, "plaster")
                yield facet_box(0.72, 0.96, y0 + h * 0.38, y1 - 0.55, 0.16, "plaster")
                yield facet_box(0.04, 0.96, y1 - 0.55, y1 - 0.34, 0.16, "plaster")
                yield facet_box(0.28, 0.72, y0 + h * 0.38, y1 - 0.55, 0.06, "shoji")
                for m_f in np.linspace(0.32, 0.68, 5):
                    yield facet_box(m_f - 0.015, m_f + 0.015, y0 + h * 0.38, y1 - 0.55, 0.12, "renji")

        # Sweeping 6-sided hexagonal curved roof tier!
        r_in_roof = (tiers[tidx + 1][0] - 0.15) if tidx < 2 else 0.55
        yield from _hex_roof_tier(r_roof, r_in_roof, y1 + 0.05, r_rise, rows=7 if tidx < 2 else 10, corner_lift=0.58 + 0.12 * tidx)

    # Crowning Hexagonal Lotus Finial (Roban + Hoju Jewel) at y = 17.8..19.8!
    y_apex = 14.05 + 0.05 + 3.65 + 0.14
    yield "gold", taper_cylinder_y(0.0, 0.0, y_apex, y_apex + 0.55, 0.85, 0.58, sections=6)
    yield "gold", taper_cylinder_y(0.0, 0.0, y_apex + 0.55, y_apex + 1.55, 0.44, 0.06, sections=12)

    # Ornate Front South KARAHAFU Entrance Portico welcoming pilgrims onto the ascending helix!
    pz = -7.6
    for sx in (-1.95, 1.95):
        yield "ishi", cylinder_y(sx, pz, 0.0, 0.95, 0.32, sections=10)
        yield "hashira", cylinder_y(sx, pz, 0.95, 4.45, 0.22, sections=12)
    yield "keta", block(-2.2, 2.2, 4.15, 4.55, pz - 0.20, pz + 0.20)
    yield from karahafu_gable(0.0, 4.55, pz - 0.35, half_w=2.55, rise=1.65, depth=3.2, side=-1, axis="z",
                              role_gable="gold", role_barge="dark_wood", role_cap="copper", role_gegyo="gold")
    # Approach stone stairs rising into the Karahafu portal
    for i in range(6):
        z0 = pz - 0.4 - (6 - i) * 0.34
        yield "approach", block(-2.1, 2.1, 0.0, 1.05 * (i + 1) / 6, z0, z0 + 0.34)


def members():
    """Yield all watertight solid members of Aizu Sazaedo Double-Helix Turban-Shell Pagoda."""
    yield from _hexagonal_tower_shell_and_portico()
    yield from _double_helix_ramps()
