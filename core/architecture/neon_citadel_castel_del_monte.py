"""Castel del Monte — Emperor Frederick II's Octagonal Apulian Crown Fortress (1240).

Architectural layout (Y-up metres, exact 8-fold octagonal geometry centered at origin):
- Stepped Apulian hilltop limestone plinth & vaulted subterranean octagonal cistern (y = -3.6..0.0)
- Exact octagonal main ring (R_outer = 20.8m, R_inner = 10.4m, height = 20.2m) clasping
  EIGHT identical octagonal corner towers (r = 4.25m, height = 22.8m) at every vertex
- Two grand storeys (y = 0..9.6 and y = 9.6..19.2) divided into 8 trapezoidal royal halls
  per floor (16 total), each crowned with quadripartite Gothic rib vaults & corner shafts
- Helical stone spiral staircases inside 3 alternating corner towers (k = 1, 4, 6)
- Iconic East Classical-Gothic Marble Triumphal Portal: twin symmetrical entrance stairs,
  fluted coral-breccia pilasters, triangular classical pediment, and pointed Gothic arch
- Ground monofora lancets, upper twin-arched Gothic bifora windows with marble mullions,
  and an inner octagonal marble-trimmed Courtyard (Cortile) with blind wall arcades
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    box,
    cylinder_y,
    place_on_segment,
    pointed_arch_ring,
    prism_quad,
    rib_vault_bay,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
)

N_SIDES = 8
DA = tau / N_SIDES
A0 = -pi / 8.0  # Face 0 (from A0 to A0+DA) faces directly East (+X)

R_OUT = 20.8
R_IN = 10.4
TOWER_R = 4.25
MAIN_H = 20.2
TOWER_H = 22.8
FLOOR2_Y = 9.6
STAIR_TOWERS = (1, 4, 6)

# Corner tower centers (exact vertices of the outer octagon)
TOWER_CENTERS = [(R_OUT * cos(A0 + k * DA), R_OUT * sin(A0 + k * DA)) for k in range(N_SIDES)]


def _oct_pt(r: float, k: int, offset: float = 0.0):
    a = A0 + k * DA + offset
    return (r * cos(a), r * sin(a))


def _hill_plinth_and_cistern():
    """Stepped Apulian limestone bedrock terrace and vaulted octagonal subterranean cistern."""
    # Two broad stepped octagonal limestone plinth terraces (y = -3.4..0.0)
    for tier, (r_p, y0, y1, role) in enumerate([
        (29.5, -3.6, -1.8, 'bedrock'),
        (26.2, -1.8, -0.35, 'limestone'),
    ]):
        for k in range(N_SIDES):
            p0 = _oct_pt(r_p, k)
            p1 = _oct_pt(r_p, (k + 1) % N_SIDES)
            # Keep central octagonal cistern hollow inside r < 7.8!
            i0 = _oct_pt(7.8, k)
            i1 = _oct_pt(7.8, (k + 1) % N_SIDES)
            yield role, prism_quad(i0, i1, p1, p0, y0, y1)

    # Subterranean octagonal rainwater cistern beneath the inner courtyard (y = -3.4..-0.25)
    yield 'bedrock', prism_quad((-8.2, -8.2), (8.2, -8.2), (8.2, 8.2), (-8.2, 8.2), -3.8, -3.3)
    for k in range(N_SIDES):
        p0 = _oct_pt(7.8, k)
        p1 = _oct_pt(7.8, (k + 1) % N_SIDES)
        i0 = _oct_pt(0.2, k)
        i1 = _oct_pt(0.2, (k + 1) % N_SIDES)
        yield 'water', prism_quad(i0, i1, p1, p0, -3.25, -1.55)
        yield 'flagstone', prism_quad(i0, i1, p1, p0, -0.35, 0.0)
        # Cistern perimeter stone liner wall
        yield from ashlar_wall(p1, p0, -3.3, -0.35, 0.75, course_h=0.60, block_len=1.5, role='darkstone')

    # Main floor paving slabs across all 8 trapezoidal ground rooms
    for k in range(N_SIDES):
        in0, in1 = _oct_pt(R_IN - 0.2, k), _oct_pt(R_IN - 0.2, (k + 1) % N_SIDES)
        out0, out1 = _oct_pt(R_OUT + 0.2, k), _oct_pt(R_OUT + 0.2, (k + 1) % N_SIDES)
        yield 'flagstone', prism_quad(in0, in1, out1, out0, -0.35, 0.0)


def _octagonal_corner_tower(cx: float, cz: float, k: int, has_stair: bool):
    """Single octagonal Apulian corner tower with crisp chamfered corners, arrow slits & molded cornice."""
    r = TOWER_R
    y0, y1 = -0.35, TOWER_H
    wall_t = 0.92
    sides = 8
    ang0 = A0 + k * DA + pi / 8.0
    course_h = 0.68
    n_courses = round((y1 - y0) / course_h)
    dy = (y1 - y0) / n_courses

    # Direction inward toward castle center so interior doorway faces into the trapezoidal halls
    ang_in = (A0 + k * DA + pi) % tau
    door_faces = {
        s for s in range(sides)
        if abs(((ang0 + (s + 0.5) * tau / sides - ang_in + pi) % tau) - pi) < 0.78
    }

    for s in range(sides):
        a0 = ang0 + s * tau / sides
        a1 = ang0 + (s + 1) * tau / sides
        p0 = (cx + r * cos(a0), cz + r * sin(a0))
        p1 = (cx + r * cos(a1), cz + r * sin(a1))
        ri = r - wall_t
        i0 = (cx + ri * cos(a0), cz + ri * sin(a0))
        i1 = (cx + ri * cos(a1), cz + ri * sin(a1))
        for c in range(n_courses):
            cy0 = y0 + c * dy
            cy1 = y0 + (c + 1) * dy
            is_door = (s in door_faces) and ((0.0 <= cy0 < 3.0) or (FLOOR2_Y <= cy0 < FLOOR2_Y + 3.0))
            is_slit = (s not in door_faces) and (
                (3.6 <= cy0 < 5.6) or (12.8 <= cy0 < 15.0) or (18.6 <= cy0 < 20.4)
            )
            if is_door:
                spans = [(0.0, 0.25), (0.75, 1.0)]
            elif is_slit:
                spans = [(0.0, 0.43), (0.57, 1.0)]
            else:
                spans = [(0.0, 0.5), (0.5, 1.0)] if c % 2 == 0 else [(0.0, 0.35), (0.35, 1.0)]

            def lerp(u, a, b):
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)

            role = 'quoin' if (c % 5 == 0) else 'limestone'
            for u0, u1 in spans:
                yield role, prism_quad(
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, p0, p1), lerp(u0, p0, p1),
                    cy0, cy1,
                )

        # Horizontal stringcourse & bold classical roof cornice on every tower face
        for sy in (FLOOR2_Y, MAIN_H - 0.25, y1 - 0.35):
            yield 'trim', prism_quad(
                (cx + (r - 0.08) * cos(a0), cz + (r - 0.08) * sin(a0)),
                (cx + (r - 0.08) * cos(a1), cz + (r - 0.08) * sin(a1)),
                (cx + (r + 0.20) * cos(a1), cz + (r + 0.20) * sin(a1)),
                (cx + (r + 0.20) * cos(a0), cz + (r + 0.20) * sin(a0)),
                sy - 0.14, sy + 0.14,
            )
        # Low solid stone parapet ring crowning each octagonal tower (Frederick II's flat-topped crown!)
        r_p = r - 0.48
        yield 'limestone', prism_quad(
            (cx + r_p * cos(a0), cz + r_p * sin(a0)), (cx + r_p * cos(a1), cz + r_p * sin(a1)),
            p1, p0, y1, y1 + 1.05,
        )
        yield 'coping', prism_quad(
            (cx + (r_p - 0.05) * cos(a0), cz + (r_p - 0.05) * sin(a0)),
            (cx + (r_p - 0.05) * cos(a1), cz + (r_p - 0.05) * sin(a1)),
            (cx + (r + 0.06) * cos(a1), cz + (r + 0.06) * sin(a1)),
            (cx + (r + 0.06) * cos(a0), cz + (r + 0.06) * sin(a0)),
            y1 + 1.05, y1 + 1.24,
        )

    # Interior tower floors or spiral staircase
    if has_stair:
        yield from spiral_stair(
            cx, cz, 0.42, r - wall_t - 0.08, 0.0, y1 - 0.15,
            n_steps=64, turns=4.0, role='stair', newel_role='trim',
        )
    else:
        for fy in (FLOOR2_Y, MAIN_H, y1):
            r_fl = r - wall_t + 0.12 if fy < y1 else r - 0.42
            for s in range(sides):
                a0 = ang0 + s * tau / sides
                a1 = ang0 + (s + 1) * tau / sides
                yield 'flagstone', prism_quad(
                    (cx + 0.15 * cos(a0), cz + 0.15 * sin(a0)), (cx + 0.15 * cos(a1), cz + 0.15 * sin(a1)),
                    (cx + r_fl * cos(a1), cz + r_fl * sin(a1)), (cx + r_fl * cos(a0), cz + r_fl * sin(a0)),
                    fy - 0.30, fy,
                )


def _outer_octagonal_walls_and_portal():
    """Eight outer curtain faces with Gothic bifora/trifora windows and East Classical-Gothic Marble Portal."""
    for k in range(N_SIDES):
        v0 = _oct_pt(R_OUT, k)
        v1 = _oct_pt(R_OUT, (k + 1) % N_SIDES)
        dx, dz = v1[0] - v0[0], v1[1] - v0[1]
        L_full = hypot(dx, dz)
        ux, uz = dx / L_full, dz / L_full
        # Trim neatly into flanking octagonal towers
        trim_d = TOWER_R * 0.72
        p0 = (v0[0] + ux * trim_d, v0[1] + uz * trim_d)
        p1 = (v1[0] - ux * trim_d, v1[1] - uz * trim_d)
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L

        is_east_portal = (k == 0)
        is_west_trifora = (k == 4)
        openings = []
        if is_east_portal:
            # Grand East Entrance Portal on ground floor + Bifora above
            openings.append((mid - 1.65, mid + 1.65, 0.8, 5.2))
            openings.append((mid - 1.35, mid + 1.35, FLOOR2_Y + 2.0, FLOOR2_Y + 5.8))
        else:
            # Ground-floor Gothic monofora lancet
            openings.append((mid - 0.78, mid + 0.78, 2.8, 6.2))
            # Upper-floor twin-arched Gothic bifora (or triple trifora on West face k==4!)
            hw_u = 1.85 if is_west_trifora else 1.35
            openings.append((mid - hw_u, mid + hw_u, FLOOR2_Y + 2.0, FLOOR2_Y + 5.8))

        yield from ashlar_wall(
            p0, p1, -0.35, MAIN_H, thick_bot=2.15, thick_top=1.95,
            course_h=0.68, block_len=1.60, role='limestone',
            openings=openings, stringcourse_ys=(FLOOR2_Y, MAIN_H - 0.25), string_role='trim',
        )
        # Outer flat roof parapet wall & molded coping (Castel del Monte has a continuous classical cornice!)
        yield from ashlar_wall(p0, p1, MAIN_H, MAIN_H + 1.15, 0.65, course_h=0.58, block_len=1.55, role='limestone')
        yield from ashlar_wall(p0, p1, MAIN_H + 1.15, MAIN_H + 1.38, 0.80, course_h=0.23, block_len=1.55, role='coping')

        # Sculpted Gothic Bifora / Trifora window tracery on the upper piano nobile!
        hw_u = 1.85 if is_west_trifora else 1.35
        n_lites = 3 if is_west_trifora else 2
        lite_w = (2 * hw_u) / n_lites
        win_parts = []
        # Outer pointed Gothic hood arch
        win_parts.extend(transform_parts(
            pointed_arch_ring(2 * hw_u, 1.55, 0.85, 0.28, n_voussoirs=9, role='voussoir', key_role='keystone'),
            tx=mid, ty=FLOOR2_Y + 4.45, tz=0.55,
        ))
        # Coral-breccia marble mullion colonnettes & sub-arches
        for m_i in range(1, n_lites):
            mx = mid - hw_u + m_i * lite_w
            win_parts.append(('coral', cylinder_y(0.10, FLOOR2_Y + 2.0, FLOOR2_Y + 4.45, mx, 0.65, sections=10)))
            win_parts.append(('trim', box(mx - 0.16, mx + 0.16, FLOOR2_Y + 4.35, FLOOR2_Y + 4.55, 0.45, 0.85)))
        for l_i in range(n_lites):
            lx = mid - hw_u + (l_i + 0.5) * lite_w
            win_parts.extend(transform_parts(
                pointed_arch_ring(lite_w - 0.14, 0.72, 0.42, 0.14, n_voussoirs=5, role='trim', key_role='trim'),
                tx=lx, ty=FLOOR2_Y + 4.45, tz=0.65,
            ))
        # Ground-floor lancet arch hood
        if not is_east_portal:
            win_parts.extend(transform_parts(
                pointed_arch_ring(1.56, 0.92, 0.85, 0.24, n_voussoirs=7, role='voussoir'),
                tx=mid, ty=5.35, tz=0.55,
            ))
        yield from place_on_segment(win_parts, p0, p1, 0.0)

        # ICONIC EAST CLASSICAL-GOTHIC MARBLE TRIUMPHAL PORTAL & TWIN SYMMETRICAL STAIRS!
        if is_east_portal:
            portal = []
            # Fluted coral-breccia classical pilasters & entablature framing the pointed Gothic portal arch!
            for sgn in (-1, 1):
                px = mid + sgn * 2.15
                portal.append(('coral', box(px - 0.42, px + 0.42, 0.6, 6.4, 0.85, 1.55)))
                portal.append(('trim', box(px - 0.54, px + 0.54, 6.25, 6.68, 0.80, 1.68)))
                # Carved coral-breccia lion-base plinth at pilaster foot
                portal.append(('coral', box(px - 0.52, px + 0.52, 0.0, 0.85, 0.85, 1.75)))
            # Classical horizontal architrave & stepped triangular Greco-Roman pediment!
            portal.append(('coral', box(mid - 2.85, mid + 2.85, 6.68, 7.22, 0.85, 1.65)))
            for step in range(5):
                frac = 1.0 - step * 0.19
                sy0 = 7.22 + step * 0.34
                portal.append(('coral', box(mid - 2.95 * frac, mid + 2.95 * frac, sy0, sy0 + 0.34, 0.90, 1.60)))
            # Recessed pointed Gothic entrance arch inside the classical pediment!
            portal.extend(transform_parts(
                pointed_arch_ring(3.3, 1.85, 1.55, 0.38, n_voussoirs=11, role='coral', key_role='keystone'),
                tx=mid, ty=3.55, tz=0.45,
            ))
            # Monumental twin symmetrical stone entrance staircase ascending to the portal landing (y = 0.85)!
            portal.append(('flagstone', box(mid - 2.4, mid + 2.4, -0.35, 0.85, 1.0, 3.6)))
            for sgn in (-1, 1):
                for st in range(6):
                    sx0 = mid + sgn * (2.4 + st * 0.45)
                    sx1 = mid + sgn * (2.4 + (st + 1) * 0.45)
                    hy = 0.85 - (st + 1) * 0.19
                    portal.append(('stair', box(min(sx0, sx1), max(sx0, sx1), -0.35, max(-0.15, hy), 1.4, 3.4)))
                portal.append(('trim', box(mid - 2.5, mid + 2.5, 0.85, 1.65, 3.35, 3.65)))
            yield from place_on_segment(portal, p0, p1, 0.0)


def _inner_courtyard_and_vaulted_halls():
    """Inner octagonal Courtyard (Cortile), radial partition walls, and 16 quadripartite rib-vaulted trapezoidal halls."""
    # 1. Inner Octagonal Courtyard Walls (R_IN = 10.4) with pointed ground portals & upper Gothic courtyard windows!
    for k in range(N_SIDES):
        # Reverse order (k+1 -> k) so wall outward normal points INWARD into the courtyard!
        p0 = _oct_pt(R_IN, (k + 1) % N_SIDES)
        p1 = _oct_pt(R_IN, k)
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        mid = 0.5 * L
        openings = []
        # Three ground-floor courtyard portals (k in 0, 2, 5) + upper courtyard bifora windows on every face!
        if k in (0, 2, 5):
            openings.append((mid - 1.35, mid + 1.35, 0.0, 4.2))
        openings.append((mid - 1.20, mid + 1.20, FLOOR2_Y + 1.6, FLOOR2_Y + 5.2))

        yield from ashlar_wall(
            p0, p1, -0.35, MAIN_H, thick_bot=1.35, thick_top=1.25,
            course_h=0.68, block_len=1.50, role='limestone',
            openings=openings, stringcourse_ys=(FLOOR2_Y, MAIN_H - 0.25), string_role='coral',
        )
        # Courtyard blind classical-Gothic marble arch molding framing each bay!
        c_parts = []
        if k in (0, 2, 5):
            c_parts.extend(transform_parts(
                pointed_arch_ring(2.7, 1.55, 1.35, 0.30, n_voussoirs=9, role='coral', key_role='keystone'),
                tx=mid, ty=2.75, tz=0.05,
            ))
        # Upper blind wall-arcade arch spanning the full courtyard face
        c_parts.extend(transform_parts(
            pointed_arch_ring(L - 1.2, 2.25, 0.38, 0.28, n_voussoirs=11, role='trim', key_role='coral'),
            tx=mid, ty=FLOOR2_Y + 5.4, tz=0.62,
        ))
        # Coral marble mullion in upper courtyard window
        c_parts.append(('coral', cylinder_y(0.09, FLOOR2_Y + 1.6, FLOOR2_Y + 5.2, mid, 0.35, sections=8)))
        yield from place_on_segment(c_parts, p0, p1, 0.0)

    # 2. Eight Radial Partition Walls separating the 8 trapezoidal royal rooms (with inter-room connecting portals!)
    for k in range(N_SIDES):
        pin = _oct_pt(R_IN + 0.5, k)
        pout = _oct_pt(R_OUT - 1.2, k)
        L = hypot(pout[0] - pin[0], pout[1] - pin[1])
        mid = 0.5 * L
        # Pointed arched doorways linking every adjacent octagonal chamber in an unbroken ceremonial enfilade!
        openings = [
            (mid - 1.25, mid + 1.25, 0.0, 3.8),
            (mid - 1.25, mid + 1.25, FLOOR2_Y, FLOOR2_Y + 3.8),
        ]
        yield from ashlar_wall(
            pin, pout, 0.0, MAIN_H - 0.4, thick_bot=1.05, thick_top=1.05,
            course_h=0.72, block_len=1.55, role='limestone', openings=openings,
        )

    # 3. Sixteen Quadripartite Gothic Rib-Vaulted Trapezoidal Chambers (8 ground + 8 piano nobile) + Upper Floor & Roof Terrace!
    for k in range(N_SIDES):
        am = A0 + (k + 0.5) * DA
        r_mid = 0.5 * (R_IN + R_OUT)
        cx, cz = r_mid * cos(am), r_mid * sin(am)
        # Room tangential width at r_mid ~ 2 * 15.6 * sin(pi/8) - 1.6 = 10.3m; radial depth ~ 8.4m
        in0, in1 = _oct_pt(R_IN + 0.3, k), _oct_pt(R_IN + 0.3, (k + 1) % N_SIDES)
        out0, out1 = _oct_pt(R_OUT - 0.6, k), _oct_pt(R_OUT - 0.6, (k + 1) % N_SIDES)

        for lvl, fy in enumerate((0.0, FLOOR2_Y)):
            # Four triple-clustered coral-marble engaged shafts in each trapezoidal room corners!
            for rp in (R_IN + 1.05, R_OUT - 1.65):
                for s_off in (-0.38 * DA, 0.38 * DA):
                    px, pz = rp * cos(am + s_off), rp * sin(am + s_off)
                    yield 'coral', cylinder_y(0.18, fy, fy + 5.9, px, pz, sections=10)
                    yield 'trim', cylinder_y(0.28, fy + 5.75, fy + 6.08, px, pz, sections=10)
            # Quadripartite Gothic Rib Vault spanning each royal chamber!
            yield from transform_parts(
                rib_vault_bay(8.2, 7.6, fy + 6.0, 2.95, rib_t=0.22, web_t=0.18, role='vault', rib_role='rib', boss_role='keystone'),
                angle=-am, tx=cx, tz=cz,
            )

        # Second-floor slab (y = FLOOR2_Y) & flat stone octagonal roof terrace deck (y = MAIN_H)
        yield 'flagstone', prism_quad(in0, in1, out1, out0, FLOOR2_Y - 0.34, FLOOR2_Y)
        yield 'flagstone', prism_quad(in0, in1, out1, out0, MAIN_H - 0.36, MAIN_H)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Castel del Monte."""
    yield from _hill_plinth_and_cistern()
    for k, (cx, cz) in enumerate(TOWER_CENTERS):
        yield from _octagonal_corner_tower(cx, cz, k, has_stair=(k in STAIR_TOWERS))
    yield from _outer_octagonal_walls_and_portal()
    yield from _inner_courtyard_and_vaulted_halls()
