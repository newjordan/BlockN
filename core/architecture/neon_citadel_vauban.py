"""Vauban Star Bastion Citadel — Pentagonal Trace-Italienne Artillery Fortress.

Architectural layout (Y-up metres, 5-fold pentagonal symmetry around central Place d'Armes):
- Sloping grassy outer Glacis (r = 50..64m), covered-way (chemin couvert), stone
  counterscarp wall, and star-shaped flooded moat (y = -3.8..-1.8)
- Five detached stone-revetted triangular Ravelins (demi-lunes) shielding the five
  curtain walls in the flooded star moat
- Pentagonal Trace-Italienne Main Enceinte with FIVE pointed arrowhead Bastions:
  - Battered masonry escarpment walls with projecting stone cordon moulding
  - Cantilevered stone sentry-box échauguettes at all 5 salient prows
  - Angled flank casemate galleries with vaulted brick/stone gun embrasures & cannons
  - Turf-backed artillery rampart parapets with cut-stone embrasure cheeks
  - Classical Porte Royale triumphal gatehouse & timber drawbridge across the south moat
- Two bomb-proof thick-vaulted Vauban Powder Magazines (poudrières) with heavy exterior
  buttresses and vaulted chambers tucked inside the bastion gorges
- Central pentagonal Place d'Armes parade ground encircled by five 2-storey French
  classical arcaded stone Garrison Barracks with mansard slate roofs & central obelisk
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    cylinder_y,
    hex_solid,
    place_on_segment,
    pointed_arch_ring,
    prism_quad,
    tapered_quad_prism,
    transform_parts,
    _U,
    _V,
    _W,
)

N_BASTIONS = 5
DA = tau / N_BASTIONS
A0 = -0.5 * pi  # Sector 0 salient points south (-Z)

R_CURT = 24.5
R_SHLD = 31.8
R_TIP = 42.6
R_RAV_BASE = 32.8
R_RAV_TIP = 46.8

RAMPART_Y_WALL = 5.4
RAMPART_Y_CREST = 7.2

# Exact bastion salient & ravelin tip coordinates (verified by pytest)
BASTION_TIPS = [(R_TIP * cos(A0 + k * DA), R_TIP * sin(A0 + k * DA)) for k in range(N_BASTIONS)]
RAVELIN_TIPS = [(R_RAV_TIP * cos(A0 + (k + 0.5) * DA), R_RAV_TIP * sin(A0 + (k + 0.5) * DA)) for k in range(N_BASTIONS)]
MAGAZINE_SECTORS = (1, 4)


def _pol(r: float, ang: float):
    return (r * cos(ang), r * sin(ang))


def _bastion_ring_vertices():
    """Return 25-vertex (5 vertices per sector) CCW star-fortress main enceinte contour."""
    verts = []
    for k in range(N_BASTIONS):
        ak = A0 + k * DA
        verts.append(('flank_r', _pol(R_CURT, ak - 0.25 * DA)))
        verts.append(('face_r', _pol(R_SHLD, ak - 0.16 * DA)))
        verts.append(('face_l', _pol(R_TIP, ak)))
        verts.append(('flank_l', _pol(R_SHLD, ak + 0.16 * DA)))
        verts.append(('curtain', _pol(R_CURT, ak + 0.25 * DA)))
    return verts


def _moat_and_outer_glacis():
    """Flooded star-shaped moat floor, stone counterscarp, covered way, and sloping outer glacis."""
    # Moat bed & blue water spanning r = 0..54m (underneath citadel and filling all star ditches)
    n_seg = 40
    for i in range(n_seg):
        a0, a1 = i * tau / n_seg, (i + 1) * tau / n_seg
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        yield 'bedrock', prism_quad(
            (1.0 * ca0, 1.0 * sa0), (1.0 * ca1, 1.0 * sa1),
            (54.5 * ca1, 54.5 * sa1), (54.5 * ca0, 54.5 * sa0),
            -4.6, -3.4,
        )
        yield 'moat', prism_quad(
            (22.0 * ca0, 22.0 * sa0), (22.0 * ca1, 22.0 * sa1),
            (53.5 * ca1, 53.5 * sa1), (53.5 * ca0, 53.5 * sa0),
            -3.4, -1.9,
        )

    # Star-shaped outer counterscarp wall & sloping grassy Glacis wrapping all 5 bastions & 5 ravelins!
    # 10-pointed star polygon alternating outside bastion tips (r=49.5) and ravelin tips (r=53.2)
    outer_pts = []
    for k in range(N_BASTIONS):
        ak = A0 + k * DA
        outer_pts.append(_pol(49.5, ak))
        outer_pts.append(_pol(44.2, ak + 0.24 * DA))
        outer_pts.append(_pol(53.4, ak + 0.50 * DA))
        outer_pts.append(_pol(44.2, ak + 0.76 * DA))

    m = len(outer_pts)
    for i in range(m):
        p0 = outer_pts[i]
        p1 = outer_pts[(i + 1) % m]
        # Counterscarp retaining masonry wall facing INWARD toward the moat (reverse segment order!)
        yield from ashlar_wall(p1, p0, -3.6, 1.4, thick_bot=1.5, thick_top=1.1, course_h=0.82, block_len=2.4, role='darkstone')
        # Covered-way banquette walkway (r -> r + 3.2) and sloping grassy Glacis crest (y = 2.4 -> -1.4 over 12m!)
        a0 = atan2(p0[1], p0[0])
        a1 = atan2(p1[1], p1[0])
        r0 = hypot(*p0)
        r1 = hypot(*p1)
        c0 = _pol(r0 + 3.0, a0)
        c1 = _pol(r1 + 3.0, a1)
        g0 = _pol(r0 + 13.5, a0)
        g1 = _pol(r1 + 13.5, a1)
        # Covered way flat shelf
        yield 'flagstone', prism_quad(p0, p1, c1, c0, 0.85, 1.35)
        # Sloping glacis embankment wedge from crest (c0,c1 at y=2.2) tapering smoothly down to outer plain (g0,g1 at y=-1.6)
        # Build with hex_solid directly so top face slopes continuously!
        q0, q1, q2, q3 = np.array(c0), np.array(c1), np.array(g1), np.array(g0)
        xz = (1 - _U)[:, None] * ((1 - _W)[:, None] * q0 + _W[:, None] * q3) + _U[:, None] * (
            (1 - _W)[:, None] * q1 + _W[:, None] * q2
        )
        y_top_gl = 2.25 * (1 - _W) + (-1.35) * _W
        y_val = -4.6 * (1 - _V) + y_top_gl * _V
        yield 'glacis', hex_solid(np.column_stack((xz[:, 0], y_val, xz[:, 1])))


def _cannon_on_carriage():
    """Bronze/iron siege cannon on oak timber naval/fortress carriage pointing along +Z."""
    # Twin stepped oak carriage cheeks & axle
    for sx in (-0.32, 0.32):
        yield 'timber', box(sx - 0.08, sx + 0.08, 0.12, 0.62, -0.75, 0.55)
    yield 'timber', box(-0.46, 0.46, 0.0, 0.28, 0.20, 0.44)
    yield 'timber', box(-0.46, 0.46, 0.0, 0.28, -0.58, -0.34)
    # Tapered cast-iron/bronze cannon barrel oriented along +Z
    yield 'iron', tapered_quad_prism(
        (-0.16, -0.82), (0.16, -0.82), (0.11, 1.35), (-0.11, 1.35),
        (-0.16, -0.82), (0.16, -0.82), (0.11, 1.35), (-0.11, 1.35),
        0.52, 0.80,
    )


def _main_star_enceinte_and_casemates():
    """Pentagonal Trace-Italienne escarpment, 5 arrowhead bastions, flank casemates, Porte Royale & cannons."""
    verts = _bastion_ring_vertices()
    n = len(verts)

    # Solid raised earthen/stone interior citadel plateau filling inside the curtain ring (y = -3.4..0.0)
    for k in range(N_BASTIONS):
        ak = A0 + k * DA
        a_next = ak + DA
        yield 'bedrock', prism_quad((0.0, 0.0), (0.05, 0.01), _pol(R_CURT + 0.5, ak + 0.25 * DA), _pol(R_CURT + 0.5, ak - 0.25 * DA), -3.4, -0.15)
        yield 'bedrock', prism_quad((0.0, 0.0), (0.05, 0.01), _pol(R_CURT + 0.5, a_next - 0.25 * DA), _pol(R_CURT + 0.5, ak + 0.25 * DA), -3.4, -0.15)
        # Bastion earth-filled terreplein interior platform (pull gorge out on magazine sectors so vaulted poudrières stand in open gorge yards!)
        p_sh_r = _pol(R_SHLD - 1.5, ak - 0.16 * DA)
        p_tip = _pol(R_TIP - 2.6, ak)
        p_sh_l = _pol(R_SHLD - 1.5, ak + 0.16 * DA)
        p_gorge = _pol(30.2 if k in MAGAZINE_SECTORS else R_CURT - 3.0, ak)
        yield 'earth', prism_quad(p_gorge, p_sh_r, p_tip, p_sh_l, -3.4, RAMPART_Y_WALL - 0.15)
        yield 'flagstone', prism_quad(p_gorge, p_sh_r, p_tip, p_sh_l, RAMPART_Y_WALL - 0.15, RAMPART_Y_WALL)
        # Earth rampart terreplein walk behind the curtain walls (connecting bastion to bastion)
        c0 = _pol(R_CURT - 0.6, ak + 0.25 * DA)
        c1 = _pol(R_CURT - 0.6, a_next - 0.25 * DA)
        ci0 = _pol(R_CURT - 5.2, ak + 0.25 * DA)
        ci1 = _pol(R_CURT - 5.2, a_next - 0.25 * DA)
        # Leave central Porte Royale gate tunnel open on curtain k == 0 (between bastion 0 and 1? Wait: let's put Porte Royale on k == 0 curtain!)
        if k == 0:
            # Split terreplein earth around the vaulted Porte Royale gate passage (midpoint of curtain 0)
            mid_out = (0.5 * (c0[0] + c1[0]), 0.5 * (c0[1] + c1[1]))
            mid_in = (0.5 * (ci0[0] + ci1[0]), 0.5 * (ci0[1] + ci1[1]))
            u_c = np.array([c1[0] - c0[0], c1[1] - c0[1]])
            u_c /= np.linalg.norm(u_c)
            for sgn, qa, qb, ia, ib in [
                (-1, c0, (mid_out[0] - u_c[0] * 2.4, mid_out[1] - u_c[1] * 2.4), ci0, (mid_in[0] - u_c[0] * 2.4, mid_in[1] - u_c[1] * 2.4)),
                (1, (mid_out[0] + u_c[0] * 2.4, mid_out[1] + u_c[1] * 2.4), c1, (mid_in[0] + u_c[0] * 2.4, mid_in[1] + u_c[1] * 2.4), ci1),
            ]:
                yield 'earth', prism_quad(ia, ib, qb, qa, -0.1, RAMPART_Y_WALL - 0.15)
                yield 'flagstone', prism_quad(ia, ib, qb, qa, RAMPART_Y_WALL - 0.15, RAMPART_Y_WALL)
        else:
            yield 'earth', prism_quad(ci0, ci1, c1, c0, -0.1, RAMPART_Y_WALL - 0.15)
            yield 'flagstone', prism_quad(ci0, ci1, c1, c0, RAMPART_Y_WALL - 0.15, RAMPART_Y_WALL)

    # Walk all 25 perimeter escarpment segments building battered ashlar walls, casemate embrasures, parapets & cannons!
    for i in range(n):
        seg_type, p0 = verts[i]
        _, p1 = verts[(i + 1) % n]
        L = hypot(p1[0] - p0[0], p1[1] - p0[1])
        ux, uz = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
        nx, nz = uz, -ux  # Outward normal
        ang_out = atan2(nz, nx)

        openings = []
        if seg_type in ('flank_r', 'flank_l'):
            # Two lower vaulted casemate gun embrasures sweeping the moat & adjacent curtain in enfilade!
            openings = [
                (L * 0.25 - 0.75, L * 0.25 + 0.75, 0.8, 3.0),
                (L * 0.72 - 0.75, L * 0.72 + 0.75, 0.8, 3.0),
            ]
        elif seg_type == 'curtain' and i == 4:
            # Grand Porte Royale gateway opening on southern curtain (sector 0 -> 1)
            mid = 0.5 * L
            openings = [(mid - 2.1, mid + 2.1, 0.0, 4.3)]

        # Thick battered Vauban stone escarpment revetment rising from moat bed (-3.4) to cordon (5.4)
        yield from ashlar_wall(
            p0, p1, -3.4, RAMPART_Y_WALL, thick_bot=3.1, thick_top=1.75,
            course_h=0.80, block_len=2.0, role='sandstone', openings=openings,
            stringcourse_ys=(RAMPART_Y_WALL - 0.22,), string_role='trim',
        )

        # Vaulted stone casemate chambers & bronze/iron cannons inside every bastion flank!
        if seg_type in ('flank_r', 'flank_l'):
            for frac in (0.25, 0.72):
                sc = L * frac
                # Pointed/semicircular stone voussoir embrasure arch on the flank face
                e_arch = list(pointed_arch_ring(1.5, 0.75, 1.9, 0.28, n_voussoirs=7, pointed=False))
                yield from place_on_segment(transform_parts(e_arch, tx=sc, ty=2.25), p0, p1, 0.0)
                # Vaulted casemate recess directly behind the flank wall
                casemate = list(barrel_vault(3.4, span=2.0, rise=1.05, thick=0.32, bays=2, n_voussoirs=7, pointed=False))
                yield from place_on_segment(transform_parts(casemate, tx=sc, ty=2.0, tz=-4.0), p0, p1, 0.0)
                # Cannon barrel protruding slightly into the casemate embrasure!
                yield from place_on_segment(transform_parts(_cannon_on_carriage(), tx=sc, ty=0.85, tz=-0.5), p0, p1, 0.0)

        # Classical Porte Royale Triumphal Archway, Vaulted Rampart Tunnel & Drawbridge across Moat!
        if seg_type == 'curtain' and i == 4:
            mid = 0.5 * L
            # Rusticated classical triumphal frontispiece + pediment
            p_arch = list(pointed_arch_ring(4.2, 2.0, 2.2, 0.42, n_voussoirs=11, pointed=False))
            yield from place_on_segment(transform_parts(p_arch, tx=mid, ty=2.3), p0, p1, 0.0)
            frontispiece = [
                ('trim', box(mid - 3.3, mid - 2.2, 0.0, 5.5, 0.65, 1.15)),
                ('trim', box(mid + 2.2, mid + 3.3, 0.0, 5.5, 0.65, 1.15)),
                ('trim', box(mid - 3.5, mid + 3.5, 5.3, 5.85, 0.55, 1.25)),
                # Classical triangular pediment steps
                ('limestone', box(mid - 3.1, mid + 3.1, 5.85, 6.45, 0.55, 1.15)),
                ('limestone', box(mid - 2.1, mid + 2.1, 6.45, 7.05, 0.55, 1.15)),
                ('limestone', box(mid - 1.0, mid + 1.0, 7.05, 7.60, 0.55, 1.15)),
            ]
            yield from place_on_segment(frontispiece, p0, p1, 0.0)
            # Vaulted stone rampart tunnel passing underneath the terreplein into the Place d'Armes
            tunnel = list(barrel_vault(5.2, span=4.2, rise=2.0, thick=0.38, bays=3, n_voussoirs=9, pointed=False))
            yield from place_on_segment(transform_parts(tunnel, tx=mid, ty=2.3, tz=-5.8), p0, p1, 0.0)
            # Timber drawbridge & stone causeway piers bridging across the flooded moat to the ravelin gorge!
            bridge = [
                ('oak', box(mid - 1.9, mid + 1.9, -0.22, 0.05, 1.0, 9.2)),
                ('timber', box(mid - 2.0, mid - 1.75, 0.05, 0.95, 1.0, 9.2)),
                ('timber', box(mid + 1.75, mid + 2.0, 0.05, 0.95, 1.0, 9.2)),
                ('ashlar', box(mid - 2.0, mid + 2.0, -3.4, -0.22, 4.4, 5.4)),
                ('ashlar', box(mid - 2.0, mid + 2.0, -3.4, -0.22, 8.6, 9.6)),
            ]
            yield from place_on_segment(bridge, p0, p1, 0.0)

        # Turf-backed Earthen Artillery Parapet with cut-stone cannon embrasure merlons along rampart crest (y = 5.4..7.2)!
        n_em = 3 if seg_type in ('face_r', 'face_l') else (2 if seg_type == 'curtain' else 1)
        seg_w = L / n_em
        for k in range(n_em):
            sa = k * seg_w
            sb = (k + 1) * seg_w
            sm = 0.5 * (sa + sb)
            # Split parapet around an angled cannon embrasure notch
            for ua, ub in ((sa, sm - 0.55), (sm + 0.55, sb)):
                if ub - ua < 0.25:
                    continue
                pa0 = (p0[0] + ux * ua, p0[1] + uz * ua)
                pb0 = (p0[0] + ux * ub, p0[1] + uz * ub)
                # Earthen sloped artillery merlon backed by stone revetment
                yield 'earth', tapered_quad_prism(
                    (pa0[0] - nx * 2.4, pa0[1] - nz * 2.4), (pb0[0] - nx * 2.4, pb0[1] - nz * 2.4),
                    (pb0[0] + nx * 0.7, pb0[1] + nz * 0.7), (pa0[0] + nx * 0.7, pa0[1] + nz * 0.7),
                    (pa0[0] - nx * 1.9, pa0[1] - nz * 1.9), (pb0[0] - nx * 1.9, pb0[1] - nz * 1.9),
                    (pb0[0] + nx * 0.2, pb0[1] + nz * 0.2), (pa0[0] + nx * 0.2, pa0[1] + nz * 0.2),
                    RAMPART_Y_WALL, RAMPART_Y_CREST,
                )
            # Mount a rooftop artillery cannon in the embrasure on every main bastion face!
            if seg_type in ('face_r', 'face_l') and k == 1:
                yield from place_on_segment(transform_parts(_cannon_on_carriage(), tx=sm, ty=RAMPART_Y_WALL, tz=-0.8), p0, p1, 0.0)

    # Cantilevered Vauban Stone Sentry-Box Bartizans (Échauguettes) at all 5 Arrowhead Salient Prows!
    for tx, tz in BASTION_TIPS:
        yield from bartizan_turret(
            tx, tz, y_corbel=RAMPART_Y_WALL + 0.55, body_h=2.55, radius=0.92, spire_h=2.45,
            segs=10, role='limestone', corbel_role='trim', roof_role='blueslate', trim_role='copper',
        )


def _five_detached_ravelins():
    """Five triangular detached stone-revetted Ravelins (demi-lunes) standing in the flooded star moat."""
    for k in range(N_BASTIONS):
        am = A0 + (k + 0.5) * DA
        p_r = _pol(R_RAV_BASE, am - 0.165 * DA)
        p_tip = _pol(R_RAV_TIP, am)
        p_l = _pol(R_RAV_BASE, am + 0.165 * DA)
        p_gorge = _pol(R_RAV_BASE - 1.8, am)

        # Two outward stone-revetted faces + inner gorge wall (CCW so outward normals face out!)
        for qa, qb in ((p_r, p_tip), (p_tip, p_l)):
            yield from ashlar_wall(
                qa, qb, -3.4, 4.4, thick_bot=2.5, thick_top=1.45,
                course_h=0.78, block_len=1.9, role='sandstone',
                stringcourse_ys=(4.15,), string_role='trim',
            )
            # Turf artillery parapet atop the ravelin faces
            L = hypot(qb[0] - qa[0], qb[1] - qa[1])
            ux, uz = (qb[0] - qa[0]) / L, (qb[1] - qa[1]) / L
            nx, nz = uz, -ux
            yield 'earth', tapered_quad_prism(
                (qa[0] - nx * 2.1, qa[1] - nz * 2.1), (qb[0] - nx * 2.1, qb[1] - nz * 2.1),
                (qb[0] + nx * 0.5, qb[1] + nz * 0.5), (qa[0] + nx * 0.5, qa[1] + nz * 0.5),
                (qa[0] - nx * 1.6, qa[1] - nz * 1.6), (qb[0] - nx * 1.6, qb[1] - nz * 1.6),
                (qb[0] + nx * 0.1, qb[1] + nz * 0.1), (qa[0] + nx * 0.1, qa[1] + nz * 0.1),
                4.4, 5.95,
            )
        yield from ashlar_wall(p_l, p_r, -3.4, 4.2, thick_bot=1.5, thick_top=1.2, course_h=0.80, block_len=1.9, role='darkstone')
        # Earth fill & stone artillery platform inside each ravelin
        yield 'earth', prism_quad(p_gorge, p_r, p_tip, p_l, -3.4, 4.15)
        yield 'flagstone', prism_quad(p_gorge, p_r, p_tip, p_l, 4.15, 4.4)
        # Small sentry échauguette at each ravelin tip!
        yield from bartizan_turret(
            p_tip[0], p_tip[1], y_corbel=4.85, body_h=2.1, radius=0.78, spire_h=1.95,
            segs=8, role='limestone', corbel_role='trim', roof_role='blueslate', trim_role='copper',
        )


def _vaulted_powder_magazines():
    """Two heavy bomb-proof Vauban vaulted stone powder magazines (poudrières) with thick exterior buttresses."""
    for k in MAGAZINE_SECTORS:
        ak = A0 + k * DA
        mx, mz = _pol(23.2, ak)
        # Local magazine centered at (0,0,0): 8.4m long along Z, 6.4m wide along X
        mag = []
        hw, hl = 3.2, 4.2
        # Heavy 1.35m thick bomb-proof side walls + end walls with arched entry door
        mag.extend(ashlar_wall((-hw, -hl), (-hw, hl), 0.0, 3.8, 1.35, course_h=0.64, block_len=1.4, role='limestone'))
        mag.extend(ashlar_wall((hw, hl), (hw, -hl), 0.0, 3.8, 1.35, course_h=0.64, block_len=1.4, role='limestone'))
        mag.extend(ashlar_wall((-hw, hl), (hw, hl), 0.0, 6.2, 1.25, course_h=0.64, block_len=1.4, role='limestone'))
        mag.extend(ashlar_wall((hw, -hl), (-hw, -hl), 0.0, 6.2, 1.25, course_h=0.64, block_len=1.4, role='limestone',
                               openings=[(2.2, 4.2, 0.0, 2.8)]))
        # 4 massive stepped exterior buttresses on each side resisting bomb blast & vault thrust!
        for sgn in (-1, 1):
            for bz in (-3.2, -1.05, 1.05, 3.2):
                mag.append(('sandstone', tapered_quad_prism(
                    (sgn * (hw + 0.5), bz - 0.42), (sgn * (hw + 1.55), bz - 0.42),
                    (sgn * (hw + 1.55), bz + 0.42), (sgn * (hw + 0.5), bz + 0.42),
                    (sgn * (hw + 0.5), bz - 0.36), (sgn * (hw + 1.15), bz - 0.36),
                    (sgn * (hw + 1.15), bz + 0.36), (sgn * (hw + 0.5), bz + 0.36),
                    0.0, 3.8,
                )))
        # Heavy bomb-proof thick semicircular stone barrel vault + pitched terracotta roof over it!
        mag.extend(transform_parts(
            barrel_vault(2 * hl - 0.6, span=2 * hw - 1.8, rise=2.35, thick=0.68, bays=4, n_voussoirs=11, pointed=False, role='vault', rib_role='rib'),
            tz=-hl + 0.3, ty=3.55,
        ))
        # Pitched terracotta tile saddle roof shielding the bomb-proof vault
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            x0, x1 = (hw + 0.85) * (1.0 - t0), (hw + 0.85) * (1.0 - t1)
            ry0, ry1 = 4.0 + 3.2 * t0, 4.0 + 3.2 * t1 + 0.04
            for sgn in (-1, 1):
                mag.append(('terracotta', tapered_quad_prism(
                    (sgn * x0, -hl - 0.2), (sgn * x0, hl + 0.2), (sgn * max(0.05, x0 - 0.24), hl + 0.2), (sgn * max(0.05, x0 - 0.24), -hl - 0.2),
                    (sgn * max(0.04, x1), -hl - 0.2), (sgn * max(0.04, x1), hl + 0.2), (sgn * max(0.01, x1 - 0.24), hl + 0.2), (sgn * max(0.01, x1 - 0.24), -hl - 0.2),
                    ry0, ry1,
                )))
        yield from transform_parts(mag, angle=-ak + pi * 0.5, tx=mx, ty=0.0, tz=mz)


def _place_darmes_and_barracks():
    """Central pentagonal Place d'Armes parade ground, classical stone Garrison Barracks & central obelisk."""
    # Paved pentagonal Place d'Armes parade ground (r = 0..21m)
    for k in range(N_BASTIONS):
        a0 = A0 + k * DA
        a1 = A0 + (k + 1) * DA
        yield 'flagstone', prism_quad((0.0, 0.0), (0.05, 0.01), _pol(21.5, a1), _pol(21.5, a0), -0.15, 0.05)

    # Central classical stone Parade Obelisk & stepped pedestal at (0, 0)
    yield 'limestone', box(-2.6, 2.6, 0.05, 0.55, -2.6, 2.6)
    yield 'trim', box(-1.9, 1.9, 0.55, 1.15, -1.9, 1.9)
    yield 'limestone', box(-1.1, 1.1, 1.15, 3.2, -1.1, 1.1)
    yield 'trim', tapered_quad_prism(
        (-0.72, -0.72), (0.72, -0.72), (0.72, 0.72), (-0.72, 0.72),
        (-0.28, -0.28), (0.28, -0.28), (0.28, 0.28), (-0.28, 0.28),
        3.2, 8.8,
    )
    yield 'gold', tapered_quad_prism(
        (-0.28, -0.28), (0.28, -0.28), (0.28, 0.28), (-0.28, 0.28),
        (-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02),
        8.8, 9.6,
    )

    # Five symmetrical 2-storey French Classical Stone Garrison Barracks ringing the pentagonal Place d'Armes!
    # Leave gap on k == 0 for the Porte Royale entrance avenue!
    for k in range(N_BASTIONS):
        if k == 0:
            continue
        am = A0 + (k + 0.5) * DA
        r_mid = 14.2
        bx, bz = _pol(r_mid, am)
        L_bar = 13.6
        W_bar = 5.4
        hl, hw = 0.5 * L_bar, 0.5 * W_bar
        y_eave = 6.8

        bar = []
        # Ground-floor rusticated arcade facing the parade ground (-Z local) + upper classical mullioned windows
        openings_front = []
        openings_back = []
        for bay in range(5):
            sx = 1.4 + bay * 2.7
            openings_front.append((sx - 0.75, sx + 0.75, 0.0, 2.95))    # Ground arcade arch
            openings_front.append((sx - 0.60, sx + 0.60, 4.1, 6.0))     # Upper barracks window
            openings_back.append((sx - 0.55, sx + 0.55, 1.2, 2.9))
            openings_back.append((sx - 0.55, sx + 0.55, 4.1, 6.0))

        bar.extend(ashlar_wall((-hl, -hw), (hl, -hw), 0.0, y_eave, 0.65, course_h=0.68, block_len=1.5, role='limestone',
                               openings=openings_front, stringcourse_ys=(3.4, y_eave - 0.2), quoin_ends=True))
        bar.extend(ashlar_wall((hl, hw), (-hl, hw), 0.0, y_eave, 0.65, course_h=0.68, block_len=1.5, role='limestone',
                               openings=openings_back, stringcourse_ys=(3.4, y_eave - 0.2), quoin_ends=True))
        bar.extend(ashlar_wall((-hl, hw), (-hl, -hw), 0.0, y_eave, 0.65, course_h=0.68, block_len=1.5, role='limestone', quoin_ends=True))
        bar.extend(ashlar_wall((hl, -hw), (hl, hw), 0.0, y_eave, 0.65, course_h=0.68, block_len=1.5, role='limestone', quoin_ends=True))
        # Second-floor barracks slab + ground-floor arched voussoirs
        bar.append(('flagstone', box(-hl + 0.4, hl - 0.4, 3.25, 3.55, -hw + 0.4, hw - 0.4)))
        for bay in range(5):
            ax = -hl + 1.4 + bay * 2.7
            arc = list(pointed_arch_ring(1.5, 0.72, 0.72, 0.22, n_voussoirs=7, pointed=False))
            bar.extend(transform_parts(arc, tx=ax, ty=2.25, tz=-hw))

        # Steep French Mansard blue-slate roof + stone chimney stacks!
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            # Lower steep curb slope then upper hipped crown
            z0 = (hw + 0.35) * (1.0 - 0.85 * t0)
            z1 = (hw + 0.35) * (1.0 - 0.85 * t1)
            x0 = (hl + 0.35) * (1.0 - 0.28 * t0)
            x1 = (hl + 0.35) * (1.0 - 0.28 * t1)
            ry0, ry1 = y_eave + 3.4 * t0, y_eave + 3.4 * t1 + 0.04
            bar.append(('blueslate', tapered_quad_prism(
                (-x0, -z0), (x0, -z0), (x0, z0), (-x0, z0),
                (-x1, -z1), (x1, -z1), (x1, z1), (-x1, z1),
                ry0, ry1,
            )))
        for sx in (-hl * 0.5, hl * 0.5):
            bar.append(('trim', box(sx - 0.48, sx + 0.48, y_eave + 2.6, y_eave + 4.4, -0.42, 0.42)))
        # Rotate barracks so local -Z faces inward toward (0,0) (local +Z faces outward along am)
        yield from transform_parts(bar, angle=-am + pi * 0.5, tx=bx, ty=0.0, tz=bz)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of the Vauban Star Bastion Citadel."""
    yield from _moat_and_outer_glacis()
    yield from _main_star_enceinte_and_casemates()
    yield from _five_detached_ravelins()
    yield from _vaulted_powder_magazines()
    yield from _place_darmes_and_barracks()
