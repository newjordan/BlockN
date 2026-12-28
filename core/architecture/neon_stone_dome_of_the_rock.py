"""Dome of the Rock (Qubbat al-Sakhra, Umayyad Jerusalem, 691 CE).

Y-up, metres. Centered on the Sacred Foundation Stone (Al-Sakhra).
Features the raised Haram limestone esplanade with axial Mawazin arcades,
the octagonal outer sanctuary clad in lower veined marble revetment panels and
upper cobalt-blue/turquoise Iznik tiles with 7 recessed arched bays per side,
four axial columned porticos, concentric octagonal & circular striped ablaq
voussoir arcades, the 16-window mosaic-lined cylindrical drum, true double-shell
gilded dome with structural cavity & crescent finial, and the tiered limestone
Foundation Stone with the recessed Cave of the Souls beneath it.
"""
from math import cos, pi, sin, tan, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    pointed_voussoir_arch,
    ring_wedge,
    rotate_y,
    voussoir_arch,
)

R_OCT_OUT = 26.8
R_OCT_IN = 25.4
WALL_H = 10.8
R_MID_ARC = 18.8
R_DRUM = 10.6
DRUM_Y0 = 13.8
DRUM_Y1 = 23.2
DOME_R_OUT = 10.55
DOME_R_IN = 9.45
DOME_H = 11.4


def _oct_edge_pts(r, side):
    """Return start, end, unit tangent, unit outward normal, and length for octagon side `side` (0..7)."""
    a0 = side * (tau / 8.0) - pi / 8.0
    a1 = a0 + tau / 8.0
    p0 = np.array([r * cos(a0), r * sin(a0)])
    p1 = np.array([r * cos(a1), r * sin(a1)])
    d = p1 - p0
    L = float(np.linalg.norm(d))
    t = d / L
    am = a0 + pi / 8.0
    n = np.array([cos(am), sin(am)])
    return p0, p1, t, n, L, am


def _oriented_box(p0, t, n, s0, s1, y0, y1, d0, d1):
    """Watertight box in local (tangent s, height y, normal d) coordinates anchored at 2D point p0."""
    s = s0 + (s1 - s0) * _U
    y = y0 + (y1 - y0) * _V
    d = d0 + (d1 - d0) * _W
    x = p0[0] + s * t[0] + d * n[0]
    z = p0[1] + s * t[1] + d * n[1]
    return hex_solid(np.column_stack((x, y, z)))


def _esplanade_and_mawazin():
    """Raised Jerusalem limestone terrace (Haram platform) with axial stairs & arched Mawazin scales."""
    # Broad stepped limestone platform
    yield 'limestone_dark', block(-42.0, 42.0, -3.2, -1.6, -42.0, 42.0)
    yield 'limestone', block(-39.0, 39.0, -1.6, -0.25, -39.0, 39.0)

    # Radial octagonal limestone courtyard flagstones encircling the sanctuary
    n_rings = 5
    for ir in range(n_rings):
        r0 = 26.8 + ir * 2.2
        r1 = r0 + 2.16
        for k in range(32):
            a0, a1 = k * tau / 32.0, (k + 1) * tau / 32.0
            role = 'limestone_light' if (ir + k) % 2 == 0 else 'limestone'
            yield role, ring_wedge(r0, r1, -0.25, 0.0, a0, a1)

    # Interior octagonal marble pavement floor (leaving central Sakhra bedrock zone r < 7.6 open)
    for ir in range(4):
        r0 = 7.8 + ir * 4.4
        r1 = r0 + 4.35
        for k in range(24):
            a0, a1 = k * tau / 24.0, (k + 1) * tau / 24.0
            role = 'marble_cream' if (ir + k) % 2 == 0 else 'marble_vein'
            yield role, ring_wedge(r0, r1, -0.22, 0.0, a0, a1)

    # Two iconic freestanding Mawazin (Qanatir / Scales) arched stone colonnades atop South & West stair heads!
    for angle in (0.0, 0.5 * pi, pi, -0.5 * pi):
        st_parts = []
        # Ceremonial limestone staircase ascending to the terrace edge (z = 38.5..43.2)
        for s in range(7):
            sy = -2.8 + s * 0.40
            sz0 = 38.6 + (6 - s) * 0.62
            st_parts.append(('limestone_light' if s % 2 == 0 else 'limestone',
                             block(-6.4, 6.4, sy, sy + 0.40, sz0, sz0 + 0.65)))
        # Freestanding 3-bay pointed-arch Mawazin arcade crowning the top of the South & West stairs
        if angle in (0.0, 0.5 * pi):
            span = 2.9
            for b in range(4):
                bx = -4.35 + b * span
                st_parts.append(('limestone', block(bx - 0.42, bx + 0.42, 0.0, 0.55, 37.8, 38.8)))
                st_parts.append(('marble_cream', cylinder_y(0.24, 0.55, 4.3, bx, 38.3, sections=10)))
                st_parts.append(('gold', block(bx - 0.34, bx + 0.34, 4.3, 4.65, 37.96, 38.64)))
                if b < 3:
                    cx = bx + 0.5 * span
                    for idx, (_, m) in enumerate(pointed_voussoir_arch(cx, 4.65, 38.3, 1.15, 1.55, 0.45, 0.56, 4)):
                        st_parts.append(('ablaq_dark' if idx % 2 == 0 else 'limestone_light', m))
                    st_parts.append(('limestone', block(bx - 0.15, bx + span + 0.15, 6.25, 6.85, 37.98, 38.62)))
        yield from rotate_y(st_parts, angle)


def _octagonal_outer_walls():
    """Octagonal masonry walls: lower marble revetment, upper blue/turquoise Iznik tiles, 7 bays & 4 porticos."""
    # Octagonal stepped marble base plinth
    for side in range(8):
        p0, p1, t, n, L, am = _oct_edge_pts(R_OCT_OUT, side)
        yield 'marble_vein', _oriented_box(p0, t, n, -0.35, L + 0.35, 0.0, 0.65, -1.6, 0.38)

        # 7 blind/windowed recessed bays along each octagonal face!
        n_bays = 7
        bay_w = L / n_bays
        pier_w = 0.68
        for b in range(n_bays):
            s0 = b * bay_w
            s1 = (b + 1) * bay_w
            sm = 0.5 * (s0 + s1)
            is_center_door = (side % 2 == 0) and (b == 3)

            # Vertical wall pier between bays (full height, lower marble / upper cobalt tile)
            yield 'marble_cream', _oriented_box(p0, t, n, s0, s0 + pier_w, 0.65, 5.2, -1.4, 0.05)
            yield 'iznik_blue', _oriented_box(p0, t, n, s0, s0 + pier_w, 5.2, 9.8, -1.4, 0.08)
            if b == n_bays - 1:
                yield 'marble_cream', _oriented_box(p0, t, n, s1 - pier_w, s1, 0.65, 5.2, -1.4, 0.05)
                yield 'iznik_blue', _oriented_box(p0, t, n, s1 - pier_w, s1, 5.2, 9.8, -1.4, 0.08)

            # Recessed bay infill (lower veined marble panel OR open axial doorway on N/S/E/W center bay!)
            bs0, bs1 = s0 + pier_w, s1 - pier_w
            if not is_center_door:
                # 3 stacked bookmatched veined marble slabs on lower register
                for rj in range(3):
                    ry0 = 0.65 + rj * 1.50
                    role = 'marble_vein' if (b + rj) % 2 == 0 else 'marble_cream'
                    yield role, _oriented_box(p0, t, n, bs0, bs1, ry0, ry0 + 1.48, -1.35, -0.18)
            else:
                # Axial bronze-framed portal lintel above tall open doorway
                yield 'gold', _oriented_box(p0, t, n, bs0 - 0.1, bs1 + 0.1, 4.35, 5.2, -1.45, 0.12)

            # Upper Iznik glazed tile register (y = 5.2..9.8): outer 2 bays blind tiled niches, inner 5 bays stained-glass windows!
            is_window = 1 <= b <= 5
            if is_window:
                # Window sill & lower tiled apron
                yield 'iznik_turquoise', _oriented_box(p0, t, n, bs0, bs1, 5.2, 6.1, -1.35, -0.12)
                # Recessed stained-glass lattice grille (pierced with dark shadow / jewel glass)
                yield 'stained_glass', _oriented_box(p0, t, n, bs0 + 0.12, bs1 - 0.12, 6.1, 8.5, -0.85, -0.62)
                # Pointed tiled window arch spandrel
                yield 'iznik_turquoise', _oriented_box(p0, t, n, bs0, bs1, 8.5, 9.8, -1.35, -0.05)
            else:
                yield 'iznik_blue', _oriented_box(p0, t, n, bs0, bs1, 5.2, 8.2, -1.35, -0.18)
                yield 'iznik_turquoise', _oriented_box(p0, t, n, bs0, bs1, 8.2, 9.8, -1.35, -0.08)

            # Pointed blind arch hood crowning every bay on the outer tiled facade
            hs = 0.5 * (bs1 - bs0) + 0.12
            arch_pts = pointed_voussoir_arch(0.0, 8.05, 0.0, hs, hs * 1.25, 0.36, 0.28, 4)
            for idx, (_, m) in enumerate(arch_pts):
                # Map arch local (x->tangent, y->y, z->normal) onto octagon side!
                v = m.vertices
                sx = sm + v[:, 0]
                ny = v[:, 1]
                nd = v[:, 2] + 0.06
                wx = p0[0] + sx * t[0] + nd * n[0]
                wz = p0[1] + sx * t[1] + nd * n[1]
                role = 'gold' if idx % 2 == 0 else 'iznik_turquoise'
                yield role, hex_solid(np.column_stack((wx, ny, wz)))

        # Continuous Gold Calligraphic Tile Frieze & Turquoise Parapet Band crowning each octagonal face!
        for k in range(10):
            fs0 = k * (L / 10.0)
            fs1 = (k + 1) * (L / 10.0)
            yield 'gold' if k % 2 == 0 else 'iznik_blue', _oriented_box(p0, t, n, fs0, fs1, 9.8, 10.45, -1.4, 0.14)
            yield 'iznik_turquoise', _oriented_box(p0, t, n, fs0 + 0.12, fs1 - 0.12, 10.45, 10.95, -0.55, 0.18)

        # Four Axial Columned Entrance Porticos on Cardinal Sides (0, 2, 4, 6)!
        if side % 2 == 0:
            pm_s = 0.5 * L
            # Two pairs of flanking marble portico columns + projecting canopy
            for ds in (-2.4, -1.3, 1.3, 2.4):
                cx = p0[0] + (pm_s + ds) * t[0] + 2.55 * n[0]
                cz = p0[1] + (pm_s + ds) * t[1] + 2.55 * n[1]
                yield 'marble_vein', cylinder_y(0.32, 0.0, 0.45, cx, cz, sections=10)
                yield 'marble_cream', cylinder_y(0.22, 0.45, 4.45, cx, cz, sections=10)
                yield 'gold', cylinder_y(0.34, 4.45, 4.85, cx, cz, sections=8, r_top=0.38)
            yield 'iznik_blue', _oriented_box(p0, t, n, pm_s - 2.9, pm_s + 2.9, 4.85, 5.75, 0.0, 2.95)
            yield 'gold', _oriented_box(p0, t, n, pm_s - 3.05, pm_s + 3.05, 5.75, 6.15, 0.0, 3.10)

    # Sloped Lead-Clad Octagonal Ambulatory Roof fitting EXACTLY inside the octagonal turquoise parapet!
    n_rad = 6
    apothem_in = R_OCT_OUT * cos(pi / 8.0) - 0.55
    for side in range(8):
        a0 = side * (tau / 8.0) - pi / 8.0
        a1 = a0 + tau / 8.0
        am = 0.5 * (a0 + a1)
        for sub in range(4):
            sa0 = a0 + sub * (a1 - a0) / 4.0
            sa1 = a0 + (sub + 1) * (a1 - a0) / 4.0
            for ir in range(n_rad):
                f0, f1 = ir / n_rad, (ir + 1) / n_rad
                ang = sa0 + (sa1 - sa0) * _W
                r_edge = apothem_in / np.cos(ang - am)
                r_start = R_DRUM + 0.35
                r = r_start + (f0 + (f1 - f0) * _U) * (r_edge - r_start)
                # Pitch gently downward from drum base y=13.9 to outer cornice y=10.65
                y0_t = 13.9 - 3.25 * f0
                y1_t = 13.9 - 3.25 * f1
                y_bot = (y0_t - 0.55) + (y1_t - y0_t) * _U
                y = y_bot + 0.55 * _V
                role = 'lead_roof' if (sub + ir) % 2 == 0 else 'lead_roof_dark'
                yield role, hex_solid(np.column_stack((r * np.cos(ang), y, r * np.sin(ang))))


def _concentric_ablaq_arcades():
    """Outer Octagonal Arcade (8 piers + 16 columns + 24 ablaq arches) & Inner Circular Arcade (4 piers + 12 columns)."""
    # 1. OUTER OCTAGONAL AMBULATORY ARCADE (R_MID_ARC = 18.8 m)
    for side in range(8):
        p0, p1, t, n, L, am = _oct_edge_pts(R_MID_ARC, side)
        # Corner marble-revetted structural pier at vertex p0
        yield 'marble_vein', cylinder_y(0.78, 0.0, 5.4, p0[0], p0[1], sections=8)
        yield 'gold', cylinder_y(0.86, 5.4, 5.85, p0[0], p0[1], sections=8)
        # 2 monolithic Corinthian marble columns dividing each side into 3 bays!
        span = L / 3.0
        for c in (1, 2):
            cp = p0 + (c * span) * t
            yield 'marble_vein', cylinder_y(0.46, 0.0, 0.55, cp[0], cp[1], sections=10)
            yield 'marble_porphyry' if (side + c) % 2 == 0 else 'marble_cream', cylinder_y(
                0.34, 0.55, 5.15, cp[0], cp[1], sections=12, r_top=0.30
            )
            yield 'gold', cylinder_y(0.48, 5.15, 5.85, cp[0], cp[1], sections=8, r_top=0.54)
        # Gilded Umayyad timber tie-beam spanning continuously across the capitals
        yield 'gold', _oriented_box(p0, t, n, 0.0, L, 5.55, 5.85, -0.35, 0.35)
        # 3 striped black-and-white ABLAQ semicircular voussoir arches per octagonal side (24 total!)
        for b in range(3):
            sm = (b + 0.5) * span
            r_arch = 0.5 * span - 0.34
            for idx, (_, m) in enumerate(voussoir_arch(0.0, 5.85, 0.0, r_arch, r_arch + 0.55, 0.72, 9)):
                v = m.vertices
                sx = sm + v[:, 0]
                wx = p0[0] + sx * t[0] + v[:, 2] * n[0]
                wz = p0[1] + sx * t[1] + v[:, 2] * n[1]
                role = 'ablaq_dark' if idx % 2 == 0 else 'marble_cream'
                yield role, hex_solid(np.column_stack((wx, v[:, 1], wz)))
        # Upper Umayyad gold-and-green mosaic arcade spandrel frieze carrying the ambulatory roof
        yield 'mosaic_gold', _oriented_box(p0, t, n, 0.0, L, 8.2, 11.4, -0.40, 0.40)

    # 2. INNER CIRCULAR ROTUNDA ARCADE (R = 10.6 m): 4 massive curved piers + 12 columns + 16 ablaq arches!
    n_bays = 16
    da = tau / n_bays
    for i in range(n_bays):
        ang = i * da
        cx, cz = R_DRUM * cos(ang), R_DRUM * sin(ang)
        if i % 4 == 0:
            # 4 colossal curved marble-clad drum piers supporting the dome drum!
            yield 'marble_vein', ring_wedge(R_DRUM - 0.68, R_DRUM + 0.68, 0.0, 6.2, ang - 0.085, ang + 0.085)
            yield 'gold', ring_wedge(R_DRUM - 0.76, R_DRUM + 0.76, 6.2, 6.65, ang - 0.095, ang + 0.095)
        else:
            # 12 monolithic green-veined & porphyry Corinthian columns
            yield 'marble_cream', cylinder_y(0.50, 0.0, 0.60, cx, cz, sections=10)
            yield 'marble_porphyry' if i % 2 == 0 else 'marble_vein', cylinder_y(
                0.38, 0.60, 5.85, cx, cz, sections=12, r_top=0.33
            )
            yield 'gold', cylinder_y(0.52, 5.85, 6.65, cx, cz, sections=8, r_top=0.58)

        # Striped ABLAQ arch spanning chord between support i and support i+1
        a_next = (i + 1) * da
        p0 = np.array([R_DRUM * cos(ang), R_DRUM * sin(ang)])
        p1 = np.array([R_DRUM * cos(a_next), R_DRUM * sin(a_next)])
        d = p1 - p0
        L = float(np.linalg.norm(d))
        t = d / L
        am = ang + 0.5 * da
        n = np.array([cos(am), sin(am)])
        r_arch = 0.5 * L - 0.36
        for idx, (_, m) in enumerate(voussoir_arch(0.0, 6.65, 0.0, r_arch, r_arch + 0.58, 0.92, 9)):
            v = m.vertices
            sx = 0.5 * L + v[:, 0]
            wx = p0[0] + sx * t[0] + v[:, 2] * n[0]
            wz = p0[1] + sx * t[1] + v[:, 2] * n[1]
            role = 'ablaq_dark' if idx % 2 == 0 else 'marble_cream'
            yield role, hex_solid(np.column_stack((wx, v[:, 1], wz)))

    # Continuous Umayyad Emerald-and-Gold Mosaic Drum Entablature Ring (y = 8.6..13.8 m)
    for c in range(5):
        ya = 8.6 + c * 1.04
        yb = ya + 1.04
        for k in range(32):
            a0, a1 = k * tau / 32.0, (k + 1) * tau / 32.0
            role = 'mosaic_gold' if (c + k) % 2 == 0 else 'mosaic_green'
            yield role, ring_wedge(R_DRUM - 0.58, R_DRUM + 0.58, ya, yb, a0, a1)


def drum_and_double_dome():
    """16-window Iznik-tiled & mosaic-lined cylindrical drum + true double-shell gilded dome with crescent finial!"""
    # 1. CYLINDRICAL DRUM (y = 13.8..23.2 m) pierced by 16 arched clerestory windows!
    n_win = 16
    da = tau / n_win
    # Lower solid tiled drum register (y = 13.8..16.4)
    for c in range(3):
        ya = DRUM_Y0 + c * (2.6 / 3.0)
        yb = ya + (2.6 / 3.0)
        for k in range(32):
            a0, a1 = k * tau / 32.0, (k + 1) * tau / 32.0
            role = 'iznik_blue' if (c + k) % 2 == 0 else 'iznik_turquoise'
            yield role, ring_wedge(R_DRUM - 0.62, R_DRUM + 0.62, ya, yb, a0, a1)

    # Pierced Clerestory Window Zone (y = 16.4..20.4 m): 16 masonry piers + 16 open arched window bays!
    for i in range(n_win):
        a0 = i * da
        a_pier0 = a0 - 0.16 * da
        a_pier1 = a0 + 0.16 * da
        for c in range(4):
            ya = 16.4 + c * 1.0
            role = 'iznik_blue' if c % 2 == 0 else 'gold'
            yield role, ring_wedge(R_DRUM - 0.62, R_DRUM + 0.62, ya, ya + 1.0, a_pier0, a_pier1)
        # Window arch lintel block spanning across the open window bay above y = 20.4
        a_w0 = a_pier1
        a_w1 = (i + 1) * da - 0.16 * da
        yield 'gold', ring_wedge(R_DRUM - 0.62, R_DRUM + 0.64, 20.4, 21.1, a_w0, a_w1)

    # Upper tiled drum cornice & gilded mosaic belt (y = 20.4..23.2 m)
    for c in range(3):
        ya = 21.1 + c * 0.70
        yb = ya + 0.70
        for k in range(32):
            a0, a1 = k * tau / 32.0, (k + 1) * tau / 32.0
            role = 'gold' if c == 2 else ('iznik_turquoise' if k % 2 == 0 else 'iznik_blue')
            yield role, ring_wedge(R_DRUM - 0.64, R_DRUM + 0.72, ya, yb, a0, a1)

    # 2. TRUE DOUBLE-SHELL GILDED DOME (Outer golden shell + ~0.85 m cavity + Inner coffered dome!)
    # Outer Gilded Shell (y = 23.2..34.6 m, slightly stilted parabolic-hemispherical profile!)
    n_rings_out = 16
    n_az = 32
    da_d = tau / n_az
    th_o = 0.34
    for ir in range(n_rings_out):
        p0 = (ir / n_rings_out) * (0.455 * pi)
        p1 = ((ir + 1) / n_rings_out) * (0.455 * pi)
        r0_o, y0_o = DOME_R_OUT * cos(p0), DOME_H * sin(p0)
        r1_o, y1_o = DOME_R_OUT * cos(p1), DOME_H * sin(p1)
        r0_i, y0_i = (DOME_R_OUT - th_o) * cos(p0), (DOME_H - th_o) * sin(p0)
        r1_i, y1_i = (DOME_R_OUT - th_o) * cos(p1), (DOME_H - th_o) * sin(p1)
        for k in range(n_az):
            a0, a1 = k * da_d, (k + 1) * da_d
            role = 'gold_bright' if (ir + k) % 3 == 0 else 'gold'
            yield role, dome_course_block(0.0, DRUM_Y1, 0.0, r0_i, y0_i, r0_o, y0_o, r1_i, y1_i, r1_o, y1_o, a0, a1)
            # Subtle projecting standing-seam gold ribs every 2nd meridian!
            if k % 2 == 0:
                r0_rb, y0_rb = (DOME_R_OUT + 0.14) * cos(p0), (DOME_H + 0.14) * sin(p0)
                r1_rb, y1_rb = (DOME_R_OUT + 0.14) * cos(p1), (DOME_H + 0.14) * sin(p1)
                yield 'gold_bright', dome_course_block(
                    0.0, DRUM_Y1, 0.0, r0_o, y0_o, r0_rb, y0_rb, r1_o, y1_o, r1_rb, y1_rb, a0, a0 + 0.18 * da_d
                )

    # Outer dome apex cap & soaring Islamic Gold Crescent Finial (`Alam`)!
    top_y = DRUM_Y1 + DOME_H * sin(0.455 * pi)
    top_r = DOME_R_OUT * cos(0.455 * pi)
    yield 'gold_bright', cylinder_y(top_r + 0.08, top_y - 0.25, top_y + 0.45, 0.0, 0.0, sections=24, r_top=0.45)
    yield 'gold_bright', cylinder_y(0.14, top_y + 0.45, top_y + 4.2, 0.0, 0.0, sections=10, r_top=0.08)
    for by in (top_y + 1.1, top_y + 2.0, top_y + 2.85):
        yield 'gold_bright', cylinder_y(0.42, by - 0.28, by + 0.28, 0.0, 0.0, sections=12, r_top=0.32)
    # Continuous curved Islamic Gold Crescent (`Hilal`) crowning the finial!
    c_cy = top_y + 4.85
    n_cr = 12
    for k in range(n_cr):
        a0 = -1.25 * pi + k * (1.50 * pi / n_cr)
        a1 = -1.25 * pi + (k + 1) * (1.50 * pi / n_cr)
        ang = a0 + (a1 - a0) * _V
        r = 0.62 + 0.18 * _U
        z_c = -0.09 + 0.18 * _W
        yield 'gold_bright', hex_solid(np.column_stack((r * np.cos(ang), c_cy + r * np.sin(ang), z_c)))

    # Inner Coffered Umayyad Plaster-and-Gold Dome Shell (R = 9.45 m -> ~0.85 m hollow cavity between shells!)
    n_rings_in = 14
    th_i = 0.30
    for ir in range(n_rings_in):
        p0 = (ir / n_rings_in) * (0.455 * pi)
        p1 = ((ir + 1) / n_rings_in) * (0.455 * pi)
        r0_o, y0_o = DOME_R_IN * cos(p0), (DOME_H - 1.15) * sin(p0)
        r1_o, y1_o = DOME_R_IN * cos(p1), (DOME_H - 1.15) * sin(p1)
        r0_i, y0_i = (DOME_R_IN - th_i) * cos(p0), (DOME_H - 1.15 - th_i) * sin(p0)
        r1_i, y1_i = (DOME_R_IN - th_i) * cos(p1), (DOME_H - 1.15 - th_i) * sin(p1)
        for k in range(24):
            a0, a1 = k * (tau / 24.0), (k + 1) * (tau / 24.0)
            role = 'inner_dome_red' if (ir + k) % 2 == 0 else 'mosaic_gold'
            yield role, dome_course_block(0.0, DRUM_Y1, 0.0, r0_i, y0_i, r0_o, y0_o, r1_i, y1_i, r1_o, y1_o, a0, a1)
    top_y_in = DRUM_Y1 + (DOME_H - 1.15) * sin(0.455 * pi)
    top_r_in = DOME_R_IN * cos(0.455 * pi)
    yield 'mosaic_gold', cylinder_y(top_r_in + 0.05, top_y_in - 0.25, top_y_in + 0.15, 0.0, 0.0, sections=18)


def _sacred_sakhra_and_cave():
    """The Sacred Foundation Stone (Al-Sakhra) bedrock outcrop, carved wooden Maqsurah balustrade & Cave of Souls."""
    # Subterranean recessed Cave of the Souls (Bir al-Arwah) carved beneath SE quadrant of the Rock!
    yield 'limestone_dark', block(-5.2, 5.2, -3.2, -2.5, -5.2, 5.2)
    # 5 carved limestone steps descending on the SE flank into the cave chamber
    for s in range(5):
        yield 'limestone_light', block(3.4 + s * 0.42, 3.85 + s * 0.42, -2.5 + s * 0.48, -2.0 + s * 0.48, 2.2, 4.4)

    # Organic sculpted multi-tiered natural limestone bedrock slabs of Al-Sakhra (13 m x 11 m, rising to y = 2.35 m)
    # Leaves a recessed hollowed cave vault underneath the SE sector (x in [-1.5..3.5], z in [-1.5..3.0], y in [-2.5..0.1])
    n_az = 20
    da = tau / n_az
    for tier in range(5):
        ya = -0.15 + tier * 0.48
        yb = ya + 0.50
        r_base = 6.8 - tier * 1.05
        for k in range(n_az):
            a0, a1 = k * da, (k + 1) * da
            am = 0.5 * (a0 + a1)
            # Natural irregular limestone outcrop radii
            undul = 1.0 + 0.14 * cos(2 * am + 0.5) + 0.08 * sin(3 * am - 0.4)
            ro = r_base * undul
            ri = max(0.35, ro - 1.65)
            # Keep SE cave entrance notch open on lowest tier!
            if tier == 0 and (0.12 * pi < am < 0.36 * pi):
                continue
            role = 'bedrock_light' if (tier + k) % 3 == 0 else 'bedrock'
            yield role, ring_wedge(ri, ro, ya, yb, a0, a1)
    # Crown rock slab closing the central crest of the Foundation Stone
    yield 'bedrock_light', cylinder_y(1.85, 1.95, 2.42, -0.3, -0.2, sections=14, r_top=1.35)

    # Carved wooden/marble protective Maqsurah balustrade encircling the Sacred Rock at R = 8.1 m!
    for k in range(24):
        a0, a1 = k * (tau / 24.0), (k + 1) * (tau / 24.0)
        if k == 3:
            continue  # entrance gate toward the Cave stairs
        yield 'wood_balustrade', ring_wedge(7.95, 8.22, 0.0, 1.45, a0 + 0.02, a1 - 0.02)
        cx, cz = 8.08 * cos(a0), 8.08 * sin(a0)
        yield 'gold', cylinder_y(0.14, 0.0, 1.75, cx, cz, sections=8)


def members():
    """Yield watertight (role, Trimesh) stone, marble, Iznik tile & gold members of the Dome of the Rock."""
    yield from _esplanade_and_mawazin()
    yield from _octagonal_outer_walls()
    yield from _concentric_ablaq_arcades()
    yield from drum_and_double_dome()
    yield from _sacred_sakhra_and_cave()
