"""Hagia Sophia Great Pendentive Basilica (Constantinople, 537 CE).

Y-up, metres. Longitudinal nave axis along X (West -X to East +X),
transverse aisles along Z (North -Z to South +Z).
"""
from math import acos, cos, pi, sin, sqrt, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    mirror_parts,
    prism_y,
    ring_wedge,
    rotate_y,
    voussoir_arch,
)

DOME_R = 15.5
SPRING_Y = 24.0
CROWN_Y = SPRING_Y + DOME_R  # 39.5 m — exact spherical pendentive ring height
DRUM_TOP_Y = 45.2
DOME_RISE = 10.8
N_DOME_WINDOWS = 40
MINARET_POS = ((-42.5, -34.5), (-42.5, 34.5), (41.5, -34.5), (41.5, 34.5))


def _column_assembly(x, z, y0, y1, r, shaft_role='verde'):
    """Classical Byzantine column with square plinth, torus base, shaft, and basket capital."""
    # Square plinth + molded attic base
    pl = r * 1.48
    yield 'marble', block(x - pl, x + pl, y0, y0 + 0.45, z - pl, z + pl)
    yield 'marble', cylinder_y(r * 1.24, y0 + 0.45, y0 + 0.72, x, z, sections=14, r_top=r * 1.06)
    # Monolithic marble shaft
    cap_y0 = y1 - max(0.85, r * 1.65)
    yield shaft_role, cylinder_y(r, y0 + 0.72, cap_y0, x, z, sections=16, r_top=r * 0.92)
    # Bronze/marble necking ring
    yield 'gold', cylinder_y(r * 1.02, cap_y0 - 0.14, cap_y0, x, z, sections=14)
    # Carved Byzantine basket capital + abacus impost block
    ab_y0 = y1 - 0.28
    yield 'capital', cylinder_y(r * 0.94, cap_y0, ab_y0, x, z, sections=12, r_top=r * 1.38)
    ab = r * 1.44
    yield 'capital', block(x - ab, x + ab, ab_y0, y1, z - ab, z + ab)


def _plinth_and_floor():
    """Stepped marble stylobate, opus sectile nave pavement, and raised East bema."""
    # Three-step podium comfortably seating the basilica and all four corner minarets
    for k in range(3):
        pad = 2.4 - k * 0.75
        y0 = -2.4 + k * 0.8
        yield 'plinth', block(-46.8 - pad, 45.8 + pad, y0, y0 + 0.8, -38.8 - pad, 38.8 + pad)

    # Nave and aisle pavement slabs in rhythmic grid with porphyry/verde bands
    xs = np.linspace(-31.0, 31.0, 17)
    zs = np.linspace(-31.0, 31.0, 17)
    for ix in range(len(xs) - 1):
        for iz in range(len(zs) - 1):
            cx = 0.5 * (xs[ix] + xs[ix + 1])
            cz = 0.5 * (zs[iz] + zs[iz + 1])
            if abs(cz) < 15.5 and (ix % 4 == 0 or iz % 4 == 0):
                role = 'marble_band'
            else:
                role = 'marble'
            yield role, block(xs[ix], xs[ix + 1], -0.32, 0.0, zs[iz], zs[iz + 1])

    # Ceremonial Omphalion inlay disc in southeast nave floor
    yield 'porphyry', cylinder_y(2.4, 0.0, 0.06, 6.5, 6.8, sections=20)
    yield 'gold', cylinder_y(1.1, 0.06, 0.10, 6.5, 6.8, sections=16)

    # Raised East sanctuary bema + steps
    for s in range(3):
        x0 = 24.5 + s * 0.55
        yield 'marble', block(x0, 38.2, s * 0.36, (s + 1) * 0.36, -7.4 + s * 0.25, 7.4 - s * 0.25)

    # Marble altar & four-column gilded ciborium canopy in the sanctuary
    yield 'marble', block(31.2, 33.4, 1.08, 2.28, -1.5, 1.5)
    yield 'gold', block(31.05, 33.55, 2.28, 2.44, -1.65, 1.65)
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield from _column_assembly(32.3 + sx * 1.9, sz * 2.1, 1.08, 5.8, 0.20, shaft_role='porphyry')
    yield 'gold', block(30.1, 34.5, 5.8, 6.35, -2.4, 2.4)
    # Miniature ciborium dome + finial orb
    for j in range(4):
        p0, p1 = j * (0.44 * pi / 4), (j + 1) * (0.44 * pi / 4)
        for i in range(12):
            a0, a1 = i * tau / 12, (i + 1) * tau / 12
            yield 'gold', dome_course_block(
                32.3, 6.35, 0.0,
                1.8 * cos(p0), 1.6 * sin(p0), 2.05 * cos(p0), 1.8 * sin(p0),
                1.8 * cos(p1), 1.6 * sin(p1), 2.05 * cos(p1), 1.8 * sin(p1),
                a0, a1,
            )
    yield 'gold', cylinder_y(0.45, 7.9, 8.6, 32.3, 0.0, sections=12, r_top=0.12)


def _main_piers_and_buttresses():
    """Four colossal opus-mixtum main piers + North/South exterior buttress towers + transverse arches."""
    def one_quadrant():
        # Colossal main pier at (+15.5..+20.1, +15.5..+20.1) in 16 ashlar/brick courses
        x0, x1 = DOME_R, DOME_R + 4.6
        z0, z1 = DOME_R, DOME_R + 4.6
        yield 'marble', block(x0 - 0.25, x1 + 0.25, 0.0, 1.2, z0 - 0.25, z1 + 0.25)
        n_courses = 16
        dy = (SPRING_Y - 2.0) / n_courses
        for c in range(n_courses):
            ya = 1.2 + c * dy
            yb = ya + dy
            role = 'brick' if c % 4 == 3 else 'ashlar'
            # Split into 2x2 masonry blocks per course for crisp stone coursing
            xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            for xa, xb in ((x0, xm), (xm, x1)):
                for za, zb in ((z0, zm), (zm, z1)):
                    yield role, block(xa, xb, ya, yb, za, zb)
        # Molded marble gallery-level stringcourse & upper impost capital
        yield 'cornice', block(x0 - 0.35, x1 + 0.35, 11.4, 12.2, z0 - 0.35, z1 + 0.35)
        yield 'cornice', block(x0 - 0.45, x1 + 0.45, SPRING_Y - 0.85, SPRING_Y, z0 - 0.45, z1 + 0.45)

        # Outer buttress tower resisting lateral dome thrust (z = 25.5..34.2)
        bx0, bx1 = DOME_R - 0.2, DOME_R + 4.8
        bz0, bz1 = 25.6, 34.4
        yield 'plinth', block(bx0 - 0.3, bx1 + 0.3, 0.0, 1.4, bz0 - 0.3, bz1 + 0.3)
        for c in range(18):
            ya = 1.4 + c * 1.75
            yb = ya + 1.75
            # Exterior stepped setback above gallery level
            z_outer = bz1 if c < 11 else (bz1 - 1.6 if c < 15 else bz1 - 3.2)
            role = 'brick' if c % 4 == 2 else 'ashlar'
            yield role, block(bx0, bx1, ya, yb, bz0, z_outer)
        # Buttress cap & lead weather hood
        yield 'cornice', block(bx0 - 0.2, bx1 + 0.2, 32.9, 33.6, bz0 - 0.2, bz1 - 3.0)
        yield 'lead', block(bx0, bx1, 33.6, 34.4, bz0, bz1 - 3.2)

        # Double-tier transverse arches bracing main pier (z=20.1) to outer buttress (z=25.6)
        zc = 0.5 * (z1 + bz0)  # 22.85
        span_r = 0.5 * (bz0 - z1)  # 2.75
        for arch_y in (9.0, 21.0):
            yield from voussoir_arch(
                0.5 * (x0 + x1), arch_y, zc, span_r, span_r + 1.15,
                x1 - x0 - 0.2, 11, axis='x', role='voussoir', keystone_role='cornice'
            )
            # Spandrel masonry above transverse arch
            yield 'ashlar', block(x0 + 0.1, x1 - 0.1, arch_y + span_r + 0.8, arch_y + span_r + 2.2, z1, bz0)
        # Upper flying-wall masonry connecting buttress tower up to great arch haunch
        yield 'ashlar', block(x0 + 0.2, x1 - 0.2, 24.8, 31.8, z1 - 0.2, bz0 + 0.4)
        yield 'lead', block(x0 + 0.1, x1 - 0.1, 31.8, 32.5, z1 - 0.2, bz0 + 0.4)

    base = list(one_quadrant())
    for mx in (False, True):
        for mz in (False, True):
            yield from mirror_parts(base, mx=mx, mz=mz)


def _great_arches():
    """Four colossal semicircular great arches carrying pendentives and main dome."""
    # North & South great arches in XY plane at z = ±16.6
    for sz in (-1, 1):
        yield from voussoir_arch(
            0.0, SPRING_Y, sz * (DOME_R + 1.1),
            DOME_R, DOME_R + 2.2, 2.2, 29,
            axis='z', role='voussoir', keystone_role='cornice', keystone_boost=0.18
        )
    # East & West great arches in ZY plane at x = ±16.6
    for sx in (-1, 1):
        yield from voussoir_arch(
            sx * (DOME_R + 1.1), SPRING_Y, 0.0,
            DOME_R, DOME_R + 2.2, 2.2, 29,
            axis='x', role='voussoir', keystone_role='cornice', keystone_boost=0.18
        )


def pendentive_quadrant():
    """One true spherical-triangle pendentive in the (+X, +Z) quadrant (y = 24.0..39.5).

    Lies on the circumscribing sphere R_s = DOME_R * sqrt(2) centered at (0, SPRING_Y, 0),
    sweeping seamlessly from pier corner (+R, +R) up to the circular cornice ring r = R.
    """
    r_sphere = DOME_R * sqrt(2.0)
    thick = 1.35
    n_courses = 12
    # Solid masonry seat anchoring vertex flush inside the main pier impost at y=24.0
    yield 'pendentive', block(DOME_R, DOME_R + 1.5, SPRING_Y, SPRING_Y + 0.85,
                              DOME_R, DOME_R + 1.5)

    dys = np.linspace(0.65, DOME_R, n_courses + 1)
    for j in range(n_courses):
        dy0, dy1 = float(dys[j]), float(dys[j + 1])
        rc0 = sqrt(max(1e-6, r_sphere * r_sphere - dy0 * dy0))
        rc1 = sqrt(max(1e-6, r_sphere * r_sphere - dy1 * dy1))
        a_lo0 = acos(min(1.0, DOME_R / rc0))
        a_lo1 = acos(min(1.0, DOME_R / rc1))
        a_hi0 = 0.5 * pi - a_lo0
        a_hi1 = 0.5 * pi - a_lo1
        n_seg = 4 + j
        for k in range(n_seg):
            f0, f1 = k / n_seg, (k + 1) / n_seg
            t00 = a_lo0 + f0 * (a_hi0 - a_lo0)
            t01 = a_lo0 + f1 * (a_hi0 - a_lo0)
            t10 = a_lo1 + f0 * (a_hi1 - a_lo1)
            t11 = a_lo1 + f1 * (a_hi1 - a_lo1)

            # Interpolate angle smoothly between lower (v=0) and upper (v=1) latitude edges
            t_bot = t00 + (t01 - t00) * _W
            t_top = t10 + (t11 - t10) * _W
            t = t_bot + (t_top - t_bot) * _V
            rc = rc0 + (rc1 - rc0) * _V
            dy = dy0 + (dy1 - dy0) * _V
            # Radially outward along sphere normal for thick curved vault block
            r_in = rc
            y_in = SPRING_Y + dy
            r_out = rc + thick * (rc / r_sphere)
            y_out = SPRING_Y + dy + thick * (dy / r_sphere)
            r = r_in + (r_out - r_in) * _U
            y = y_in + (y_out - y_in) * _U
            verts = np.column_stack((r * np.cos(t), y, r * np.sin(t)))
            role = 'pendentive_gold' if (j % 3 == 2) else 'pendentive'
            yield role, hex_solid(verts)

    # Exterior square-base corner haunch masonry backing the pendentive up to the drum platform
    for step in range(4):
        ya = SPRING_Y + 7.5 + step * 2.0
        yb = ya + 2.0
        inset = step * 0.42
        # Solid corner L-haunch strictly outside the circular drum radius
        yield 'ashlar', block(DOME_R - 2.2 + inset, DOME_R + 2.2, ya, yb,
                              DOME_R - 2.2 + inset, DOME_R + 2.2)
    # Stepped lead cornice deck at the square-to-drum transition corners
    yield 'lead', block(DOME_R - 0.6, DOME_R + 2.3, CROWN_Y - 0.2, CROWN_Y + 0.45,
                        DOME_R - 0.6, DOME_R + 2.3)


def _pendentives():
    """All four spherical-triangle pendentives around the central dome bay."""
    quad = list(pendentive_quadrant())
    for mx in (False, True):
        for mz in (False, True):
            yield from mirror_parts(quad, mx=mx, mz=mz)


def _dome_drum_and_main_dome():
    """Circular marble cornice, 40-window pierced drum with radial buttresses, and 40-ribbed main dome."""
    n = N_DOME_WINDOWS
    step = tau / n

    # Molded circular marble cornice ring at y = 39.5..40.4
    for i in range(n):
        a0, a1 = i * step, (i + 1) * step
        yield 'cornice', ring_wedge(DOME_R - 0.45, DOME_R + 1.95, CROWN_Y, CROWN_Y + 0.55, a0, a1)
        yield 'marble', ring_wedge(DOME_R - 0.15, DOME_R + 1.85, CROWN_Y + 0.55, CROWN_Y + 0.90, a0, a1)

    # 40 pierced window piers + 40 exterior stepped radial drum buttresses + window heads
    win_y0 = CROWN_Y + 0.90   # 40.40
    win_y1 = DRUM_TOP_Y - 0.95  # 44.25
    for i in range(n):
        a_mid = (i + 0.5) * step
        # Pier occupies 44% of each 9-degree bay, leaving 56% open window slot
        pa0 = i * step - 0.22 * step
        pa1 = i * step + 0.22 * step
        yield 'drum', ring_wedge(DOME_R - 0.08, DOME_R + 1.75, win_y0, win_y1, pa0, pa1)
        # Exterior stepped radial buttress fin on each pier
        ba0 = i * step - 0.16 * step
        ba1 = i * step + 0.16 * step
        yield 'ashlar', ring_wedge(DOME_R + 1.75, DOME_R + 3.05, CROWN_Y + 0.4, win_y0 + 2.4, ba0, ba1)
        yield 'ashlar', ring_wedge(DOME_R + 1.75, DOME_R + 2.45, win_y0 + 2.4, DRUM_TOP_Y + 0.3, ba0, ba1)
        yield 'lead', ring_wedge(DOME_R + 1.75, DOME_R + 3.10, win_y0 + 2.4, win_y0 + 2.75, ba0, ba1, drop=-0.22)
        # Window sill and arched header spanning across the window bay
        wa0, wa1 = i * step + 0.22 * step, (i + 1) * step - 0.22 * step
        yield 'marble', ring_wedge(DOME_R - 0.05, DOME_R + 1.65, win_y0, win_y0 + 0.25, wa0, wa1)
        yield 'drum', ring_wedge(DOME_R - 0.08, DOME_R + 1.85, win_y1, DRUM_TOP_Y, i * step, (i + 1) * step)
        # Exterior cornice lip at top of drum
        yield 'cornice', ring_wedge(DOME_R + 1.70, DOME_R + 2.15, DRUM_TOP_Y - 0.35, DRUM_TOP_Y + 0.1,
                                    a_mid - 0.5 * step, a_mid + 0.5 * step)

    # Colossal 40-ribbed main dome (shallow Byzantine profile, 10 latitude courses)
    n_rings = 10
    phis = np.linspace(0.0, 0.465 * pi, n_rings + 1)

    def profile(phi):
        r = (DOME_R - 0.05) * cos(phi)
        y = DOME_RISE * sin(phi) + 0.50 * sin(2.0 * phi)
        return r, y

    for j in range(n_rings):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, y0 = profile(p0)
        r1, y1 = profile(p1)
        # Normal outward thickness (thicker near haunches, lighter toward crown)
        th0 = 1.05 - 0.38 * (j / n_rings)
        th1 = 1.05 - 0.38 * ((j + 1) / n_rings)
        nr0, ny0 = cos(p0), sin(p0)
        nr1, ny1 = cos(p1), sin(p1)
        for i in range(n):
            a0, a1 = i * step, (i + 1) * step
            # Inner gold-mosaic masonry vault shell
            yield 'dome_mosaic', dome_course_block(
                0.0, DRUM_TOP_Y, 0.0,
                r0, y0, r0 + th0 * 0.58 * nr0, y0 + th0 * 0.58 * ny0,
                r1, y1, r1 + th1 * 0.58 * nr1, y1 + th1 * 0.58 * ny1,
                a0, a1,
            )
            # Outer lead-sheathed masonry shell
            yield 'lead', dome_course_block(
                0.0, DRUM_TOP_Y, 0.0,
                r0 + th0 * 0.58 * nr0, y0 + th0 * 0.58 * ny0,
                r0 + th0 * nr0, y0 + th0 * ny0,
                r1 + th1 * 0.58 * nr1, y1 + th1 * 0.58 * ny1,
                r1 + th1 * nr1, y1 + th1 * ny1,
                a0, a1,
            )
            # Projecting interior structural dome rib aligned with each window pier
            ra0 = i * step - 0.14 * step
            ra1 = i * step + 0.14 * step
            rib_d = 0.44 * (1.0 - 0.35 * j / n_rings)
            yield 'rib', dome_course_block(
                0.0, DRUM_TOP_Y, 0.0,
                max(0.4, r0 - rib_d * nr0), y0 - rib_d * ny0, r0, y0,
                max(0.4, r1 - rib_d * nr1), y1 - rib_d * ny1, r1, y1,
                ra0, ra1,
            )

    # Central crown medallion, lead cap, and gilded bronze alem finial
    r_cap, y_cap = profile(float(phis[-1]))
    crown_base = DRUM_TOP_Y + y_cap
    yield 'dome_mosaic', cylinder_y(r_cap + 0.2, crown_base - 0.45, crown_base + 0.25, sections=20)
    yield 'lead', cylinder_y(r_cap + 0.45, crown_base + 0.25, crown_base + 0.95, sections=20, r_top=0.85)
    yield 'gold', cylinder_y(0.62, crown_base + 0.95, crown_base + 1.8, sections=14, r_top=0.22)
    yield 'gold', cylinder_y(0.16, crown_base + 1.8, crown_base + 5.8, sections=12, r_top=0.07)
    for gy, gr in ((2.6, 0.52), (3.8, 0.40), (4.8, 0.28)):
        yield 'gold', cylinder_y(gr, crown_base + gy, crown_base + gy + 0.45, sections=14, r_top=gr * 0.72)


def _east_west_semidomes():
    """Cascading East and West great semi-domes (R=15.5) with 5 pierced windows & interior ribs."""
    def east_semidome():
        cx = DOME_R + 0.5  # +16.0
        r_sd = DOME_R
        y_drum0 = SPRING_Y
        y_drum1 = SPRING_Y + 3.2
        y_top = CROWN_Y - 0.4  # 39.1 m, tucking crisply against East great arch
        rise = y_top - y_drum1  # 11.9 m

        # Semicircular drum wall pierced by 5 arched windows across [-pi/2, +pi/2]
        n_bays = 10  # 5 windows alternating with piers
        for i in range(n_bays):
            a0 = -0.5 * pi + i * (pi / n_bays)
            a1 = -0.5 * pi + (i + 1) * (pi / n_bays)
            if i % 2 == 1:
                # Open window bay: sill + arched head + narrow flanking jambs
                yield 'marble', ring_wedge(r_sd - 0.05, r_sd + 1.35, y_drum0, y_drum0 + 0.55, a0, a1, cx=cx)
                yield 'drum', ring_wedge(r_sd - 0.05, r_sd + 1.45, y_drum1 - 0.65, y_drum1, a0, a1, cx=cx)
            else:
                # Solid masonry pier + exterior buttress rib
                yield 'drum', ring_wedge(r_sd - 0.05, r_sd + 1.45, y_drum0, y_drum1, a0, a1, cx=cx)
                am = 0.5 * (a0 + a1)
                yield 'ashlar', ring_wedge(r_sd + 1.45, r_sd + 2.25, y_drum0, y_drum1 + 0.2,
                                           am - 0.045, am + 0.045, cx=cx)
        # Semi-dome cornice ring
        for i in range(16):
            a0 = -0.5 * pi + i * (pi / 16)
            a1 = -0.5 * pi + (i + 1) * (pi / 16)
            yield 'cornice', ring_wedge(r_sd - 0.35, r_sd + 1.65, y_drum0 - 0.45, y_drum0 + 0.1, a0, a1, cx=cx)

        # Curved ribbed quarter-sphere vault (8 latitude courses x 16 azimuthal sectors)
        n_rings, n_seg = 8, 16
        phis = np.linspace(0.0, 0.47 * pi, n_rings + 1)
        for j in range(n_rings):
            p0, p1 = float(phis[j]), float(phis[j + 1])
            r0, y0 = r_sd * cos(p0), rise * sin(p0)
            r1, y1 = r_sd * cos(p1), rise * sin(p1)
            th = 0.92
            for i in range(n_seg):
                a0 = -0.5 * pi + i * (pi / n_seg)
                a1 = -0.5 * pi + (i + 1) * (pi / n_seg)
                yield 'dome_mosaic', dome_course_block(
                    cx, y_drum1, 0.0,
                    r0, y0, r0 + 0.5 * th * cos(p0), y0 + 0.5 * th * sin(p0),
                    r1, y1, r1 + 0.5 * th * cos(p1), y1 + 0.5 * th * sin(p1),
                    a0, a1,
                )
                yield 'lead', dome_course_block(
                    cx, y_drum1, 0.0,
                    r0 + 0.5 * th * cos(p0), y0 + 0.5 * th * sin(p0),
                    r0 + th * cos(p0), y0 + th * sin(p0),
                    r1 + 0.5 * th * cos(p1), y1 + 0.5 * th * sin(p1),
                    r1 + th * cos(p1), y1 + th * sin(p1),
                    a0, a1,
                )
                if i % 2 == 0:
                    yield 'rib', dome_course_block(
                        cx, y_drum1, 0.0,
                        max(0.3, r0 - 0.32 * cos(p0)), y0 - 0.32 * sin(p0), r0, y0,
                        max(0.3, r1 - 0.32 * cos(p1)), y1 - 0.32 * sin(p1), r1, y1,
                        a0, a0 + 0.035,
                    )
        # Crown closure plate at apex of semi-dome (8 radial sectors spanning semicircle)
        r_end = r_sd * cos(float(phis[-1]))
        y_end = y_drum1 + rise * sin(float(phis[-1]))
        for i in range(8):
            a0 = -0.5 * pi + i * (pi / 8)
            a1 = -0.5 * pi + (i + 1) * (pi / 8)
            yield 'lead', ring_wedge(0.15, r_end + 0.5, y_end - 0.35, y_end + 0.45, a0, a1, cx=cx)

    east = list(east_semidome())
    yield from mirror_parts(east, mx=False)
    yield from mirror_parts(east, mx=True)


def _corner_exedrae():
    """Four semicircular corner exedrae with two-tier porphyry/verde colonnades & cascading quarter-domes."""
    def one_exedra():
        # Centered along the northeast diagonal of the East semi-dome
        cx, cz = 24.4, 10.6
        r_ex = 5.6
        a_center = 0.24 * pi  # angled outward NE
        a_start, a_end = a_center - 0.48 * pi, a_center + 0.48 * pi

        # Ground floor: 2 monumental red porphyry columns + 3 arcade arches
        for f in (1 / 3, 2 / 3):
            ang = a_start + f * (a_end - a_start)
            yield from _column_assembly(cx + r_ex * cos(ang), cz + r_ex * sin(ang), 0.0, 9.4, 0.48, shaft_role='porphyry')
        # Curved ground entablature & gallery deck ring
        for i in range(12):
            t0 = a_start + i * (a_end - a_start) / 12
            t1 = a_start + (i + 1) * (a_end - a_start) / 12
            yield 'marble', ring_wedge(r_ex - 0.42, r_ex + 0.55, 9.4, 11.4, t0, t1, cx=cx, cz=cz)
            yield 'cornice', ring_wedge(r_ex - 0.55, r_ex + 0.65, 11.4, 12.1, t0, t1, cx=cx, cz=cz)
            yield 'marble', ring_wedge(r_ex - 0.35, r_ex - 0.10, 12.1, 13.2, t0, t1, cx=cx, cz=cz)

        # Upper gallery: 4 slender columns + upper cornice
        for k in range(1, 5):
            ang = a_start + (k / 5.0) * (a_end - a_start)
            yield from _column_assembly(cx + r_ex * cos(ang), cz + r_ex * sin(ang), 12.1, 19.6, 0.33, shaft_role='verde')
        for i in range(12):
            t0 = a_start + i * (a_end - a_start) / 12
            t1 = a_start + (i + 1) * (a_end - a_start) / 12
            yield 'cornice', ring_wedge(r_ex - 0.45, r_ex + 0.95, 19.6, 21.0, t0, t1, cx=cx, cz=cz)

        # Exedra quarter-dome vault + exterior lead hood (y = 21.0..26.6)
        n_rings, n_seg = 6, 10
        phis = np.linspace(0.0, 0.46 * pi, n_rings + 1)
        for j in range(n_rings):
            p0, p1 = float(phis[j]), float(phis[j + 1])
            r0, y0 = r_ex * cos(p0), 5.6 * sin(p0)
            r1, y1 = r_ex * cos(p1), 5.6 * sin(p1)
            for i in range(n_seg):
                t0 = a_start + i * (a_end - a_start) / n_seg
                t1 = a_start + (i + 1) * (a_end - a_start) / n_seg
                yield 'dome_mosaic', dome_course_block(
                    cx, 21.0, cz,
                    r0, y0, r0 + 0.4 * cos(p0), y0 + 0.4 * sin(p0),
                    r1, y1, r1 + 0.4 * cos(p1), y1 + 0.4 * sin(p1),
                    t0, t1,
                )
                yield 'lead', dome_course_block(
                    cx, 21.0, cz,
                    r0 + 0.4 * cos(p0), y0 + 0.4 * sin(p0),
                    r0 + 0.85 * cos(p0), y0 + 0.85 * sin(p0),
                    r1 + 0.4 * cos(p1), y1 + 0.4 * sin(p1),
                    r1 + 0.85 * cos(p1), y1 + 0.85 * sin(p1),
                    t0, t1,
                )

    ex = list(one_exedra())
    for mx in (False, True):
        for mz in (False, True):
            yield from mirror_parts(ex, mx=mx, mz=mz)


def _east_apse():
    """Projecting polygonal East sanctuary apse with two window tiers and conch semi-dome."""
    cx = 31.2
    r_ap = 6.6
    # Three-faceted outer wall / semicircular inner drum with 3 lower + 3 upper arched windows
    n_seg = 9  # 3 windows at indices 1, 4, 7; piers at 0, 2, 3, 5, 6, 8
    for i in range(n_seg):
        a0 = -0.5 * pi + i * (pi / n_seg)
        a1 = -0.5 * pi + (i + 1) * (pi / n_seg)
        is_win = i in (1, 4, 7)
        if is_win:
            yield 'ashlar', ring_wedge(r_ap, r_ap + 1.5, 0.0, 3.6, a0, a1, cx=cx)
            yield 'cornice', ring_wedge(r_ap - 0.1, r_ap + 1.6, 9.6, 11.8, a0, a1, cx=cx)
            yield 'ashlar', ring_wedge(r_ap, r_ap + 1.5, 17.6, 20.6, a0, a1, cx=cx)
        else:
            for c in range(10):
                ya = c * 2.06
                role = 'brick' if c % 3 == 2 else 'ashlar'
                yield role, ring_wedge(r_ap, r_ap + 1.55, ya, ya + 2.06, a0, a1, cx=cx)
    # Cornice & apse conch semi-dome (y = 20.6..26.8)
    for i in range(12):
        a0 = -0.5 * pi + i * (pi / 12)
        a1 = -0.5 * pi + (i + 1) * (pi / 12)
        yield 'cornice', ring_wedge(r_ap - 0.35, r_ap + 1.85, 20.2, 20.8, a0, a1, cx=cx)
    phis = np.linspace(0.0, 0.46 * pi, 7)
    for j in range(6):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, y0 = r_ap * cos(p0), 6.2 * sin(p0)
        r1, y1 = r_ap * cos(p1), 6.2 * sin(p1)
        for i in range(12):
            a0 = -0.5 * pi + i * (pi / 12)
            a1 = -0.5 * pi + (i + 1) * (pi / 12)
            yield 'dome_mosaic', dome_course_block(
                cx, 20.6, 0.0,
                r0, y0, r0 + 0.45 * cos(p0), y0 + 0.45 * sin(p0),
                r1, y1, r1 + 0.45 * cos(p1), y1 + 0.45 * sin(p1),
                a0, a1,
            )
            yield 'lead', dome_course_block(
                cx, 20.6, 0.0,
                r0 + 0.45 * cos(p0), y0 + 0.45 * sin(p0),
                r0 + 0.95 * cos(p0), y0 + 0.95 * sin(p0),
                r1 + 0.45 * cos(p1), y1 + 0.45 * sin(p1),
                r1 + 0.95 * cos(p1), y1 + 0.95 * sin(p1),
                a0, a1,
            )


def _colonnades_tympana_and_aisles():
    """Two-tier North & South marble colonnade galleries, pierced tympanum walls, and outer aisle walls."""
    def south_side():
        # Ground colonnade along z = +15.5 (4 monumental Thessalian green marble columns -> 5 arches)
        xs_g = (-9.3, -3.1, 3.1, 9.3)
        for cx in xs_g:
            yield from _column_assembly(cx, DOME_R, 0.0, 9.0, 0.56, shaft_role='verde')
        # 5 semicircular ground arcade arches (span = 6.2 m)
        centers_g = (-12.4, -6.2, 0.0, 6.2, 12.4)
        for cx in centers_g:
            yield from voussoir_arch(cx, 9.0, DOME_R, 2.45, 3.10, 1.35, 11, axis='z', role='marble')
        # Spandrel masonry & carved marble entablature frieze (y = 9.0..12.2)
        for cx in xs_g:
            yield 'marble_band', block(cx - 0.68, cx + 0.68, 9.0, 11.6, DOME_R - 0.58, DOME_R + 0.58)
        yield 'cornice', block(-DOME_R, DOME_R, 11.6, 12.35, DOME_R - 0.78, DOME_R + 0.85)

        # Gallery floor slab spanning side aisle (z = 15.5..31.0, y = 11.7..12.35)
        for ix in range(8):
            xa = -31.0 + ix * 7.75
            yield 'marble', block(xa, xa + 7.75, 11.7, 12.35, DOME_R + 0.6, 30.8)
        # Side aisle intermediate support columns along z = 23.2
        for cx in (-24.5, -12.4, 0.0, 12.4, 24.5):
            yield from _column_assembly(cx, 23.2, 0.0, 11.7, 0.44, shaft_role='marble')
            yield from _column_assembly(cx, 23.2, 12.35, 22.0, 0.36, shaft_role='marble')

        # Carved marble gallery parapet balustrade overlooking nave
        for k in range(10):
            xa = -DOME_R + k * (2 * DOME_R / 10)
            yield 'marble', block(xa + 0.12, xa + 2 * DOME_R / 10 - 0.12, 12.35, 13.55,
                                  DOME_R - 0.25, DOME_R + 0.08)
            yield 'cornice', block(xa, xa + 2 * DOME_R / 10, 13.55, 13.78, DOME_R - 0.32, DOME_R + 0.15)

        # Upper gallery colonnade along z = +15.5 (6 columns -> 7 arches)
        xs_u = np.linspace(-DOME_R + 2 * DOME_R / 7, DOME_R - 2 * DOME_R / 7, 6)
        for cx in xs_u:
            yield from _column_assembly(float(cx), DOME_R, 12.35, 19.6, 0.39, shaft_role='verde')
        bay_u = 2 * DOME_R / 7
        for k in range(7):
            cx = -DOME_R + (k + 0.5) * bay_u
            yield from voussoir_arch(cx, 19.6, DOME_R, 1.75, 2.25, 1.15, 9, axis='z', role='marble')
        yield 'cornice', block(-DOME_R, DOME_R, 21.85, 22.8, DOME_R - 0.65, DOME_R + 0.9)
        yield 'ashlar', block(-DOME_R, DOME_R, 22.8, SPRING_Y, DOME_R - 0.25, DOME_R + 1.05)

        # Great Tympanum Wall inside the South great arch (y = 24.0..39.5) pierced by 5 + 7 windows!
        # Lower band (y = 24.0..30.2) with 5 arched windows
        w_centers_lo = np.linspace(-10.4, 10.4, 5)
        w_half_lo = 1.15
        edges_lo = [-DOME_R + 0.2]
        for c in w_centers_lo:
            edges_lo.extend([c - w_half_lo, c + w_half_lo])
        edges_lo.append(DOME_R - 0.2)
        for idx in range(0, len(edges_lo) - 1, 2):
            xa, xb = edges_lo[idx], edges_lo[idx + 1]
            # Clip pier top to semicircle x^2 + (y - 24)^2 <= 15.5^2
            x_lim = max(abs(xa), abs(xb))
            y_cap = SPRING_Y + sqrt(max(0.25, DOME_R * DOME_R - x_lim * x_lim))
            yt = min(30.4, y_cap)
            if yt > SPRING_Y + 0.5:
                yield 'ashlar', block(xa, xb, SPRING_Y, yt, DOME_R + 0.05, DOME_R + 1.25)
        for c in w_centers_lo:
            yield 'marble', block(c - w_half_lo, c + w_half_lo, SPRING_Y, SPRING_Y + 0.75,
                                  DOME_R + 0.05, DOME_R + 1.20)
            yield from voussoir_arch(float(c), 28.6, DOME_R + 0.65, w_half_lo, w_half_lo + 0.45,
                                     1.15, 7, axis='z', role='brick')

        # Mid horizontal stringcourse across tympanum (y = 30.2..31.1)
        x_mid_max = sqrt(DOME_R * DOME_R - (31.1 - SPRING_Y) ** 2) - 0.2
        yield 'cornice', block(-x_mid_max, x_mid_max, 30.15, 31.15, DOME_R - 0.05, DOME_R + 1.35)

        # Upper tympanum band (y = 31.15..35.8) with 7 arched clerestory windows
        w_centers_hi = np.linspace(-9.6, 9.6, 7)
        w_half_hi = 0.82
        edges_hi = [-x_mid_max]
        for c in w_centers_hi:
            edges_hi.extend([c - w_half_hi, c + w_half_hi])
        edges_hi.append(x_mid_max)
        for idx in range(0, len(edges_hi) - 1, 2):
            xa, xb = edges_hi[idx], edges_hi[idx + 1]
            x_lim = max(abs(xa), abs(xb))
            y_cap = SPRING_Y + sqrt(max(0.25, DOME_R * DOME_R - x_lim * x_lim))
            yt = min(36.0, y_cap)
            if yt > 31.5 and xb - xa > 0.15:
                yield 'ashlar', block(xa, xb, 31.15, yt, DOME_R + 0.05, DOME_R + 1.25)
        for c in w_centers_hi:
            yield from voussoir_arch(float(c), 34.4, DOME_R + 0.65, w_half_hi, w_half_hi + 0.35,
                                     1.15, 7, axis='z', role='brick')

        # Curved crown tympanum spandrel strips filling y = 35.8..39.3 cleanly inside great arch
        for k in range(4):
            ya = 35.6 + k * 0.92
            yb = ya + 0.92
            xr = sqrt(max(0.5, DOME_R * DOME_R - (yb - SPRING_Y) ** 2)) - 0.15
            if xr > 0.8:
                yield 'ashlar', block(-xr, xr, ya, yb, DOME_R + 0.08, DOME_R + 1.22)

        # Outer South aisle wall (z = 30.6..32.0, x = -31.0..+31.0) with rhythmic arched windows & pilasters
        n_wall_bays = 10
        bw = 62.0 / n_wall_bays
        for k in range(n_wall_bays):
            xa = -31.0 + k * bw
            xb = xa + bw
            xm = 0.5 * (xa + xb)
            # Pier segments flanking each window bay
            for px0, px1 in ((xa, xa + 1.55), (xb - 1.55, xb)):
                for c in range(10):
                    ya = c * 2.24
                    role = 'brick' if c % 3 == 2 else 'ashlar'
                    yield role, block(px0, px1, ya, ya + 2.24, 30.6, 32.0)
            # Exterior pilaster strip
            yield 'ashlar', block(xa - 0.35, xa + 0.45, 0.0, 22.6, 32.0, 32.65)
            # Lower & upper window sills and headers
            yield 'ashlar', block(xa + 1.55, xb - 1.55, 0.0, 3.2, 30.6, 31.9)
            yield from voussoir_arch(xm, 7.6, 31.3, 1.55, 2.05, 1.3, 7, axis='z', role='brick')
            yield 'ashlar', block(xa + 1.55, xb - 1.55, 9.2, 13.8, 30.6, 31.9)
            yield from voussoir_arch(xm, 18.2, 31.3, 1.55, 2.05, 1.3, 7, axis='z', role='brick')
            yield 'ashlar', block(xa + 1.55, xb - 1.55, 19.9, 22.4, 30.6, 32.0)
        yield 'cornice', block(-31.4, 31.4, 22.4, 23.1, 30.4, 32.6)

        # Sloping lead-clad gallery aisle roof (z = 16.5..32.4, y = 24.4 -> 22.9)
        for k in range(12):
            xa = -31.0 + k * (62.0 / 12)
            xb = xa + (62.0 / 12)
            # Pitched roof slab using hex_solid
            z0, z1 = 16.6, 32.5
            y_hi, y_lo = 24.3, 22.9
            y_base = y_hi + (y_lo - y_hi) * _W
            verts = np.column_stack((xa + (xb - xa) * _U, y_base + 0.55 * _V, z0 + (z1 - z0) * _W))
            yield 'lead', hex_solid(verts)

        # East end wall flanking the apse (x = 30.8..32.2, z = 6.6..31.8)
        for c in range(10):
            ya = c * 2.24
            role = 'brick' if c % 3 == 2 else 'ashlar'
            yield role, block(30.8, 32.2, ya, ya + 2.24, 6.6, 31.8)
        yield 'cornice', block(30.6, 32.6, 22.4, 23.1, 6.5, 32.2)

    south = list(south_side())
    yield from mirror_parts(south, mz=False)
    yield from mirror_parts(south, mz=True)


def _west_narthex():
    """West double narthex (esonarthex + exonarthex), Imperial Doorway, and approach steps."""
    # Inner esonarthex wall at x = -32.2..-30.8 with grand Imperial Doorway (z = -3.4..+3.4)
    for sz in (-1, 1):
        for c in range(10):
            ya = c * 2.24
            role = 'brick' if c % 3 == 2 else 'ashlar'
            yield role, block(-32.2, -30.8, ya, ya + 2.24, sz * 3.4 if sz > 0 else -31.8,
                              31.8 if sz > 0 else -3.4)
    # Imperial doorway marble jambs, lintel, and relieving arch
    yield 'marble', block(-32.5, -30.5, 0.0, 7.6, -3.7, -3.1)
    yield 'marble', block(-32.5, -30.5, 0.0, 7.6, 3.1, 3.7)
    yield 'cornice', block(-32.6, -30.4, 7.4, 8.4, -3.9, 3.9)
    yield from voussoir_arch(-31.5, 8.4, 0.0, 3.1, 4.0, 1.8, 11, axis='x', role='marble')
    yield 'ashlar', block(-32.2, -30.8, 12.0, 22.4, -3.6, 3.6)

    # Outer exonarthex arcade wall at x = -41.5..-40.1 (9 arched bays across z = -31..+31)
    n_bays = 9
    bw = 62.0 / n_bays
    for k in range(n_bays):
        za = -31.0 + k * bw
        zb = za + bw
        zm = 0.5 * (za + zb)
        yield 'ashlar', block(-41.5, -40.1, 0.0, 15.2, za, za + 1.6)
        yield 'ashlar', block(-41.5, -40.1, 0.0, 15.2, zb - 1.6, zb)
        yield from voussoir_arch(-40.8, 6.2, zm, 1.85, 2.45, 1.4, 9, axis='x', role='voussoir')
        yield 'ashlar', block(-41.5, -40.1, 8.4, 15.2, za + 1.5, zb - 1.5)
    yield 'cornice', block(-41.9, -39.9, 15.2, 15.9, -31.6, 31.6)

    # Narthex end walls (z = ±31.0, x = -41.5..-31.0)
    for sz in (-1, 1):
        za, zb = (30.6, 32.0) if sz > 0 else (-32.0, -30.6)
        yield 'ashlar', block(-41.5, -30.8, 0.0, 15.4, za, zb)
        yield 'ashlar', block(-36.5, -30.8, 15.4, 22.4, za, zb)

    # Narthex gallery slab and two-stepped lead roofs
    yield 'marble', block(-40.2, -32.0, 11.4, 12.1, -30.8, 30.8)
    for k in range(10):
        za = -31.2 + k * 6.24
        zb = za + 6.24
        # Sloping exonarthex roof (x = -41.8..-35.5)
        y_ex = 15.8 + 1.8 * _U
        yield 'lead', hex_solid(np.column_stack((-41.8 + 6.3 * _U, y_ex + 0.5 * _V, za + (zb - za) * _W)))
        # Upper esonarthex roof (x = -36.2..-30.8)
        y_es = 21.8 + 1.6 * _U
        yield 'lead', hex_solid(np.column_stack((-36.2 + 5.4 * _U, y_es + 0.5 * _V, za + (zb - za) * _W)))

    # West entrance steps
    for s in range(6):
        yield 'marble', block(-45.0 + s * 0.58, -41.5, -2.4 + s * 0.4, -2.0 + s * 0.4, -14.0, 14.0)


def _minaret(cx, cz):
    """Slender Ottoman stone minaret with square base, fluted shaft, 3 serefe balconies, and lead spire."""
    # Square ashlar base (y = 0..12.0)
    yield 'plinth', block(cx - 3.1, cx + 3.1, 0.0, 1.6, cz - 3.1, cz + 3.1)
    for c in range(5):
        ya = 1.6 + c * 2.08
        role = 'brick' if c % 3 == 2 else 'minaret'
        yield role, block(cx - 2.65, cx + 2.65, ya, ya + 2.08, cz - 2.65, cz + 2.65)
    yield 'cornice', block(cx - 2.85, cx + 2.85, 12.0, 12.6, cz - 2.85, cz + 2.85)

    # Octagonal chamfered transition prism (y = 12.6..17.0)
    yield 'minaret', cylinder_y(2.55, 12.6, 17.0, cx, cz, sections=8, r_top=1.92)
    yield 'cornice', cylinder_y(2.05, 16.8, 17.35, cx, cz, sections=16, r_top=1.95)

    # Tall tapering fluted cylindrical masonry shaft (y = 17.35..57.5)
    n_drums = 14
    for d in range(n_drums):
        ya = 17.35 + d * (40.15 / n_drums)
        yb = 17.35 + (d + 1) * (40.15 / n_drums)
        r0 = 1.88 - 0.42 * (d / n_drums)
        r1 = 1.88 - 0.42 * ((d + 1) / n_drums)
        yield 'minaret', cylinder_y(r0, ya, yb, cx, cz, sections=16, r_top=r1)

    # Three cantilevered serefe balconies with muqarnas-corbel brackets & pierced parapets
    for by, br in ((30.5, 1.74), (42.8, 1.60), (53.6, 1.50)):
        # Corbel ring (12 radial stepped stone brackets)
        for k in range(12):
            a0 = k * tau / 12
            a1 = a0 + 0.55 * (tau / 12)
            yield 'cornice', ring_wedge(br - 0.05, br + 0.45, by - 1.35, by - 0.65, a0, a1, cx=cx, cz=cz)
            yield 'cornice', ring_wedge(br - 0.05, br + 0.82, by - 0.65, by, a0, a1, cx=cx, cz=cz)
        # Balcony deck + carved stone parapet ring
        yield 'marble', cylinder_y(br + 0.92, by, by + 0.35, cx, cz, sections=16)
        for k in range(16):
            a0 = k * tau / 16
            a1 = (k + 1) * tau / 16 - 0.03
            yield 'marble', ring_wedge(br + 0.72, br + 0.92, by + 0.35, by + 1.55, a0, a1, cx=cx, cz=cz)

    # Conical lead-sheathed spire (y = 57.5..71.5) & gilded finial
    yield 'cornice', cylinder_y(1.62, 57.2, 57.7, cx, cz, sections=16)
    yield 'lead', cylinder_y(1.52, 57.7, 71.5, cx, cz, sections=16, r_top=0.14)
    yield 'gold', cylinder_y(0.12, 71.5, 75.0, cx, cz, sections=10, r_top=0.05)
    yield 'gold', cylinder_y(0.32, 72.4, 72.9, cx, cz, sections=12, r_top=0.22)
    yield 'gold', cylinder_y(0.24, 73.5, 73.9, cx, cz, sections=12, r_top=0.16)


def members():
    """Yield watertight (role, Trimesh) masonry members of Hagia Sophia."""
    yield from _plinth_and_floor()
    yield from _main_piers_and_buttresses()
    yield from _great_arches()
    yield from _pendentives()
    yield from _dome_drum_and_main_dome()
    yield from _east_west_semidomes()
    yield from _corner_exedrae()
    yield from _east_apse()
    yield from _colonnades_tympana_and_aisles()
    yield from _west_narthex()
    for mx, mz in MINARET_POS:
        yield from _minaret(mx, mz)
