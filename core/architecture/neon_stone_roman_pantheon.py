"""The Roman Pantheon Coffered Oculus Rotunda (Rome, 126 CE).

Y-up, metres. Centered on the 43.2 m rotunda center (0, 0).
Octastyle Egyptian granite Corinthian portico faces -Z; 5-ring x 28-bay (140)
stepped sunken coffers crown the hemispherical concrete dome around an open 9 m oculus.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    ring_wedge,
    rotate_y,
    voussoir_arch,
)

ROTUNDA_R_IN = 21.6
ROTUNDA_R_OUT = 27.6
SPRING_Y = 21.6
OCULUS_R = 4.5
OCULUS_Y = 43.2
COFFER_RINGS = 5
COFFER_BAYS = 28


def _roman_column(x, z, y0, y1, r, *, shaft_role='granite_grey', cap_role='marble'):
    """Monolithic Roman Corinthian column with square plinth, Attic base, shaft, and acanthus capital."""
    pl = r * 1.42
    yield 'marble', block(x - pl, x + pl, y0, y0 + 0.42, z - pl, z + pl)
    yield 'marble', cylinder_y(r * 1.24, y0 + 0.42, y0 + 0.78, x, z, sections=14, r_top=r * 1.04)
    cap_h = max(1.1, r * 2.1)
    cap_y0 = y1 - cap_h
    yield shaft_role, cylinder_y(r, y0 + 0.78, cap_y0, x, z, sections=16, r_top=r * 0.88)
    yield cap_role, cylinder_y(r * 0.90, cap_y0, y1 - 0.28, x, z, sections=12, r_top=r * 1.35)
    # 8 projecting carved marble acanthus leaf clusters around capital bell
    for k in range(8):
        ang = k * tau / 8
        yield 'marble_bright', ring_wedge(r * 0.92, r * 1.38, cap_y0 + 0.15, y1 - 0.34, ang - 0.15, ang + 0.15, cx=x, cz=z)
    ab = r * 1.46
    yield 'marble_bright', block(x - ab, x + ab, y1 - 0.28, y1, z - ab, z + ab)


def _opus_sectile_floor():
    """Stepped travertine podium and iconic polychrome Roman opus sectile marble floor."""
    # Circular rotunda & portico podium (y = -1.8..0.0)
    yield 'travertine', cylinder_y(ROTUNDA_R_OUT + 2.4, -1.8, -0.5, 0.0, 0.0, sections=48)
    yield 'marble', cylinder_y(ROTUNDA_R_OUT + 1.4, -0.5, 0.0, 0.0, 0.0, sections=48)
    yield 'travertine', block(-18.6, 18.6, -1.8, 0.0, -45.6, -20.0)
    # Five broad marble approach steps at front of portico (z = -48.0..-45.6)
    for s in range(5):
        yield 'marble', block(-18.6, 18.6, -1.8 + s * 0.36, -1.44 + s * 0.36, -48.0 + s * 0.48, -45.5)

    # Polychrome square-and-disc opus sectile floor grid inside the 43.2 m rotunda
    grid = np.linspace(-19.5, 19.5, 14)
    for ix in range(len(grid) - 1):
        for iz in range(len(grid) - 1):
            xm = 0.5 * (grid[ix] + grid[ix + 1])
            zm = 0.5 * (grid[iz] + grid[iz + 1])
            if np.hypot(xm, zm) > ROTUNDA_R_IN - 0.4:
                continue
            if (ix + iz) % 2 == 0:
                yield 'giallo', block(grid[ix] + 0.18, grid[ix + 1] - 0.18, -0.02, 0.06, grid[iz] + 0.18, grid[iz + 1] - 0.18)
            else:
                yield 'porphyry', cylinder_y(0.95, -0.02, 0.06, xm, zm, sections=14)
            yield 'marble_bright', block(grid[ix], grid[ix + 1], -0.18, -0.02, grid[iz], grid[iz + 1])


def _rotunda_drum_and_exedrae():
    """6m-thick Roman brick drum with 7 recessed marble exedrae, 8 aediculae, attic order & exterior relieving arches."""
    # Divide 360 degrees into 56 sectors (aligned cleanly with the 28 coffer meridians: 2 sectors per coffer!)
    n_sec = 56
    da = tau / n_sec
    # Exedra center angles: 8 cardinal/diagonal stations; station at -pi/2 (-Z) is the entrance portal!
    # The other 7 stations are recessed marble exedrae (main apse at +pi/2, plus 6 flanking exedrae!)
    niche_centers = [k * (pi / 4) for k in range(8)]

    def is_in_niche(ang):
        # Normalize angle to [-pi, pi]
        a = (ang + pi) % tau - pi
        for nc in niche_centers:
            nc_n = (nc + pi) % tau - pi
            diff = abs((a - nc_n + pi) % tau - pi)
            # Entrance (-pi/2) & main apse (+pi/2) span slightly narrower open arch; side exedrae span +-15 deg
            lim = 0.21 if abs(abs(nc_n) - 0.5 * pi) < 0.05 else 0.24
            if diff < lim:
                return nc_n
        return None

    # 1. Lower Drum Masonry (y = 0.0..12.6) & Middle Attic Masonry (y = 12.6..21.6) & Upper Drum Parapet (y = 21.6..30.6)
    for i in range(n_sec):
        a0, a1 = i * da, (i + 1) * da
        am = 0.5 * (a0 + a1)
        nc = is_in_niche(am)

        # Lower zone (y = 0.0..12.6): recessed 4.2 m deep inside the 7 exedrae; open completely at entrance (-pi/2)!
        if nc is not None and abs(nc + 0.5 * pi) < 0.05:
            # Entrance doorway passage open through drum up to y = 11.4
            yield 'brick', ring_wedge(ROTUNDA_R_IN, ROTUNDA_R_OUT, 11.4, 12.6, a0, a1)
        elif nc is not None:
            # Deeply recessed marble-lined exedra back wall (r = 25.4..27.6) + lower marble dado
            yield 'marble', ring_wedge(ROTUNDA_R_IN + 3.6, ROTUNDA_R_IN + 4.0, 0.0, 12.4, a0, a1)
            yield 'brick', ring_wedge(ROTUNDA_R_IN + 4.0, ROTUNDA_R_OUT, 0.0, 12.6, a0, a1)
            # Exedra ceiling coffered soffit at y = 12.0..13.2
            yield 'marble_bright', ring_wedge(ROTUNDA_R_IN, ROTUNDA_R_IN + 4.0, 12.0, 13.0, a0, a1)
        else:
            # Solid massive Roman pier between exedrae (interior marble revetment + thick Roman brick core)
            yield 'giallo' if i % 2 == 0 else 'marble', ring_wedge(ROTUNDA_R_IN, ROTUNDA_R_IN + 0.55, 0.0, 12.4, a0, a1)
            yield 'brick', ring_wedge(ROTUNDA_R_IN + 0.55, ROTUNDA_R_OUT, 0.0, 12.6, a0, a1)

        # Continuous projecting Interior Lower Marble Entablature (y = 12.4..14.4)
        if not (nc is not None and abs(abs(nc) - 0.5 * pi) < 0.05):
            yield 'marble_bright', ring_wedge(ROTUNDA_R_IN - 0.65, ROTUNDA_R_IN + 0.6, 12.4, 13.2, a0, a1)
            yield 'porphyry', ring_wedge(ROTUNDA_R_IN - 0.48, ROTUNDA_R_IN + 0.5, 13.2, 13.9, a0, a1)
            yield 'marble_bright', ring_wedge(ROTUNDA_R_IN - 0.85, ROTUNDA_R_IN + 0.6, 13.9, 14.45, a0, a1)

        # Interior Attic Order (y = 14.45..21.6) with polychrome porphyry pilasters & recessed marble windows
        yield 'brick', ring_wedge(ROTUNDA_R_IN + 0.8, ROTUNDA_R_OUT, 12.6, 21.6, a0, a1)
        if i % 2 == 0:
            yield 'porphyry', ring_wedge(ROTUNDA_R_IN - 0.12, ROTUNDA_R_IN + 0.8, 14.45, 20.6, a0, a1)
        else:
            yield 'giallo', ring_wedge(ROTUNDA_R_IN + 0.25, ROTUNDA_R_IN + 0.8, 14.45, 20.6, a0, a1)
            yield 'marble_bright', ring_wedge(ROTUNDA_R_IN - 0.05, ROTUNDA_R_IN + 0.35, 16.0, 19.2, a0 + 0.02, a1 - 0.02)

        # Projecting Interior Upper Dome-Springing Cornice Ring (y = 20.6..21.75)
        yield 'marble_bright', ring_wedge(ROTUNDA_R_IN - 0.95, ROTUNDA_R_IN + 0.9, 20.6, 21.75, a0, a1)

        # Exterior Upper Drum Haunch Wall (y = 21.6..30.6) buttressing the lower dome haunches!
        yield 'brick', ring_wedge(ROTUNDA_R_OUT - 3.6, ROTUNDA_R_OUT, 21.6, 30.6, a0, a1)
        # Exterior Roman travertine/marble stringcourse bands at y = 12.0, 21.4, and top cornice y = 30.2!
        yield 'travertine', ring_wedge(ROTUNDA_R_OUT - 0.1, ROTUNDA_R_OUT + 0.65, 11.8, 12.5, a0, a1)
        yield 'travertine', ring_wedge(ROTUNDA_R_OUT - 0.1, ROTUNDA_R_OUT + 0.72, 21.2, 21.95, a0, a1)
        yield 'travertine', ring_wedge(ROTUNDA_R_OUT - 0.2, ROTUNDA_R_OUT + 1.05, 29.8, 30.85, a0, a1)
        # Exterior radial brick relieving-arch bands (iconic structural signature of the Pantheon's drum!)
        if i % 4 in (1, 2):
            yield 'brick_arch', ring_wedge(ROTUNDA_R_OUT - 0.15, ROTUNDA_R_OUT + 0.14, 15.2, 19.4, a0, a1)
            yield 'brick_arch', ring_wedge(ROTUNDA_R_OUT - 0.15, ROTUNDA_R_OUT + 0.14, 24.0, 28.2, a0, a1)

    # 2. Paired Fluted Marble Corinthian Columns screening the 6 Side Exedrae (12 giant columns!)
    for nc in niche_centers:
        nc_n = (nc + pi) % tau - pi
        if abs(abs(nc_n) - 0.5 * pi) < 0.05:
            continue  # entrance & main apse remain wide unobstructed arches!
        for d_ang in (-0.095, 0.095):
            ang = nc_n + d_ang
            yield from _roman_column(
                (ROTUNDA_R_IN + 0.45) * cos(ang), (ROTUNDA_R_IN + 0.45) * sin(ang),
                0.0, 12.4, 0.58, shaft_role='giallo', cap_role='marble_bright'
            )

    # 3. Main South Apse Sanctuary Arch, Half-Dome Conch & High Altar at +Z (ang = +pi/2)
    yield 'marble_bright', block(-3.2, 3.2, 0.0, 0.75, ROTUNDA_R_IN - 0.2, ROTUNDA_R_IN + 4.0)
    yield 'porphyry', block(-1.9, 1.9, 0.75, 2.05, ROTUNDA_R_IN + 1.2, ROTUNDA_R_IN + 2.8)
    yield 'gold', block(-2.05, 2.05, 2.05, 2.25, ROTUNDA_R_IN + 1.05, ROTUNDA_R_IN + 2.95)
    # Flanking colossal yellow marble columns at main apse entrance
    for sx in (-1, 1):
        yield from _roman_column(sx * 4.9, ROTUNDA_R_IN + 0.2, 0.0, 12.4, 0.64, shaft_role='giallo')

    # 4. Eight Protruding Pedimented Marble Aediculae standing against the 8 piers between the niches!
    for k in range(8):
        ang = (k + 0.5) * (pi / 4)
        r_ae = ROTUNDA_R_IN - 0.85
        # Build canonical aedicula facing -Z at (0, 0, r_ae) and rotate to ang!
        def one_aedicula(triangular=(k % 2 == 0)):
            yield 'marble', block(-2.1, 2.1, 0.0, 2.2, -0.9, 0.9)
            yield 'porphyry', block(-1.75, 1.75, 2.2, 7.6, 0.1, 0.9)
            for sx in (-1, 1):
                yield from _roman_column(sx * 1.45, -0.55, 2.2, 7.6, 0.26, shaft_role='porphyry')
            yield 'marble_bright', block(-2.1, 2.1, 7.6, 8.35, -1.0, 0.9)
            if triangular:
                for step in range(4):
                    w = 2.05 - step * 0.46
                    yield 'marble_bright', block(-w, w, 8.35 + step * 0.34, 8.69 + step * 0.34, -1.0, 0.8)
            else:
                yield from voussoir_arch(0.0, 8.15, -0.1, 1.15, 1.95, 1.8, 7, axis='z', role='marble_bright')

        # Place at ang by rotating canonical (+Z facing inward -> -Z)
        yield from rotate_y(
            one_aedicula(),
            0.5 * pi - ang,
            origin=(0.0, 0.0, 0.0),
            shift=(r_ae * cos(ang), 0.0, r_ae * sin(ang)),
        )


def coffered_dome_and_oculus():
    """True 5-ring x 28-bay (140) stepped sunken coffered concrete dome, 7 exterior step-rings & open 9 m oculus."""
    n_az = COFFER_BAYS  # 28
    step_a = tau / n_az
    # Latitude angle phi from 0 (equator y = 21.6) up to oculus edge phi_oc = arccos(4.5 / 21.6) = 1.3609 rad!
    phi_oc = float(np.arccos(OCULUS_R / ROTUNDA_R_IN))  # ~77.98 deg
    # Five coffer bands span phi in [0.06, 1.08] rad (~3.4 deg to ~62 deg); upper smooth ring spans [1.08, phi_oc]
    coffer_phis = np.linspace(0.06, 1.08, COFFER_RINGS + 1)

    def dome_pt(phi, r_rad):
        return r_rad * cos(phi), r_rad * sin(phi)

    # Lower smooth springing collar band (phi = 0.0 .. 0.06)
    for i in range(n_az):
        a0, a1 = i * step_a, (i + 1) * step_a
        r0, y0 = dome_pt(0.0, ROTUNDA_R_IN)
        r1, y1 = dome_pt(0.06, ROTUNDA_R_IN)
        yield 'concrete_inner', dome_course_block(
            0.0, SPRING_Y, 0.0,
            r0, y0, r0 + 2.8 * cos(0.0), y0 + 2.8 * sin(0.0),
            r1, y1, r1 + 2.7 * cos(0.06), y1 + 2.7 * sin(0.06),
            a0, a1,
        )

    # 5 RINGS x 28 BAYS = 140 TRUE 3D STEPPED SUNKEN COFFERS!
    for j in range(COFFER_RINGS):
        p0, p1 = float(coffer_phis[j]), float(coffer_phis[j + 1])
        dp = p1 - p0
        # Shell thickness tapers authentically from 2.6 m at base down to 1.55 m near crown!
        th_shell = 2.65 - 0.24 * j
        # Meridian structural rib width (24% of bay) & horizontal ring rib height (22% of ring)
        rib_a = 0.12 * step_a
        rib_p = 0.11 * dp
        step2_a = 0.20 * step_a
        step2_p = 0.20 * dp

        for i in range(n_az):
            a0, a1 = i * step_a, (i + 1) * step_a

            # 1. Left & right radial structural rib faces protruding inward to R_in
            for ra0, ra1 in ((a0, a0 + rib_a), (a1 - rib_a, a1)):
                r0i, y0i = dome_pt(p0, ROTUNDA_R_IN)
                r1i, y1i = dome_pt(p1, ROTUNDA_R_IN)
                r0o, y0o = dome_pt(p0, ROTUNDA_R_IN + th_shell)
                r1o, y1o = dome_pt(p1, ROTUNDA_R_IN + th_shell)
                yield 'coffer_rib', dome_course_block(
                    0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, ra0, ra1
                )

            # 2. Lower & upper horizontal ring ribs bridging between meridian ribs
            for rp0, rp1 in ((p0, p0 + rib_p), (p1 - rib_p, p1)):
                r0i, y0i = dome_pt(rp0, ROTUNDA_R_IN)
                r1i, y1i = dome_pt(rp1, ROTUNDA_R_IN)
                r0o, y0o = dome_pt(rp0, ROTUNDA_R_IN + th_shell)
                r1o, y1o = dome_pt(rp1, ROTUNDA_R_IN + th_shell)
                yield 'coffer_rib', dome_course_block(
                    0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, a0 + rib_a, a1 - rib_a
                )

            # 3. Recessed Step-1 Inner Coffer Frame (sunk +0.48 m radially deeper into the dome!)
            r_s1 = ROTUNDA_R_IN + 0.48
            for ra0, ra1 in ((a0 + rib_a, a0 + step2_a), (a1 - step2_a, a1 - rib_a)):
                r0i, y0i = dome_pt(p0 + rib_p, r_s1)
                r1i, y1i = dome_pt(p1 - rib_p, r_s1)
                r0o, y0o = dome_pt(p0 + rib_p, ROTUNDA_R_IN + th_shell)
                r1o, y1o = dome_pt(p1 - rib_p, ROTUNDA_R_IN + th_shell)
                yield 'coffer_step', dome_course_block(
                    0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, ra0, ra1
                )
            for rp0, rp1 in ((p0 + rib_p, p0 + step2_p), (p1 - step2_p, p1 - rib_p)):
                r0i, y0i = dome_pt(rp0, r_s1)
                r1i, y1i = dome_pt(rp1, r_s1)
                r0o, y0o = dome_pt(rp0, ROTUNDA_R_IN + th_shell)
                r1o, y1o = dome_pt(rp1, ROTUNDA_R_IN + th_shell)
                yield 'coffer_step', dome_course_block(
                    0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, a0 + step2_a, a1 - step2_a
                )

            # 4. Deepest Recessed Sunken Coffer Backing Panel (sunk +0.96 m deep!)
            r_deep = ROTUNDA_R_IN + 0.96
            r0i, y0i = dome_pt(p0 + step2_p, r_deep)
            r1i, y1i = dome_pt(p1 - step2_p, r_deep)
            r0o, y0o = dome_pt(p0 + step2_p, ROTUNDA_R_IN + th_shell)
            r1o, y1o = dome_pt(p1 - step2_p, ROTUNDA_R_IN + th_shell)
            yield 'coffer_back', dome_course_block(
                0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, a0 + step2_a, a1 - step2_a
            )

    # Upper smooth concrete crown collar converging cleanly from top coffer ring (phi=1.08) to OPEN 9 m OCULUS!
    upper_phis = np.linspace(1.08, phi_oc, 5)
    for j in range(4):
        p0, p1 = float(upper_phis[j]), float(upper_phis[j + 1])
        th = 1.45 - 0.10 * j
        r0i, y0i = dome_pt(p0, ROTUNDA_R_IN)
        r1i, y1i = dome_pt(p1, ROTUNDA_R_IN)
        r0o, y0o = dome_pt(p0, ROTUNDA_R_IN + th)
        r1o, y1o = dome_pt(p1, ROTUNDA_R_IN + th)
        for i in range(n_az):
            a0, a1 = i * step_a, (i + 1) * step_a
            yield 'concrete_inner' if j < 3 else 'lead', dome_course_block(
                0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, a0, a1
            )

    # Molded Gilded-Bronze Compression Ring framing the OPEN 9 m Oculus sky aperture!
    y_oc = SPRING_Y + ROTUNDA_R_IN * sin(phi_oc)  # ~42.72 m
    for i in range(n_az):
        a0, a1 = i * step_a, (i + 1) * step_a
        yield 'bronze', ring_wedge(OCULUS_R, OCULUS_R + 1.35, y_oc - 0.45, y_oc + 1.05, a0, a1)
        yield 'gold', ring_wedge(OCULUS_R - 0.08, OCULUS_R + 0.35, y_oc - 0.55, y_oc + 1.15, a0, a1)

    # SEVEN MONUMENTAL EXTERIOR ROMAN STEP-RINGS buttressing the lower dome haunches (y = 30.6..37.2 m)!
    for step in range(7):
        ya = 30.6 + step * 0.94
        yb = ya + 0.94
        r_out = ROTUNDA_R_OUT - 1.2 - step * 1.42
        r_in = max(OCULUS_R + 2.0, r_out - 3.6)
        for i in range(n_az):
            a0, a1 = i * step_a, (i + 1) * step_a
            yield 'travertine' if step % 2 == 0 else 'concrete_outer', ring_wedge(r_in, r_out, ya, yb, a0, a1)

    # Smooth lead-sheathed exterior saucer dome cap above the 7 step-rings up to the oculus!
    cap_phis = np.linspace(0.74, phi_oc, 6)
    for j in range(5):
        p0, p1 = float(cap_phis[j]), float(cap_phis[j + 1])
        r0i, y0i = dome_pt(p0, ROTUNDA_R_IN + 1.4)
        r1i, y1i = dome_pt(p1, ROTUNDA_R_IN + 1.4)
        r0o, y0o = dome_pt(p0, ROTUNDA_R_IN + 2.05)
        r1o, y1o = dome_pt(p1, ROTUNDA_R_IN + 2.05)
        for i in range(n_az):
            a0, a1 = i * step_a, (i + 1) * step_a
            yield 'lead', dome_course_block(
                0.0, SPRING_Y, 0.0, r0i, y0i, r0o, y0o, r1i, y1i, r1o, y1o, a0, a1
            )


def _avant_corps_and_octastyle_portico():
    """Intermediate brick avant-corps block with ghost pediment + 16-column octastyle granite Corinthian portico."""
    # 1. Intermediate Brick Avant-Corps Block (x = -16.8..+16.8, z = -29.8..-22.0, y = 0.0..30.8)
    # Central bronze portal opening x in [-3.8, +3.8], y in [0.0, 11.4]
    yield 'brick', block(-16.8, -3.8, 0.0, 30.6, -29.8, -22.2)
    yield 'brick', block(3.8, 16.8, 0.0, 30.6, -29.8, -22.2)
    yield 'brick', block(-4.2, 4.2, 11.4, 30.6, -29.8, -22.2)
    # Recessed monumental flanking porch apse niches on front face of avant-corps
    for sx in (-1, 1):
        nx = sx * 10.6
        yield 'marble', block(nx - 2.6, nx + 2.6, 0.0, 1.4, -30.2, -29.5)
        yield 'marble_bright', block(nx - 2.4, nx - 1.9, 1.4, 9.6, -30.1, -29.5)
        yield 'marble_bright', block(nx + 1.9, nx + 2.4, 1.4, 9.6, -30.1, -29.5)
        yield from voussoir_arch(nx, 9.4, -29.8, 1.9, 2.5, 0.75, 9, axis='z', role='marble_bright')
    # Colossal Roman Bronze Portal Doors & Marble Frame at z = -29.8
    yield 'marble_bright', block(-4.5, -3.7, 0.0, 11.8, -30.2, -29.2)
    yield 'marble_bright', block(3.7, 4.5, 0.0, 11.8, -30.2, -29.2)
    yield 'marble_bright', block(-4.8, 4.8, 11.4, 12.6, -30.4, -29.0)
    yield 'bronze', block(-3.7, -0.08, 0.0, 11.2, -29.3, -28.6)
    yield 'bronze', block(0.08, 3.7, 0.0, 11.2, -29.3, -28.6)
    # Iconic upper marble cornice & HIGHER SECOND "GHOST" PEDIMENT on the brick avant-corps (y = 30.6..36.2)!
    yield 'travertine', block(-17.4, 17.4, 29.8, 30.8, -30.5, -21.8)
    for side in (-1, 1):
        n_seg = 10
        dx = 16.8 / n_seg
        for i in range(n_seg):
            if side > 0:
                xa, xb = i * dx, (i + 1) * dx
                f0, f1 = 1.0 - i / n_seg, 1.0 - (i + 1) / n_seg
            else:
                xa, xb = -(i + 1) * dx, -i * dx
                f0, f1 = 1.0 - (i + 1) / n_seg, 1.0 - i / n_seg
            ya, yb = 30.8 + 5.2 * f0, 30.8 + 5.2 * f1
            yt = ya + (yb - ya) * _U
            yield 'brick', hex_solid(np.column_stack((xa + (xb - xa) * _U, 30.8 + np.maximum(0.08, yt - 30.8) * _V, -29.6 + 7.4 * _W)))
            yield 'travertine', hex_solid(np.column_stack((xa + (xb - xa) * _U, yt + 0.65 * _V, -30.4 + 8.4 * _W)))

    # 2. OCTASTYLE EGYPTIAN GRANITE CORINTHIAN PORTICO (16 colossal 12.6 m granite columns!)
    # Front row of 8 grey granite columns along z = -43.2
    front_xs = np.linspace(-15.4, 15.4, 8)
    for cx in front_xs:
        yield from _roman_column(float(cx), -43.2, 0.0, 12.6, 0.72, shaft_role='granite_grey')
    # Two inner rows of 4 pink Aswan granite columns framing the grand central aisle (z = -38.6 and -34.0)
    inner_xs = (float(front_xs[0]), float(front_xs[2]), float(front_xs[5]), float(front_xs[7]))
    for cz in (-38.6, -34.0):
        for cx in inner_xs:
            yield from _roman_column(cx, cz, 0.0, 12.6, 0.70, shaft_role='granite_pink')

    # Classical Portico Marble Entablature (y = 12.6..16.2): architrave, Agrippa frieze, 44 dentils, cornice
    yield 'marble', block(-16.8, 16.8, 12.6, 13.7, -44.2, -29.8)
    yield 'marble_bright', block(-16.9, 16.9, 13.7, 15.1, -44.1, -29.8)
    yield 'bronze', block(-13.8, 13.8, 14.1, 14.75, -44.22, -44.05)  # Agrippa inscription band
    for k in range(44):
        dx = -16.2 + k * (32.4 / 43)
        yield 'marble_bright', block(dx - 0.18, dx + 0.18, 15.1, 15.55, -44.45, -43.95)
    yield 'marble_bright', block(-17.4, 17.4, 15.55, 16.35, -44.95, -29.8)

    # Steep Classical Roman Triangular Pediment & Pitched Terracotta Tile Roof (y = 16.35..23.6)
    for side in (-1, 1):
        n_seg = 12
        dx = 17.2 / n_seg
        for i in range(n_seg):
            if side > 0:
                xa, xb = i * dx, (i + 1) * dx
                f0, f1 = 1.0 - i / n_seg, 1.0 - (i + 1) / n_seg
            else:
                xa, xb = -(i + 1) * dx, -i * dx
                f0, f1 = 1.0 - (i + 1) / n_seg, 1.0 - i / n_seg
            ya, yb = 16.35 + 7.2 * f0, 16.35 + 7.2 * f1
            yt = ya + (yb - ya) * _U
            # Recessed marble tympanum
            yield 'marble', hex_solid(np.column_stack((xa + (xb - xa) * _U, 16.35 + np.maximum(0.08, yt - 16.35) * _V, -43.8 + 14.0 * _W)))
            # Projecting raking marble pediment cornice
            yield 'marble_bright', hex_solid(np.column_stack((xa + (xb - xa) * _U, yt + 0.72 * _V, -44.95 + 1.6 * _W)))
            # Terracotta pitched roof behind raking cornice
            yield 'terracotta', hex_solid(np.column_stack((xa + (xb - xa) * _U, yt + 0.58 * _V, -43.35 + 13.6 * _W)))


def members():
    """Yield watertight (role, Trimesh) masonry, marble, and concrete members of the Roman Pantheon."""
    yield from _opus_sectile_floor()
    yield from _rotunda_drum_and_exedrae()
    yield from coffered_dome_and_oculus()
    yield from _avant_corps_and_octastyle_portico()
