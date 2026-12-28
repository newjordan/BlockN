"""Taj Mahal White Marble Mausoleum & Charbagh (Mughal Empire, 1632-1653 CE).

Y-up, metres. Centered on Mumtaz Mahal's octagonal cenotaph chamber at (0, 0).
Axial Charbagh reflecting channel extends along -Z toward the grand approach.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    mirror_parts,
    pointed_voussoir_arch,
    ring_wedge,
    rotate_y,
)

PLINTH_Y = 6.6
PLINTH_HALF = 37.5
MAUS_HALF = 22.5
CHAMFER_CUT = 6.2
PARAPET_Y = 27.6
PISHTAQ_Y = 33.4
DRUM_R = 9.8
DRUM_TOP_Y = 38.8
MINARET_OFF = 34.0


def _onion_dome_profile(t, r_drum, r_swell, rise):
    """Canonical Mughal bulbous onion-dome profile for t in [0, 1]."""
    if t <= 0.28:
        s = t / 0.28
        r = r_drum + (r_swell - r_drum) * sin(0.5 * pi * s)
    else:
        s = (t - 0.28) / 0.72
        # Gentle reverse-inflection S-curve into a sharp lotus apex
        r = r_swell * (cos(0.47 * pi * s) ** 0.92) * (1.0 - 0.08 * sin(pi * s))
    y = rise * (t ** 0.92)
    return r, y


def _guldasta_spire(x, z, y0, h, r=0.42):
    """Slender octagonal Mughal pinnacle spire topped by lotus bud and delicate golden finial."""
    shaft_top = y0 + h - 2.4
    yield 'marble', cylinder_y(r, y0, shaft_top, x, z, sections=8, r_top=r * 0.88)
    yield 'pietra', cylinder_y(r * 1.06, shaft_top - 0.35, shaft_top + 0.15, x, z, sections=8)
    yield 'marble_bright', cylinder_y(r * 1.18, shaft_top + 0.15, shaft_top + 1.25, x, z, sections=10, r_top=r * 0.26)
    yield 'gold', cylinder_y(r * 0.24, shaft_top + 1.25, shaft_top + 2.45, x, z, sections=8, r_top=0.05)


def _chhatri_kiosk(cx, cz, y0, r, col_h, dome_h):
    """Open 8-column octagonal Mughal marble chhatri pavilion with chhajja eave & onion dome."""
    # Octagonal stepped plinth
    yield 'marble', cylinder_y(r * 1.12, y0, y0 + 0.55, cx, cz, sections=8)
    # 8 slender octagonal marble columns
    for k in range(8):
        ang = k * tau / 8 + pi / 8
        px, pz = cx + r * cos(ang), cz + r * sin(ang)
        yield 'marble_bright', cylinder_y(r * 0.10, y0 + 0.55, y0 + 0.55 + col_h, px, pz, sections=8, r_top=r * 0.085)
        # Miniature arched lintel band between columns
        a0, a1 = ang, ang + tau / 8
        yield 'marble', ring_wedge(r * 0.88, r * 1.04, y0 + col_h - 0.25, y0 + col_h + 0.75, a0, a1, cx=cx, cz=cz)
    # Projecting sloped chhajja dripstone eave
    y_eave = y0 + 0.55 + col_h
    for k in range(8):
        a0, a1 = k * tau / 8, (k + 1) * tau / 8
        yield 'marble_bright', ring_wedge(r * 0.92, r * 1.38, y_eave + 0.15, y_eave + 0.42, a0, a1, cx=cx, cz=cz, drop=-0.38)
    yield 'pietra', cylinder_y(r * 1.02, y_eave + 0.42, y_eave + 0.85, cx, cz, sections=8)

    # Bulbous white marble chhatri dome + inverted lotus + golden finial
    y_d0 = y_eave + 0.85
    n_rings, n_az = 7, 16
    ts = np.linspace(0.0, 0.96, n_rings + 1)
    for j in range(n_rings):
        t0, t1 = float(ts[j]), float(ts[j + 1])
        r0, yy0 = _onion_dome_profile(t0, r * 0.92, r * 1.06, dome_h)
        r1, yy1 = _onion_dome_profile(t1, r * 0.92, r * 1.06, dome_h)
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            yield 'marble_bright', dome_course_block(
                cx, y_d0, cz,
                max(0.15, r0 - 0.35), yy0, r0, yy0,
                max(0.15, r1 - 0.30), yy1, r1, yy1,
                a0, a1,
            )
    y_apex = y_d0 + dome_h * 0.97
    yield 'marble', cylinder_y(r * 0.34, y_apex - 0.2, y_apex + 0.35, cx, cz, sections=12, r_top=r * 0.14)
    yield 'gold', cylinder_y(r * 0.12, y_apex + 0.35, y_apex + 2.4, cx, cz, sections=10, r_top=0.04)
    yield 'gold', cylinder_y(r * 0.24, y_apex + 0.9, y_apex + 1.25, cx, cz, sections=10, r_top=r * 0.18)


def _red_sandstone_terrace_and_charbagh():
    """Raised red-sandstone riverfront terrace & axial white-marble Charbagh reflecting pool."""
    # Broad red-sandstone riverfront terrace (x = -54..+54, z = -44..+44, y = -2.4..0.0)
    yield 'red_sandstone', block(-54.0, 54.0, -2.4, -0.35, -44.0, 44.0)
    # Checkered red-sandstone & white marble terrace paving border
    for ix in range(18):
        xa = -54.0 + ix * 6.0
        yield 'red_sandstone' if ix % 2 == 0 else 'red_dark', block(xa, xa + 6.0, -0.35, 0.0, -44.0, -37.5)
        yield 'red_sandstone' if ix % 2 == 1 else 'red_dark', block(xa, xa + 6.0, -0.35, 0.0, 37.5, 44.0)
    for iz in range(14):
        za = -42.0 + iz * 6.0
        yield 'red_sandstone' if iz % 2 == 0 else 'red_dark', block(-54.0, -37.5, -0.35, 0.0, za, za + 6.0)
        yield 'red_sandstone' if iz % 2 == 1 else 'red_dark', block(37.5, 54.0, -0.35, 0.0, za, za + 6.0)
    # Recessed decorative white-marble border coping along terrace edge
    yield 'marble', block(-54.2, 54.2, -0.42, 0.15, -44.3, -43.5)
    yield 'marble', block(-54.2, 54.2, -0.42, 0.15, 43.5, 44.3)
    yield 'marble', block(-54.3, -53.5, -0.42, 0.15, -44.3, 44.3)
    yield 'marble', block(53.5, 54.3, -0.42, 0.15, -44.3, 44.3)

    # Axial Charbagh Reflecting Channel extending along -Z (z = -78..-44)
    # Red-sandstone garden promenade & lush sunken parterre lawns framing the mirror pool!
    yield 'garden', block(-34.0, -10.5, -2.4, -1.75, -78.0, -44.0)
    yield 'garden', block(10.5, 34.0, -2.4, -1.75, -78.0, -44.0)
    yield 'red_sandstone', block(-10.5, 10.5, -2.4, -1.35, -78.0, -44.0)
    # White marble coping framing the long axial reflecting channel (x = -4.6..+4.6)
    yield 'marble_bright', block(-5.2, -4.4, -1.35, -0.82, -78.0, -44.0)
    yield 'marble_bright', block(4.4, 5.2, -1.35, -0.82, -78.0, -44.0)
    yield 'marble_bright', block(-5.2, 5.2, -1.35, -0.82, -78.0, -77.2)
    yield 'water', block(-4.4, 4.4, -1.35, -1.02, -77.2, -44.0)

    # Central raised marble lotus reflection tank (Hawd al-Kawthar) at z = -61
    yield 'marble_bright', block(-7.6, 7.6, -1.35, -0.55, -67.8, -54.2)
    yield 'water', block(-6.6, 6.6, -0.85, -0.52, -66.8, -55.2)
    # Row of delicate marble fountain jets along the reflecting channel
    for fz in (-74.0, -70.0, -61.0, -51.5, -47.5):
        yield 'marble_bright', cylinder_y(0.32, -1.05, -0.35, 0.0, fz, sections=10, r_top=0.14)
    # Symmetrical cypress garden tree borders flanking the reflecting channel walkways
    for sx in (-1, 1):
        for tz in (-74.0, -68.0, -61.0, -54.0, -48.0):
            yield 'marble', block(sx * 11.4 - 0.6, sx * 11.4 + 0.6, -1.75, -1.15, tz - 0.6, tz + 0.6)
            yield 'cypress', cylinder_y(0.95, -1.15, 2.4, sx * 11.4, tz, sections=10, r_top=0.18)
    # Grand red-sandstone steps climbing from Charbagh promenade up to the riverfront terrace
    for s in range(5):
        yield 'marble', block(-7.5, 7.5, -1.35 + s * 0.27, -1.08 + s * 0.27, -45.5 + s * 0.35, -43.8)


def _white_marble_plinth_and_minarets():
    """Raised 76x76m Makrana white marble plinth with blind-arch niches, crypt chamber & 4 corner minarets."""
    ph = PLINTH_HALF  # 37.5
    # Core plinth slab split cleanly around the subterranean crypt chamber (|x| < 5.2, |z| < 5.2, y = 0.2..5.8)
    yield 'marble', block(-ph, ph, 0.0, 0.5, -ph, ph)
    yield 'marble', block(-ph, -5.2, 0.5, PLINTH_Y - 0.6, -ph, ph)
    yield 'marble', block(5.2, ph, 0.5, PLINTH_Y - 0.6, -ph, ph)
    yield 'marble', block(-5.2, 5.2, 0.5, PLINTH_Y - 0.6, -ph, -5.2)
    yield 'marble', block(-5.2, 5.2, 0.5, PLINTH_Y - 0.6, 5.2, ph)
    # Subterranean crypt vault ceiling & lower real tombs of Mumtaz Mahal and Shah Jahan!
    yield 'marble_bright', block(-ph, ph, PLINTH_Y - 0.6, PLINTH_Y, -ph, ph)
    yield 'marble_bright', block(-1.1, 1.1, 0.5, 1.65, -1.6, 1.6)
    yield 'pietra', block(-0.95, 0.95, 1.65, 1.85, -1.4, 1.4)
    yield 'marble_bright', block(-3.2, -1.5, 0.5, 1.85, -1.8, 1.8)
    yield 'pietra', block(-3.0, -1.65, 1.85, 2.05, -1.6, 1.6)

    # Recessed pointed blind-arch arcade ringing all 4 sides of the marble plinth!
    def plinth_face():
        # Front (-Z) face along z = -ph; 14 rhythmic blind-arch niches with central recessed stairs
        n_niches = 14
        nw = (2.0 * ph - 2.4) / n_niches
        for k in range(n_niches):
            xa = -ph + 1.2 + k * nw
            xb = xa + nw
            xm = 0.5 * (xa + xb)
            # Decorative marble pier strip + dark pietra dura framing outline
            yield 'marble_bright', block(xa, xa + 0.55, 0.0, PLINTH_Y, -ph - 0.32, -ph + 0.1)
            yield 'marble_bright', block(xb - 0.55, xb, 0.0, PLINTH_Y, -ph - 0.32, -ph + 0.1)
            yield from pointed_voussoir_arch(xm, 3.6, -ph - 0.16, nw * 0.38, 1.75, 0.34, 0.35, 5, axis='z', role='marble_bright')
            yield 'pietra', block(xa + 0.45, xb - 0.45, PLINTH_Y - 0.72, PLINTH_Y - 0.45, -ph - 0.35, -ph - 0.15)
        yield 'marble_bright', block(-ph - 0.45, ph + 0.45, PLINTH_Y - 0.45, PLINTH_Y + 0.15, -ph - 0.52, -ph + 0.1)

    pface = list(plinth_face())
    for side in range(4):
        yield from rotate_y(pface, side * 0.5 * pi)

    # Grand recessed ceremonial stair ascending front (-Z) marble plinth
    for s in range(14):
        ya = s * (PLINTH_Y / 14)
        yb = (s + 1) * (PLINTH_Y / 14)
        yield 'marble_bright', block(-3.8, 3.8, ya, yb, -ph - 6.0 + s * 0.44, -ph + 0.2)
    for sx in (-1, 1):
        yield 'marble', block(sx * 4.1 - 0.45, sx * 4.1 + 0.45, 0.0, PLINTH_Y + 0.5, -ph - 6.2, -ph + 0.2)

    # Four Tapering White Marble Corner Minarets at (±34.0, ±34.0), rising 41.5 m above plinth!
    def one_minaret(cx, cz):
        # Octagonal molded plinth base (y = 6.6..10.4)
        yield 'marble', cylinder_y(3.25, PLINTH_Y, PLINTH_Y + 0.8, cx, cz, sections=8)
        yield 'marble_bright', cylinder_y(2.95, PLINTH_Y + 0.8, PLINTH_Y + 3.6, cx, cz, sections=8, r_top=2.72)
        yield 'pietra', cylinder_y(2.80, PLINTH_Y + 3.4, PLINTH_Y + 3.72, cx, cz, sections=8)

        # Tapering coursed marble shaft (16 courses with dark pietra dura joint inlays)
        y_s0 = PLINTH_Y + 3.72  # 10.32
        shaft_h = 30.2
        n_c = 16
        dh = shaft_h / n_c
        for c in range(n_c):
            ya = y_s0 + c * dh
            yb = ya + dh
            r0 = 2.55 - 0.78 * (c / n_c)
            r1 = 2.55 - 0.78 * ((c + 1) / n_c)
            yield 'marble_bright', cylinder_y(r0, ya, yb - 0.09, cx, cz, sections=16, r_top=r1)
            yield 'pietra', cylinder_y(r1 + 0.02, yb - 0.09, yb, cx, cz, sections=16, r_top=r1 + 0.02)

        # Three cantilevered marble balconies with radial stone corbel brackets & pierced railings
        for by, br in ((20.2, 2.28), (30.2, 2.02), (40.2, 1.78)):
            for k in range(12):
                a0 = k * tau / 12
                a1 = a0 + 0.48 * (tau / 12)
                yield 'marble', ring_wedge(br - 0.05, br + 0.55, by - 0.95, by - 0.35, a0, a1, cx=cx, cz=cz)
                yield 'marble_bright', ring_wedge(br - 0.05, br + 0.95, by - 0.35, by + 0.15, a0, a1, cx=cx, cz=cz)
            yield 'marble_bright', cylinder_y(br + 1.02, by + 0.15, by + 0.45, cx, cz, sections=16)
            for k in range(16):
                a0 = k * tau / 16
                a1 = (k + 1) * tau / 16 - 0.05
                yield 'marble', ring_wedge(br + 0.82, br + 1.00, by + 0.45, by + 1.48, a0, a1, cx=cx, cz=cz)

        # Open 8-column marble chhatri pavilion crowning each minaret (y = 40.5..48.2)
        yield from _chhatri_kiosk(cx, cz, 40.5, 1.55, 3.6, 2.6)

    for sx in (-1, 1):
        for sz in (-1, 1):
            yield from one_minaret(sx * MINARET_OFF, sz * MINARET_OFF)


def _chamfered_mausoleum_body():
    """Chamfered octagonal (Hasht-Bihisht) white marble mausoleum with 4 pishtaq iwans & 2-story corner niches."""
    mh = MAUS_HALF  # 22.5
    y0 = PLINTH_Y   # 6.6

    # Build one quadrant/cardinal facade + chamfered corner and rotate 4x around Y!
    def cardinal_facade():
        # Front face at z = -mh (facing -Z), spanning x in [-mh + CHAMFER_CUT, +mh - CHAMFER_CUT] = [-16.3, +16.3]
        # 1. Central monumental Pishtaq Iwan: x in [-8.6, +8.6], rising to PISHTAQ_Y (33.4 m)!
        pw = 8.6
        arch_half = 6.2
        arch_spring = y0 + 9.2   # 15.8
        arch_rise = 10.6         # crown at 26.4
        recess_d = 5.4

        # Left & right pishtaq piers with pietra dura rectangular calligraphy border frame
        for sx in (-1, 1):
            xa, xb = (arch_half, pw) if sx > 0 else (-pw, -arch_half)
            yield 'marble_bright', block(xa, xb, y0, PISHTAQ_Y, -mh, -mh + recess_d)
            # Dark pietra dura calligraphy frame strip around the pishtaq rectangle
            bx0, bx1 = (pw - 0.72, pw - 0.25) if sx > 0 else (-pw + 0.25, -pw + 0.72)
            yield 'pietra', block(bx0, bx1, y0 + 0.4, PISHTAQ_Y - 0.6, -mh - 0.08, -mh + 0.05)
            # Slender guldasta corner pinnacle spire rising above each pishtaq shoulder
            yield from _guldasta_spire(sx * pw, -mh, y0, PISHTAQ_Y - y0 + 4.8, r=0.45)

        # Grand pointed Mughal pishtaq arch voussoirs
        yield from pointed_voussoir_arch(
            0.0, arch_spring, -mh + 0.55, arch_half, arch_rise, 0.85, 1.35, 11,
            axis='z', role='marble_bright', keystone_role='pietra'
        )
        # Pishtaq spandrel masonry above pointed arch + horizontal top epigraphic panel
        crown_y = arch_spring + arch_rise + 0.5
        n_sp = 6
        for k in range(n_sp):
            ya = arch_spring + k * ((crown_y - arch_spring) / n_sp)
            yb = arch_spring + (k + 1) * ((crown_y - arch_spring) / n_sp)
            frac = min(1.0, max(0.0, (ya - arch_spring) / arch_rise))
            open_x = arch_half * ((1.0 - frac ** 1.35) ** 0.55)
            if open_x < arch_half - 0.12:
                for sx in (-1, 1):
                    xa, xb = (open_x, arch_half + 0.15) if sx > 0 else (-arch_half - 0.15, -open_x)
                    yield 'marble', block(xa, xb, ya, yb, -mh, -mh + 1.3)
        # Rectangular pishtaq crown header & carved pietra dura calligraphy frieze
        yield 'marble_bright', block(-pw, pw, crown_y, PISHTAQ_Y, -mh, -mh + 1.8)
        yield 'pietra', block(-pw + 0.35, pw - 0.35, PISHTAQ_Y - 1.35, PISHTAQ_Y - 0.68, -mh - 0.08, -mh + 0.08)
        yield 'marble_bright', block(-pw - 0.25, pw + 0.25, PISHTAQ_Y, PISHTAQ_Y + 0.48, -mh - 0.28, -mh + 2.2)

        # Vaulted ceiling slab & stepped squinch-ribs inside the pishtaq iwan alcove
        for step in range(4):
            ya = arch_spring + 2.2 + step * 2.1
            yb = ya + 2.1
            inset = step * 0.95
            yield 'marble', block(-arch_half + inset, arch_half - inset, ya, yb, -mh + recess_d - 1.4 - step * 0.6, -mh + recess_d)
        yield 'marble', block(-pw + 0.4, pw - 0.4, crown_y - 0.4, PARAPET_Y, -mh + 1.6, -mh + recess_d)

        # Back wall of pishtaq recess (z = -mh + recess_d) pierced by central doorway into octagonal cenotaph hall
        z_bk = -mh + recess_d
        door_w = 2.4
        yield 'marble', block(-arch_half, -door_w, y0, PARAPET_Y, z_bk, z_bk + 1.8)
        yield 'marble', block(door_w, arch_half, y0, PARAPET_Y, z_bk, z_bk + 1.8)
        yield from pointed_voussoir_arch(0.0, y0 + 4.4, z_bk + 0.9, door_w, 2.8, 0.55, 1.8, 7, axis='z', role='marble_bright')
        yield 'marble', block(-door_w - 0.2, door_w + 0.2, y0 + 7.2, PARAPET_Y, z_bk, z_bk + 1.8)
        # Upper carved jali marble window screen above the portal doorway
        yield 'jali', block(-2.1, 2.1, y0 + 10.0, y0 + 14.8, z_bk + 0.2, z_bk + 1.2)

        # 2. Two-Story Flanking Arched Bays on BOTH sides of the pishtaq (x in [8.6..16.3] and [-16.3..-8.6])
        for sx in (-1, 1):
            bx0, bx1 = (pw, mh - CHAMFER_CUT) if sx > 0 else (-mh + CHAMFER_CUT, -pw)
            bm = 0.5 * (bx0 + bx1)
            bw = bx1 - bx0
            # Side piers + back recess wall
            yield 'marble_bright', block(bx0, bx0 + 1.15, y0, PARAPET_Y, -mh, -mh + 3.6)
            yield 'marble_bright', block(bx1 - 1.15, bx1, y0, PARAPET_Y, -mh, -mh + 3.6)
            yield 'marble', block(bx0, bx1, y0, PARAPET_Y, -mh + 3.4, -mh + 6.8)
            # Mid gallery floor dividing lower & upper arched loggia alcoves
            y_mid = y0 + 10.2
            yield 'marble_bright', block(bx0, bx1, y_mid - 0.55, y_mid + 0.45, -mh - 0.12, -mh + 3.6)
            # Lower & upper pointed arches + spandrels
            yield from pointed_voussoir_arch(bm, y0 + 5.2, -mh + 0.55, bw * 0.36, 3.4, 0.48, 1.1, 7, axis='z', role='marble_bright')
            yield 'marble', block(bx0 + 1.0, bx1 - 1.0, y0 + 8.6, y_mid - 0.5, -mh, -mh + 1.1)
            yield from pointed_voussoir_arch(bm, y_mid + 4.8, -mh + 0.55, bw * 0.36, 3.2, 0.48, 1.1, 7, axis='z', role='marble_bright')
            yield 'marble', block(bx0 + 1.0, bx1 - 1.0, y_mid + 8.0, PARAPET_Y, -mh, -mh + 1.1)
            yield 'marble_bright', block(bx0 - 0.1, bx1 + 0.1, PARAPET_Y - 0.6, PARAPET_Y + 0.4, -mh - 0.3, -mh + 4.0)
            yield 'pietra', block(bx0 + 0.2, bx1 - 0.2, PARAPET_Y - 0.85, PARAPET_Y - 0.55, -mh - 0.12, -mh + 0.1)

            # Corner guldasta pinnacle spire at the chamfered corner transition
            yield from _guldasta_spire(sx * (mh - CHAMFER_CUT), -mh, y0, PARAPET_Y - y0 + 3.4, r=0.36)

    face = list(cardinal_facade())
    for side in range(4):
        yield from rotate_y(face, side * 0.5 * pi)

    # 3. Four 45-degree Chamfered Diagonal Corner Facades (Baghdadi Octagon corners!)
    # Each diagonal face bridges (+mh - CHAMFER_CUT, -mh) to (+mh, -mh + CHAMFER_CUT)
    def diagonal_chamfer():
        # Distance from origin to diagonal face plane: d_diag = (2*mh - CHAMFER_CUT) / sqrt(2)
        d_diag = (2.0 * mh - CHAMFER_CUT) / np.sqrt(2.0)  # 27.435
        half_w = CHAMFER_CUT / np.sqrt(2.0)               # 4.384
        # Build canonical diagonal face at z = -d_diag, then rotate by +pi/4 + k*pi/2!
        yield 'marble_bright', block(-half_w, -half_w + 1.05, y0, PARAPET_Y, -d_diag, -d_diag + 3.2)
        yield 'marble_bright', block(half_w - 1.05, half_w, y0, PARAPET_Y, -d_diag, -d_diag + 3.2)
        yield 'marble', block(-half_w, half_w, y0, PARAPET_Y, -d_diag + 3.0, -d_diag + 7.5)
        y_mid = y0 + 10.2
        yield 'marble_bright', block(-half_w, half_w, y_mid - 0.55, y_mid + 0.45, -d_diag - 0.1, -d_diag + 3.2)
        yield from pointed_voussoir_arch(0.0, y0 + 5.2, -d_diag + 0.5, half_w - 1.0, 3.2, 0.45, 1.0, 7, axis='z', role='marble_bright')
        yield 'marble', block(-half_w + 1.0, half_w - 1.0, y0 + 8.4, y_mid - 0.5, -d_diag, -d_diag + 1.0)
        yield from pointed_voussoir_arch(0.0, y_mid + 4.8, -d_diag + 0.5, half_w - 1.0, 3.0, 0.45, 1.0, 7, axis='z', role='marble_bright')
        yield 'marble', block(-half_w + 1.0, half_w - 1.0, y_mid + 7.8, PARAPET_Y, -d_diag, -d_diag + 1.0)
        yield 'marble_bright', block(-half_w - 0.1, half_w + 0.1, PARAPET_Y - 0.6, PARAPET_Y + 0.4, -d_diag - 0.25, -d_diag + 5.0)

    diag = list(diagonal_chamfer())
    for k in range(4):
        yield from rotate_y(diag, (k + 0.5) * 0.5 * pi)

    # Flat marble roof terrace deck around the central octagonal drum opening (r_in = 9.4..22.2)
    for k in range(32):
        a0, a1 = k * tau / 32, (k + 1) * tau / 32
        # Clip outer radius cleanly inside chamfered octagon
        ca = abs(cos(0.5 * (a0 + a1)))
        sa = abs(sin(0.5 * (a0 + a1)))
        r_max = min(mh / max(ca, sa, 1e-6), (2.0 * mh - CHAMFER_CUT) / max(ca + sa, 1e-6)) - 0.6
        yield 'marble', ring_wedge(DRUM_R - 0.2, r_max, PARAPET_Y - 0.8, PARAPET_Y, a0, a1)


def _interior_cenotaph_hall_and_double_dome():
    """Octagonal inner cenotaph hall, pierced jali screen, twin cenotaphs, 4 roof chhatris & double-shell onion dome."""
    y0 = PLINTH_Y  # 6.6
    r_hall = 8.9

    # Octagonal inner hall perimeter piers & 8 interior pointed wall arches (y = 6.6..22.0)
    for k in range(8):
        ang = k * tau / 8
        a0 = ang - 0.08
        a1 = ang + 0.08
        yield 'marble', ring_wedge(r_hall, r_hall + 2.4, y0, 22.0, a0, a1)
        # Upper gallery recessed arches ringing the octagonal cenotaph chamber
        b0, b1 = ang + 0.08, ang + tau / 8 - 0.08
        yield 'marble_bright', ring_wedge(r_hall, r_hall + 1.6, 17.5, 22.0, b0, b1)
        yield 'pietra', ring_wedge(r_hall - 0.06, r_hall + 0.15, 21.3, 21.85, ang, ang + tau / 8)

    # Pierced Octagonal Marble JALI Lattice Screen encircling the twin cenotaphs (R = 4.6 m, y = 6.6..9.1)
    r_jali = 4.6
    for k in range(8):
        ang = k * tau / 8
        # Leave small ceremonial entrance gap on South/North (-Z, k=6)
        if k == 6:
            continue
        a0 = ang + 0.05
        a1 = ang + tau / 8 - 0.05
        # Lower solid dado + pierced lattice bars + top carved marble rail
        yield 'marble_bright', ring_wedge(r_jali - 0.16, r_jali + 0.16, y0, y0 + 0.45, a0, a1)
        yield 'marble_bright', ring_wedge(r_jali - 0.18, r_jali + 0.18, y0 + 2.15, y0 + 2.48, a0, a1)
        for m in range(5):
            ma0 = a0 + m * (a1 - a0) / 5 + 0.02
            ma1 = ma0 + 0.48 * (a1 - a0) / 5
            yield 'jali', ring_wedge(r_jali - 0.10, r_jali + 0.10, y0 + 0.45, y0 + 2.15, ma0, ma1)
        # Corner screen post finial
        yield 'marble_bright', cylinder_y(0.20, y0, y0 + 2.8, r_jali * cos(ang), r_jali * sin(ang), sections=8)

    # Twin Stepped White Marble & Pietra Dura CENOTAPHS inside the jali screen!
    # Mumtaz Mahal (centered at x=0, z=0)
    yield 'marble_bright', block(-1.05, 1.05, y0, y0 + 0.55, -1.65, 1.65)
    yield 'marble', block(-0.82, 0.82, y0 + 0.55, y0 + 1.35, -1.35, 1.35)
    yield 'pietra', block(-0.62, 0.62, y0 + 1.35, y0 + 1.65, -1.10, 1.10)
    # Shah Jahan (slightly taller and larger, directly to the west x = -2.1)
    yield 'marble_bright', block(-3.25, -1.25, y0, y0 + 0.68, -1.95, 1.95)
    yield 'marble', block(-3.00, -1.50, y0 + 0.68, y0 + 1.65, -1.62, 1.62)
    yield 'pietra', block(-2.78, -1.72, y0 + 1.65, y0 + 2.02, -1.35, 1.35)

    # INNER VAULTED MARBLE CENOTAPH DOME (y = 22.0..34.8, R = 8.9 m) — true double-shell inner ceiling!
    n_in_r, n_az = 10, 32
    phis = np.linspace(0.0, 0.465 * pi, n_in_r + 1)
    for j in range(n_in_r):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, yy0 = r_hall * cos(p0), 12.6 * sin(p0)
        r1, yy1 = r_hall * cos(p1), 12.6 * sin(p1)
        th = 0.78
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            role = 'marble_bright' if (i + j) % 2 == 0 else 'marble'
            yield role, dome_course_block(
                0.0, 22.0, 0.0,
                r0, yy0, r0 + th * cos(p0), yy0 + th * sin(p0),
                r1, yy1, r1 + th * cos(p1), yy1 + th * sin(p1),
                a0, a1,
            )
    yield 'pietra', cylinder_y(1.25, 34.3, 35.0, 0.0, 0.0, sections=16)

    # HIGH CYLINDRICAL MARBLE DOME DRUM (y = 27.6..38.8, R_in = 9.2, R_out = 10.1)
    # Clad in inlaid pietra-dura blind arches & golden-lotus collar band!
    for i in range(32):
        a0, a1 = i * tau / 32, (i + 1) * tau / 32
        yield 'marble_bright', ring_wedge(DRUM_R - 0.65, DRUM_R + 0.35, PARAPET_Y, DRUM_TOP_Y - 1.2, a0, a1)
        if i % 2 == 0:
            yield 'pietra', ring_wedge(DRUM_R + 0.30, DRUM_R + 0.42, PARAPET_Y + 1.8, DRUM_TOP_Y - 2.6,
                                       a0 + 0.03, a1 - 0.03)
        yield 'pietra', ring_wedge(DRUM_R - 0.55, DRUM_R + 0.48, DRUM_TOP_Y - 1.2, DRUM_TOP_Y - 0.55, a0, a1)
        yield 'marble_bright', ring_wedge(DRUM_R - 0.55, DRUM_R + 0.55, DRUM_TOP_Y - 0.55, DRUM_TOP_Y, a0, a1)

    # OUTER BULBOUS MAKRANA WHITE MARBLE ONION DOME (y = 38.8..60.8 m, R_max = 11.45 m!)
    # Leaves a soaring 25-metre acoustic hollow void above the inner cenotaph dome!
    n_out_r, n_az = 16, 36
    ts = np.linspace(0.0, 0.968, n_out_r + 1)
    dome_rise = 22.0
    for j in range(n_out_r):
        t0, t1 = float(ts[j]), float(ts[j + 1])
        r0, yy0 = _onion_dome_profile(t0, DRUM_R + 0.15, 11.45, dome_rise)
        r1, yy1 = _onion_dome_profile(t1, DRUM_R + 0.15, 11.45, dome_rise)
        th0 = 1.05 - 0.42 * t0
        th1 = 1.05 - 0.42 * t1
        for i in range(n_az):
            a0, a1 = i * tau / n_az, (i + 1) * tau / n_az
            role = 'marble_bright' if j % 2 == 0 else 'marble'
            yield role, dome_course_block(
                0.0, DRUM_TOP_Y, 0.0,
                max(0.35, r0 - th0), yy0, r0, yy0,
                max(0.35, r1 - th1), yy1, r1, yy1,
                a0, a1,
            )

    # Inverted Carved Marble Lotus Crown (Padmakosha) + Gleaming Golden Kalasha Finial (y = 59.8..70.5 m)
    r_top, y_top = _onion_dome_profile(float(ts[-1]), DRUM_R + 0.15, 11.45, dome_rise)
    y_lotus = DRUM_TOP_Y + y_top
    for i in range(16):
        a0, a1 = i * tau / 16, (i + 1) * tau / 16 - 0.04
        yield 'marble_bright', ring_wedge(0.35, r_top + 1.05, y_lotus - 1.1, y_lotus + 0.65, a0, a1, drop=-0.75)
    yield 'marble', cylinder_y(r_top + 0.35, y_lotus + 0.25, y_lotus + 1.55, 0.0, 0.0, sections=16, r_top=0.68)
    # Tall gilded bronze Mughal Kalasha finial (3 golden orbs + crescent + spear tip)
    fy = y_lotus + 1.55
    yield 'gold', cylinder_y(0.24, fy, fy + 8.6, 0.0, 0.0, sections=12, r_top=0.07)
    for dy, rb, rt, h in [
        (0.0, 0.72, 0.92, 0.75), (0.75, 0.92, 0.42, 0.75),
        (2.1, 0.68, 0.80, 0.55), (2.65, 0.80, 0.36, 0.55),
        (4.1, 0.54, 0.62, 0.45), (4.55, 0.62, 0.28, 0.45),
        (6.0, 0.42, 0.14, 0.75),
    ]:
        yield 'gold', cylinder_y(rb, fy + dy, fy + dy + h, 0.0, 0.0, sections=14, r_top=rt)

    # Four Symmetric Corner Roof Chhatri Kiosks framing the great central onion dome!
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield from _chhatri_kiosk(sx * 12.6, sz * 12.6, PARAPET_Y, 3.25, 5.4, 4.4)


def members():
    """Yield watertight (role, Trimesh) marble, red-sandstone & inlay members of the Taj Mahal."""
    yield from _red_sandstone_terrace_and_charbagh()
    yield from _white_marble_plinth_and_minarets()
    yield from _chamfered_mausoleum_body()
    yield from _interior_cenotaph_hall_and_double_dome()
