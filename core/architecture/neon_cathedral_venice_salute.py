"""Santa Maria della Salute (Venice, Baldassare Longhena, 1631-1687) — Baroque Octagon, Giant Volute Orecchioni & Twin Domes.

Venice's supreme Istrian-stone Baroque votive basilica rising beside the Grand Canal:
  - Grand stepped Istrian-stone canal quay & monumental ceremonial staircase
    descending into the Grand Canal waters.
  - Main Octagonal Rotunda with Palladian Corinthian temple-front entrance
    portico, vaulted octagonal ambulatory, and 6 radiating classical chapels.
  - Longhena's iconic **16 Giant Spiral Volute Buttresses (*Orecchioni*)**:
    paired coiled Baroque S-scroll stone buttresses with eye medallions
    sweeping from the outer octagon piers up to the drum, crowned by marble
    statues of prophets and saints.
  - Pierced 16-window white Istrian-marble drum, soaring hemispherical lead
    Great Dome with ribbed coffered interior, classical lantern & Virgin statue.
  - Secondary Choir Sanctuary behind with its **second smaller lead dome**
    flanked by **twin symmetrical Baroque Campanili bell towers**.
"""
from math import cos, pi, sin, sqrt, tan, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; Main Octagonal Dome centered at (0,0), Grand Canal entry toward -Z, Choir at +Z)
Y_WATER = 0.5
Y_QUAY = 1.4
Y_FLOOR = 2.8
Y_AMB_TOP = 16.5
Y_DRUM_BOT = 17.5
Y_DRUM_TOP = 31.8
Y_DOME_TOP = 46.2
Y_STATUE_TOP = 55.8

R_IN = 10.6         # Inner octagonal sanctuary apothem
R_OUT = 16.8        # Outer octagonal ambulatory apothem
OCT_SEC = 1.0 / cos(pi / 8.0)
OCT_TAN = tan(pi / 8.0)
CHOIR_Z = 24.8


def _spiral_volute_orecchione(r_in, r_out, y_bot, y_top, lateral_z=0.0):
    """Longhena's iconic coiled Baroque S-scroll stone volute buttress (*orecchione*) in local +X radial plane!"""
    # Main sweeping S-curve stone spine from outer cornice (r_out, y_bot) up to upper drum wall (r_in, y_top)!
    pts = []
    for j in range(15):
        t = j / 14.0
        # S-scroll curve: bows gracefully outward at base, curves smoothly inward at top!
        r = r_out * (1.0 - t) + r_in * t - 0.85 * sin(tau * t) * 0.45
        y = y_bot + (y_top - y_bot) * (t + 0.14 * sin(pi * t))
        pts.append((r, y, lateral_z))
    yield from rib_chain(pts, 1.05, 1.35, "marble_white", ref_normal=(0, 0, 1))
    # Gilded/carved outer scroll lip molding riding along top of S-scroll
    pts_top = [(r + 0.35, y + 0.48, lateral_z) for r, y, _ in pts]
    yield from rib_chain(pts_top, 0.72, 0.36, "travertine", ref_normal=(0, 0, 1))
    # Lower giant coiled spiral eye cylinder at outer foot of the orecchione (r_out - 0.6, y_bot + 1.6)!
    r_eye = 1.55
    eye_pts = [(r_out - 0.8 + r_eye * cos(a), y_bot + 1.7 + r_eye * sin(a), lateral_z) for a in np.linspace(0.0, 1.85 * pi, 14)]
    yield from rib_chain(eye_pts, 0.96, 0.55, "marble_white", ref_normal=(0, 0, 1))
    # Recessed dark eye boss medallion inside the spiral coil!
    yield "travertine", hexa(
        (r_out - 1.3, y_bot + 1.2, lateral_z - 0.62), (r_out - 0.3, y_bot + 1.2, lateral_z - 0.62),
        (r_out - 1.3, y_bot + 2.2, lateral_z - 0.62), (r_out - 0.3, y_bot + 2.2, lateral_z - 0.62),
        (r_out - 1.3, y_bot + 1.2, lateral_z + 0.62), (r_out - 0.3, y_bot + 1.2, lateral_z + 0.62),
        (r_out - 1.3, y_bot + 2.2, lateral_z + 0.62), (r_out - 0.3, y_bot + 2.2, lateral_z + 0.62),
    )
    # Upper tight spiral eye curl nestled against the drum!
    r_u = 0.85
    u_pts = [(r_in + 0.8 + r_u * cos(a), y_top - 0.9 + r_u * sin(a), lateral_z) for a in np.linspace(0.0, 1.75 * pi, 10)]
    yield from rib_chain(u_pts, 0.82, 0.44, "marble_white", ref_normal=(0, 0, 1))
    # Solid backing wedge masonry under the scroll curve
    yield "travertine", hexa(
        (r_in, y_bot, lateral_z - 0.42), (r_out - 1.2, y_bot, lateral_z - 0.42),
        (r_in, y_top - 1.2, lateral_z - 0.42), (r_in + 1.4, y_top - 1.2, lateral_z - 0.42),
        (r_in, y_bot, lateral_z + 0.42), (r_out - 1.2, y_bot, lateral_z + 0.42),
        (r_in, y_top - 1.2, lateral_z + 0.42), (r_in + 1.4, y_top - 1.2, lateral_z + 0.42),
    )


def _canal_quay_and_octagonal_rotunda():
    """Grand Canal water base, Istrian stone quay, ceremonial steps, main octagon, Palladian portico & chapels."""
    # Sparkling Venetian Grand Canal waters & Istrian stone quay embankment (Punta della Dogana!)
    yield "water", block(-32.0, 32.0, 0.0, Y_WATER, -32.0, 44.0)
    yield "travertine", block(-26.0, 26.0, Y_WATER - 0.1, Y_QUAY, -26.5, 41.0)
    # Monumental Octagonal Stepped Istrian-Marble Ceremonial Staircase rising from quay to Basilica floor!
    for s in range(6):
        y0 = Y_QUAY + s * ((Y_FLOOR - Y_QUAY) / 6.0)
        y1 = Y_QUAY + (s + 1) * ((Y_FLOOR - Y_QUAY) / 6.0)
        yield "marble_white", frustum(R_OUT * OCT_SEC + 4.4 - s * 0.55, R_OUT * OCT_SEC + 4.2 - s * 0.55, y0, y1, 0.0, 0.0, sections=8, phase=pi / 8.0)
    # Broad front Grand Canal ceremonial stair flight facing -Z
    for s in range(7):
        y0 = Y_QUAY + s * ((Y_FLOOR - Y_QUAY) / 7.0)
        y1 = Y_QUAY + (s + 1) * ((Y_FLOOR - Y_QUAY) / 7.0)
        yield "marble_white", block(-8.5, 8.5, y0, y1, -24.8 + s * 0.85, -18.0)

    # Radial Venetian Polychrome Marble Rosette Floor inside the Octagonal Sanctuary!
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        for ir in range(5):
            r0, r1 = 1.2 + ir * 2.9, 4.1 + ir * 2.9
            role = "marble_white" if (k + ir) % 2 == 0 else "marble_pink" if ir == 2 else "floor_dark"
            yield role, regular_ring_block(r0, r1, Y_FLOOR, Y_FLOOR + 0.14, a0, a1)
    yield "gold", frustum(1.3, 1.3, Y_FLOOR, Y_FLOOR + 0.18, 0.0, 0.0, sections=8, phase=pi / 8.0)

    # 8 Colossal Classical Corinthian Sanctuary Piers at inner octagon corners (r = R_IN * OCT_SEC)
    for k in range(8):
        ang = k * pi / 4.0 + pi / 8.0
        r_p = R_IN * OCT_SEC
        px, pz = r_p * cos(ang), r_p * sin(ang)
        yield "marble_white", frustum(1.85, 1.75, Y_FLOOR + 0.14, Y_AMB_TOP - 0.8, px, pz, sections=8, phase=pi / 8.0)
        # Giant attached Corinthian column standing on tall marble pedestal facing inward!
        in_x, in_z = px - 1.65 * cos(ang), pz - 1.65 * sin(ang)
        yield "travertine", block(in_x - 0.65, in_x + 0.65, Y_FLOOR + 0.14, Y_FLOOR + 2.8, in_z - 0.65, in_z + 0.65)
        yield "marble_white", cylinder(0.52, Y_FLOOR + 2.8, Y_AMB_TOP - 1.5, in_x, in_z, sections=10)
        yield "gold", frustum(0.55, 0.78, Y_AMB_TOP - 1.6, Y_AMB_TOP - 0.7, in_x, in_z, sections=8)
        yield "marble_white", frustum(2.15, 2.25, Y_AMB_TOP - 0.8, Y_AMB_TOP + 0.6, px, pz, sections=8, phase=pi / 8.0)

    # 8 Inner Sanctuary Triumphal Arches + Continuous Octagonal Ambulatory Vault & Roof Deck!
    half_in = R_IN * OCT_TAN
    half_out = R_OUT * OCT_TAN
    for face in range(8):
        ang = face * pi / 4.0

        def _face_local():
            # Built along +X radial axis
            # Inner sanctuary arch (r = R_IN)
            pts = [(R_IN, 10.6 + 5.2 * sin(pi * j / 12.0), -half_in + 2.0 * half_in * j / 12.0) for j in range(13)]
            yield from rib_chain(pts, 1.35, 1.15, "marble_white", ref_normal=(1, 0, 0))
            # Ambulatory flat vaulted roof slab & carved Istrian-marble balustrade (y = Y_AMB_TOP)
            yield "travertine", block(R_IN - 0.4, R_OUT + 0.8, Y_AMB_TOP, Y_AMB_TOP + 1.1, -half_out, half_out)
            yield "marble_white", block(R_OUT + 0.2, R_OUT + 1.15, Y_AMB_TOP + 0.5, Y_AMB_TOP + 1.45, -half_out - 0.3, half_out + 0.3)
            for jb in range(10):
                bz = -half_out + 0.6 + jb * ((2.0 * half_out - 1.2) / 9.0)
                yield "marble_white", cylinder(0.11, Y_AMB_TOP + 1.45, Y_AMB_TOP + 2.55, R_OUT + 0.85, bz, sections=6)
            yield "marble_white", block(R_OUT + 0.68, R_OUT + 1.04, Y_AMB_TOP + 2.52, Y_AMB_TOP + 2.78, -half_out, half_out)

            # Face 6 (-Z, ang=3*pi/2 -> Grand Canal Entrance!) gets Palladio/Longhena's Triumphal Temple Portico!
            # Face 2 (+Z, ang=pi/2 -> opens into Secondary Choir Sanctuary!)
            # Other 6 faces get Classical Temple-Front Radiating Chapels with paired Corinthian columns & pediments!
            if face == 2:
                # Open triumphal choir arch connecting main octagon to secondary choir rotunda!
                pass
            else:
                is_front = (face == 6)
                r_fac = R_OUT + (2.6 if is_front else 1.4)
                hw_f = 5.4 if is_front else 4.2
                # Chapel / Portico side cheek walls & recessed facade wall
                yield "marble_white", block(R_OUT - 0.4, r_fac - 0.6, Y_FLOOR, Y_AMB_TOP + 0.5, -hw_f - 0.8, -hw_f + 0.2)
                yield "marble_white", block(R_OUT - 0.4, r_fac - 0.6, Y_FLOOR, Y_AMB_TOP + 0.5, hw_f - 0.2, hw_f + 0.8)
                yield "travertine", block(R_OUT - 0.5, R_OUT + 0.4, Y_FLOOR, Y_AMB_TOP + 0.5, -half_out, half_out)
                if is_front:
                    # Monumental Grand Canal Bronze Triumphal Portal + 4 Giant Freestanding Corinthian Portico Columns!
                    yield "bronze", block(R_OUT + 0.1, R_OUT + 0.7, Y_FLOOR, 10.6, -2.6, 2.6)
                    for cz_c in (-4.8, -2.6, 2.6, 4.8):
                        yield "marble_white", block(r_fac - 0.65, r_fac + 0.65, Y_FLOOR, Y_FLOOR + 2.2, cz_c - 0.65, cz_c + 0.65)
                        yield "marble_white", cylinder(0.46, Y_FLOOR + 2.2, Y_AMB_TOP - 1.2, r_fac, cz_c, sections=10)
                        yield "carving", frustum(0.48, 0.68, Y_AMB_TOP - 1.3, Y_AMB_TOP - 0.4, r_fac, cz_c, sections=8)
                else:
                    # Classical temple-front radiating chapel with paired columns & lunette Thermal (Diocletian) window!
                    for cz_c in (-3.6, -2.5, 2.5, 3.6):
                        yield "marble_white", cylinder(0.32, Y_FLOOR + 0.8, Y_AMB_TOP - 1.0, r_fac, cz_c, sections=8)
                    yield "glass_gold" if face % 2 == 0 else "glass_blue", block(R_OUT + 0.3, R_OUT + 0.55, 8.5, 13.6, -2.1, 2.1)
                # Classical Triangular Temple Pediment & Crowning Istrian-Marble Saint Statues!
                yield "marble_white", block(r_fac - 0.9, r_fac + 0.75, Y_AMB_TOP - 0.4, Y_AMB_TOP + 0.85, -hw_f - 0.8, hw_f + 0.8)
                for j in range(5):
                    t0, t1 = j / 5.0, (j + 1) / 5.0
                    w0, w1 = (hw_f + 0.6) * (1.0 - t0), max(0.25, (hw_f + 0.6) * (1.0 - t1))
                    ya, yb = Y_AMB_TOP + 0.85 + t0 * (4.2 if is_front else 3.2), Y_AMB_TOP + 0.85 + t1 * (4.2 if is_front else 3.2)
                    yield "marble_white", hexa(
                        (r_fac - 0.7, ya, -w0), (r_fac + 0.6, ya, -w0),
                        (r_fac - 0.7, yb, -w1), (r_fac + 0.6, yb, -w1),
                        (r_fac - 0.7, ya, w0), (r_fac + 0.6, ya, w0),
                        (r_fac - 0.7, yb, w1), (r_fac + 0.6, yb, w1),
                    )
                # 3 Classical Roofline Statues crowning the triangular pediment apex & eaves!
                y_apex = Y_AMB_TOP + 0.85 + (4.2 if is_front else 3.2)
                yield "marble_white", cylinder(0.32, y_apex, y_apex + 2.4, r_fac, 0.0, sections=6)
                for sz_s in (-1.0, 1.0):
                    yield "marble_white", cylinder(0.26, Y_AMB_TOP + 0.85, Y_AMB_TOP + 2.8, r_fac, sz_s * (hw_f + 0.4), sections=6)

            # LONGHENA'S ICONIC PAIRED GIANT SPIRAL VOLUTE *ORECCHIONI* BUTTRESSES (2 per octagon face = 16 total!)
            # Placed symmetrically at each octagon corner boundary leaping from outer ambulatory cornice up to the drum!
            for lat_z in (-half_in * 0.78, half_in * 0.78):
                yield from _spiral_volute_orecchione(R_IN + 0.6, R_OUT - 0.1, Y_AMB_TOP + 1.0, Y_DRUM_TOP - 4.2, lateral_z=lat_z)
                # Sculpted Marble Prophet Statue standing proudly atop the outer scroll eye of every Orecchione!
                yield "marble_white", cylinder(0.30, Y_AMB_TOP + 4.3, Y_AMB_TOP + 6.9, R_OUT - 0.75, lat_z, sections=8)
                yield "marble_white", frustum(0.36, 0.15, Y_AMB_TOP + 6.8, Y_AMB_TOP + 7.5, R_OUT - 0.75, lat_z, sections=6)

        yield from rot_y(_face_local(), -ang)


def _great_dome_and_secondary_choir():
    """Pierced 16-window white drum, soaring ribbed lead Great Dome + Lantern, and Secondary Choir Dome & Twin Campanili!"""
    # 1. TALL PIERCED 16-WINDOW WHITE ISTRIAN-MARBLE DRUM (y = Y_DRUM_BOT..Y_DRUM_TOP)
    r_d_in = R_IN - 0.2
    r_d_out = R_IN + 1.15
    n_w = 16
    for k in range(n_w):
        a0, a1 = k * tau / n_w, (k + 1) * tau / n_w
        ca, sa = cos(a0), sin(a0)
        # Lower drum pedestal & upper cornice entablature
        yield "marble_white", regular_ring_block(r_d_in, r_d_out, Y_DRUM_BOT, Y_DRUM_BOT + 3.2, a0, a1)
        yield "marble_white", regular_ring_block(r_d_in - 0.2, r_d_out + 0.55, Y_DRUM_TOP - 2.2, Y_DRUM_TOP + 0.4, a0, a1)
        # Paired classical pilasters between the 16 tall arched drum windows!
        yield "marble_white", regular_ring_block(r_d_in, r_d_out + 0.22, Y_DRUM_BOT + 3.2, Y_DRUM_TOP - 2.0, a0 - 0.055, a0 + 0.055)
        yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(
            r_d_in + 0.45, r_d_in + 0.70, Y_DRUM_BOT + 3.4, Y_DRUM_TOP - 2.4, a0 + 0.058, a1 - 0.058
        )

    # 2. SOARING DOUBLE-SHELL HEMISPHERICAL GREAT DOME (y = 31.8..46.2 m, lead outer + white coffered inner!)
    n_seg = 24
    n_r = 10
    for k in range(n_seg):
        a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(n_r):
            t0, t1 = ir / n_r, (ir + 1) / n_r
            # Outer tall bulbous-hemispherical Venetian lead dome
            ro0 = 2.6 + (r_d_out - 2.6) * cos(0.48 * pi * t0)
            ro1 = 2.6 + (r_d_out - 2.6) * cos(0.48 * pi * t1)
            yo0 = Y_DRUM_TOP + (Y_DOME_TOP - Y_DRUM_TOP) * sin(0.48 * pi * t0)
            yo1 = Y_DRUM_TOP + (Y_DOME_TOP - Y_DRUM_TOP) * sin(0.48 * pi * t1)
            yield "lead", hexa(
                ((ro0 - 0.35) * c0, yo0, (ro0 - 0.35) * s0), (ro0 * c0, yo0, ro0 * s0),
                ((ro1 - 0.35) * c0, yo1, (ro1 - 0.35) * s0), (ro1 * c0, yo1, ro1 * s0),
                ((ro0 - 0.35) * c1, yo0, (ro0 - 0.35) * s1), (ro0 * c1, yo0, ro0 * s1),
                ((ro1 - 0.35) * c1, yo1, (ro1 - 0.35) * s1), (ro1 * c1, yo1, ro1 * s1),
            )
            # Inner white & gold coffered masonry dome shell
            ri0 = 2.2 + (r_d_in - 2.2) * cos(0.5 * pi * t0)
            ri1 = 2.2 + (r_d_in - 2.2) * cos(0.5 * pi * t1)
            yi0 = Y_DRUM_TOP + (Y_DOME_TOP - 2.2 - Y_DRUM_TOP) * sin(0.5 * pi * t0)
            yi1 = Y_DRUM_TOP + (Y_DOME_TOP - 2.2 - Y_DRUM_TOP) * sin(0.5 * pi * t1)
            yield "gold" if (ir % 2 == 1 and k % 2 == 0) else "marble_white", hexa(
                (ri0 * c0, yi0, ri0 * s0), ((ri0 + 0.42) * c0, yi0, (ri0 + 0.42) * s0),
                (ri1 * c0, yi1, ri1 * s0), ((ri1 + 0.42) * c0, yi1, (ri1 + 0.42) * s0),
                (ri0 * c1, yi0, ri0 * s1), ((ri0 + 0.42) * c1, yi0, (ri0 + 0.42) * s1),
                (ri1 * c1, yi1, ri1 * s1), ((ri1 + 0.42) * c1, yi1, (ri1 + 0.42) * s1),
            )
        # Raised white Istrian-marble exterior meridian rib
        if k % 2 == 0:
            pts = [((2.7 + (r_d_out - 2.5) * cos(0.48 * pi * t)) * c0, Y_DRUM_TOP + (Y_DOME_TOP - Y_DRUM_TOP) * sin(0.48 * pi * t), (2.7 + (r_d_out - 2.5) * cos(0.48 * pi * t)) * s0) for t in np.linspace(0.0, 1.0, 10)]
            yield from rib_chain(pts, 0.24, 0.24, "marble_white")

    # Classical Marble Lantern & Crowning Virgin Mary Statue (y = 46.0..55.8 m!)
    yl0, yl1 = Y_DOME_TOP - 0.2, Y_DOME_TOP + 5.8
    yield "marble_white", frustum(3.0, 2.85, yl0, yl0 + 0.85, 0.0, 0.0, sections=12)
    for k in range(8):
        a = k * tau / 8.0
        yield "marble_white", cylinder(0.22, yl0 + 0.8, yl1, 2.45 * cos(a), 2.45 * sin(a), sections=8)
    yield "glass_gold", frustum(2.1, 2.1, yl0 + 1.0, yl1 - 0.4, 0.0, 0.0, sections=8)
    yield "marble_white", frustum(2.85, 0.35, yl1, yl1 + 2.8, 0.0, 0.0, sections=12)
    yield "gold", cylinder(0.32, yl1 + 2.7, Y_STATUE_TOP, 0.0, 0.0, sections=8)

    # 3. SECONDARY CHOIR SANCTUARY DOME (z = CHOIR_Z = +24.8) & TWIN BAROQUE CAMPANILI BELL TOWERS!
    cz = CHOIR_Z
    # Choir block & semicircular side apses
    yield "marble_white", block(-9.2, 9.2, Y_FLOOR, Y_AMB_TOP + 0.8, 16.5, cz + 9.2)
    for sx in (-1.0, 1.0):
        yield "marble_white", frustum(5.4, 5.2, Y_FLOOR, Y_AMB_TOP, sx * 9.2, cz, sections=12)
        yield "terracotta", frustum(5.6, 0.6, Y_AMB_TOP, Y_AMB_TOP + 3.2, sx * 9.2, cz, sections=12)
    # Smaller Second Sanctuary Drum & Lead Dome (y = 17.5..35.5 m!)
    r_c = 6.2
    yield "marble_white", frustum(r_c + 0.4, r_c + 0.3, Y_AMB_TOP + 0.6, 25.5, 0.0, cz, sections=16)
    for k in range(16):
        a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(6):
            t0, t1 = ir / 6.0, (ir + 1) / 6.0
            r0, r1 = 1.4 + (r_c - 1.4) * cos(0.48 * pi * t0), 1.4 + (r_c - 1.4) * cos(0.48 * pi * t1)
            y0, y1 = 25.5 + 8.4 * sin(0.48 * pi * t0), 25.5 + 8.4 * sin(0.48 * pi * t1)
            yield "lead", hexa(
                ((r0 - 0.25) * c0, y0, cz + (r0 - 0.25) * s0), (r0 * c0, y0, cz + r0 * s0),
                ((r1 - 0.25) * c0, y1, cz + (r1 - 0.25) * s0), (r1 * c0, y1, cz + r1 * s0),
                ((r0 - 0.25) * c1, y0, cz + (r0 - 0.25) * s1), (r0 * c1, y0, cz + r0 * s1),
                ((r1 - 0.25) * c1, y1, cz + (r1 - 0.25) * s1), (r1 * c1, y1, cz + r1 * s1),
            )
    yield "marble_white", frustum(1.65, 1.55, 33.8, 37.2, 0.0, cz, sections=8)
    yield "marble_white", frustum(1.6, 0.2, 37.2, 39.4, 0.0, cz, sections=8)
    yield "gold", cylinder(0.14, 39.3, 41.2, 0.0, cz, sections=6)

    # TWIN SYMMETRICAL VENETIAN BAROQUE CAMPANILI flanking the rear choir at (±11.2, cz + 8.6)!
    for sx in (-1.0, 1.0):
        tx, tz = sx * 11.2, cz + 8.4
        yield "travertine", block(tx - 2.2, tx + 2.2, Y_FLOOR, 27.5, tz - 2.2, tz + 2.2)
        yield "marble_white", block(tx - 2.5, tx + 2.5, 27.2, 28.2, tz - 2.5, tz + 2.5)
        # Open arched belfry lantern & lead onion cupola (y = 28.2..39.0 m)
        for dx in (-1.75, 1.75):
            for dz in (-1.75, 1.75):
                yield "marble_white", block(tx + dx - 0.45, tx + dx + 0.45, 28.2, 34.0, tz + dz - 0.45, tz + dz + 0.45)
        yield "bronze", frustum(0.75, 0.32, 29.8, 32.2, tx, tz, sections=8)
        yield "marble_white", block(tx - 2.4, tx + 2.4, 33.8, 34.8, tz - 2.4, tz + 2.4)
        yield "lead", frustum(2.1, 0.22, 34.8, 38.8, tx, tz, sections=10)
        yield "gold", cylinder(0.10, 38.7, 40.6, tx, tz, sections=6)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Santa Maria della Salute, Venice."""
    yield from _canal_quay_and_octagonal_rotunda()
    yield from _great_dome_and_secondary_choir()
