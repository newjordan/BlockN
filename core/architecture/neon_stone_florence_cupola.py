"""Brunelleschi's Octagonal Double-Shell Ribbed Cupola (Santa Maria del Fiore, Florence, 1420-1436 CE).

Y-up, metres. Centered on the octagonal crossing altar (0, 0).
West nave bay extends along -X; three polygonal radiating tribunes on East (+X),
North (-Z), and South (+Z); four diagonal Renaissance dead tribunes (tribune morte);
8-oculus Tuscan polychrome drum; double-shell pointed fifth-arc octagonal brick dome
with inter-shell ribs & walkways; and Brunelleschi's flying-buttress marble lantern.
"""
from math import cos, pi, sin, sqrt, tan, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    pointed_voussoir_arch,
    ring_wedge,
    rotate_y,
    voussoir_arch,
)

DRUM_Y0 = 33.0
DRUM_TOP_Y = 48.0
DOME_TOP_Y = 82.5
LANTERN_TOP_Y = 104.5
APOTHEM_IN = 20.4
APOTHEM_OUT = 24.4
SPLAY = tan(pi / 8)  # half-width of octagonal face per unit apothem (~0.41421)


def _oct_panel(r_in0, y0, r_out0, r_in1, y1, r_out1, s0, s1):
    """Single watertight octagonal-face masonry slab on canonical +Z face (s in [-1, +1] across face width)."""
    # At vertical parameter v in [0, 1]: apothem goes linearly from r0 to r1;
    # horizontal X spans [s0, s1] * (r * SPLAY).
    r_in = r_in0 + (r_in1 - r_in0) * _V
    r_out = r_out0 + (r_out1 - r_out0) * _V
    r = r_in + (r_out - r_in) * _U
    s = s0 + (s1 - s0) * _W
    x = s * r * SPLAY
    y = y0 + (y1 - y0) * _V
    z = r
    return hex_solid(np.column_stack((x, y, z)))


def quinto_acuto_profile(t, r_base, r_top, rise):
    """Exact pointed fifth-arc (quinto acuto) vertical dome curve for t in [0, 1]."""
    # Center shifted across the octagon by 0.60 * (2*r_base); circular arc from r_base to r_top
    # Smoothly blended pointed ogival curve matching Brunelleschi's 1:5 pointed profile!
    a_max = 0.425 * pi
    ang = t * a_max
    # Circular arc centered at x = -0.60 * r_base with radius R_arc = 1.60 * r_base
    r_arc = 1.60 * r_base
    r_raw = r_arc * cos(ang) - 0.60 * r_base
    r_end = r_arc * cos(a_max) - 0.60 * r_base
    # Normalize cleanly so t=0 -> r_base and t=1 -> r_top
    frac = (r_raw - r_end) / (r_base - r_end)
    r = r_top + (r_base - r_top) * frac
    y = rise * (sin(ang) / sin(a_max))
    return r, y


def _crossing_and_tribunes():
    """Octagonal crossing piers, polychrome marble floor, 3 radiating tribunes, 4 dead tribunes & West nave stub."""
    # Broad stepped marble platform & polychrome crossing floor
    yield 'marble', cylinder_y(44.5, -1.6, 0.0, 0.0, 0.0, sections=8)
    yield 'marble', block(-48.0, 0.0, -1.6, 0.0, -21.0, 21.0)
    # Central octagonal marble choir enclosure (coro) & high altar directly beneath the cupola!
    for k in range(8):
        a0, a1 = k * tau / 8 + pi / 8, (k + 1) * tau / 8 + pi / 8
        if k == 3:
            continue  # West entry gap facing nave
        yield 'marble_bright', ring_wedge(9.4, 10.2, 0.0, 2.2, a0, a1)
        yield 'prato_green', ring_wedge(9.32, 10.28, 2.2, 2.55, a0, a1)
    yield 'marble_bright', block(-1.8, 1.8, 0.0, 0.65, -2.8, 2.8)
    yield 'pink_marble', block(-1.2, 1.2, 0.65, 1.85, -2.0, 2.0)
    yield 'gold', block(-1.35, 1.35, 1.85, 2.05, -2.15, 2.15)

    # 8 Colossal Octagonal Crossing Piers & Tuscan Polychrome Marble Lower Drum Wall (y = 0..33.0)
    # Four cardinal faces (0:+Z, 2:+X, 4:-Z, 6:-X) open via soaring pointed Gothic crossing arches!
    # Four diagonal faces (1, 3, 5, 7) are solid massive piers with recessed Tuscan marble paneling!
    for face in range(8):
        ang = face * pi / 4
        is_cardinal = (face % 2 == 0)

        def one_lower_face():
            # Massive flanking corner pier columns on both ends of every octagonal face
            for s0, s1 in ((-1.0, -0.68), (0.68, 1.0)):
                for c in range(10):
                    ya = c * (DRUM_Y0 / 10)
                    yb = (c + 1) * (DRUM_Y0 / 10)
                    yield 'marble' if c % 3 != 1 else 'prato_green', _oct_panel(
                        APOTHEM_IN, ya, APOTHEM_OUT, APOTHEM_IN, yb, APOTHEM_OUT, s0, s1
                    )
            if is_cardinal:
                # Soaring pointed crossing arch spanning open across the cardinal bay (y = 18..31.5)
                half_w = 0.68 * APOTHEM_IN * SPLAY
                yield from pointed_voussoir_arch(
                    0.0, 17.5, 0.5 * (APOTHEM_IN + APOTHEM_OUT),
                    half_w, 12.2, 1.5, APOTHEM_OUT - APOTHEM_IN, 9,
                    axis='z', role='pietra_serena', keystone_role='marble_bright'
                )
                # Spandrel wall above crossing arch up to drum cornice y = 33.0
                yield 'marble', _oct_panel(APOTHEM_IN, 29.5, APOTHEM_OUT, APOTHEM_IN, DRUM_Y0, APOTHEM_OUT, -0.70, 0.70)
            else:
                # Diagonal solid pier wall with recessed polychrome Carrara/Prato/Pink marble panels
                for c in range(10):
                    ya = c * (DRUM_Y0 / 10)
                    yb = (c + 1) * (DRUM_Y0 / 10)
                    r_in = 'marble' if c % 2 == 0 else 'pietra_serena'
                    yield r_in, _oct_panel(APOTHEM_IN, ya, APOTHEM_OUT - 0.4, APOTHEM_IN, yb, APOTHEM_OUT - 0.4, -0.68, 0.68)
                    r_ext = 'prato_green' if c in (0, 4, 8) else ('pink_marble' if c in (2, 6) else 'marble_bright')
                    yield r_ext, _oct_panel(APOTHEM_OUT - 0.4, ya, APOTHEM_OUT, APOTHEM_OUT - 0.4, yb, APOTHEM_OUT, -0.68, 0.68)
            # Continuous interior marble walkway gallery cornice (ballatoio interno) at y = 32.0..33.4
            yield 'pietra_serena', _oct_panel(APOTHEM_IN - 1.35, 31.8, APOTHEM_IN + 0.2,
                                              APOTHEM_IN - 1.35, 32.6, APOTHEM_IN + 0.2, -1.0, 1.0)
            yield 'marble_bright', _oct_panel(APOTHEM_IN - 1.35, 32.6, APOTHEM_IN - 1.05,
                                              APOTHEM_IN - 1.35, 33.8, APOTHEM_IN - 1.05, -1.0, 1.0)

        yield from rotate_y(one_lower_face(), ang)

    # Three Polygonal Radiating Tribune Apses (South +Z, East +X, North -Z — angles 0, +pi/2, pi)
    def one_tribune():
        # Centered at (0, 0, +24.4), projecting outward in +Z with 5 faceted radiating chapels!
        cz = APOTHEM_OUT - 1.2
        r_tr = 15.2
        y_tr_wall = 24.5
        y_tr_crown = 33.5
        # 5 radial apse facets spanning [-0.5*pi, +0.5*pi] around +Z (angles 0..pi in XZ)
        n_f = 5
        for k in range(n_f):
            a0 = k * (pi / n_f)
            a1 = (k + 1) * (pi / n_f)
            am = 0.5 * (a0 + a1)
            # Pier pilasters flanking each apse facet
            for pa0, pa1 in ((a0, a0 + 0.08), (a1 - 0.08, a1)):
                yield 'marble_bright', ring_wedge(r_tr - 1.4, r_tr + 0.4, 0.0, y_tr_wall, pa0, pa1, cz=cz)
                yield 'prato_green', ring_wedge(r_tr + 0.25, r_tr + 0.52, 0.0, y_tr_wall, pa0 + 0.02, pa1 - 0.02, cz=cz)
            # Facet wall pierced by tall pointed Gothic lancet window
            wa0, wa1 = a0 + 0.08, a1 - 0.08
            wm0, wm1 = am - 0.09, am + 0.09
            yield 'marble', ring_wedge(r_tr - 1.2, r_tr, 0.0, 9.0, wa0, wa1, cz=cz)
            yield 'marble', ring_wedge(r_tr - 1.2, r_tr, 9.0, 19.5, wa0, wm0, cz=cz)
            yield 'marble', ring_wedge(r_tr - 1.2, r_tr, 9.0, 19.5, wm1, wa1, cz=cz)
            yield 'marble_bright', ring_wedge(r_tr - 1.2, r_tr + 0.2, 19.5, y_tr_wall, wa0, wa1, cz=cz)
            yield 'prato_green', ring_wedge(r_tr - 0.1, r_tr + 0.35, 22.8, 24.2, wa0, wa1, cz=cz)
            # Terracotta pitched polygonal half-dome roof over the tribune (y = 24.5..33.5)
            for step in range(6):
                t0, t1 = step / 6.0, (step + 1) / 6.0
                r0 = r_tr * (1.0 - 0.85 * t0)
                r1 = r_tr * (1.0 - 0.85 * t1)
                ya = y_tr_wall + (y_tr_crown - y_tr_wall) * t0
                yb = y_tr_wall + (y_tr_crown - y_tr_wall) * t1
                yield 'terracotta', ring_wedge(max(0.8, r1), r0 + 0.5, ya, yb, a0, a1, cz=cz)
                yield 'marble_bright', ring_wedge(max(0.8, r1), r0 + 0.65, ya, yb, a0 - 0.025, a0 + 0.025, cz=cz)
            # Lower projecting radiating chapel skirt (y = 0..13.5)
            yield 'marble', ring_wedge(r_tr, r_tr + 3.2, 0.0, 12.2, a0 + 0.04, a1 - 0.04, cz=cz)
            yield 'prato_green', ring_wedge(r_tr + 3.05, r_tr + 3.32, 1.5, 11.5, a0 + 0.06, a1 - 0.06, cz=cz)
            yield 'terracotta', ring_wedge(r_tr, r_tr + 3.45, 12.2, 13.6, a0 + 0.02, a1 - 0.02, cz=cz, drop=-1.1)

    trib = list(one_tribune())
    for ang in (0.0, -0.5 * pi, pi):
        yield from rotate_y(trib, ang)

    # Four Diagonal Renaissance "Dead Tribunes" (Tribune Morte) tucked between the crossing piers!
    def one_dead_tribune():
        # Placed at diagonal (0, 0, APOTHEM_OUT + 1.0), rotated to 45, 135, 225, 315 deg!
        cz = APOTHEM_OUT + 0.4
        r_dt = 5.4
        y0 = 16.5
        y1 = 28.5
        # Solid drum podium + semicircular Renaissance exedra with paired Corinthian half-columns & shell niches
        for i in range(8):
            a0 = i * (pi / 8)
            a1 = (i + 1) * (pi / 8)
            yield 'marble', ring_wedge(r_dt - 1.2, r_dt, 0.0, y0, a0, a1, cz=cz)
            yield 'prato_green' if i % 2 == 0 else 'pink_marble', ring_wedge(r_dt - 0.8, r_dt, y0, y1, a0, a1, cz=cz)
            yield 'marble_bright', ring_wedge(r_dt - 0.9, r_dt + 0.65, y1, y1 + 1.1, a0, a1, cz=cz)
            # Paired Renaissance half-columns between niches
            px, pz = (r_dt + 0.22) * cos(a0), cz + (r_dt + 0.22) * sin(a0)
            yield 'marble_bright', cylinder_y(0.32, y0 + 0.6, y1, px, pz, sections=10)
            # Semicircular terracotta/lead conical cap roof (y = 29.6..33.8)
            for s in range(4):
                r_a = r_dt * (1.0 - s * 0.22)
                r_b = r_dt * (1.0 - (s + 1) * 0.22)
                yield 'terracotta', ring_wedge(max(0.4, r_b), r_a + 0.3, y1 + 1.1 + s * 0.95, y1 + 2.05 + s * 0.95, a0, a1, cz=cz)

    dtrib = list(one_dead_tribune())
    for k in range(4):
        yield from rotate_y(dtrib, (k + 0.5) * 0.5 * pi)

    # West Gothic Nave Crossing Stub (x = -46..-24, z = -19..+19) anchoring the basilica silhouette!
    for sz in (-1, 1):
        # Outer aisle walls & high clerestory walls
        za, zb = (17.5, 19.2) if sz > 0 else (-19.2, -17.5)
        yield 'marble', block(-46.0, -22.5, 0.0, 17.0, za, zb)
        yield 'prato_green', block(-46.0, -22.5, 14.8, 16.4, za - 0.1 * sz, zb + 0.1 * sz)
        # Inner nave piers & high clerestory walls (z = ±9.6)
        cz_n = sz * 9.6
        for px in (-44.0, -34.0, -24.5):
            yield 'pietra_serena', block(px - 1.1, px + 1.1, 0.0, 19.5, cz_n - 1.1, cz_n + 1.1)
        for cx in (-39.0, -29.2):
            yield from pointed_voussoir_arch(cx, 13.5, cz_n, 4.0, 5.2, 1.1, 1.8, 7, axis='z', role='pietra_serena')
        yield 'marble', block(-46.0, -23.0, 19.5, 31.0, cz_n - 0.9, cz_n + 0.9)
        # Side aisle terracotta lean-to roof
        ya_lo, ya_hi = 16.8, 21.8
        z_lo, z_hi = (10.5, 19.6) if sz > 0 else (-19.6, -10.5)
        y_slope = (ya_hi + (ya_lo - ya_hi) * _W) if sz > 0 else (ya_lo + (ya_hi - ya_lo) * _W)
        yield 'terracotta', hex_solid(np.column_stack((-46.0 + 23.0 * _U, y_slope + 0.65 * _V, z_lo + (z_hi - z_lo) * _W)))
    # Pitched terracotta nave roof (z = -10.5..+10.5, y = 31.0..37.2)
    for sz in (-1, 1):
        z0, z1 = (0.0, 10.8) if sz > 0 else (-10.8, 0.0)
        y_r = (37.2 - 6.2 * _W) if sz > 0 else (31.0 + 6.2 * _W)
        yield 'terracotta', hex_solid(np.column_stack((-46.2 + 23.8 * _U, y_r + 0.7 * _V, z0 + (z1 - z0) * _W)))
    # West gable end wall closing nave stub neatly
    yield 'marble', block(-46.4, -45.2, 0.0, 31.2, -19.2, 19.2)


def _octagonal_oculus_drum():
    """Octagonal Tuscan polychrome drum (y = 33.0..48.0) pierced by 8 colossal circular oculi windows!"""
    y0, y1 = DRUM_Y0, DRUM_TOP_Y
    y_oc = 0.5 * (y0 + y1) + 0.3  # 40.8 m
    r_oc = 2.75

    def one_drum_face():
        # Split octagonal face into 7 vertical strips x 7 horizontal strips, carving out the circular oculus r < r_oc!
        n_s, n_y = 9, 7
        ss = np.linspace(-1.0, 1.0, n_s + 1)
        ys = np.linspace(y0, y1, n_y + 1)
        for iy in range(n_y):
            ya, yb = float(ys[iy]), float(ys[iy + 1])
            ym = 0.5 * (ya + yb)
            for ix in range(n_s):
                s0, s1 = float(ss[ix]), float(ss[ix + 1])
                sm = 0.5 * (s0 + s1)
                xm = sm * APOTHEM_OUT * SPLAY
                if sqrt(xm * xm + (ym - y_oc) ** 2) < r_oc + 0.35:
                    continue  # leave colossal circular oculus window open!
                # Interior masonry + Tuscan exterior polychrome marble paneling
                yield 'pietra_serena' if iy == 0 else 'marble', _oct_panel(
                    APOTHEM_IN, ya, APOTHEM_OUT - 0.35, APOTHEM_IN, yb, APOTHEM_OUT - 0.35, s0, s1
                )
                is_frame = (ix in (0, n_s - 1)) or (iy in (0, n_y - 1))
                role_ext = 'prato_green' if is_frame else ('pink_marble' if (ix + iy) % 3 == 0 else 'marble_bright')
                yield role_ext, _oct_panel(
                    APOTHEM_OUT - 0.35, ya, APOTHEM_OUT, APOTHEM_OUT - 0.35, yb, APOTHEM_OUT, s0, s1
                )

        # Molded circular white-and-green marble oculus ring framing the open round window!
        n_ring = 16
        for k in range(n_ring):
            a0, a1 = k * tau / n_ring, (k + 1) * tau / n_ring
            r_rad = r_oc + 0.95 * _U
            ang = a0 + (a1 - a0) * _V
            z_d = (APOTHEM_IN - 0.15) + (APOTHEM_OUT - APOTHEM_IN + 0.55) * _W
            verts = np.column_stack((r_rad * np.cos(ang), y_oc + r_rad * np.sin(ang), z_d))
            yield 'marble_bright' if k % 2 == 0 else 'prato_green', hex_solid(verts)

        # Projecting upper drum cornice & classic Tuscan arcade gallery (ballatoio) at y = 47.0..48.8
        yield 'marble_bright', _oct_panel(APOTHEM_IN - 0.3, y1 - 1.1, APOTHEM_OUT + 1.15,
                                          APOTHEM_IN - 0.3, y1, APOTHEM_OUT + 1.15, -1.0, 1.0)
        yield 'prato_green', _oct_panel(APOTHEM_OUT + 0.85, y1 - 0.8, APOTHEM_OUT + 1.25,
                                        APOTHEM_OUT + 0.85, y1 - 0.25, APOTHEM_OUT + 1.25, -1.0, 1.0)

    face = list(one_drum_face())
    for k in range(8):
        yield from rotate_y(face, k * pi / 4)


def double_shell_octagonal_cupola():
    """Brunelleschi's double-shell pointed fifth-arc octagonal cupola with 8 white marble corner ribs,
    16 intermediate masonry spurs, and 3 concentric inter-shell staircase walkways!"""
    y0 = DRUM_TOP_Y
    rise = DOME_TOP_Y - y0  # 34.5 m
    n_courses = 16
    ts = np.linspace(0.0, 1.0, n_courses + 1)

    def one_octant():
        for j in range(n_courses):
            t0, t1 = float(ts[j]), float(ts[j + 1])
            # Inner structural herringbone brick shell (tapers from 1.45 m thick at base to 0.90 m at crown)
            ri0, yi0 = quinto_acuto_profile(t0, APOTHEM_IN, 3.1, rise)
            ri1, yi1 = quinto_acuto_profile(t1, APOTHEM_IN, 3.1, rise)
            th_in0 = 1.45 - 0.55 * t0
            th_in1 = 1.45 - 0.55 * t1

            # Outer terracotta-clad weather shell separated by a dramatic 1.8..1.2 m walkable hollow cavity!
            ro0, yo0 = quinto_acuto_profile(t0, APOTHEM_OUT + 0.5, 5.4, rise)
            ro1, yo1 = quinto_acuto_profile(t1, APOTHEM_OUT + 0.5, 5.4, rise)
            th_out0 = 0.75 - 0.22 * t0
            th_out1 = 0.75 - 0.22 * t1

            # Subdivide each octagonal face into 6 masonry panels so terracotta tiles & brick ribs show crisp joints!
            n_sub = 6
            for k in range(n_sub):
                s0 = -1.0 + k * (2.0 / n_sub)
                s1 = -1.0 + (k + 1) * (2.0 / n_sub)
                # Inner structural brick dome shell (visible inside cathedral & in section!)
                yield 'brick_inner' if (j + k) % 2 == 0 else 'fresco', _oct_panel(
                    ri0, y0 + yi0, ri0 + th_in0,
                    ri1, y0 + yi1, ri1 + th_in1,
                    s0, s1
                )
                # Outer terracotta-tiled weather dome shell (visible on exterior & in section!)
                yield 'terracotta' if (j + k) % 2 == 0 else 'terracotta_warm', _oct_panel(
                    ro0 - th_out0, y0 + yo0, ro0,
                    ro1 - th_out1, y0 + yo1, ro1,
                    s0, s1
                )

            # Iconic projecting WHITE CARRARA MARBLE CORNER RIBS sweeping up every octagon arris (s = ±1.0)!
            yield 'marble_bright', _oct_panel(
                ro0 - th_out0, y0 + yo0, ro0 + 0.72,
                ro1 - th_out1, y0 + yo1, ro1 + 0.72,
                0.90, 1.0
            )
            yield 'marble_bright', _oct_panel(
                ro0 - th_out0, y0 + yo0, ro0 + 0.72,
                ro1 - th_out1, y0 + yo1, ro1 + 0.72,
                -1.0, -0.90
            )

            # STRUCTURAL INTER-SHELL MASONRY RIBS bridging the hollow cavity between inner & outer shells!
            # 1 primary corner spur at each octagon arris + 2 intermediate radial spurs per face (24 total ribs!)
            for rs0, rs1 in ((-0.98, -0.84), (-0.36, -0.26), (0.26, 0.36), (0.84, 0.98)):
                yield 'pietra_serena', _oct_panel(
                    ri0 + th_in0 - 0.05, y0 + yi0, ro0 - th_out0 + 0.05,
                    ri1 + th_in1 - 0.05, y0 + yi1, ro1 - th_out1 + 0.05,
                    rs0, rs1
                )

            # Three concentric stone chain rings & interior staircase walkways inside the hollow inter-shell cavity!
            if j in (3, 8, 13):
                yield 'marble', _oct_panel(
                    ri0 + th_in0 - 0.05, y0 + yi0, ro0 - th_out0 + 0.05,
                    ri0 + th_in0 - 0.05, y0 + yi0 + 0.55, ro0 - th_out0 + 0.05,
                    -0.84, 0.84
                )

    octant = list(one_octant())
    for k in range(8):
        yield from rotate_y(octant, k * pi / 4)

    # Molded octagonal marble compression collar closing the top of the double-shell dome around the lantern oculus
    for k in range(8):
        a0, a1 = k * tau / 8 + pi / 8, (k + 1) * tau / 8 + pi / 8
        yield 'marble_bright', ring_wedge(3.4, 5.8, DOME_TOP_Y - 0.6, DOME_TOP_Y + 0.85, a0, a1)


def _brunelleschi_marble_lantern():
    """Brunelleschi's iconic white-marble flying-buttress octagonal lantern & Verrocchio's golden orb."""
    y0 = DOME_TOP_Y + 0.85  # 83.35
    y_win1 = y0 + 10.6      # 93.95
    r_lan = 3.9

    # Octagonal lantern podium & 8 tall arched window piers + 8 Renaissance flying-buttress volute spurs!
    for k in range(8):
        ang = k * pi / 4
        # Corner pier + outer projecting flying-buttress spur with semicircular arch & marble scroll!
        def one_spur():
            # Main fluted corner pier flanking the tall lantern windows
            yield 'marble_bright', block(-0.62, 0.62, y0, y_win1, r_lan - 0.65, r_lan + 0.55)
            # Outer buttress pier + miniature flying-buttress arch & stepped classical scroll bracket
            yield 'marble', block(-0.48, 0.48, y0, y0 + 8.4, r_lan + 1.55, r_lan + 2.65)
            yield from voussoir_arch(0.0, y0 + 5.8, r_lan + 1.05, 0.52, 1.05, 0.78, 7, axis='x', role='marble_bright')
            # Renaissance scroll volute stepping inward toward lantern cornice
            yield 'marble_bright', block(-0.42, 0.42, y0 + 8.4, y0 + 9.4, r_lan + 0.55, r_lan + 2.2)
            yield 'marble_bright', block(-0.36, 0.36, y0 + 9.4, y0 + 10.4, r_lan + 0.45, r_lan + 1.5)
            # Carved marble pinnacle atop each flying buttress!
            yield 'marble_bright', cylinder_y(0.35, y0 + 8.4, y0 + 10.6, 0.0, r_lan + 2.1, sections=8, r_top=0.08)

        yield from rotate_y(one_spur(), ang)
        # Arched window header & octagonal marble entablature bridging between the 8 lantern piers
        a0, a1 = ang + 0.08, ang + pi / 4 - 0.08
        yield 'marble_bright', ring_wedge(r_lan - 0.65, r_lan + 0.45, y_win1 - 1.35, y_win1 + 0.65, a0, a1)
        yield 'marble_bright', ring_wedge(r_lan - 0.7, r_lan + 1.05, y_win1 + 0.65, y_win1 + 1.45, ang, ang + pi / 4)

    # Steep Fluted 8-Sided White Marble Lantern Spire (y = 95.4..101.2 m)
    y_sp0 = y_win1 + 1.45
    yield 'marble_bright', cylinder_y(r_lan + 0.25, y_sp0, y_sp0 + 5.6, 0.0, 0.0, sections=8, r_top=0.58)
    for k in range(8):
        ang = k * pi / 4
        yield 'marble', ring_wedge(0.6, r_lan + 0.35, y_sp0, y_sp0 + 5.5, ang - 0.04, ang + 0.04, r_top_shift=-(r_lan - 0.35))

    # Verrocchio's Iconic Gilded Copper Orb (Palla) & Cross crowning the Cathedral!
    y_orb = y_sp0 + 5.6
    yield 'gold', cylinder_y(0.62, y_orb, y_orb + 0.9, 0.0, 0.0, sections=14, r_top=1.18)
    yield 'gold', cylinder_y(1.18, y_orb + 0.9, y_orb + 1.8, 0.0, 0.0, sections=14, r_top=0.52)
    yield 'gold', block(-0.18, 0.18, y_orb + 1.75, y_orb + 4.2, -0.18, 0.18)
    yield 'gold', block(-0.95, 0.95, y_orb + 2.95, y_orb + 3.30, -0.18, 0.18)


def members():
    """Yield watertight (role, Trimesh) masonry & marble members of Brunelleschi's Florence Cupola."""
    yield from _crossing_and_tribunes()
    yield from _octagonal_oculus_drum()
    yield from double_shell_octagonal_cupola()
    yield from _brunelleschi_marble_lantern()
