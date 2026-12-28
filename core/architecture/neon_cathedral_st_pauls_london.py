"""St. Paul's Cathedral (London, 1675-1710) — Wren's Triple-Shell Brick-Cone Dome, Peristyle & Twin Towers.

Sir Christopher Wren's supreme English Baroque structural masterpiece:
  - **TRIPLE-SHELL DOME SYSTEM** clearly revealed in section & cutaway:
      1. Inner coffered Portland-stone dome rising above the cantilevered
         **Whispering Gallery** with central oculus.
      2. Hidden **steep structural red-brick cone** rising straight from the
         drum to carry the 700-ton Portland stone Lantern, Golden Gallery,
         and gilded orb & cross.
      3. Graceful **timber-framed lead-clad outer dome** braced by 32 radial
         oak trusses resting against the brick cone.
  - Unmistakable circular **32-column Corinthian Peristyle Drum** (with every
    4th bay solid-buttressed as a classical niche pier) and Stone Gallery.
  - Classical Portland-stone basilica body with semicircular transept porticos,
    two-tier paired-column West Portico with pediment, and Wren's **Twin
    Baroque West Bell Towers** with circular tempietto cupolas.
"""
from math import cos, pi, sin, sqrt, tau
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

# Primary dimensions (metres, Y-up; Triple-Shell Dome centered at (0,0); West Portico & Twin Towers at z=-30)
Y_FLOOR = 1.2
Y_ENTAB = 25.5
Y_WHISPER = 31.2
Y_PERISTYLE_BOT = 31.5
Y_PERISTYLE_TOP = 46.8
Y_ATTIC_TOP = 54.0
Y_INNER_TOP = 56.2
Y_CONE_TOP = 75.5
Y_OUTER_TOP = 77.2
Y_CROSS_TOP = 98.5

R_IN = 13.6         # Inner dome / Whispering gallery radius
R_CONE0 = 14.5      # Structural brick cone base radius (cleanly inside outer drum wall!)
R_CONE1 = 3.6       # Structural brick cone apex radius carrying lantern!
R_OUT = 16.8        # Outer lead dome radius
R_PERI = 17.8       # 32-column Corinthian peristyle ring radius
Z_FAC = -29.5


def _basilica_body_and_west_towers():
    """Portland stone basilica crossing, 8 piers, nave/choir/transepts, West Portico & Twin Baroque Bell Towers."""
    # Stepped Portland stone podium & black-and-white marble basilica floor
    yield "plinth", block(-29.0, 29.0, 0.0, 0.60, Z_FAC - 8.5, 25.5)
    yield "travertine", block(-27.5, 27.5, 0.60, Y_FLOOR, Z_FAC - 6.8, 24.5)
    for ix in range(12):
        for iz in range(14):
            xa, xb = -24.0 + ix * 4.0, -20.0 + ix * 4.0
            za, zb = -28.0 + iz * 3.6, -24.4 + iz * 3.6
            xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
            if abs(xm) <= 18.0 or abs(zm) <= 13.0:
                role = "marble_white" if (ix + iz) % 2 == 0 else "floor_dark"
                yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)

    # 8 Monumental Octagonal Crossing Piers supporting Wren's 8-arch dome space (at R = 14.8 m)
    for k in range(8):
        ang = k * pi / 4.0 + pi / 8.0
        px, pz = 15.2 * cos(ang), 15.2 * sin(ang)
        yield "limestone", frustum(3.25, 3.10, Y_FLOOR, Y_ENTAB, px, pz, sections=8, phase=pi / 8.0)
        yield "marble_white", frustum(3.35, 3.45, Y_ENTAB - 0.6, Y_ENTAB + 0.8, px, pz, sections=8, phase=pi / 8.0)
        yield "limestone", frustum(3.15, 2.95, Y_ENTAB + 0.8, Y_WHISPER, px, pz, sections=8, phase=pi / 8.0)
        # Paired interior Corinthian pilasters on each pier face
        for da in (-0.28, 0.28):
            yield "marble_white", cylinder(0.36, Y_FLOOR + 0.5, Y_ENTAB - 0.5, px - 2.9 * cos(ang + da), pz - 2.9 * sin(ang + da), sections=8)

    # 8 Great Semicircular Crossing Arches & Continuous Circular Whispering Gallery Ring (y = 31.2 m!)
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        p0, p1 = (15.0 * cos(a0), 15.0 * sin(a0)), (15.0 * cos(a1), 15.0 * sin(a1))
        pts = [(p0[0] + t * (p1[0] - p0[0]), 22.8 + 7.2 * sin(pi * t), p0[1] + t * (p1[1] - p0[1])) for t in np.linspace(0.0, 1.0, 9)]
        yield from rib_chain(pts, 1.85, 1.45, "limestone")
    # Cantilevered Whispering Gallery Stone Deck & Gilded Iron Railings encircling the inner drum at y = 31.2 m!
    for k in range(32):
        a0, a1 = k * tau / 32.0, (k + 1) * tau / 32.0
        yield "marble_white", regular_ring_block(R_IN - 1.35, R_OUT + 1.4, Y_WHISPER - 0.6, Y_WHISPER + 0.35, a0, a1)
        yield "gold", regular_ring_block(R_IN - 1.32, R_IN - 1.15, Y_WHISPER + 0.35, Y_WHISPER + 1.35, a0 + 0.04, a1 - 0.04)

    # Nave (-Z), Choir (+Z), North (-X) & South (+X) Portland Stone Basilica Wings with Classical Pilasters & Windows
    # North & South Transepts with Semicircular Classical Porticos at x = ±24.5
    for sx in (-1.0, 1.0):
        tx = sx * 22.5
        yield "limestone", block(min(sx * 16.0, tx), max(sx * 16.0, tx), Y_FLOOR, Y_ENTAB + 1.8, -11.8, 11.8)
        yield "marble_white", block(min(sx * 15.8, tx + sx * 0.4), max(sx * 15.8, tx + sx * 0.4), Y_ENTAB + 1.2, Y_ENTAB + 2.4, -12.2, 12.2)
        # Semicircular Classical Transept Portico!
        n_p = 7
        for j in range(n_p):
            a = (-0.42 * pi + j * 0.84 * pi / (n_p - 1)) if sx > 0 else (pi - 0.42 * pi + j * 0.84 * pi / (n_p - 1))
            yield "marble_white", cylinder(0.45, Y_FLOOR + 0.4, 12.6, tx + 5.2 * cos(a), 5.2 * sin(a), sections=8)
        yield "marble_white", frustum(5.6, 5.4, 12.5, 13.8, tx, 0.0, sections=14)
        yield "lead", frustum(5.2, 0.6, 13.8, 16.4, tx, 0.0, sections=14)
        # Low-pitched lead transept roof
        yield "lead", block(min(sx * 15.0, tx), max(sx * 15.0, tx), Y_ENTAB + 2.4, Y_ENTAB + 3.2, -11.4, 11.4)

    # Eastern Choir Arm (+Z: z = 14..24) & Western Nave Arm (-Z: z = -29..-14)
    for za, zb in ((14.0, 24.0), (Z_FAC + 1.2, -14.0)):
        for sx in (-1.0, 1.0):
            wx = sx * 13.8
            yield "limestone", block(wx - 1.1, wx + 1.1, Y_FLOOR, Y_ENTAB + 1.8, za, zb)
            yield "marble_white", block(wx - 1.35, wx + 1.35, Y_ENTAB + 1.2, Y_ENTAB + 2.4, za - 0.2, zb + 0.2)
            # Classical paired pilasters & arched windows along flank
            gxa, gxb = min(wx + sx * 1.0, wx + sx * 1.25), max(wx + sx * 1.0, wx + sx * 1.25)
            for wz in np.linspace(za + 2.5, zb - 2.5, 4):
                yield "marble_white", cylinder(0.38, Y_FLOOR + 0.5, Y_ENTAB + 1.0, wx + sx * 1.15, wz, sections=8)
                yield "glass_blue", block(gxa, gxb, 6.0, 12.0, wz + 0.7, wz + 2.1)
                yield "glass_gold", block(gxa, gxb, 15.5, 21.5, wz + 0.7, wz + 2.1)
        yield "lead", block(-14.2, 14.2, Y_ENTAB + 2.2, Y_ENTAB + 3.4, za, zb)
    # East Choir Apse end wall
    yield "limestone", block(-14.2, 14.2, Y_FLOOR, Y_ENTAB + 2.0, 23.2, 24.4)

    # WREN'S TWO-STOREY COUPLED-COLUMN WEST PORTICO & PEDIMENT (z = Z_FAC = -29.5)!
    # Ceremonial stepped staircase rising to portico
    for s in range(6):
        y0 = 0.60 + s * ((Y_FLOOR - 0.60) / 6.0)
        yield "travertine", block(-14.0, 14.0, y0, y0 + 0.14, Z_FAC - 6.8 + s * 0.9, Z_FAC - 1.2)
    # West facade backing wall
    yield "limestone", block(-15.5, 15.5, Y_FLOOR, Y_ENTAB + 2.2, Z_FAC, Z_FAC + 1.6)
    # Lower Portico: 6 pairs (12 coupled Corinthian columns!) at y = 1.2..13.2
    for px in (-11.2, -6.8, -2.4, 2.4, 6.8, 11.2):
        for dx in (-0.52, 0.52):
            yield "marble_white", cylinder(0.42, Y_FLOOR + 0.2, 12.6, px + dx, Z_FAC - 2.6, sections=10)
            yield "carving", frustum(0.44, 0.60, 12.4, 13.2, px + dx, Z_FAC - 2.6, sections=8)
    yield "marble_white", block(-13.4, 13.4, 13.1, 14.6, Z_FAC - 3.3, Z_FAC + 0.6)
    # Upper Portico: 4 pairs (8 coupled Corinthian columns!) at y = 14.6..25.5 + Triangular Pediment!
    for px in (-8.2, -2.8, 2.8, 8.2):
        for dx in (-0.48, 0.48):
            yield "marble_white", cylinder(0.38, 14.6, Y_ENTAB - 0.5, px + dx, Z_FAC - 2.4, sections=10)
            yield "carving", frustum(0.40, 0.54, Y_ENTAB - 0.6, Y_ENTAB + 0.2, px + dx, Z_FAC - 2.4, sections=8)
    yield "marble_white", block(-11.4, 11.4, Y_ENTAB + 0.2, Y_ENTAB + 2.0, Z_FAC - 3.1, Z_FAC + 0.6)
    # Classical Triangular West Pediment + Crowning St. Paul Statue!
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = 11.2 * (1.0 - t0), max(0.3, 11.2 * (1.0 - t1))
        ya, yb = Y_ENTAB + 2.0 + t0 * 5.2, Y_ENTAB + 2.0 + t1 * 5.2
        yield "marble_white", hexa(
            (-w0, ya, Z_FAC - 3.0), (w0, ya, Z_FAC - 3.0),
            (-w1, yb, Z_FAC - 3.0), (w1, yb, Z_FAC - 3.0),
            (-w0, ya, Z_FAC - 1.4), (w0, ya, Z_FAC - 1.4),
            (-w1, yb, Z_FAC - 1.4), (w1, yb, Z_FAC - 1.4),
        )
    yield "gold", cylinder(0.32, Y_ENTAB + 7.2, Y_ENTAB + 9.8, 0.0, Z_FAC - 2.2, sections=8)

    # WREN'S ICONIC TWIN BAROQUE WEST BELL TOWERS at (±16.8, Z_FAC + 1.2) rising to 62 m!
    for sx in (-1.0, 1.0):
        tx, tz = sx * 16.8, Z_FAC + 1.2
        hw = 4.2
        # Lower square Portland stone tower podium & clock stage (y = 1.2..36.0)
        yield "limestone", block(tx - hw, tx + hw, Y_FLOOR, 35.8, tz - hw, tz + hw)
        for sy in (14.0, Y_ENTAB + 1.2, 35.4):
            yield "marble_white", block(tx - hw - 0.45, tx + hw + 0.45, sy, sy + 0.9, tz - hw - 0.45, tz + hw + 0.45)
        # Baroque circular/octagonal open columned Belfry Tempietto (y = 36.2..49.5) with paired columns!
        r_t = 3.45
        for k in range(8):
            a = k * tau / 8.0
            ca, sa = cos(a), sin(a)
            ta, tb = -sa, ca
            for off in (-0.36, 0.36):
                yield "marble_white", cylinder(0.24, 36.4, 48.2, tx + r_t * ca + off * ta, tz + r_t * sa + off * tb, sections=8)
            yield "glass_gold", regular_ring_block(r_t - 0.6, r_t - 0.4, 37.5, 47.0, a + 0.14, a + tau / 8.0 - 0.14, cx=tx, cz=tz)
        yield "marble_white", frustum(r_t + 0.8, r_t + 0.95, 48.0, 49.4, tx, tz, sections=12)
        # Concave-convex Baroque ogee lead cupola & golden pineapple finial (y = 49.4..62.5 m!)
        og = [(0.0, 3.3), (0.28, 3.0), (0.58, 1.8), (0.85, 0.9), (1.0, 0.35)]
        for j in range(len(og) - 1):
            t0, r0 = og[j]
            t1, r1 = og[j + 1]
            yield "lead" if j < 3 else "marble_white", frustum(r0, r1, 49.4 + t0 * 9.8, 49.4 + t1 * 9.8, tx, tz, sections=12)
        yield "gold", frustum(0.62, 0.12, 59.1, 62.6, tx, tz, sections=8)


def _wren_peristyle_and_triple_shell_dome():
    """32-Column Corinthian Peristyle Drum + Wren's TRIPLE-SHELL DOME (Inner Coffered + Brick Cone + Outer Lead) + Lantern!"""
    # =========================================================================
    # 1. CIRCULAR 32-COLUMN CORINTHIAN PERISTYLE DRUM & STONE GALLERY (y = 31.5..54.0 m)
    # =========================================================================
    n_col = 32
    for k in range(n_col):
        a0 = k * tau / n_col
        a1 = (k + 1) * tau / n_col
        am = 0.5 * (a0 + a1)
        ca, sa = cos(a0), sin(a0)
        # Inner solid drum masonry wall (pierced by tall classical windows behind the peristyle!)
        if k % 4 == 0:
            # Every 4th bay is a SOLID radial buttress pier with sculpted classical niche (Wren's hidden structural ribs!)
            yield "limestone", regular_ring_block(R_IN, R_PERI + 0.4, Y_PERISTYLE_BOT, Y_PERISTYLE_TOP, a0 - 0.08, a0 + 0.08)
            yield "marble_white", regular_ring_block(R_PERI + 0.1, R_PERI + 0.6, Y_PERISTYLE_BOT + 3.0, Y_PERISTYLE_TOP - 3.5, a0 - 0.05, a0 + 0.05)
        else:
            # Freestanding Corinthian Peristyle Column standing proudly around the circular drum!
            yield "marble_white", frustum(0.62, 0.55, Y_PERISTYLE_BOT, Y_PERISTYLE_BOT + 1.4, R_PERI * ca, R_PERI * sa, sections=10)
            yield "marble_white", cylinder(0.48, Y_PERISTYLE_BOT + 1.35, Y_PERISTYLE_TOP - 1.9, R_PERI * ca, R_PERI * sa, sections=10)
            yield "carving", frustum(0.50, 0.72, Y_PERISTYLE_TOP - 1.95, Y_PERISTYLE_TOP - 0.85, R_PERI * ca, R_PERI * sa, sections=8)
            # Tall glazed window in the recessed inner drum wall (outside the brick cone skirt!)
            yield "limestone", regular_ring_block(R_IN + 0.6, R_IN + 1.8, Y_PERISTYLE_BOT, Y_PERISTYLE_BOT + 2.2, a0, a1)
            yield "limestone", regular_ring_block(R_IN + 0.6, R_IN + 1.8, Y_PERISTYLE_TOP - 2.4, Y_PERISTYLE_TOP, a0, a1)
            yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(R_IN + 1.45, R_IN + 1.65, Y_PERISTYLE_BOT + 2.2, Y_PERISTYLE_TOP - 2.4, a0 + 0.03, a1 - 0.03)

        # Continuous circular Peristyle Entablature & Stone Gallery Balustrade (y = 46.2..49.2 m)
        yield "marble_white", regular_ring_block(R_IN - 0.2, R_PERI + 1.15, Y_PERISTYLE_TOP - 0.9, Y_PERISTYLE_TOP + 0.95, a0, a1)
        yield "carving", regular_ring_block(R_PERI + 0.55, R_PERI + 0.95, Y_PERISTYLE_TOP + 0.95, Y_PERISTYLE_TOP + 2.25, a0 + 0.03, a1 - 0.03)
        # Upper Recessed Attic Drum Storey (y = 47.5..54.0 m) with square clerestory windows!
        yield "limestone", regular_ring_block(R_OUT - 1.1, R_OUT + 0.15, Y_PERISTYLE_TOP + 0.8, Y_ATTIC_TOP, a0, a0 + 0.09)
        yield "limestone", regular_ring_block(R_OUT - 1.1, R_OUT + 0.15, Y_PERISTYLE_TOP + 0.8, Y_PERISTYLE_TOP + 2.6, a0 + 0.09, a1)
        yield "limestone", regular_ring_block(R_OUT - 1.1, R_OUT + 0.15, Y_ATTIC_TOP - 1.4, Y_ATTIC_TOP, a0 + 0.09, a1)
        yield "glass_gold", regular_ring_block(R_OUT - 0.65, R_OUT - 0.45, Y_PERISTYLE_TOP + 2.6, Y_ATTIC_TOP - 1.4, a0 + 0.09, a1 - 0.01)

    # =========================================================================
    # 2. SHELL 1 — INNER COFFERED MASONRY DOME (y = 34.0..56.2 m, R = 13.8 -> 2.8 m)
    # =========================================================================
    n_seg = 32
    n_r_in = 12
    for k in range(n_seg):
        a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(n_r_in):
            t0, t1 = ir / n_r_in, (ir + 1) / n_r_in
            r0 = 2.8 + (R_IN - 2.8) * cos(0.5 * pi * t0)
            r1 = 2.8 + (R_IN - 2.8) * cos(0.5 * pi * t1)
            y0 = 34.5 + (Y_INNER_TOP - 34.5) * sin(0.5 * pi * t0)
            y1 = 34.5 + (Y_INNER_TOP - 34.5) * sin(0.5 * pi * t1)
            role = "gold" if (ir % 2 == 1 and k % 2 == 0) else "travertine"
            yield role, hexa(
                (r0 * c0, y0, r0 * s0), ((r0 + 0.55) * c0, y0, (r0 + 0.55) * s0),
                (r1 * c0, y1, r1 * s0), ((r1 + 0.55) * c0, y1, (r1 + 0.55) * s0),
                (r0 * c1, y0, r0 * s1), ((r0 + 0.55) * c1, y0, (r0 + 0.55) * s1),
                (r1 * c1, y1, r1 * s1), ((r1 + 0.55) * c1, y1, (r1 + 0.55) * s1),
            )

    # =========================================================================
    # 3. SHELL 2 — WREN'S HIDDEN STRUCTURAL RED-BRICK CONE (y = 43.0..75.5 m, R = 14.5 -> 3.6 m!)
    #    Straight steep brick masonry cone carrying the 700-ton Portland Stone Lantern!
    # =========================================================================
    n_r_cone = 16
    for k in range(n_seg):
        a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(n_r_cone):
            t0, t1 = ir / n_r_cone, (ir + 1) / n_r_cone
            r0 = R_CONE0 * (1.0 - t0) + R_CONE1 * t0
            r1 = R_CONE0 * (1.0 - t1) + R_CONE1 * t1
            y0 = 43.0 + t0 * (Y_CONE_TOP - 43.0)
            y1 = 43.0 + t1 * (Y_CONE_TOP - 43.0)
            role = "brick" if (ir + k) % 2 == 0 else "brick_header"
            yield role, hexa(
                (r0 * c0, y0, r0 * s0), ((r0 + 0.62) * c0, y0, (r0 + 0.62) * s0),
                (r1 * c0, y1, r1 * s0), ((r1 + 0.62) * c0, y1, (r1 + 0.62) * s0),
                (r0 * c1, y0, r0 * s1), ((r0 + 0.62) * c1, y0, (r0 + 0.62) * s1),
                (r1 * c1, y1, r1 * s1), ((r1 + 0.62) * c1, y1, (r1 + 0.62) * s1),
            )

    # =========================================================================
    # 4. SHELL 3 — OUTER TIMBER-FRAMED LEAD-CLAD DOME (y = 53.5..77.2 m, R = 16.8 -> 4.1 m!)
    # =========================================================================
    n_r_out = 12
    for k in range(n_seg):
        a0, a1 = k * tau / n_seg, (k + 1) * tau / n_seg
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        # 32 Radial oak structural truss ribs bracing the outer lead dome against the brick cone!
        for t_tr in (0.16, 0.38, 0.60, 0.80):
            y_tr = Y_ATTIC_TOP + t_tr * (Y_OUTER_TOP - Y_ATTIC_TOP)
            t_cone = (y_tr - 43.0) / (Y_CONE_TOP - 43.0)
            r_c_at = R_CONE0 * (1.0 - t_cone) + R_CONE1 * t_cone + 0.55
            r_o_at = 4.1 + (R_OUT - 4.1) * cos(0.5 * pi * t_tr) - 0.35
            if r_o_at > r_c_at + 0.4:
                yield from strut((r_c_at * c0, y_tr, r_c_at * s0), (r_o_at * c0, y_tr, r_o_at * s0), 0.30, 0.36, "timber")
        for ir in range(n_r_out):
            t0, t1 = ir / n_r_out, (ir + 1) / n_r_out
            r0 = 4.1 + (R_OUT - 4.1) * cos(0.5 * pi * t0)
            r1 = 4.1 + (R_OUT - 4.1) * cos(0.5 * pi * t1)
            y0 = Y_ATTIC_TOP + (Y_OUTER_TOP - Y_ATTIC_TOP) * sin(0.5 * pi * t0)
            y1 = Y_ATTIC_TOP + (Y_OUTER_TOP - Y_ATTIC_TOP) * sin(0.5 * pi * t1)
            yield "lead", hexa(
                ((r0 - 0.35) * c0, y0, (r0 - 0.35) * s0), (r0 * c0, y0, r0 * s0),
                ((r1 - 0.35) * c0, y1, (r1 - 0.35) * s0), (r1 * c0, y1, r1 * s0),
                ((r0 - 0.35) * c1, y0, (r0 - 0.35) * s1), (r0 * c1, y0, r0 * s1),
                ((r1 - 0.35) * c1, y1, (r1 - 0.35) * s1), (r1 * c1, y1, r1 * s1),
            )
        # Raised lead meridian standing-seam rib along the outer dome
        rib_pts = [
            ((4.1 + (R_OUT - 4.1) * cos(0.5 * pi * t) + 0.16) * c0, Y_ATTIC_TOP + (Y_OUTER_TOP - Y_ATTIC_TOP) * sin(0.5 * pi * t), (4.1 + (R_OUT - 4.1) * cos(0.5 * pi * t) + 0.16) * s0)
            for t in np.linspace(0.0, 1.0, 11)
        ]
        yield from rib_chain(rib_pts, 0.24, 0.24, "marble_white")

    # =========================================================================
    # 5. GOLDEN GALLERY, 700-TON PORTLAND STONE LANTERN & GILDED BALL + CROSS (y = 75.5..98.5 m!)
    # =========================================================================
    # Golden Gallery balcony & gilded railing encircling the brick cone crown!
    for k in range(16):
        a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
        yield "marble_white", regular_ring_block(R_CONE1 - 0.2, R_CONE1 + 1.5, Y_OUTER_TOP - 0.6, Y_OUTER_TOP + 0.8, a0, a1)
        yield "gold", regular_ring_block(R_CONE1 + 1.25, R_CONE1 + 1.48, Y_OUTER_TOP + 0.8, Y_OUTER_TOP + 2.0, a0 + 0.04, a1 - 0.04)

    # Tall Portland Stone Baroque Lantern (y = 78.0..89.5) with 8 paired columns & arched windows!
    yl0, yl1 = Y_OUTER_TOP + 0.8, Y_OUTER_TOP + 11.4
    r_lan = 3.2
    for k in range(8):
        ang = k * tau / 8.0
        ca, sa = cos(ang), sin(ang)
        ta, tb = -sa, ca
        for off in (-0.34, 0.34):
            yield "marble_white", cylinder(0.24, yl0, yl1, (r_lan + 0.45) * ca + off * ta, (r_lan + 0.45) * sa + off * tb, sections=8)
        yield "glass_gold", regular_ring_block(r_lan - 0.15, r_lan + 0.1, yl0 + 0.8, yl1 - 1.2, ang + 0.16, ang + tau / 8.0 - 0.16)
    yield "marble_white", frustum(r_lan + 0.85, r_lan + 1.0, yl1 - 0.3, yl1 + 0.9, 0.0, 0.0, sections=12)
    # Lantern conical cupola + iconic Golden Ball & Cross at y = 94..99 m!
    yield "marble_white", frustum(r_lan + 0.2, 0.55, yl1 + 0.9, yl1 + 4.8, 0.0, 0.0, sections=12)
    y_orb = yl1 + 6.0
    r_orb = 1.25
    for j in range(6):
        a0, a1 = -0.5 * pi + j * pi / 6.0, -0.5 * pi + (j + 1) * pi / 6.0
        yield "gold", frustum(max(0.10, r_orb * cos(a0)), max(0.10, r_orb * cos(a1)), y_orb + r_orb * sin(a0), y_orb + r_orb * sin(a1), 0.0, 0.0, sections=14)
    yc = y_orb + r_orb
    yield "gold", cylinder(0.14, yc - 0.1, yc + 3.4, 0.0, 0.0, sections=8)
    yield "gold", block(-1.15, 1.15, yc + 1.85, yc + 2.12, -0.12, 0.12)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of St. Paul's Cathedral London."""
    yield from _basilica_body_and_west_towers()
    yield from _wren_peristyle_and_triple_shell_dome()
