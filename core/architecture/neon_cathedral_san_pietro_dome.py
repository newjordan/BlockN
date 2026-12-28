"""St. Peter's Basilica — Double-Shell Ribbed Dome, Bernini Baldachin & Sweeping Piazza Colonnade (Vatican, 1546-1667).

Monumental Renaissance-Baroque ensemble:
  - Crossing Basilica with 4 colossal chamfered travertine piers (*piloni*),
    coffered barrel arches, three apsidal arms, Maderno's classical Corinthian
    facade, and twin flanking Vignola minor cupolas.
  - Michelangelo's circular Corinthian drum with 16 paired freestanding column
    spurs and 16 alternating triangular/segmental pedimented windows.
  - Double-shell 16-ribbed ovoid dome: gilded coffered inner shell, radial
    inter-shell ribs & hoop rings, lead-clad outer shell with 16 bold
    travertine ribs and dormer vents, and paired-column lantern with gilt orb.
  - Bernini's bronze Baldachin beneath the dome with 4 helical Solomonic
    twisted bronze columns and S-scroll volute canopy.
  - Bernini's sweeping curved Tuscan piazza colonnade embrace with rooftop
    statue balustrade, central Vatican Obelisk, and twin Baroque fountains.
"""
from math import asin, cos, pi, sin, sqrt, tau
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

# Primary dimensions (metres, Y-up; crossing dome centered at (0, 0), facade & piazza toward -Z)
Y_PIAZZA = 0.4
Y_FLOOR = 1.6
Y_ENTAB = 24.5
Y_DRUM_BASE = 33.8
Y_DRUM_TOP = 50.8
Y_DOME_TOP = 76.2
Y_ORB_TOP = 95.8

R_IN_BASE = 14.2
R_OUT_BASE = 16.4
R_IN_TOP = 2.9
R_OUT_TOP = 3.7
N_BAYS = 16


def _dome_rz(t, outer=False):
    """Pointed ovoid (slightly raised hemispherical) dome meridian (r, y) for t in [0, 1]."""
    r0 = R_OUT_BASE if outer else R_IN_BASE
    r1 = R_OUT_TOP if outer else R_IN_TOP
    h = Y_DOME_TOP - Y_DRUM_TOP
    # Circular arc centered horizontally on Y_DRUM_TOP (vertical springing tangent!)
    dr = r0 - r1
    R = 0.5 * dr + (h * h) / (2.0 * dr)
    rc = r0 - R
    phi_max = asin(h / R)
    phi = t * phi_max
    return rc + R * cos(phi), Y_DRUM_TOP + R * sin(phi)


def _basilica_core_and_facade():
    """Basilica crossing piers, barrel arches, 3 apsidal arms, twin minor cupolas, and Maderno's facade."""
    # Broad travertine basilica podium & inlaid polychrome marble nave/crossing floor
    yield "plinth", block(-31.0, 31.0, 0.0, Y_FLOOR, -32.0, 29.0)
    for ix in range(10):
        for iz in range(10):
            role = "marble_white" if (ix + iz) % 2 == 0 else "travertine" if (ix + iz) % 3 else "marble_pink"
            yield role, block(-25.0 + ix * 5.0, -20.0 + ix * 5.0, Y_FLOOR, Y_FLOOR + 0.12, -25.0 + iz * 5.0, -20.0 + iz * 5.0)

    # 4 Colossal Crossing Piers (Piloni) at (±12.2, ±12.2) carrying the 4 great crossing arches
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            px, pz = sx * 12.6, sz * 12.6
            yield "travertine", frustum(5.4, 5.2, Y_FLOOR, Y_ENTAB, px, pz, sections=8, phase=pi / 8.0)
            yield "marble_white", frustum(5.65, 5.75, Y_ENTAB - 0.6, Y_ENTAB + 1.0, px, pz, sections=8, phase=pi / 8.0)
            # Paired giant Corinthian pilasters & Bernini relic loggia balcony on inner chamfered pier face
            a_in = np.arctan2(-sz, -sx)
            for da in (-0.32, 0.32):
                lx = px + 5.1 * cos(a_in + da)
                lz = pz + 5.1 * sin(a_in + da)
                yield "marble_white", cylinder(0.55, Y_FLOOR + 0.5, Y_ENTAB - 0.6, lx, lz, sections=8)
            # Upper crossing spandrel masonry supporting the circular dome ring
            yield "travertine", frustum(5.1, 4.8, Y_ENTAB + 1.0, Y_DRUM_BASE, px, pz, sections=8, phase=pi / 8.0)

    # 4 Great Coffered Semicircular Crossing Arches & Barrel Vaults (North, South, East, West)
    for k in range(4):
        ang = k * 0.5 * pi
        def _arch_local():
            # Spans X in [-9.2, +9.2] across Z in [11.2, 16.4] with recessed gilded barrel coffers!
            r_a = 9.2
            for iz, zv in enumerate((11.4, 13.8, 16.2)):
                pts = [(r_a * cos(pi * j / 12.0), Y_ENTAB + r_a * sin(pi * j / 12.0), zv) for j in range(13)]
                yield from rib_chain(pts, 1.35 if iz == 1 else 0.95, 1.45, "travertine", ref_normal=(0, 0, 1))
                pts_g = [((r_a - 0.72) * cos(pi * j / 12.0), Y_ENTAB + (r_a - 0.72) * sin(pi * j / 12.0), zv) for j in range(13)]
                yield from rib_chain(pts_g, 0.75, 0.24, "gold", ref_normal=(0, 0, 1))
            # Recessed gilded coffer panels between barrel vault ribs
            for j in range(10):
                a0 = pi * (j + 1) / 12.0
                a1 = pi * (j + 2) / 12.0
                for za, zb in ((11.7, 13.4), (14.2, 15.9)):
                    p00 = (r_a * cos(a0), Y_ENTAB + r_a * sin(a0), za)
                    p10 = ((r_a + 0.6) * cos(a0), Y_ENTAB + (r_a + 0.6) * sin(a0), za)
                    p01 = (r_a * cos(a1), Y_ENTAB + r_a * sin(a1), za)
                    p11 = ((r_a + 0.6) * cos(a1), Y_ENTAB + (r_a + 0.6) * sin(a1), za)
                    yield "gold" if j % 2 == 0 else "travertine", hexa(
                        p00, p10, p01, p11,
                        (p00[0], p00[1], zb), (p10[0], p10[1], zb),
                        (p01[0], p01[1], zb), (p11[0], p11[1], zb),
                    )
        yield from rot_y(_arch_local(), ang)

    # Circular Pendentive Ring Cornice (the famous Latin frieze band inside the base of the drum!)
    for k in range(32):
        a0, a1 = k * tau / 32.0, (k + 1) * tau / 32.0
        yield "travertine", regular_ring_block(R_IN_BASE - 0.5, R_OUT_BASE + 0.8, Y_DRUM_BASE - 2.2, Y_DRUM_BASE + 0.4, a0, a1)
        yield "gold", regular_ring_block(R_IN_BASE - 0.62, R_IN_BASE - 0.38, Y_DRUM_BASE - 1.6, Y_DRUM_BASE - 0.5, a0, a1)

    # Three Classical Semicircular Apsidal Transept/Choir Arms (East +X, West -X, North +Z)
    for ang in (0.0, 0.5 * pi, pi):
        def _apse_arm():
            cx = 16.2
            r_arm = 11.4
            n_s = 10
            angs = np.linspace(-0.5 * pi, 0.5 * pi, n_s + 1)
            for j in range(n_s):
                a0, a1 = angs[j], angs[j + 1]
                yield "travertine", regular_ring_block(r_arm - 1.4, r_arm, Y_FLOOR, Y_ENTAB + 2.2, a0, a1, cx=cx)
                # Giant exterior Corinthian pilasters around apse wall
                px, pz = cx + (r_arm + 0.25) * cos(a0), (r_arm + 0.25) * sin(a0)
                yield "marble_white", block(px - 0.55, px + 0.55, Y_FLOOR + 0.8, Y_ENTAB + 1.2, pz - 0.55, pz + 0.55)
                # Stepped lead half-dome roof over apse arm
                for ic in range(4):
                    t0, t1 = ic / 4.0, (ic + 1) / 4.0
                    ra = max(0.3, (r_arm + 0.3) * (1.0 - t0))
                    rb = max(0.15, (r_arm + 0.3) * (1.0 - t1))
                    ya = Y_ENTAB + 2.2 + 5.8 * sin(0.5 * pi * t0)
                    yb = Y_ENTAB + 2.2 + 5.8 * sin(0.5 * pi * t1)
                    yield "lead", hexa(
                        (cx + ra * cos(a0), ya, ra * sin(a0)),
                        (cx + rb * cos(a0), yb, rb * sin(a0)),
                        (cx + ra * cos(a0), ya + 0.45, ra * sin(a0)),
                        (cx + rb * cos(a0), yb + 0.45, rb * sin(a0)),
                        (cx + ra * cos(a1), ya, ra * sin(a1)),
                        (cx + rb * cos(a1), yb, rb * sin(a1)),
                        (cx + ra * cos(a1), ya + 0.45, ra * sin(a1)),
                        (cx + rb * cos(a1), yb + 0.45, rb * sin(a1)),
                    )
            # Attic cornice ring
            yield "marble_white", frustum(r_arm + 0.6, r_arm + 0.7, Y_ENTAB + 1.5, Y_ENTAB + 2.6, cx, 0.0, sections=16)

        yield from rot_y(_apse_arm(), ang)

    # Twin Flanking Vignola Minor Cupolas at (±19.0, -13.5) framing Michelangelo's Great Dome!
    for sx in (-1.0, 1.0):
        cx, cz = sx * 19.2, -13.5
        # Octagonal tambour drum + paired miniature pilasters + ribbed lead minor dome + lantern
        yield "travertine", frustum(5.4, 5.2, Y_ENTAB + 0.5, Y_ENTAB + 10.5, cx, cz, sections=12)
        for k in range(8):
            a = k * tau / 8.0
            yield "marble_white", cylinder(0.36, Y_ENTAB + 1.0, Y_ENTAB + 9.8, cx + 5.45 * cos(a), cz + 5.45 * sin(a), sections=8)
            am = a + pi / 8.0
            yield "glass_gold", block(
                cx + 5.25 * cos(am) - 0.35, cx + 5.25 * cos(am) + 0.35,
                Y_ENTAB + 3.0, Y_ENTAB + 8.2,
                cz + 5.25 * sin(am) - 0.35, cz + 5.25 * sin(am) + 0.35,
            )
        yield "marble_white", frustum(5.6, 5.8, Y_ENTAB + 10.2, Y_ENTAB + 11.2, cx, cz, sections=12)
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            r0 = max(1.1, 5.2 * cos(0.42 * pi * t0))
            r1 = max(0.9, 5.2 * cos(0.42 * pi * t1))
            y0 = Y_ENTAB + 11.2 + 7.2 * sin(0.42 * pi * t0)
            y1 = Y_ENTAB + 11.2 + 7.2 * sin(0.42 * pi * t1)
            yield "lead", frustum(r0, r1, y0, y1, cx, cz, sections=12)
        # Minor cupola lantern & cross
        yield "marble_white", frustum(1.25, 1.15, Y_ENTAB + 18.2, Y_ENTAB + 22.0, cx, cz, sections=8)
        yield "marble_white", frustum(1.20, 0.15, Y_ENTAB + 22.0, Y_ENTAB + 24.4, cx, cz, sections=8)
        yield "gold", cylinder(0.10, Y_ENTAB + 24.3, Y_ENTAB + 26.2, cx, cz, sections=6)

    # Carlo Maderno's Monumental Baroque Travertine Facade (facing -Z Piazza at z = -29.0)!
    zf = -29.0
    # Nave connecting block between crossing and facade
    yield "travertine", block(-26.0, 26.0, Y_FLOOR, Y_ENTAB + 2.0, zf + 1.0, -14.0)
    # Sweeping main travertine facade screen (58 m wide x 29 m tall!) with 5 portal openings & Benediction Loggia
    yield "travertine", block(-29.0, 29.0, Y_FLOOR + 5.2, Y_ENTAB + 2.8, zf - 1.2, zf + 1.2)
    # 5 arched ground portico piers along the facade front
    for px in (-26.5, -19.5, -12.5, -6.5, -2.5, 2.5, 6.5, 12.5, 19.5, 26.5):
        yield "travertine", block(px - 1.35, px + 1.35, Y_FLOOR, Y_FLOOR + 5.4, zf - 1.2, zf + 1.2)
    # Giant Corinthian Columns across Maderno's facade (8 monumental columns!)
    for cx_c in (-24.5, -17.5, -11.0, -5.0, 5.0, 11.0, 17.5, 24.5):
        yield "marble_white", frustum(1.15, 1.05, Y_FLOOR, Y_FLOOR + 2.4, cx_c, zf - 1.6, sections=8)
        yield "marble_white", cylinder(0.88, Y_FLOOR + 2.4, Y_ENTAB - 1.2, cx_c, zf - 1.6, sections=12)
        yield "carving", frustum(0.95, 1.32, Y_ENTAB - 1.2, Y_ENTAB + 0.3, cx_c, zf - 1.6, sections=8)
    # Classical entablature, attic storey with 9 windows, central triangular pediment & crowning Christ/Apostle statues!
    yield "marble_white", block(-29.8, 29.8, Y_ENTAB + 0.2, Y_ENTAB + 2.2, zf - 2.3, zf + 1.4)
    yield "travertine", block(-29.2, 29.2, Y_ENTAB + 2.2, Y_ENTAB + 6.4, zf - 1.5, zf + 1.2)
    # Central classical triangular pediment
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0 = 13.5 * (1.0 - t0)
        w1 = max(0.3, 13.5 * (1.0 - t1))
        ya = Y_ENTAB + 2.2 + t0 * 5.2
        yb = Y_ENTAB + 2.2 + t1 * 5.2
        yield "marble_white", hexa(
            (-w0, ya, zf - 2.4), (w0, ya, zf - 2.4),
            (-w1, yb, zf - 2.4), (w1, yb, zf - 2.4),
            (-w0, ya, zf - 1.2), (w0, ya, zf - 1.2),
            (-w1, yb, zf - 1.2), (w1, yb, zf - 1.2),
        )
    # 13 sculpted marble statues along Maderno's attic roofline!
    for sx_st in np.linspace(-26.0, 26.0, 13):
        yield "marble_white", cylinder(0.45, Y_ENTAB + 6.4, Y_ENTAB + 9.2, sx_st, zf - 1.2, sections=8)
        yield "marble_white", frustum(0.55, 0.25, Y_ENTAB + 9.0, Y_ENTAB + 10.1, sx_st, zf - 1.2, sections=8)
    # Broad stepped ceremonial travertine staircase descending from Maderno's portico to Piazza San Pietro
    for s in range(6):
        y0 = Y_PIAZZA + s * ((Y_FLOOR - Y_PIAZZA) / 6.0)
        y1 = Y_PIAZZA + (s + 1) * ((Y_FLOOR - Y_PIAZZA) / 6.0)
        yield "travertine", block(-22.0, 22.0, y0, y1, zf - 7.5 + s * 1.1, zf - 1.0)


def _michelangelo_paired_column_drum():
    """Circular drum pierced by 16 pedimented windows and buttressed by 16 paired Corinthian column spurs (32 columns!)."""
    y_bot = Y_DRUM_BASE
    y_top = Y_DRUM_TOP
    y_win0 = y_bot + 2.2
    y_win1 = y_top - 4.4

    for k in range(N_BAYS):
        a0 = k * tau / N_BAYS
        a1 = (k + 1) * tau / N_BAYS
        am = 0.5 * (a0 + a1)
        ca, sa = cos(a0), sin(a0)
        ta, tb = -sa, ca

        # 1. Radial Buttress Spur Pier at angle a0 with PAIRED FREESTANDING CORINTHIAN COLUMNS!
        yield "travertine", regular_ring_block(R_IN_BASE, R_OUT_BASE + 1.45, y_bot, y_top - 1.6, a0 - 0.068, a0 + 0.068)
        # Projecting plinth pedestal & entablature ressaut block over each column pair
        yield "marble_white", regular_ring_block(R_OUT_BASE + 0.6, R_OUT_BASE + 3.15, y_bot, y_bot + 2.1, a0 - 0.085, a0 + 0.085)
        yield "marble_white", regular_ring_block(R_OUT_BASE + 0.6, R_OUT_BASE + 3.25, y_top - 2.6, y_top - 0.8, a0 - 0.09, a0 + 0.09)
        # Paired twin Corinthian columns standing proudly at radius R_OUT_BASE + 2.35!
        r_col = R_OUT_BASE + 2.35
        for side in (-0.82, 0.82):
            cx_c = r_col * ca + side * ta
            cz_c = r_col * sa + side * tb
            yield "marble_white", frustum(0.62, 0.56, y_bot + 2.0, y_bot + 2.6, cx_c, cz_c, sections=10)
            yield "marble_white", cylinder(0.48, y_bot + 2.55, y_top - 3.6, cx_c, cz_c, sections=10)
            yield "carving", frustum(0.52, 0.72, y_top - 3.65, y_top - 2.55, cx_c, cz_c, sections=8)
        # Sculpted double-volute attic pedestal atop each paired-column buttress
        yield "carving", regular_ring_block(R_OUT_BASE + 0.3, R_OUT_BASE + 1.8, y_top - 0.8, y_top + 1.6, a0 - 0.06, a0 + 0.06)

        # 2. Drum Curtain Wall & Classical Pedimented Window centered at angle am
        yield "travertine", regular_ring_block(R_IN_BASE, R_OUT_BASE, y_bot, y_win0, a0 + 0.065, a1 - 0.065)
        yield "travertine", regular_ring_block(R_IN_BASE, R_OUT_BASE, y_win1, y_top, a0 + 0.065, a1 - 0.065)
        # Interior paired pilasters flanking each drum window
        yield "marble_white", regular_ring_block(R_IN_BASE - 0.32, R_IN_BASE + 0.05, y_bot, y_top - 1.2, a0 - 0.055, a0 + 0.055)
        # Window jambs, glazing & alternating triangular / segmental classical pediments!
        yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(
            R_IN_BASE + 0.85, R_IN_BASE + 1.10, y_win0 + 0.1, y_win1 - 0.1, a0 + 0.085, a1 - 0.085
        )
        # Mullion cross-bar inside classical drum window
        yield "marble_white", regular_ring_block(
            R_IN_BASE + 0.78, R_IN_BASE + 1.18, 0.5 * (y_win0 + y_win1) - 0.14, 0.5 * (y_win0 + y_win1) + 0.14, a0 + 0.08, a1 - 0.08
        )
        # Alternating triangular (even k) & curved segmental (odd k) Baroque window pediments!
        if k % 2 == 0:
            # Triangular gable pediment
            for s_p in (-1.0, 1.0):
                p0 = ((R_OUT_BASE + 0.45) * cos(am + s_p * 0.11), y_win1 + 0.15, (R_OUT_BASE + 0.45) * sin(am + s_p * 0.11))
                p1 = ((R_OUT_BASE + 0.45) * cos(am), y_win1 + 1.55, (R_OUT_BASE + 0.45) * sin(am))
                yield from strut(p0, p1, 0.42, 0.34, "marble_white")
        else:
            # Curved segmental pediment arch
            pts_seg = [
                (
                    (R_OUT_BASE + 0.45) * cos(am + u * 0.11),
                    y_win1 + 0.15 + 1.25 * cos(0.5 * pi * u),
                    (R_OUT_BASE + 0.45) * sin(am + u * 0.11),
                )
                for u in np.linspace(-1.0, 1.0, 7)
            ]
            yield from rib_chain(pts_seg, 0.42, 0.34, "marble_white")

        # Continuous circular drum attic entablature & interior drum gallery cornice
        yield "marble_white", regular_ring_block(R_IN_BASE - 0.65, R_OUT_BASE + 1.35, y_top - 1.1, y_top + 0.45, a0, a1)


def _double_shell_coffered_dome_and_lantern():
    """16-ribbed double-shell dome with gilded coffered inner shell, lead outer shell, dormers & paired-column lantern."""
    n_rings = 12
    # 1. INNER COFFERED STRUCTURAL SHELL (deep sculpted coffers with gilded moldings!)
    for k in range(N_BAYS):
        a0 = k * tau / N_BAYS
        a1 = (k + 1) * tau / N_BAYS
        da = a1 - a0
        for ir in range(n_rings):
            t0, t1 = ir / n_rings, (ir + 1) / n_rings
            r0, y0 = _dome_rz(t0, outer=False)
            r1, y1 = _dome_rz(t1, outer=False)
            shell_t = 0.72 - 0.25 * t0
            # Recessed coffer backing slab
            yield "travertine", regular_ring_block(r0, r0 + shell_t, y0, y1, a0 + 0.08 * da, a1 - 0.08 * da, y0_out=y0, y1_out=y1)
            # Horizontal coffer band rib protruding inward + gilded trim every 2nd ring!
            if ir % 2 == 0:
                yield "marble_white", regular_ring_block(r0 - 0.32, r0 + 0.15, y0, y0 + 0.42, a0, a1)
                yield "gold", regular_ring_block(r0 - 0.38, r0 - 0.22, y0 + 0.08, y0 + 0.32, a0 + 0.12 * da, a1 - 0.12 * da)
            # Gilded coffer medallion rosette inside alternating coffers
            elif ir < n_rings - 1:
                am = 0.5 * (a0 + a1)
                rm = 0.5 * (r0 + r1) - 0.12
                ym = 0.5 * (y0 + y1)
                yield "gold", regular_ring_block(rm - 0.14, rm + 0.08, ym - 0.38, ym + 0.38, am - 0.16 * da, am + 0.16 * da)

    # 2. OUTER LEAD-CLAD RIBBED SHELL + 16 STRUCTURAL CAVITY RIBS + 16 BOLD TRAVERTINE EXTERIOR RIBS!
    for k in range(N_BAYS):
        a0 = k * tau / N_BAYS
        a1 = (k + 1) * tau / N_BAYS
        am = 0.5 * (a0 + a1)
        ca, sa = cos(a0), sin(a0)
        ta, tb = -sa, ca

        # Outer lead-sheathed curved dome gore panels
        for ir in range(n_rings):
            t0, t1 = ir / n_rings, (ir + 1) / n_rings
            r0, y0 = _dome_rz(t0, outer=True)
            r1, y1 = _dome_rz(t1, outer=True)
            t_out = 0.45
            c0, s0 = cos(a0 + 0.04), sin(a0 + 0.04)
            c1, s1 = cos(a1 - 0.04), sin(a1 - 0.04)
            yield "lead", hexa(
                ((r0 - t_out) * c0, y0, (r0 - t_out) * s0),
                (r0 * c0, y0, r0 * s0),
                ((r1 - t_out) * c0, y1, (r1 - t_out) * s0),
                (r1 * c0, y1, r1 * s0),
                ((r0 - t_out) * c1, y0, (r0 - t_out) * s1),
                (r0 * c1, y0, r0 * s1),
                ((r1 - t_out) * c1, y1, (r1 - t_out) * s1),
                (r1 * c1, y1, r1 * s1),
            )
            # Small Baroque dormer *oculi* vents dotting the outer lead dome in 3 staggered tiers!
            if (ir == 2 and k % 2 == 0) or (ir == 5 and k % 2 == 1) or (ir == 8 and k % 2 == 0):
                rm = 0.5 * (r0 + r1) + 0.25
                ym = 0.5 * (y0 + y1)
                cm, sm = cos(am), sin(am)
                yield "travertine", block(rm * cm - 0.55, rm * cm + 0.55, ym - 0.65, ym + 0.65, rm * sm - 0.55, rm * sm + 0.55)

        # Structural radial masonry rib inside the hollow cavity linking inner & outer shells!
        for ir in range(n_rings):
            t0, t1 = ir / n_rings, (ir + 1) / n_rings
            ri0, y0 = _dome_rz(t0, outer=False)
            ro0, _ = _dome_rz(t0, outer=True)
            ri1, y1 = _dome_rz(t1, outer=False)
            ro1, _ = _dome_rz(t1, outer=True)
            hw = 0.36 - 0.12 * t0
            yield "travertine", hexa(
                ((ri0 - 0.25) * ca - hw * ta, y0, (ri0 - 0.25) * sa - hw * tb),
                ((ro0 - 0.10) * ca - hw * ta, y0, (ro0 - 0.10) * sa - hw * tb),
                ((ri1 - 0.25) * ca - hw * ta, y1, (ri1 - 0.25) * sa - hw * tb),
                ((ro1 - 0.10) * ca - hw * ta, y1, (ro1 - 0.10) * sa - hw * tb),
                ((ri0 - 0.25) * ca + hw * ta, y0, (ri0 - 0.25) * sa + hw * tb),
                ((ro0 - 0.10) * ca + hw * ta, y0, (ro0 - 0.10) * sa + hw * tb),
                ((ri1 - 0.25) * ca + hw * ta, y1, (ri1 - 0.25) * sa + hw * tb),
                ((ro1 - 0.10) * ca + hw * ta, y1, (ro1 - 0.10) * sa + hw * tb),
            )

        # Bold projecting exterior travertine rib sweeping up the lead dome!
        rib_pts = []
        for j in range(n_rings + 1):
            ro, yr = _dome_rz(j / n_rings, outer=True)
            rib_pts.append(((ro + 0.28) * ca, yr, (ro + 0.28) * sa))
        yield from rib_chain(rib_pts, 0.78, 0.65, "marble_white", ref_normal=(ta, 0.0, tb))

    # 3. Concentric Tension Hoop Rings inside the double-shell cavity
    for t_h in (0.20, 0.48, 0.76):
        ri, yh = _dome_rz(t_h, outer=False)
        ro, _ = _dome_rz(t_h, outer=True)
        rm = 0.5 * (ri + ro)
        for k in range(N_BAYS):
            a0, a1 = k * tau / N_BAYS, (k + 1) * tau / N_BAYS
            yield "bronze", regular_ring_block(rm - 0.20, rm + 0.20, yh - 0.22, yh + 0.22, a0, a1)

    # 4. MICHELANGELO'S PAIRED-COLUMN LANTERN, CONICAL SPIRE & GILDED ORB (y = 76.2 to 95.8 m!)
    yl0 = Y_DOME_TOP
    # Circular compression collar around the dome oculus
    for k in range(16):
        a0, a1 = k * tau / 16.0, (k + 1) * tau / 16.0
        yield "marble_white", regular_ring_block(R_IN_TOP - 0.1, R_OUT_TOP + 0.95, yl0 - 0.4, yl0 + 1.8, a0, a1)

    yl_col0 = yl0 + 1.8
    yl_col1 = yl_col0 + 8.6
    r_lan = 3.25
    for k in range(8):
        ang = k * tau / 8.0
        ca, sa = cos(ang), sin(ang)
        ta, tb = -sa, ca
        # Paired lantern columns & radial flying volute scroll!
        for side in (-0.34, 0.34):
            yield "marble_white", cylinder(0.24, yl_col0, yl_col1, (r_lan + 0.45) * ca + side * ta, (r_lan + 0.45) * sa + side * tb, sections=8)
        yield from strut(
            ((r_lan + 0.95) * ca, yl_col0 + 0.5, (r_lan + 0.95) * sa),
            ((r_lan + 0.20) * ca, yl_col1 - 0.5, (r_lan + 0.20) * sa),
            0.34,
            0.48,
            "travertine",
            ref_normal=(ta, 0.0, tb),
        )
        # Tall arched lantern skylight glass between column pairs
        am = ang + pi / 8.0
        yield "glass_gold", regular_ring_block(r_lan - 0.15, r_lan + 0.08, yl_col0 + 0.6, yl_col1 - 0.9, ang + 0.14, ang + tau / 8.0 - 0.14)

    # Lantern entablature, stepped ribbed travertine spire & gilded bronze orb + cross!
    yield "marble_white", frustum(r_lan + 0.85, r_lan + 1.05, yl_col1 - 0.2, yl_col1 + 1.0, 0.0, 0.0, sections=16)
    y_sp0 = yl_col1 + 1.0
    y_sp1 = y_sp0 + 4.4
    yield "marble_white", frustum(r_lan + 0.2, 0.42, y_sp0, y_sp1, 0.0, 0.0, sections=16)
    # Gilded bronze orb (palla) & papal cross
    y_orb = y_sp1 + 1.15
    yield "gold", frustum(0.45, 0.30, y_sp1 - 0.1, y_orb - 0.8, 0.0, 0.0, sections=12)
    r_orb = 1.05
    for j in range(6):
        a0, a1 = -0.5 * pi + j * pi / 6.0, -0.5 * pi + (j + 1) * pi / 6.0
        yield "gold", frustum(max(0.08, r_orb * cos(a0)), max(0.08, r_orb * cos(a1)), y_orb + r_orb * sin(a0), y_orb + r_orb * sin(a1), 0.0, 0.0, sections=14)
    yc = y_orb + r_orb
    yield "gold", cylinder(0.12, yc - 0.1, yc + 2.7, 0.0, 0.0, sections=8)
    yield "gold", block(-0.95, 0.95, yc + 1.45, yc + 1.68, -0.10, 0.10)


def _bernini_baldachin():
    """Bernini's Baroque Bronze Baldachin directly beneath the dome with 4 helical Solomonic columns & volute canopy."""
    # Raised marble papal altar podium
    for s in range(3):
        y0 = Y_FLOOR + 0.12 + s * 0.24
        w = 5.4 - s * 0.45
        yield "marble_white", block(-w, w, y0, y0 + 0.24, -w, w)
    y_base = Y_FLOOR + 0.84
    # Papal Altar table at center
    yield "marble_white", block(-1.7, 1.7, y_base, y_base + 1.25, -1.1, 1.1)
    yield "gold", block(-1.82, 1.82, y_base + 1.22, y_base + 1.42, -1.2, 1.2)

    # 4 Colossal Twisted Helical Solomonic Bronze Columns at (±3.6, ±3.6)!
    y_ped1 = y_base + 2.8
    y_col1 = y_ped1 + 11.4
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            cx, cz = sx * 3.55, sz * 3.55
            # Polychrome marble pedestal base
            yield "marble_white", block(cx - 0.95, cx + 0.95, y_base, y_ped1, cz - 0.95, cz + 0.95)
            yield "gold", block(cx - 1.02, cx + 1.02, y_ped1 - 0.22, y_ped1 + 0.08, cz - 1.02, cz + 1.02)
            # Authentic helical twisting Solomonic column built as a smooth 18-segment 3D helix!
            helix_pts = []
            for j in range(19):
                t = j / 18.0
                ang = t * 3.0 * tau  # 3 full spiral twists!
                r_tw = 0.26 * sin(pi * t)  # gentle taper at base & top
                helix_pts.append((cx + r_tw * cos(ang), y_ped1 + t * (y_col1 - y_ped1), cz + r_tw * sin(ang)))
            yield from rib_chain(helix_pts, 0.72, 0.72, "bronze")
            # Gilded spiral laurel accent & Corinthian bronze capital
            yield "gold", frustum(0.55, 0.88, y_col1 - 0.85, y_col1 + 0.15, cx, cz, sections=8)
            yield "bronze", block(cx - 1.05, cx + 1.05, y_col1 + 0.12, y_col1 + 0.95, cz - 1.05, cz + 1.05)

            # Iconic Baroque S-scroll Dolphin Volute Rib sweeping from column corner to central crown orb!
            vol_pts = []
            for j in range(11):
                t = j / 10.0
                # S-curve in radius and height
                r_f = (1.0 - t) ** 1.15
                vy = y_col1 + 0.95 + 5.2 * (t + 0.18 * sin(tau * t))
                vol_pts.append((cx * r_f, vy, cz * r_f))
            yield from rib_chain(vol_pts, 0.42, 0.56, "bronze")
            # Gilded scroll angel statue perched at corner cornice
            yield "gold", frustum(0.42, 0.18, y_col1 + 0.95, y_col1 + 2.5, cx * 1.04, cz * 1.04, sections=6)

    # Draped Baroque bronze canopy cornice valance with gilded tassels
    for sz in (-3.55, 3.55):
        yield "bronze", block(-3.8, 3.8, y_col1 + 0.15, y_col1 + 1.15, sz - 0.35, sz + 0.35)
        yield "gold", block(-3.7, 3.7, y_col1 - 0.15, y_col1 + 0.18, sz - 0.38, sz + 0.38)
    for sx in (-3.55, 3.55):
        yield "bronze", block(sx - 0.35, sx + 0.35, y_col1 + 0.15, y_col1 + 1.15, -3.8, 3.8)
        yield "gold", block(sx - 0.38, sx + 0.38, y_col1 - 0.15, y_col1 + 0.18, -3.7, 3.7)
    # Central canopy ceiling & gilded crown orb + cross atop the 4 volutes (y = 21.8..24.4 m!)
    y_vtop = y_col1 + 6.15
    yield "gold", frustum(0.75, 0.55, y_vtop - 0.2, y_vtop + 0.85, 0.0, 0.0, sections=10)
    yield "gold", frustum(0.55, 0.55, y_vtop + 0.85, y_vtop + 1.55, 0.0, 0.0, sections=10)
    yield "gold", cylinder(0.09, y_vtop + 1.50, y_vtop + 3.0, 0.0, 0.0, sections=8)
    yield "gold", block(-0.62, 0.62, y_vtop + 2.25, y_vtop + 2.42, -0.08, 0.08)


def _bernini_piazza_colonnade():
    """Bernini's sweeping curved Tuscan colonnade embrace, central Vatican Obelisk & twin Baroque fountains."""
    cz_oval = -64.0
    rx_in, rz_in = 32.0, 22.0
    rx_out, rz_out = 39.5, 29.5
    y_col0 = Y_PIAZZA + 0.45
    y_col1 = y_col0 + 10.2
    y_ent1 = y_col1 + 2.4

    # Paved oval travertine Piazza San Pietro with radial marble compass sun-rays
    yield "plinth", block(-46.0, 46.0, 0.0, Y_PIAZZA, -98.0, -29.0)
    for k in range(16):
        a = k * tau / 16.0
        yield from strut(
            (3.0 * cos(a), Y_PIAZZA + 0.05, cz_oval + 3.0 * sin(a)),
            (29.0 * cos(a), Y_PIAZZA + 0.05, cz_oval + 19.5 * sin(a)),
            0.48,
            0.08,
            "marble_white",
        )

    # Two straight diagonal connecting gallery wings (Corridori / Piazza Retta) linking Maderno's facade to the curved colonnade!
    th_join = 0.26 * pi  # ~47 deg where curved hemicycle ends seamlessly meet the Corridori!
    for sx in (-1.0, 1.0):
        x_end_in = sx * rx_in * cos(th_join)
        x_end_out = sx * rx_out * cos(th_join)
        z_end_in = cz_oval + rz_in * sin(th_join)
        z_end_out = cz_oval + rz_out * sin(th_join)
        x_fac_in, x_fac_out = sx * 23.0, sx * 29.0
        z_fac = -30.2
        for j in range(6):
            t = j / 5.0
            for f_w in (0.1, 0.5, 0.9):
                xa = x_fac_in + f_w * (x_fac_out - x_fac_in)
                xb = x_end_in + f_w * (x_end_out - x_end_in)
                za = z_fac
                zb = z_end_in + f_w * (z_end_out - z_end_in)
                yield "marble_white", cylinder(0.46, y_col0, y_col1, xa + t * (xb - xa), za + t * (zb - za), sections=8)
        yield "travertine", hexa(
            (x_fac_in, y_col1, z_fac), (x_fac_out, y_col1, z_fac),
            (x_fac_in, y_ent1, z_fac), (x_fac_out, y_ent1, z_fac),
            (x_end_in, y_col1, z_end_in), (x_end_out, y_col1, z_end_out),
            (x_end_in, y_ent1, z_end_in), (x_end_out, y_ent1, z_end_out),
        )

    # Twin Sweeping Curved Semi-Elliptical Tuscan Colonnade Hemicycles (East +X & West -X arms!)
    # Each arm sweeps seamlessly from the Corridori around the oval piazza with Bernini's QUADRUPLE Tuscan column ranks!
    n_arc = 20
    for sx in (-1.0, 1.0):
        th_start = -0.34 * pi if sx > 0 else pi - th_join
        th_end = th_join if sx > 0 else pi + 0.34 * pi
        thetas = np.linspace(th_start, th_end, n_arc + 1)

        # Curved stepped colonnade plinth & sweeping classical entablature roof beam
        for j in range(n_arc):
            t0, t1 = thetas[j], thetas[j + 1]
            c0, s0 = cos(t0), sin(t0)
            c1, s1 = cos(t1), sin(t1)
            # Plinth slab
            yield "travertine", hexa(
                (rx_in * c0, Y_PIAZZA, cz_oval + rz_in * s0),
                (rx_out * c0, Y_PIAZZA, cz_oval + rz_out * s0),
                (rx_in * c0, y_col0, cz_oval + rz_in * s0),
                (rx_out * c0, y_col0, cz_oval + rz_out * s0),
                (rx_in * c1, Y_PIAZZA, cz_oval + rz_in * s1),
                (rx_out * c1, Y_PIAZZA, cz_oval + rz_out * s1),
                (rx_in * c1, y_col0, cz_oval + rz_in * s1),
                (rx_out * c1, y_col0, cz_oval + rz_out * s1),
            )
            # Curved classical entablature & flat parapet roof
            yield "travertine", hexa(
                ((rx_in - 0.5) * c0, y_col1, cz_oval + (rz_in - 0.5) * s0),
                ((rx_out + 0.5) * c0, y_col1, cz_oval + (rz_out + 0.5) * s0),
                ((rx_in - 0.5) * c0, y_ent1, cz_oval + (rz_in - 0.5) * s0),
                ((rx_out + 0.5) * c0, y_ent1, cz_oval + (rz_out + 0.5) * s0),
                ((rx_in - 0.5) * c1, y_col1, cz_oval + (rz_in - 0.5) * s1),
                ((rx_out + 0.5) * c1, y_col1, cz_oval + (rz_out + 0.5) * s1),
                ((rx_in - 0.5) * c1, y_ent1, cz_oval + (rz_in - 0.5) * s1),
                ((rx_out + 0.5) * c1, y_ent1, cz_oval + (rz_out + 0.5) * s1),
            )
            # Crown balustrade parapet along inner rim
            yield "marble_white", hexa(
                ((rx_in - 0.2) * c0, y_ent1, cz_oval + (rz_in - 0.2) * s0),
                ((rx_in + 0.5) * c0, y_ent1, cz_oval + (rz_in + 0.5) * s0),
                ((rx_in - 0.2) * c0, y_ent1 + 1.15, cz_oval + (rz_in - 0.2) * s0),
                ((rx_in + 0.5) * c0, y_ent1 + 1.15, cz_oval + (rz_in + 0.5) * s0),
                ((rx_in - 0.2) * c1, y_ent1, cz_oval + (rz_in - 0.2) * s1),
                ((rx_in + 0.5) * c1, y_ent1, cz_oval + (rz_in + 0.5) * s1),
                ((rx_in - 0.2) * c1, y_ent1 + 1.15, cz_oval + (rz_in - 0.2) * s1),
                ((rx_in + 0.5) * c1, y_ent1 + 1.15, cz_oval + (rz_in + 0.5) * s1),
            )

        # FOUR concentric ranks of classical Tuscan columns (Bernini's authentic quadruple colonnade!) + statues!
        for j, th in enumerate(thetas):
            ct, st = cos(th), sin(th)
            for frac in (0.06, 0.35, 0.65, 0.94):
                rx_c = rx_in + frac * (rx_out - rx_in)
                rz_c = rz_in + frac * (rz_out - rz_in)
                px, pz = rx_c * ct, cz_oval + rz_c * st
                yield "travertine", frustum(0.58, 0.52, y_col0, y_col0 + 0.55, px, pz, sections=8)
                yield "marble_white", cylinder(0.44, y_col0 + 0.52, y_col1 - 0.52, px, pz, sections=8)
                yield "carving", frustum(0.48, 0.62, y_col1 - 0.55, y_col1 + 0.05, px, pz, sections=8)
            # Sculpted Bernini rooftop saint statue aligned with every inner column!
            sx_s, sz_s = (rx_in + 0.2) * ct, cz_oval + (rz_in + 0.2) * st
            yield "marble_white", cylinder(0.32, y_ent1 + 1.10, y_ent1 + 3.25, sx_s, sz_s, sections=6)
            yield "marble_white", frustum(0.38, 0.16, y_ent1 + 3.15, y_ent1 + 3.95, sx_s, sz_s, sections=6)

    # Central Vatican Egyptian Granite Obelisk at (0, cz_oval) flanked by Twin Baroque Fountains!
    yield "travertine", frustum(3.6, 3.2, Y_PIAZZA, Y_PIAZZA + 1.2, 0.0, cz_oval, sections=4, phase=pi / 4.0)
    yield "marble_white", frustum(2.3, 1.9, Y_PIAZZA + 1.2, Y_PIAZZA + 5.8, 0.0, cz_oval, sections=4, phase=pi / 4.0)
    yield "granite", frustum(1.35, 0.72, Y_PIAZZA + 5.8, Y_PIAZZA + 22.8, 0.0, cz_oval, sections=4, phase=pi / 4.0)
    yield "granite", frustum(0.72, 0.06, Y_PIAZZA + 22.8, Y_PIAZZA + 24.4, 0.0, cz_oval, sections=4, phase=pi / 4.0)
    yield "gold", cylinder(0.08, Y_PIAZZA + 24.3, Y_PIAZZA + 26.2, 0.0, cz_oval, sections=6)
    yield "gold", block(-0.48, 0.48, Y_PIAZZA + 25.4, Y_PIAZZA + 25.58, cz_oval - 0.07, cz_oval + 0.07)

    # Twin Baroque Fountains (Maderno & Bernini) at (±16.5, cz_oval)
    for sx in (-1.0, 1.0):
        fx = sx * 16.5
        yield "marble_white", frustum(4.4, 4.6, Y_PIAZZA, Y_PIAZZA + 1.1, fx, cz_oval, sections=16)
        yield "water", frustum(3.9, 3.9, Y_PIAZZA + 0.75, Y_PIAZZA + 1.05, fx, cz_oval, sections=16)
        yield "marble_white", frustum(1.4, 0.85, Y_PIAZZA + 1.0, Y_PIAZZA + 3.2, fx, cz_oval, sections=12)
        yield "marble_white", frustum(2.4, 2.7, Y_PIAZZA + 3.1, Y_PIAZZA + 3.7, fx, cz_oval, sections=16)
        yield "water", frustum(0.55, 0.15, Y_PIAZZA + 3.6, Y_PIAZZA + 5.8, fx, cz_oval, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of St. Peter's Basilica & Colonnade."""
    yield from _basilica_core_and_facade()
    yield from _michelangelo_paired_column_drum()
    yield from _double_shell_coffered_dome_and_lantern()
    yield from _bernini_baldachin()
    yield from _bernini_piazza_colonnade()
