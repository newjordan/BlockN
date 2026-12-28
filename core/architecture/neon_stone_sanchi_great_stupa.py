"""Great Stupa of Sanchi & Four Carved Stone Torana Gateways (Maurya-Satavahana India, 3rd-1st c. BCE).

Y-up, metres. Centered on the 36.6 m-diameter hemispherical Anda sandstone dome (0, 0).
Features the raised circular Medhi circumambulation terrace, curved South double stairway
(Sopana), mortised monolithic stone Vedika railing (upright posts + triple lenticular rails
+ curved coping), four iconic triple-architrave volute-scroll Torana gateways crowned by
Dharmachakra wheels, crowning square Harmika balustrade, and triple Chattra umbrella spire.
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
)

MEDHI_R = 20.6
MEDHI_Y = 4.6
ANDA_R = 18.2
ANDA_TOP_Y = 19.2
VEDIKA_R = 24.4
CHATTRA_TOP_Y = 25.6


def torana_gateway(cx=0.0, cz=-27.2, y0=0.0):
    """Iconic Sanchi carved sandstone Torana gateway on canonical -Z face: twin pillars, 3 curved architraves, volutes & wheel."""
    pw = 2.15  # half-distance between the two monolithic square gateway pillars (4.3 m clear portal!)
    # 1. Twin Carved Square Monolithic Sandstone Pillars (y = 0..4.85 m) + Sculpted Capital Beasts (4.85..6.05 m)
    for sx in (-1, 1):
        px = cx + sx * pw
        yield 'sandstone_dark', block(px - 0.62, px + 0.62, y0, y0 + 0.55, cz - 0.62, cz + 0.62)
        for c in range(4):
            ya = y0 + 0.55 + c * 1.05
            yield 'sandstone' if c % 2 == 0 else 'carving', block(px - 0.46, px + 0.46, ya, ya + 1.05, cz - 0.46, cz + 0.46)
        # Sculpted four-lion / four-elephant capital block crowning each Torana pillar!
        yield 'carving', block(px - 0.72, px + 0.72, y0 + 4.75, y0 + 5.85, cz - 0.68, cz + 0.68)
        yield 'sandstone_light', block(px - 0.80, px + 0.80, y0 + 5.85, y0 + 6.18, cz - 0.72, cz + 0.72)
        # Sculpted Yakshi tree-spirit bracket curving gracefully from outer pillar shoulder up to lowest architrave!
        bx0 = px + sx * 0.45
        bx1 = px + sx * 1.85
        xa, xb = min(bx0, bx1), max(bx0, bx1)
        y_br = (y0 + 4.8 + 1.45 * _U) if sx > 0 else (y0 + 6.25 - 1.45 * _U)
        yield 'carving', hex_solid(np.column_stack((xa + (xb - xa) * _U, y_br + 0.32 * _V, (cz - 0.20) + 0.40 * _W)))

    # 2. THREE GRACEFULLY UPWARD-CURVED HORIZONTAL STONE ARCHITRAVES WITH SPIRAL VOLUTE SCROLL ENDS!
    arch_ys = (y0 + 6.22, y0 + 7.62, y0 + 9.02)
    half_spans = (4.65, 4.45, 4.25)
    for idx, (ay, hs) in enumerate(zip(arch_ys, half_spans)):
        n_seg = 14
        xs = np.linspace(-hs, hs, n_seg + 1)
        for i in range(n_seg):
            xa, xb = float(xs[i]), float(xs[i + 1])
            # Gentle upward arch bow peaking +0.52 m at center, swooping gracefully at ends!
            f0, f1 = xa / hs, xb / hs
            dy0 = 0.54 * (1.0 - f0 * f0)
            dy1 = 0.54 * (1.0 - f1 * f1)
            yc = ay + dy0 + (dy1 - dy0) * _U
            yield 'carving' if i % 2 == 0 else 'sandstone_light', hex_solid(np.column_stack((
                cx + xa + (xb - xa) * _U,
                yc + 0.62 * _V,
                (cz - 0.34) + 0.68 * _W,
            )))
        # Sculpted spiral volute scroll discs terminating BOTH ends of every architrave!
        for sx in (-1, 1):
            vx = cx + sx * (hs + 0.28)
            yield 'sandstone_light', block(vx - 0.38, vx + 0.38, ay - 0.12, ay + 0.72, cz - 0.42, cz + 0.42)
            yield 'carving', block(vx - 0.22, vx + 0.22, ay + 0.08, ay + 0.52, cz - 0.48, cz + 0.48)

    # Vertical carved spacing struts & die blocks interlocking between the 3 curved architraves!
    for ay0, ay1 in ((arch_ys[0], arch_ys[1]), (arch_ys[1], arch_ys[2])):
        for sx_pos in (-2.15, -1.05, 0.0, 1.05, 2.15):
            px = cx + sx_pos
            f = sx_pos / 4.45
            bow = 0.54 * (1.0 - f * f)
            w_st = 0.36 if abs(sx_pos) > 1.8 else 0.18
            yield 'sandstone', block(px - w_st, px + w_st, ay0 + bow + 0.55, ay1 + bow + 0.08, cz - 0.26, cz + 0.26)

    # 3. CROWNING ASHOKAN DHARMACHAKRA (Wheel of the Law) & Flanking Triratna Trident Finials!
    y_top = arch_ys[2] + 1.15
    # Central stone pedestal + 12-spoke carved circular Dharmachakra wheel facing -Z!
    yield 'carving', block(cx - 0.55, cx + 0.55, y_top - 0.1, y_top + 0.45, cz - 0.32, cz + 0.32)
    r_wh = 0.88
    y_wh = y_top + 0.45 + r_wh
    for k in range(12):
        a0, a1 = k * tau / 12, (k + 1) * tau / 12
        r_r = (r_wh - 0.24) + 0.24 * _U
        ang = a0 + (a1 - a0) * _V
        yield 'gold' if k % 2 == 0 else 'carving', hex_solid(np.column_stack((
            cx + r_r * np.cos(ang), y_wh + r_r * np.sin(ang), (cz - 0.18) + 0.36 * _W
        )))
    yield 'gold', block(cx - 0.22, cx + 0.22, y_wh - 0.22, y_wh + 0.22, cz - 0.24, cz + 0.24)
    # Flanking sculpted Triratna (Three-Jewel trident) finials above the pillar axes!
    for sx in (-1, 1):
        tx = cx + sx * pw
        yield 'carving', block(tx - 0.24, tx + 0.24, y_top - 0.2, y_top + 1.15, cz - 0.22, cz + 0.22)
        yield 'sandstone_light', block(tx - 0.58, tx + 0.58, y_top + 0.55, y_top + 0.88, cz - 0.20, cz + 0.20)
        for dx_t in (-0.44, 0.0, 0.44):
            yield 'carving', block(tx + dx_t - 0.11, tx + dx_t + 0.11, y_top + 0.88, y_top + 1.48, cz - 0.18, cz + 0.18)


def _medhi_anda_harmika_and_chattra():
    """Circular stone plaza, Medhi terrace, double Sopana stairs, 36.6 m Anda dome, Harmika & triple Chattra."""
    # Broad paved sandstone ceremonial platform (R = 32 m)
    yield 'plinth', cylinder_y(33.0, -1.4, -0.35, 0.0, 0.0, sections=48)
    yield 'pavement', cylinder_y(31.5, -0.35, 0.0, 0.0, 0.0, sections=48)

    # 1. Raised Circular Circumambulation Terrace (Medhi: R = 20.6 m, y = 0.0..4.6 m) built in 7 fine ashlar courses!
    n_az = 72
    da = tau / n_az
    for c in range(7):
        ya = c * (MEDHI_Y / 7)
        yb = (c + 1) * (MEDHI_Y / 7)
        for i in range(n_az):
            a0, a1 = i * da, (i + 1) * da
            role = 'sandstone' if (c + i) % 2 == 0 else 'sandstone_warm'
            yield role, ring_wedge(14.5, MEDHI_R, ya, yb, a0, a1)
    # Upper Medhi circumambulation floor deck (r = 0.2..20.6) & solid inner rubble core (leaving central relic vault!)
    yield 'sandstone_dark', cylinder_y(14.6, 0.0, MEDHI_Y - 0.2, 0.0, 0.0, sections=32)
    yield 'pavement', cylinder_y(MEDHI_R + 0.1, MEDHI_Y - 0.2, MEDHI_Y, 0.0, 0.0, sections=48)

    # Upper Medhi Stone Balustrade Railing (Vedika ringing the Medhi edge, leaving South Sopana entry open!)
    for i in range(64):
        a0 = i * tau / 64
        a1 = (i + 1) * tau / 64
        am = 0.5 * (a0 + a1)
        # Open South entry gap around angle -pi/2 (3*pi/2)
        if abs((am - 1.5 * pi + pi) % tau - pi) < 0.14:
            continue
        # Upright post + 3 lenticular rail bars + curved stone coping
        yield 'vedika', ring_wedge(MEDHI_R - 0.55, MEDHI_R - 0.15, MEDHI_Y, MEDHI_Y + 1.55, a0, a0 + 0.26 * (tau / 64))
        for ry in (0.35, 0.78, 1.20):
            yield 'sandstone_light', ring_wedge(MEDHI_R - 0.46, MEDHI_R - 0.24, MEDHI_Y + ry, MEDHI_Y + ry + 0.22,
                                                a0 + 0.24 * (tau / 64), a1)
        yield 'vedika_cap', ring_wedge(MEDHI_R - 0.62, MEDHI_R - 0.08, MEDHI_Y + 1.55, MEDHI_Y + 1.92, a0, a1)

    # Curved South Double Ceremonial Stairway (Sopana) ascending the Medhi drum on -Z side!
    yield 'sandstone_light', block(-3.2, 3.2, 0.0, MEDHI_Y, -(MEDHI_R + 3.4), -MEDHI_R + 0.6)
    for sx in (-1, 1):
        for s in range(14):
            ya = s * (MEDHI_Y / 14)
            yb = (s + 1) * (MEDHI_Y / 14)
            x0 = sx * (3.2 + (13 - s) * 0.45)
            x1 = sx * (3.2 + (14 - s) * 0.45)
            xa, xb = min(x0, x1), max(x0, x1)
            yield 'sandstone_light', block(xa, xb, 0.0, yb, -(MEDHI_R + 3.2), -(MEDHI_R + 0.2))
            # Stepped staircase stone balustrade railing!
            yield 'vedika', block(xa, xb, yb, yb + 1.35, -(MEDHI_R + 3.45), -(MEDHI_R + 3.05))

    # 2. COLOSSAL 36.6 m HEMISPHERICAL SANDSTONE DOME (ANDA: R = 18.2 m, y = 4.6..19.2 m)!
    # Built in 12 coursed masonry latitude rings x 48 blocks, enclosing a central relic chamber & golden relic casket!
    # Central relic chamber floor & sacred golden Stupa Relic Casket (Sariputta & Mahamoggallana relics!)
    yield 'sandstone_dark', cylinder_y(3.4, MEDHI_Y, MEDHI_Y + 0.45, 0.0, 0.0, sections=16)
    yield 'gold', cylinder_y(0.95, MEDHI_Y + 0.45, MEDHI_Y + 1.65, 0.0, 0.0, sections=14, r_top=0.82)
    yield 'gold', cylinder_y(1.05, MEDHI_Y + 1.65, MEDHI_Y + 2.35, 0.0, 0.0, sections=14, r_top=0.25)

    n_rings = 18
    # Slightly flattened top crown (phi up to 0.44 * pi) so the square Harmika sits flat on the dome apex!
    phis = np.linspace(0.0, 0.44 * pi, n_rings + 1)
    rise_anda = ANDA_TOP_Y - MEDHI_Y  # 14.6 m
    for j in range(n_rings):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, yy0 = ANDA_R * cos(p0), rise_anda * sin(p0)
        r1, yy1 = ANDA_R * cos(p1), rise_anda * sin(p1)
        th = 2.6 - 0.6 * (j / n_rings)
        for i in range(n_az):
            a0, a1 = i * da, (i + 1) * da
            role = 'anda' if (i + j) % 2 == 0 else ('anda_warm' if (i + j) % 3 == 0 else 'sandstone')
            yield role, dome_course_block(
                0.0, MEDHI_Y, 0.0,
                max(3.2, r0 - th), yy0, r0, yy0,
                max(3.2, r1 - th), yy1, r1, yy1,
                a0, a1,
            )
    # Flat circular sandstone crown platform closing the dome apex beneath the Harmika
    r_flat = ANDA_R * cos(float(phis[-1]))
    y_flat = MEDHI_Y + rise_anda * sin(float(phis[-1]))
    yield 'sandstone_light', cylinder_y(r_flat + 0.4, y_flat - 0.6, y_flat + 0.25, 0.0, 0.0, sections=24)

    # 3. CROWNING SQUARE HARMIKA STONE BALUSTRADE & TRIPLE CHATTRA UMBRELLA SPIRE (y = 19.0..25.6 m)!
    yh = y_flat + 0.25
    hh = 3.25  # 6.5 x 6.5 m square Harmika stone railing!
    def harmika_side():
        # 5 upright carved posts + 3 horizontal rails + top coping stone along z = -hh
        for k in range(5):
            px = -hh + k * (2.0 * hh / 4)
            yield 'vedika', block(px - 0.22, px + 0.22, yh, yh + 2.05, -hh - 0.22, -hh + 0.22)
        for ry in (0.42, 0.96, 1.50):
            yield 'sandstone_light', block(-hh, hh, yh + ry, yh + ry + 0.26, -hh - 0.14, -hh + 0.14)
        yield 'vedika_cap', block(-hh - 0.28, hh + 0.28, yh + 2.05, yh + 2.52, -hh - 0.28, -hh + 0.28)
    hside = list(harmika_side())
    for k in range(4):
        yield from rotate_y(hside, k * 0.5 * pi)

    # Central stone Yashti mast & TRIPLE DIMINISHING CARVED STONE CHATTRA UMBRELLAS!
    yield 'sandstone_dark', block(-1.15, 1.15, yh, yh + 1.05, -1.15, 1.15)
    yield 'sandstone_light', cylinder_y(0.36, yh + 1.05, yh + 6.45, 0.0, 0.0, sections=14, r_top=0.22)
    for dy_u, ru in ((2.65, 2.35), (4.05, 1.92), (5.35, 1.48)):
        yield 'carving', cylinder_y(ru, yh + dy_u, yh + dy_u + 0.36, 0.0, 0.0, sections=20, r_top=ru * 0.92)
        yield 'sandstone_light', cylinder_y(ru * 0.92, yh + dy_u + 0.36, yh + dy_u + 0.62, 0.0, 0.0, sections=20, r_top=ru * 0.35)
    yield 'gold', cylinder_y(0.28, yh + 6.1, yh + 6.85, 0.0, 0.0, sections=12, r_top=0.06)


def _ground_vedika_railing_and_four_toranas():
    """Complete monolithic mortised ground Vedika stone railing (96 posts x 3 rails) + 4 Cardinal Torana Gateways!"""
    # 96 monolithic upright stone posts + 3 horizontal lenticular crossbars + curved coping around R = VEDIKA_R!
    n_posts = 96
    da = tau / n_posts
    for i in range(n_posts):
        a0 = i * da
        a1 = (i + 1) * da
        am = 0.5 * (a0 + a1)
        # Leave 4 cardinal ceremonial entrance gaps at 0, pi/2, pi, 3*pi/2 (width ~ 0.17 rad = ~4.2 m!)
        is_gap = any(abs((am - ca + pi) % tau - pi) < 0.095 for ca in (0.0, 0.5 * pi, pi, 1.5 * pi))
        if is_gap:
            continue
        # Upright octagonal-profile stone Vedika post (Thaba, height 3.0 m)
        yield 'vedika', ring_wedge(VEDIKA_R - 0.36, VEDIKA_R + 0.36, 0.0, 2.85, a0, a0 + 0.32 * da)
        # THREE mortised horizontal lenticular crossbars (Suchi) bridging to the next upright post!
        for ry in (0.55, 1.32, 2.10):
            yield 'sandstone_light', ring_wedge(VEDIKA_R - 0.22, VEDIKA_R + 0.22, ry, ry + 0.42, a0 + 0.30 * da, a1)
        # Continuous rounded monolithic stone coping (Ushnisha) crowning the Vedika railing!
        yield 'vedika_cap', ring_wedge(VEDIKA_R - 0.42, VEDIKA_R + 0.42, 2.85, 3.45, a0, a1)

    # FOUR ICONIC CARVED STONE TORANA GATEWAYS standing proudly at North, South, East, and West!
    # Plus L-shaped baffle flank railings turning outward from the Vedika to frame each Torana entry!
    torana_base = list(torana_gateway(0.0, -(VEDIKA_R + 2.8), 0.0))
    for k in range(4):
        yield from rotate_y(torana_base, k * 0.5 * pi)
        # L-shaped protective Vedika baffle spur on left of each cardinal Torana
        def baffle_spur():
            yield 'vedika', block(2.2, 2.75, 0.0, 3.35, -(VEDIKA_R + 2.8), -VEDIKA_R)
            yield 'vedika_cap', block(-2.75, 2.75, 0.0, 0.35, -(VEDIKA_R + 3.4), -(VEDIKA_R + 2.2))
        yield from rotate_y(baffle_spur(), k * 0.5 * pi)


def members():
    """Yield watertight (role, Trimesh) sandstone masonry & carved Torana members of Sanchi Great Stupa."""
    yield from _medhi_anda_harmika_and_chattra()
    yield from _ground_vedika_railing_and_four_toranas()
