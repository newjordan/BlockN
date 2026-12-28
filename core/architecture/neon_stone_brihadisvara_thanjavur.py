"""Brihadisvara Great Chola Granite Temple (Peruvudaiyar Kovil, Thanjavur, 1010 CE).

Y-up, metres. Centered on the 66-metre hollow-corbelled 13-tier Dravidian Srivimana
(x = 0, z = 0), with the axial Maha-Mandapa hall, freestanding Nandi Mandapa pavilion
sheltering the monolithic granite Nandi bull, and monumental eastern Gopuram gateway
aligned along the +X (East) sacred axis inside the cloistered Prakara courtyard.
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
)

VIMANA_BASE_Y = 4.6
VIMANA_WALL_H = 14.0
TALAS_Y0 = VIMANA_BASE_Y + VIMANA_WALL_H  # 18.6 m
N_TALAS = 13


def _hollow_square_ring(cx, cz, y0, y1, hw_in, hw_out, role_a, role_b, *, n_sub=4, skip_east_door=False):
    """Yield watertight granite blocks forming a hollow square wall ring around (cx, cz)."""
    # 4 sides: North (-Z), South (+Z), West (-X), East (+X)
    # West & East span full width; North & South span between them to prevent corner overlap.
    t = hw_out - hw_in
    # North & South walls (along X from cx-hw_out to cx+hw_out)
    for side_z in (-1, 1):
        za = cz + side_z * hw_in if side_z > 0 else cz - hw_out
        zb = cz + side_z * hw_out if side_z > 0 else cz - hw_in
        xs = np.linspace(cx - hw_out, cx + hw_out, n_sub + 1)
        for i in range(n_sub):
            role = role_a if (i + (1 if side_z > 0 else 0)) % 2 == 0 else role_b
            yield role, block(float(xs[i]), float(xs[i + 1]), y0, y1, za, zb)
    # West & East walls (along Z from cz-hw_in to cz+hw_in)
    for side_x in (-1, 1):
        xa = cx + side_x * hw_in if side_x > 0 else cx - hw_out
        xb = cx + side_x * hw_out if side_x > 0 else cx - hw_in
        zs = np.linspace(cz - hw_in, cz + hw_in, n_sub + 1)
        for i in range(n_sub):
            if skip_east_door and side_x > 0 and (0.25 * n_sub <= i + 0.5 <= 0.75 * n_sub):
                continue
            role = role_a if (i + (1 if side_x > 0 else 0)) % 2 == 0 else role_b
            yield role, block(xa, xb, y0, y1, float(zs[i]), float(zs[i + 1]))


def srivimana_tower():
    """The colossal 66 m hollow-corbelled 13-tier Chola granite Srivimana, double Garbhagriha & 80-ton Shikhara!"""
    # 1. Molded Stepped Dravidian Adhishthana Plinth (y = 0.0..4.6 m, hw = 13.8 -> 12.6 m)
    plinth_steps = [
        (0.0, 1.0, 14.2, 'granite_dark'),
        (1.0, 2.0, 13.4, 'granite_ochre'),
        (2.0, 3.0, 13.8, 'granite_light'),   # projecting kumuda torus molding!
        (3.0, 3.9, 13.0, 'granite_dark'),    # recessed kantha frieze
        (3.9, 4.6, 13.5, 'granite_light'),   # crowning kapota cornice!
    ]
    for y0, y1, hw, role in plinth_steps:
        yield role, block(-hw, hw, y0, y1, -hw, hw)

    # 2. Double-Story Sculpted Granite Sanctum Body (y = 4.6..18.6 m):
    # Outer wall (hw = 12.2..11.2) + Inner Pradakshinapatha ambulatory corridor + Inner Garbhagriha Sanctum (hw = 6.2..4.6)!
    n_wc = 10
    dy_w = VIMANA_WALL_H / n_wc
    for c in range(n_wc):
        ya = VIMANA_BASE_Y + c * dy_w
        yb = ya + dy_w
        is_door = c < 5
        # Outer double-story Vimana wall with projecting central ratha bays & mid-height cornice at c == 5
        yield from _hollow_square_ring(0.0, 0.0, ya, yb, 10.6, 12.2, 'granite_ochre', 'granite_warm',
                                       n_sub=8, skip_east_door=is_door)
        if c in (4, 9):
            # Projecting carved Chola kapota eaves cornice dividing the 2 stories of the sanctum cube!
            yield from _hollow_square_ring(0.0, 0.0, ya + 0.5 * dy_w, yb + 0.15, 11.8, 13.0,
                                           'granite_light', 'granite_ochre', n_sub=8)
        # Inner Garbhagriha sanctum masonry wall creating the sacred dark circumambulatory corridor!
        yield from _hollow_square_ring(0.0, 0.0, ya, yb, 4.8, 6.2, 'granite_dark', 'granite_ochre',
                                       n_sub=6, skip_east_door=is_door)

    # Projecting carved Dravidian wall pilasters & niche shrines (Devakoshtas) framing N, S & W faces of the Sanctum!
    for side in range(4):
        if side == 0:
            continue  # East opens into Maha-Mandapa
        ang = side * 0.5 * pi
        ca, sa = cos(ang), sin(ang)
        for s_off in (-8.5, -4.2, 0.0, 4.2, 8.5):
            px = 12.45 * ca - s_off * sa
            pz = 12.45 * sa + s_off * ca
            yield 'granite_light' if s_off == 0.0 else 'granite_warm', block(
                px - 0.55, px + 0.55, VIMANA_BASE_Y, TALAS_Y0, pz - 0.55, pz + 0.55
            )

    # Colossal Monolithic Granite SHIVA LINGAM enshrined at the exact heart of the Garbhagriha (x = 0, z = 0)!
    yield 'lingam_dark', cylinder_y(2.35, VIMANA_BASE_Y, VIMANA_BASE_Y + 1.35, 0.0, 0.0, sections=16)  # Yoni-pitha pedestal
    yield 'lingam_dark', cylinder_y(1.85, VIMANA_BASE_Y + 1.35, VIMANA_BASE_Y + 1.85, 0.0, 0.0, sections=16)
    yield 'lingam_black', cylinder_y(0.95, VIMANA_BASE_Y + 1.85, VIMANA_BASE_Y + 5.25, 0.0, 0.0, sections=16, r_top=0.88)
    yield 'lingam_black', cylinder_y(0.88, VIMANA_BASE_Y + 5.25, VIMANA_BASE_Y + 5.75, 0.0, 0.0, sections=16, r_top=0.35)

    # 3. THIRTEEN HOLLOW-CORBELLED STEPPED DRAVIDIAN `TALAS` (y = 18.6..54.4 m)!
    # Each tier steps smoothly inward in a monumental hollow corbelled granite pyramid!
    h_talas = 35.8
    dh = h_talas / N_TALAS
    for t in range(N_TALAS):
        ya = TALAS_Y0 + t * dh
        yb = ya + dh
        f0 = t / N_TALAS
        hw_out = 11.4 - 6.8 * (f0 ** 0.96)
        hw_in = max(2.2, hw_out - 1.85)
        # Main stepped corbelled wall built from 2 staggered dressed-granite courses (hollow inside!)
        yield from _hollow_square_ring(0.0, 0.0, ya, ya + 0.34 * dh, hw_in, hw_out,
                                       'granite_ochre', 'granite_warm', n_sub=8)
        yield from _hollow_square_ring(0.0, 0.0, ya + 0.34 * dh, ya + 0.68 * dh, hw_in, hw_out - 0.12,
                                       'granite_warm', 'granite_ochre', n_sub=8)
        # Projecting carved kapota cornice rim crowning each tala
        yield from _hollow_square_ring(0.0, 0.0, ya + 0.68 * dh, yb, hw_in - 0.15, hw_out + 0.35,
                                       'granite_light', 'granite_ochre', n_sub=8)

        # Authentic Miniature Dravidian Shrine Parapets (`Hara`):
        # 4 Corner square domed KUTAS + axial barrel-vaulted SALAS on all 4 sides of EVERY tala!
        shrine_r = hw_out + 0.18
        sh_h = 0.72 * dh
        sh_w = max(0.62, 1.35 - 0.055 * t)
        # 4 Corner Kuta miniature domes
        for sx in (-1, 1):
            for sz in (-1, 1):
                kx, kz = sx * shrine_r, sz * shrine_r
                yield 'granite_light', block(kx - 0.5 * sh_w, kx + 0.5 * sh_w, ya + 0.35 * dh, ya + 0.35 * dh + 0.55 * sh_h,
                                             kz - 0.5 * sh_w, kz + 0.5 * sh_w)
                yield 'granite_ochre', cylinder_y(0.55 * sh_w, ya + 0.35 * dh + 0.55 * sh_h, ya + 0.35 * dh + sh_h,
                                                  kx, kz, sections=8, r_top=0.14)
        # Mid-side Sala miniature barrel-vaulted shrines (2 or 3 per side on lower tiers, 1 on upper tiers!)
        n_salas = 3 if t < 5 else (2 if t < 9 else 1)
        offsets = np.linspace(-0.55 * shrine_r, 0.55 * shrine_r, n_salas) if n_salas > 1 else [0.0]
        for off in offsets:
            for side in range(4):
                if side == 0:
                    sx, sz, wx, wz = shrine_r, float(off), 0.75 * sh_w, 1.35 * sh_w
                elif side == 1:
                    sx, sz, wx, wz = -shrine_r, float(off), 0.75 * sh_w, 1.35 * sh_w
                elif side == 2:
                    sx, sz, wx, wz = float(off), shrine_r, 1.35 * sh_w, 0.75 * sh_w
                else:
                    sx, sz, wx, wz = float(off), -shrine_r, 1.35 * sh_w, 0.75 * sh_w
                yield 'granite_light', block(sx - 0.5 * wx, sx + 0.5 * wx, ya + 0.35 * dh, ya + 0.35 * dh + 0.65 * sh_h,
                                             sz - 0.5 * wz, sz + 0.5 * wz)
                yield 'granite_dark', block(sx - 0.38 * wx, sx + 0.38 * wx, ya + 0.35 * dh + 0.65 * sh_h,
                                            ya + 0.35 * dh + 0.95 * sh_h, sz - 0.38 * wz, sz + 0.38 * wz)

    # 4. GRANITE `PHALAKA` CAP PLATFORM, GUARDIAN CORNER NANDIS, `GRIVA` NECK & 80-TON MONOLITHIC `SHIKHARA` CUPOLA!
    y_cap = TALAS_Y0 + h_talas  # 54.4 m
    yield 'granite_light', block(-4.85, 4.85, y_cap, y_cap + 1.15, -4.85, 4.85)
    # 4 Pairs of Sacred Granite Guardian Bulls (`Nandis`) seated at the 4 corners atop the 13th tala!
    for sx in (-1, 1):
        for sz in (-1, 1):
            nx, nz = sx * 3.85, sz * 3.85
            yield 'granite_warm', block(nx - 0.65, nx + 0.65, y_cap + 1.15, y_cap + 2.35, nz - 0.55, nz + 0.55)
            yield 'granite_light', cylinder_y(0.35, y_cap + 2.35, y_cap + 3.05, nx, nz, sections=8, r_top=0.22)

    # Octagonal Griva (neck drum) carrying the colossal 80-ton bulbous octagonal Shikhara cupola!
    y_griva = y_cap + 1.15
    yield 'granite_dark', cylinder_y(3.35, y_griva, y_griva + 1.85, 0.0, 0.0, sections=8)
    # Bulbous 8-lobed Dravidian `Shikhara` / `Kumbam` Cupola (y = 57.4..62.4 m)!
    y_shik0 = y_griva + 1.85
    h_shik = 5.0
    n_sr = 8
    for ir in range(n_sr):
        t0 = (ir / n_sr) * 0.92
        t1 = ((ir + 1) / n_sr) * 0.92
        # Bulbous bell-lotus cupola profile swelling to R=4.15 before curving cleanly to apex!
        r0 = max(0.55, 3.45 + 0.75 * sin(pi * t0) - 2.65 * (t0 ** 2.2))
        r1 = max(0.55, 3.45 + 0.75 * sin(pi * t1) - 2.65 * (t1 ** 2.2))
        y0 = h_shik * t0
        y1 = h_shik * t1
        for k in range(16):
            a0, a1 = k * (tau / 16.0), (k + 1) * (tau / 16.0)
            role = 'granite_light' if (ir + k) % 2 == 0 else 'granite_ochre'
            yield role, dome_course_block(0.0, y_shik0, 0.0, max(0.25, r0 - 0.65), y0, r0, y0,
                                          max(0.25, r1 - 0.65), y1, r1, y1, a0, a1)
    # Crowning Lotus Padma & 3.8 m Gilded Copper `Kalasha` Stupi Finial (reaching 66.2 m total height!)
    y_fin = y_shik0 + h_shik * 0.92
    yield 'gold', cylinder_y(1.35, y_fin - 0.15, y_fin + 0.55, 0.0, 0.0, sections=12, r_top=0.95)
    yield 'gold_bright', cylinder_y(0.72, y_fin + 0.55, y_fin + 1.55, 0.0, 0.0, sections=12, r_top=0.88)
    yield 'gold_bright', cylinder_y(0.88, y_fin + 1.55, y_fin + 2.65, 0.0, 0.0, sections=12, r_top=0.22)
    yield 'gold_bright', cylinder_y(0.22, y_fin + 2.65, y_fin + 4.15, 0.0, 0.0, sections=10, r_top=0.05)


def _mandapas_nandi_and_gopuram():
    """Axial Maha-Mandapa hall, freestanding Nandi Mandapa pavilion with monolithic bull, Gopuram & Prakara court!"""
    # Vast dressed-granite Chola temple courtyard paving (Prakara esplanade)
    yield 'courtyard_dark', block(-34.0, 82.0, -1.0, 0.0, -44.0, 44.0)
    for ix in range(12):
        x0 = -28.0 + ix * 9.0
        for iz in range(8):
            z0 = -36.0 + iz * 9.0
            role = 'courtyard_light' if (ix + iz) % 2 == 0 else 'courtyard'
            yield role, block(x0, x0 + 8.92, 0.0, 0.16, z0, z0 + 8.92)

    # 1. AXIAL MAHA-MANDAPA & MUKHA-MANDAPA ASSEMBLY HALLS (x = 12.2..40.5, z in [-10.5, +10.5])
    # Raised molded granite plinth matching the Vimana Adhishthana (y = 0.0..4.6 m)
    yield 'granite_dark', block(12.2, 41.2, 0.0, 1.8, -11.4, 11.4)
    yield 'granite_ochre', block(12.2, 40.6, 1.8, 3.8, -10.8, 10.8)
    yield 'granite_light', block(12.2, 41.0, 3.8, VIMANA_BASE_Y, -11.2, 11.2)

    # Twin Grand South & North Side Entrance Staircases ascending to Mukha-Mandapa porch (x = 34.5..39.5)!
    for side_z in (-1, 1):
        for s in range(9):
            sy = s * (VIMANA_BASE_Y / 9.0)
            sz0 = side_z * (11.2 + (8 - s) * 0.55)
            za, zb = min(sz0, sz0 + side_z * 0.60), max(sz0, sz0 + side_z * 0.60)
            yield 'granite_light' if s % 2 == 0 else 'granite_ochre', block(34.5, 39.2, 0.0, sy + 0.52, za, zb)
        # Curving elephant-trunk balustrade walls (`Yali` balustrades) flanking each staircase
        for dx_b in (34.1, 39.5):
            yield 'granite_warm', block(dx_b - 0.38, dx_b + 0.38, 0.0, VIMANA_BASE_Y + 0.85,
                                        min(side_z * 11.0, side_z * 16.0), max(side_z * 11.0, side_z * 16.0))

    # Pillared Interior Hallway + Side Walls of the Maha-Mandapa (y = 4.6..12.8 m)
    y_mh = 12.8
    for ix, px in enumerate(np.linspace(15.0, 39.0, 7)):
        for iz, pz in enumerate((-8.8, -4.4, 4.4, 8.8)):
            yield 'granite_ochre' if (ix + iz) % 2 == 0 else 'granite_light', block(
                px - 0.55, px + 0.55, VIMANA_BASE_Y, y_mh - 0.85, pz - 0.55, pz + 0.55
            )
            yield 'granite_light', block(px - 0.82, px + 0.82, y_mh - 0.85, y_mh - 0.35, pz - 0.82, pz + 0.82)
    # Side enclosure masonry walls with rhythmic recessed windows (N & S faces of Maha-Mandapa)
    for side_z in (-1, 1):
        wz = side_z * 10.2
        for k in range(8):
            xa = 12.5 + k * 3.4
            yield 'granite_warm' if k % 2 == 0 else 'granite_ochre', block(xa, xa + 2.6, VIMANA_BASE_Y, y_mh - 0.35, wz - 0.55, wz + 0.55)
    # Flat stone Mandapa roof slab + carved Dravidian parapet & miniature parapet shrines
    for ix in range(7):
        x0 = 12.4 + ix * 4.05
        yield 'mandapa_roof', block(x0, x0 + 4.0, y_mh - 0.35, y_mh + 0.45, -10.8, 10.8)
    for side_z in (-1, 1):
        for k in range(7):
            sx = 14.5 + k * 4.0
            yield 'granite_light', block(sx - 0.9, sx + 0.9, y_mh + 0.45, y_mh + 1.85, side_z * 10.3 - 0.45, side_z * 10.3 + 0.45)

    # 2. FREESTANDING PILLARED `NANDI MANDAPA` PAVILION & COLOSSAL MONOLITHIC GRANITE NANDI BULL (x = 53.5, z = 0)!
    nx_c = 53.5
    yield 'granite_dark', block(nx_c - 6.8, nx_c + 6.8, 0.0, 2.2, -6.4, 6.4)
    yield 'granite_light', block(nx_c - 6.4, nx_c + 6.4, 2.2, 2.8, -6.0, 6.0)
    # 12 perimeter sculpted Chola pillars supporting the open pavilion canopy
    for px in (nx_c - 5.2, nx_c - 1.8, nx_c + 1.8, nx_c + 5.2):
        for pz in (-4.8, 4.8):
            yield 'granite_ochre', block(px - 0.42, px + 0.42, 2.8, 8.6, pz - 0.42, pz + 0.42)
            yield 'granite_light', block(px - 0.68, px + 0.68, 8.6, 9.05, pz - 0.68, pz + 0.68)
    for pz in (-1.6, 1.6):
        for px in (nx_c - 5.2, nx_c + 5.2):
            yield 'granite_ochre', block(px - 0.42, px + 0.42, 2.8, 8.6, pz - 0.42, pz + 0.42)
    yield 'mandapa_roof', block(nx_c - 6.2, nx_c + 6.2, 9.05, 9.85, -5.8, 5.8)
    yield 'granite_light', block(nx_c - 6.6, nx_c + 6.6, 9.85, 10.65, -6.2, 6.2)

    # Iconic 20-ton Monolithic Carved Black-Granite SACRED BULL (`Nandi`) facing West (-X) toward Shiva!
    yield 'granite_light', block(nx_c - 3.3, nx_c + 3.3, 2.8, 3.65, -2.0, 2.0)  # carved pedestal
    yield 'lingam_dark', block(nx_c - 2.4, nx_c + 2.5, 3.65, 6.15, -1.35, 1.35)  # couchant bull torso
    yield 'lingam_black', cylinder_y(1.05, 5.65, 6.85, nx_c - 1.1, 0.0, sections=10, r_top=0.55)  # sacred hump
    yield 'lingam_dark', block(nx_c - 3.3, nx_c - 1.8, 5.45, 7.15, -0.78, 0.78)  # raised head looking West!
    yield 'lingam_black', block(nx_c - 3.6, nx_c - 2.9, 5.65, 6.45, -0.52, 0.52)  # snout

    # 3. MONUMENTAL EAST `GOPURAM` GATEWAY TOWER (`Keralantakan Tiruvasal`, x = 71.0, z = 0) & PRAKARA WALL!
    gx = 71.0
    # Lower monumental stone gateway base with central open axial passage (z in [-3.4, +3.4], y in [0..8.5])!
    for side_z in (-1, 1):
        za, zb = (3.4, 12.2) if side_z > 0 else (-12.2, -3.4)
        yield 'granite_dark', block(gx - 5.6, gx + 5.6, 0.0, 3.2, za, zb)
        yield 'granite_ochre', block(gx - 5.2, gx + 5.2, 3.2, 9.2, za, zb)
    yield 'granite_light', block(gx - 5.8, gx + 5.8, 9.2, 10.4, -12.6, 12.6)
    # 5 stepped rectangular Dravidian Gopuram tiers crowned by an iconic barrel-vaulted `Sala` roof + 5 golden kalashas!
    for t in range(5):
        ya = 10.4 + t * 2.55
        yb = ya + 2.55
        hw_x = 4.9 - t * 0.62
        hw_z = 11.4 - t * 1.15
        yield 'granite_ochre' if t % 2 == 0 else 'granite_warm', block(gx - hw_x, gx + hw_x, ya, ya + 2.0, -hw_z, hw_z)
        yield 'granite_light', block(gx - hw_x - 0.3, gx + hw_x + 0.3, ya + 2.0, yb, -hw_z - 0.3, hw_z + 0.3)
        # Miniature Dravidian Kuta & Sala shrines ringing every Gopuram tier!
        for sz in np.linspace(-hw_z + 0.6, hw_z - 0.6, 5):
            for sx in (-hw_x - 0.15, hw_x + 0.15):
                yield 'granite_light', block(gx + sx - 0.45, gx + sx + 0.45, ya + 0.6, ya + 2.1, float(sz) - 0.55, float(sz) + 0.55)
                yield 'granite_dark', block(gx + sx - 0.30, gx + sx + 0.30, ya + 2.1, yb + 0.25, float(sz) - 0.38, float(sz) + 0.38)
    # Barrel-vaulted `Sala` roof crowning the Gopuram (y = 23.15..26.8 m) + 5 gilded copper Kalasha finials!
    y_gtop = 10.4 + 5 * 2.55
    for ir in range(5):
        f0, f1 = ir / 5.0, (ir + 1) / 5.0
        wx_s = 2.4 * cos(0.46 * pi * f0)
        yield 'granite_light' if ir % 2 == 0 else 'granite_ochre', block(
            gx - wx_s, gx + wx_s, y_gtop + 3.4 * f0, y_gtop + 3.4 * f1, -6.2, 6.2
        )
    for kz in np.linspace(-4.8, 4.8, 5):
        yield 'gold_bright', cylinder_y(0.32, y_gtop + 3.4, y_gtop + 4.9, gx, float(kz), sections=8, r_top=0.08)

    # Cloistered Perimeter Prakara Granite Enclosure Walls framing North, South, West & East sides!
    # North & South walls (z = +-38.5, x in [-28, +72])
    for side_z in (-1, 1):
        wz = side_z * 38.5
        cz_in = wz - side_z * 4.1
        for k in range(25):
            xa = -28.0 + k * 4.0
            for c_w in range(3):
                wy0 = c_w * 1.95
                yield 'granite_ochre' if (k + c_w) % 2 == 0 else 'granite_warm', block(
                    xa, xa + 3.96, wy0, wy0 + 1.95, wz - 0.75, wz + 0.75
                )
            yield 'granite_light', block(xa, xa + 3.96, 5.85, 6.45, wz - 0.95, wz + 0.95)
            # Inner cloister colonnade pillar + flat stone cloister verandah roof
            yield 'granite_ochre', block(xa + 1.65, xa + 2.30, 0.0, 5.4, cz_in - 0.32, cz_in + 0.32)
            yield 'mandapa_roof', block(xa, xa + 3.96, 5.4, 5.95, min(wz, cz_in - side_z * 0.4), max(wz, cz_in - side_z * 0.4))
    # West wall (x = -28.5, z in [-38, +38]) with inner cloister verandah & East flanking walls (x = 71.0)
    for k in range(18):
        za = -38.0 + k * (76.0 / 18.0)
        zb = za + (76.0 / 18.0) - 0.04
        for c_w in range(3):
            wy0 = c_w * 1.95
            yield 'granite_ochre' if (k + c_w) % 2 == 0 else 'granite_warm', block(-29.2, -27.7, wy0, wy0 + 1.95, za, zb)
        yield 'granite_light', block(-29.4, -27.5, 5.85, 6.45, za, zb)
        yield 'granite_ochre', block(-24.8, -24.15, 0.0, 5.4, za + 1.7, za + 2.35)
        yield 'mandapa_roof', block(-28.4, -23.9, 5.4, 5.95, za, zb)
    for side_z in (-1, 1):
        for k in range(5):
            za = side_z * (12.6 + k * 5.15)
            z0, z1 = min(za, za + side_z * 5.10), max(za, za + side_z * 5.10)
            yield 'granite_ochre' if k % 2 == 0 else 'granite_warm', block(70.2, 71.8, 0.0, 5.8, z0, z1)
            yield 'granite_light', block(70.0, 72.0, 5.8, 6.45, z0, z1)


def members():
    """Yield watertight (role, Trimesh) Chola granite & gilded-copper members of Brihadisvara Temple."""
    yield from srivimana_tower()
    yield from _mandapas_nandi_and_gopuram()
