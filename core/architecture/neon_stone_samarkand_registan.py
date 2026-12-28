"""Ulugh Beg Madrasa & Timurid Fluted Melon-Dome Ensemble (Registan Square, Samarkand, 1417-1420 CE).

Y-up, metres. Centered on the square four-iwan student courtyard (sahn).
Grand 34.5 m star-mosaic Timurid entrance pishtaq faces -Z onto Registan Square,
flanked by twin 20-ribbed fluted turquoise melon domes (gumbaz) over vaulted
darskhana lecture halls and twin 33.5 m banna'i-tiled corner minarets.
"""
from math import cos, pi, sin, tau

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
)

COURT_HALF = 16.5
PISHTAQ_H = 34.5
MELON_RIBS = 20
DOME_CENTERS = ((-17.2, -16.8), (17.2, -16.8))
MINARET_POS = ((-25.8, -23.6), (25.8, -23.6))


def fluted_melon_dome(cx, cz, y_base, r_drum, drum_h, dome_h, *, n_ribs=MELON_RIBS):
    """Authentic Timurid Samarkand double-shell 20-ribbed fluted turquoise melon dome (gumbaz)."""
    # 1. Tall Cylindrical Epigraphic Drum (y_base .. y_base + drum_h) with Kufic gold-and-cobalt bands!
    n_az = n_ribs * 2  # 40 azimuthal segments: alternating rib crest & groove valley!
    da = tau / n_az
    for i in range(n_az):
        a0, a1 = i * da, (i + 1) * da
        # Lower drum brick-and-cobalt base
        yield 'cobalt' if i % 2 == 0 else 'brick', ring_wedge(r_drum - 0.85, r_drum, y_base, y_base + drum_h * 0.45, a0, a1, cx=cx, cz=cz)
        # Bold white-and-gold Timurid Kufic epigraphic collar band around upper drum!
        yield 'gold' if i % 3 == 0 else ('cobalt' if i % 3 == 1 else 'turquoise'), ring_wedge(
            r_drum - 0.85, r_drum + 0.08, y_base + drum_h * 0.45, y_base + drum_h * 0.84, a0, a1, cx=cx, cz=cz
        )
        # Stalactite muqarnas transition cornice ring at top of drum
        yield 'turquoise_bright' if i % 2 == 0 else 'gold', ring_wedge(
            r_drum - 0.85, r_drum + 0.34, y_base + drum_h * 0.84, y_base + drum_h, a0, a1, cx=cx, cz=cz
        )

    # 2. Inner Structural Brick Saucer Dome Ceiling inside the Lecture Hall (true double-shell!)
    n_in = 7
    phis_in = np.linspace(0.0, 0.46 * pi, n_in + 1)
    for j in range(n_in):
        p0, p1 = float(phis_in[j]), float(phis_in[j + 1])
        r0, yy0 = (r_drum - 0.85) * cos(p0), (drum_h * 0.92) * sin(p0)
        r1, yy1 = (r_drum - 0.85) * cos(p1), (drum_h * 0.92) * sin(p1)
        for i in range(20):
            a0, a1 = i * tau / 20, (i + 1) * tau / 20
            yield 'brick' if (i + j) % 2 == 0 else 'gold', dome_course_block(
                cx, y_base, cz,
                r0, yy0, r0 + 0.52 * cos(p0), yy0 + 0.52 * sin(p0),
                r1, yy1, r1 + 0.52 * cos(p1), yy1 + 0.52 * sin(p1),
                a0, a1,
            )

    # 3. OUTER DEEPLY-FLUTED 20-RIBBED MELON-GADROONED TURQUOISE DOME (y_base + drum_h .. top)!
    y_d0 = y_base + drum_h
    n_rings = 12
    ts = np.linspace(0.0, 0.96, n_rings + 1)

    def melon_r(t):
        if t <= 0.28:
            s = t / 0.28
            return r_drum * (1.0 + 0.14 * sin(0.5 * pi * s))
        s = (t - 0.28) / 0.72
        return r_drum * 1.14 * (cos(0.465 * pi * s) ** 0.90)

    for j in range(n_rings):
        t0, t1 = float(ts[j]), float(ts[j + 1])
        rb0, yy0 = melon_r(t0), dome_h * (t0 ** 0.92)
        rb1, yy1 = melon_r(t1), dome_h * (t1 ** 0.92)
        # Fluted melon rib depth swells boldly at the equator and tapers gracefully into the crown!
        rib_amp0 = 0.58 * sin(pi * t0) ** 0.55 + 0.14 * (1.0 - t0)
        rib_amp1 = 0.58 * sin(pi * t1) ** 0.55 + 0.14 * (1.0 - t1)
        for i in range(n_az):
            a0, a1 = i * da, (i + 1) * da
            # Alternating raised melon flute crests (even i) and recessed shadow grooves (odd i)!
            is_crest = (i % 2 == 0)
            r0_out = rb0 + (rib_amp0 if is_crest else 0.0)
            r1_out = rb1 + (rib_amp1 if is_crest else 0.0)
            r0_in = max(0.32, rb0 - 0.55)
            r1_in = max(0.32, rb1 - 0.55)
            role = 'turquoise_bright' if is_crest else 'cobalt'
            yield role, dome_course_block(
                cx, y_d0, cz,
                r0_in, yy0, r0_out, yy0,
                r1_in, yy1, r1_out, yy1,
                a0, a1,
            )

    # Crown turquoise cap & golden Timurid finial spire
    y_top = y_d0 + dome_h * 0.97
    yield 'turquoise_bright', cylinder_y(r_drum * 0.26, y_top - 0.3, y_top + 0.5, cx, cz, sections=12, r_top=0.35)
    yield 'gold', cylinder_y(0.14, y_top + 0.5, y_top + 3.8, cx, cz, sections=10, r_top=0.05)
    for gy, gr in ((1.1, 0.42), (2.0, 0.32), (2.8, 0.22)):
        yield 'gold', cylinder_y(gr, y_top + gy, y_top + gy + 0.38, cx, cz, sections=10, r_top=gr * 0.7)


def _timurid_minaret(cx, cz, y0, height, r_base, *, lean_x=0.0):
    """Soaring Timurid Samarkand corner minaret with geometric banna'i tile bands & muqarnas crown."""
    # Octagonal marble/brick socle
    yield 'marble', cylinder_y(r_base * 1.18, y0, y0 + 2.4, cx, cz, sections=8, r_top=r_base * 1.05)
    n_bands = 16
    shaft_h = height - 4.8
    dh = shaft_h / n_bands
    for b in range(n_bands):
        ya = y0 + 2.4 + b * dh
        yb = ya + dh
        f0, f1 = b / n_bands, (b + 1) / n_bands
        r0 = r_base * (1.0 - 0.20 * f0)
        r1 = r_base * (1.0 - 0.20 * f1)
        # Authentic subtle outward lean of Ulugh Beg's famous corner minarets!
        mx = cx + lean_x * f0
        role = ('bannai' if b % 4 in (0, 2) else ('turquoise' if b % 4 == 1 else 'cobalt'))
        yield role, cylinder_y(r0, ya, yb, mx, cz, sections=16, r_top=r1)
        if b in (4, 9, 14):
            yield 'gold', cylinder_y(r1 + 0.08, yb - 0.32, yb, mx, cz, sections=16)

    # Projecting honeycomb muqarnas cornice crown at top of Timurid minaret
    top_x = cx + lean_x
    ty = y0 + 2.4 + shaft_h
    tr = r_base * 0.80
    for k in range(12):
        a0 = k * tau / 12
        a1 = a0 + 0.65 * (tau / 12)
        yield 'cobalt', ring_wedge(tr - 0.05, tr + 0.38, ty, ty + 0.75, a0, a1, cx=top_x, cz=cz)
        yield 'turquoise_bright', ring_wedge(tr - 0.05, tr + 0.72, ty + 0.75, ty + 1.45, a0, a1, cx=top_x, cz=cz)
    yield 'gold', cylinder_y(tr + 0.78, ty + 1.45, ty + 2.2, top_x, cz, sections=16)


def _grand_star_mosaic_pishtaq():
    """Towering 34.5 m Timurid star-mosaic entrance pishtaq facing -Z onto Registan Square!"""
    z_front = -24.0
    depth = 6.8
    hw = 12.2          # 24.4 m wide soaring pishtaq!
    arch_half = 7.4
    arch_spring = 14.5
    arch_rise = 12.2   # soaring pointed Timurid arch peaking at y = 26.7 m!

    # Left & right colossal pishtaq piers with vertical turquoise mosaic cartouches & braided corner cables
    for sx in (-1, 1):
        xa, xb = (arch_half, hw) if sx > 0 else (-hw, -arch_half)
        yield 'brick', block(xa, xb, 0.0, PISHTAQ_H, z_front, z_front + depth)
        # Stacked recessed lapis & turquoise tilework cartouche panels on the front pier faces!
        xm = 0.5 * (xa + xb)
        pw = (xb - xa) * 0.36
        for k in range(5):
            ya = 1.6 + k * 6.2
            yield 'cobalt' if k % 2 == 0 else 'turquoise', block(xm - pw, xm + pw, ya, ya + 5.2, z_front - 0.18, z_front + 0.05)
            yield 'gold', block(xm - pw * 0.55, xm + pw * 0.55, ya + 1.2, ya + 4.0, z_front - 0.24, z_front - 0.12)
        # Braided turquoise cylindrical corner cable molding soaring full 34.5 m height!
        yield 'turquoise_bright', cylinder_y(0.55, 0.0, PISHTAQ_H, sx * hw, z_front, sections=12)
        yield 'gold', cylinder_y(0.60, PISHTAQ_H - 1.4, PISHTAQ_H + 0.25, sx * hw, z_front, sections=12)

    # Grand Pointed Timurid Entrance Arch Voussoirs (facing -Z)
    yield from pointed_voussoir_arch(
        0.0, arch_spring, z_front + 0.55, arch_half, arch_rise, 1.05, 1.45, 11,
        axis='z', role='turquoise_bright', keystone_role='gold'
    )

    # CELESTIAL STAR-MOSAIC SPANDREL TYMPANUM (Ulugh Beg's signature astronomical star field!)
    crown_y = arch_spring + arch_rise + 0.65
    n_sp = 8
    for k in range(n_sp):
        ya = arch_spring + k * ((crown_y - arch_spring) / n_sp)
        yb = arch_spring + (k + 1) * ((crown_y - arch_spring) / n_sp)
        frac = min(1.0, max(0.0, (ya - arch_spring) / arch_rise))
        open_x = arch_half * ((1.0 - frac ** 1.35) ** 0.55)
        if open_x < arch_half - 0.15:
            for sx in (-1, 1):
                xa, xb = (open_x, arch_half + 0.2) if sx > 0 else (-arch_half - 0.2, -open_x)
                yield 'cobalt', block(xa, xb, ya, yb, z_front - 0.06, z_front + 1.4)
                # Golden astronomical star tile inlay bosses across the cobalt spandrel sky!
                if xb - xa > 1.1 and k % 2 == 1:
                    sm = 0.5 * (xa + xb)
                    yield 'gold', block(sm - 0.42, sm + 0.42, ya + 0.25, yb - 0.25, z_front - 0.20, z_front)
    # Monumental Upper Epigraphic Frieze & Projecting Turquoise Cornice Crown (y = 27.3..34.5)
    yield 'cobalt', block(-hw + 0.3, hw - 0.3, crown_y, PISHTAQ_H - 2.2, z_front - 0.12, z_front + 1.8)
    for k in range(11):
        sx = -10.0 + k * 2.0
        yield 'gold' if k % 2 == 0 else 'turquoise_bright', block(sx - 0.55, sx + 0.55, crown_y + 1.2, PISHTAQ_H - 3.2, z_front - 0.24, z_front)
    yield 'gold', block(-hw - 0.1, hw + 0.1, PISHTAQ_H - 2.2, PISHTAQ_H - 1.1, z_front - 0.25, z_front + 2.0)
    yield 'turquoise_bright', block(-hw - 0.3, hw + 0.3, PISHTAQ_H - 1.1, PISHTAQ_H + 0.25, z_front - 0.38, z_front + 3.2)

    # Recessed Deep Half-Octagonal Vaulted Entrance Niche with 5 stepped cascading turquoise/gold vault ribs!
    for step in range(6):
        ya = arch_spring + step * 1.95
        yb = ya + 1.95
        ins = step * 0.95
        yield 'cobalt' if step % 2 == 0 else 'turquoise', block(
            -arch_half + ins, arch_half - ins, ya, yb, z_front + depth - 1.4 - step * 0.65, z_front + depth
        )
        yield 'gold', block(
            -arch_half + ins - 0.1, arch_half - ins + 0.1, yb - 0.22, yb + 0.06,
            z_front + depth - 1.55 - step * 0.65, z_front + depth - 1.1 - step * 0.65
        )
    # Rear portal wall opening straight into the square student courtyard (doorway x in [-3.4, +3.4], y in [0..8.6])
    yield 'brick', block(-arch_half, -3.4, 0.0, arch_spring + 2.0, z_front + depth - 1.1, z_front + depth)
    yield 'brick', block(3.4, arch_half, 0.0, arch_spring + 2.0, z_front + depth - 1.1, z_front + depth)
    yield from pointed_voussoir_arch(0.0, 5.2, z_front + depth - 0.55, 3.4, 3.4, 0.65, 1.15, 7, axis='z', role='turquoise_bright')
    yield 'brick', block(-3.6, 3.6, 8.6, crown_y + 1.0, z_front + depth - 1.1, z_front + depth)


def _front_wings_courtyard_and_four_iwans():
    """Flanking 2-story Registan facade wings, vaulted darskhana lecture halls & 4-iwan student courtyard!"""
    ch = COURT_HALF  # 16.5 m

    # Broad dressed stone Registan Square terrace & paved inner student courtyard (sahn)
    yield 'plinth', block(-30.0, 30.0, -1.5, -0.4, -30.0, 28.0)
    yield 'pavement', block(-28.5, 28.5, -0.4, 0.0, -28.5, 26.5)
    # Central octagonal Timurid marble garden fountain & axial stone walkways inside the sahn!
    yield 'marble', cylinder_y(3.4, 0.0, 0.72, 0.0, 0.0, sections=8)
    yield 'water', cylinder_y(2.85, 0.25, 0.66, 0.0, 0.0, sections=8)
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield 'garden', block(sx * 9.5 - 3.6, sx * 9.5 + 3.6, 0.0, 0.24, sz * 9.5 - 3.6, sz * 9.5 + 3.6)

    # Flanking Front Registan Facade Wings (x = ±12.2..±24.5, z = -23.6..-10.0) housing the two domed Darskhana lecture halls!
    for sx in (-1, 1):
        xa, xb = (12.2, 24.4) if sx > 0 else (-24.4, -12.2)
        # Front 2-story pointed-arch loggia bays overlooking Registan Square (-Z)
        yield 'brick', block(xa, xb, 0.0, 14.2, -23.6, -10.5)
        # Carve visual glazed-tile pointed arcade niches along the front Registan facade!
        for k in range(2):
            bx = (14.8 + k * 5.2) if sx > 0 else (-21.8 + k * 5.2)
            yield 'cobalt', block(bx - 1.8, bx + 1.8, 0.8, 6.2, -23.78, -23.5)
            yield from pointed_voussoir_arch(bx, 4.0, -23.68, 1.55, 1.9, 0.38, 0.36, 5, axis='z', role='turquoise')
            yield 'cobalt', block(bx - 1.8, bx + 1.8, 7.6, 12.6, -23.78, -23.5)
            yield from pointed_voussoir_arch(bx, 10.6, -23.68, 1.55, 1.8, 0.38, 0.36, 5, axis='z', role='turquoise_bright')
        yield 'turquoise_bright', block(xa - 0.1, xb + 0.1, 13.6, 14.55, -23.95, -10.4)
        yield 'gold', block(xa, xb, 13.1, 13.6, -23.85, -23.4)

    # Two-Story Pointed-Arch Student Hujra Courtyard Arcades on all 4 sides of the sahn!
    def hujra_arcade_run(start, end, depth_pos, *, axis='x', inward_sign=-1):
        n_bays = 3
        bay = (end - start) / n_bays
        d_out = depth_pos - inward_sign * 5.6
        d0, d1 = min(depth_pos, d_out), max(depth_pos, d_out)
        if axis == 'x':
            bz0, bz1 = (d1 - 0.9, d1) if inward_sign < 0 else (d0, d0 + 0.9)
            yield 'brick', block(start, end, 0.0, 11.4, bz0, bz1)
            yield 'brick', block(start, end, 5.4, 6.0, d0, d1)
            yield 'brick', block(start, end, 10.6, 11.3, d0, d1)
            fz0, fz1 = (depth_pos - 0.1, depth_pos + 0.8) if inward_sign < 0 else (depth_pos - 0.8, depth_pos + 0.1)
            yield 'cobalt', block(start, end, 10.4, 11.3, fz0, fz1)
            yield 'turquoise_bright', block(start, end, 11.3, 11.85, fz0 - 0.1, fz1 + 0.1)
        else:
            bx0, bx1 = (d1 - 0.9, d1) if inward_sign < 0 else (d0, d0 + 0.9)
            yield 'brick', block(bx0, bx1, 0.0, 11.4, start, end)
            yield 'brick', block(d0, d1, 5.4, 6.0, start, end)
            yield 'brick', block(d0, d1, 10.6, 11.3, start, end)
            fx0, fx1 = (depth_pos - 0.1, depth_pos + 0.8) if inward_sign < 0 else (depth_pos - 0.8, depth_pos + 0.1)
            yield 'cobalt', block(fx0, fx1, 10.4, 11.3, start, end)
            yield 'turquoise_bright', block(fx0 - 0.1, fx1 + 0.1, 11.3, 11.85, start, end)

        for k in range(n_bays):
            pa = start + k * bay
            pb = pa + bay
            pm = 0.5 * (pa + pb)
            pw = 0.48
            sh = 0.5 * bay - pw
            if axis == 'x':
                pz0, pz1 = (depth_pos, depth_pos + 1.1) if inward_sign < 0 else (depth_pos - 1.1, depth_pos)
                pzc = 0.5 * (pz0 + pz1)
                yield 'brick', block(pa, pa + pw, 0.0, 10.6, pz0, pz1)
                yield 'brick', block(pb - pw, pb, 0.0, 10.6, pz0, pz1)
                yield 'brick', block(pa, pa + 0.4, 0.0, 10.6, d0, d1)
                yield from pointed_voussoir_arch(pm, 3.1, pzc, sh, 1.9, 0.38, 1.05, 5, axis='z', role='turquoise')
                yield from pointed_voussoir_arch(pm, 8.1, pzc, sh, 1.8, 0.38, 1.05, 5, axis='z', role='cobalt')
                yield 'gold', block(pa + pw, pb - pw, 5.0, 5.65, pz0, pz1)
            else:
                px0, px1 = (depth_pos, depth_pos + 1.1) if inward_sign < 0 else (depth_pos - 1.1, depth_pos)
                pxc = 0.5 * (px0 + px1)
                yield 'brick', block(px0, px1, 0.0, 10.6, pa, pa + pw)
                yield 'brick', block(px0, px1, 0.0, 10.6, pb - pw, pb)
                yield 'brick', block(d0, d1, 0.0, 10.6, pa, pa + 0.4)
                yield from pointed_voussoir_arch(pxc, 3.1, pm, sh, 1.9, 0.38, 1.05, 5, axis='x', role='turquoise')
                yield from pointed_voussoir_arch(pxc, 8.1, pm, sh, 1.8, 0.38, 1.05, 5, axis='x', role='cobalt')
                yield 'gold', block(px0, px1, 5.0, 5.65, pa + pw, pb - pw)

    for seg in ((-ch, -5.8), (5.8, ch)):
        yield from hujra_arcade_run(seg[0], seg[1], ch, axis='x', inward_sign=-1)
        yield from hujra_arcade_run(seg[0], seg[1], -ch, axis='x', inward_sign=1)
        yield from hujra_arcade_run(seg[0], seg[1], ch, axis='z', inward_sign=-1)
        yield from hujra_arcade_run(seg[0], seg[1], -ch, axis='z', inward_sign=1)

    # Four Corner Courtyard Blocks & Four Axial Courtyard Iwans opening inward onto the octagonal fountain!
    for sx in (-1, 1):
        for sz in (-1, 1):
            xa, xb = (ch, ch + 5.6) if sx > 0 else (-ch - 5.6, -ch)
            za, zb = (ch, ch + 5.6) if sz > 0 else (-ch - 5.6, -ch)
            yield 'brick', block(xa, xb, 0.0, 11.4, za, zb)
            yield 'turquoise_bright', block(xa - 0.1, xb + 0.1, 11.4, 11.9, za - 0.1, zb + 0.1)

    # Four Axial Courtyard Iwans (height 17.5 m, width 11.6 m, facing INWARD onto the courtyard!)
    def one_court_iwan():
        # Canonical iwan at z = +ch opening inward toward -Z!
        hw_i, hi = 5.8, 17.6
        ah = 3.9
        yield 'brick', block(-hw_i, -ah, 0.0, hi, ch, ch + 5.8)
        yield 'brick', block(ah, hw_i, 0.0, hi, ch, ch + 5.8)
        yield 'brick', block(-hw_i, hw_i, 0.0, hi, ch + 4.8, ch + 5.8)
        yield from pointed_voussoir_arch(0.0, 8.2, ch + 0.55, ah, 5.4, 0.65, 1.1, 7, axis='z', role='turquoise_bright', keystone_role='gold')
        yield 'cobalt', block(-hw_i + 0.2, hw_i - 0.2, 13.8, hi - 0.8, ch - 0.1, ch + 1.2)
        yield 'gold', block(-hw_i, hw_i, hi - 1.2, hi - 0.5, ch - 0.18, ch + 1.4)
        yield 'turquoise_bright', block(-hw_i - 0.2, hw_i + 0.2, hi - 0.5, hi + 0.2, ch - 0.25, ch + 5.8)

    ciwan = list(one_court_iwan())
    # Place South (0), West (1), and East (3) courtyard iwans; the Grand Entrance Pishtaq forms the North Iwan!
    for k in (0, 1, 3):
        yield from rotate_y(ciwan, k * 0.5 * pi)

    # Rear South Mosque Wing behind the South Iwan (z = +22..+26.5) with twin rear turquoise corner domes!
    yield 'brick', block(-22.5, 22.5, 0.0, 12.2, ch + 5.5, ch + 9.8)
    yield 'turquoise_bright', block(-22.6, 22.6, 12.2, 12.8, ch + 5.5, ch + 9.9)
    for sx in (-1, 1):
        yield from fluted_melon_dome(sx * 16.5, ch + 5.2, 12.2, 3.6, 3.4, 5.4, n_ribs=16)


def members():
    """Yield watertight (role, Trimesh) Timurid brick, turquoise & lapis members of Samarkand Registan."""
    yield from _front_wings_courtyard_and_four_iwans()
    yield from _grand_star_mosaic_pishtaq()
    # Twin Iconic 20-Ribbed Fluted Turquoise Melon Domes flanking the Grand Entrance Pishtaq!
    for dx, dz in DOME_CENTERS:
        yield from fluted_melon_dome(dx, dz, 14.2, 5.2, 5.8, 10.6, n_ribs=MELON_RIBS)
    # Twin Soaring Slightly-Leaning Timurid Corner Minarets!
    for sx, (mx, mz) in zip((-1, 1), MINARET_POS):
        yield from _timurid_minaret(mx, mz, 0.0, 33.8, 1.95, lean_x=sx * 0.85)
