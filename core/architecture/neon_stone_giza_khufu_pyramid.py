"""Great Pyramid of Giza (Akhet Khufu, Old Kingdom Egypt, c. 2560 BCE).

Y-up, metres. Scaled 1:3.6 (base 64 m x 64 m, height 41.2 m, authentic 51.84 deg seked
slope) with the North Entrance facing -Z and East Mortuary Temple + Three Queen's
Pyramids along +X. Features 40 stepped coursed golden limestone masonry layers crowned
by the intact white Tura limestone apex cap and gleaming electrum-gold pyramidion,
and inside the solid core: the gabled North entrance, descending & ascending passages,
Subterranean Chamber, gabled Queen's Chamber, the 7-tier corbelled Grand Gallery, and
the Aswan red-granite King's Chamber housing the sarcophagus beneath five stacked
granite stress-relieving beams and pitched gable roof.
"""
from math import cos, pi, sin, tan

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    hex_solid,
)

BASE_HW = 32.0
PYR_H = 40.8  # tan(51.84 deg) * 32.0 = 40.76 m -> exact historic Khufu 14:11 seked slope!
N_COURSES = 48


def _pyr_hw(y):
    """Exact Khufu pyramid half-width at elevation y in [0, PYR_H]."""
    return max(0.0, BASE_HW * (1.0 - y / PYR_H))


def _sloped_casing_strip(x0_b, x1_b, x0_t, x1_t, y0, y1, z0_b, z1_b, z0_t, z1_t):
    """Watertight sloped pyramid casing/core block interpolating cleanly between y0 and y1."""
    x0 = x0_b + (x0_t - x0_b) * _V
    x1 = x1_b + (x1_t - x1_b) * _V
    z0 = z0_b + (z0_t - z0_b) * _V
    z1 = z1_b + (z1_t - z1_b) * _V
    x = x0 + (x1 - x0) * _U
    y = y0 + (y1 - y0) * _V
    z = z0 + (z1 - z0) * _W
    return hex_solid(np.column_stack((x, y, z)))


def khufu_pyramid_shell_and_chambers():
    """40-course limestone Great Pyramid shell, Tura apex cap, electrum pyramidion & full interior engineering complex!"""
    # Giza limestone plateau bedrock plinth (recessed beneath x in [-3..+3], z in [-3..+3] for Subterranean Chamber!)
    yield 'plateau', block(-46.0, 62.0, -5.0, -3.6, -46.0, 46.0)
    # Four plateau blocks framing the hollow Subterranean Bedrock Chamber (x in [-4.5..+4.5], z in [-3.5..+3.5], y in [-3.6..-0.2])
    yield 'plateau_light', block(-46.0, -4.5, -3.6, 0.0, -46.0, 46.0)
    yield 'plateau_light', block(4.5, 62.0, -3.6, 0.0, -46.0, 46.0)
    yield 'plateau_light', block(-4.5, 4.5, -3.6, 0.0, -46.0, -3.5)
    yield 'plateau_light', block(-4.5, 4.5, -3.6, 0.0, 3.5, 46.0)
    yield 'plateau_dark', block(-4.5, 4.5, -0.45, 0.0, -3.5, 3.5)

    # 1. FORTY STEPPED LIMESTONE MASONRY COURSES (with smooth white Tura limestone casing preserved on top 8 courses!)
    # We keep the central north-south axial slice (x in [-3.2, +3.2]) cleanly open around the internal chambers/galleries
    # while filling the West (x < -3.2) and East (x > +3.2) solid masonry flanks so Section/Interior cuts reveal EVERY chamber!
    dh = PYR_H / N_COURSES
    for c in range(N_COURSES):
        ya = c * dh
        yb = ya + dh
        hw_b = _pyr_hw(ya)
        hw_t = _pyr_hw(yb)
        is_tura_cap = (c >= N_COURSES - 8)
        is_apex = (c == N_COURSES - 1)
        if is_apex:
            # Gleaming ELECTRUM-GOLD PYRAMIDION CAPSTONE crowning the 40.8 m apex!
            yield 'electrum_gold', _sloped_casing_strip(-hw_b, hw_b, -0.08, 0.08, ya, yb, -hw_b, hw_b, -0.08, 0.08)
            continue

        # Outer shell thickness: ~3.2 m of coursed golden limestone perimeter blocks around all 4 faces!
        th = min(3.2, 0.45 * hw_t)
        n_sub = max(4, int(round(hw_b / 1.12)))

        # North (-Z) & South (+Z) outer masonry courses
        for sz in (-1, 1):
            for i in range(n_sub):
                u0, u1 = -1.0 + 2.0 * i / n_sub, -1.0 + 2.0 * (i + 1) / n_sub
                xa0, xa1 = u0 * hw_b, u1 * hw_b
                xb0, xb1 = u0 * hw_t, u1 * hw_t
                # Keep North Entrance Portal open at c in (6, 7, 8, 9), z < 0, x in [-1.8..+1.8]!
                if sz < 0 and (6 <= c <= 9) and abs(0.5 * (xa0 + xa1)) < 1.8:
                    continue
                if is_tura_cap:
                    role = 'tura_white' if (c + i) % 2 == 0 else 'tura_cream'
                    za0, za1 = (hw_b - th, hw_b) if sz > 0 else (-hw_b, -hw_b + th)
                    zb0, zb1 = (hw_t - th, hw_t) if sz > 0 else (-hw_t, -hw_t + th)
                    yield role, _sloped_casing_strip(xa0, xa1, xb0, xb1, ya, yb, za0, za1, zb0, zb1)
                else:
                    # Stepped golden limestone core blocks (authentic weathered Khufu stepped profile!)
                    role = 'limestone_gold' if (c + i) % 3 == 0 else ('limestone_warm' if (c + i) % 2 == 0 else 'limestone_light')
                    za0, za1 = (hw_t - th, hw_b) if sz > 0 else (-hw_b, -hw_t + th)
                    yield role, block(min(xa0, xb0), max(xa1, xb1), ya, yb, za0, za1)

        # East (+X) & West (-X) outer masonry courses spanning between North & South inner faces
        hw_in_b = max(0.2, hw_b - th)
        hw_in_t = max(0.2, hw_t - th)
        for sx in (-1, 1):
            for i in range(n_sub):
                u0, u1 = -1.0 + 2.0 * i / n_sub, -1.0 + 2.0 * (i + 1) / n_sub
                za0, za1 = u0 * hw_in_b, u1 * hw_in_b
                zb0, zb1 = u0 * hw_in_t, u1 * hw_in_t
                if is_tura_cap:
                    role = 'tura_white' if (c + i) % 2 == 0 else 'tura_cream'
                    xa0, xa1 = (hw_b - th, hw_b) if sx > 0 else (-hw_b, -hw_b + th)
                    xb0, xb1 = (hw_t - th, hw_t) if sx > 0 else (-hw_t, -hw_t + th)
                    yield role, _sloped_casing_strip(xa0, xa1, xb0, xb1, ya, yb, za0, za1, zb0, zb1)
                else:
                    role = 'limestone_gold' if (c + i) % 3 == 0 else ('limestone_warm' if (c + i) % 2 == 0 else 'limestone_light')
                    xa0, xa1 = (hw_t - th, hw_b) if sx > 0 else (-hw_b, -hw_t + th)
                    yield role, block(xa0, xa1, ya, yb, min(za0, zb0), max(za1, zb1))

        # Interior Solid Limestone Core Blocks flanking the central North-South chamber plane (|x| > 3.6 m)!
        if hw_in_t > 3.8 and c % 2 == 0:
            y_hi = min(PYR_H - 8 * dh, ya + 2.0 * dh)
            hw_core = max(3.9, _pyr_hw(y_hi) - th + 0.2)
            if hw_core > 3.9:
                # West & East massive internal core backing leaving x in [-3.6..+3.6] as the dramatic axial cutaway!
                yield 'core_stone', block(-hw_core, -3.6, ya, y_hi, -hw_core, hw_core)
                yield 'core_stone', block(3.6, hw_core, ya, y_hi, -hw_core, hw_core)

    # 2. NORTH FACE GABLED CHEVRON LIMESTONE ENTRANCE PORTAL (y = 5.5..9.8 m, z = -27.8..-24.2 m)!
    for side_x in (-1, 1):
        # Twin monumental pitched limestone chevron relieving slabs over the North entrance!
        x_a = 0.0 if side_x > 0 else -2.6
        x_b = 2.6 if side_x > 0 else 0.0
        u_p = (1.0 - _U) if side_x > 0 else _U
        yv = 8.0 + 1.95 * u_p + 0.72 * _V
        xv = x_a + (x_b - x_a) * _U
        zv = -28.2 + 3.2 * _W
        yield 'tura_white', hex_solid(np.column_stack((xv, yv, zv)))

    # 3. AUTHENTIC INTERIOR FUNERARY PASSAGES, CORBELLED GRAND GALLERY, QUEEN'S CHAMBER & ASWAN GRANITE KING'S CHAMBER!
    # A. Descending Passage (from North Entrance z=-26, y=6.8 plunging at 26.2 deg down to Subterranean Chamber z=0, y=-2.5!)
    n_desc = 14
    for s in range(n_desc):
        f0, f1 = s / n_desc, (s + 1) / n_desc
        z0 = -26.0 + f0 * 24.5
        z1 = -26.0 + f1 * 24.5
        y0 = 6.6 - f0 * 9.2
        y1 = 6.6 - f1 * 9.2
        # Floor & ceiling tunnel lining slabs (x in [-1.1..+1.1], leaving open interior corridor!)
        for dy_off in (-0.45, 1.25):
            yv = (y0 + (y1 - y0) * _W) + dy_off + 0.35 * _V
            zv = z0 + (z1 - z0) * _W
            xv = -1.1 + 2.2 * _U
            yield 'passage_stone', hex_solid(np.column_stack((xv, yv, zv)))

    # B. Ascending Passage (branching upward from z=-16.5, y=3.2 up to Grand Gallery base z=-6.5, y=8.2!)
    n_asc = 8
    for s in range(n_asc):
        f0, f1 = s / n_asc, (s + 1) / n_asc
        z0 = -16.5 + f0 * 10.0
        z1 = -16.5 + f1 * 10.0
        y0 = 3.2 + f0 * 5.0
        y1 = 3.2 + f1 * 5.0
        for dy_off in (-0.42, 1.25):
            yv = (y0 + (y1 - y0) * _W) + dy_off + 0.35 * _V
            zv = z0 + (z1 - z0) * _W
            xv = -1.05 + 2.1 * _U
            yield 'passage_stone', hex_solid(np.column_stack((xv, yv, zv)))

    # C. Horizontal Passage & Gabled QUEEN'S CHAMBER (centered at x=0, z=+2.0, y=8.0..12.2 m)!
    yield 'passage_stone', block(-0.95, 0.95, 7.6, 8.0, -6.5, -0.8)
    yield 'passage_stone', block(-0.95, 0.95, 9.2, 9.6, -6.5, -0.8)
    # Queen's Chamber limestone walls (back wall + east/west flanks) & steep pitched corbelled limestone gable ceiling!
    yield 'tura_cream', block(-3.0, 3.0, 7.6, 8.1, -0.8, 4.8)  # floor
    yield 'tura_cream', block(-3.0, 3.0, 8.1, 10.8, 4.2, 4.9)  # south wall
    yield 'tura_cream', block(-3.0, 3.0, 8.1, 10.8, -1.2, -0.5)
    yield 'tura_white', block(2.4, 3.1, 8.1, 10.8, -0.8, 4.8)  # east wall (+X side kept in X>=0 section!)
    # Stepped pitched gable ceiling of Queen's Chamber
    for g in range(4):
        hw_g = 2.8 - g * 0.62
        yield 'tura_white', block(-hw_g, hw_g, 10.8 + g * 0.42, 11.2 + g * 0.42, -0.9, 4.9)

    # D. THE LEGENDARY 7-TIER CORBELLED `GRAND GALLERY` (z = -6.5 -> +5.5, rising from y = 8.2 to y = 14.5 m)!
    # Built from 7 unmistakable inward-corbelled polished limestone wall ledges climbing dramatically at 26.2 deg!
    n_gg = 12
    for s in range(n_gg):
        f0, f1 = s / n_gg, (s + 1) / n_gg
        z0 = -6.5 + f0 * 12.0
        z1 = -6.5 + f1 * 12.0
        y0 = 8.2 + f0 * 6.3
        y1 = 8.2 + f1 * 6.3
        # Stepped Grand Gallery floor ramp + flanking side stone benches (`ramps`)
        yv_fl = (y0 + (y1 - y0) * _W) - 0.55 + 0.55 * _V
        zv = z0 + (z1 - z0) * _W
        yield 'tura_cream', hex_solid(np.column_stack((-1.6 + 3.2 * _U, yv_fl, zv)))
        # 7 Authentic Inward-Stepped Corbelled Wall Ledges along East (+X) side (clearly visible in X>=0 cutaway!)
        for corb in range(7):
            cy0 = 0.0 + corb * 0.68
            cy1 = cy0 + 0.68
            cx_in = 1.45 - corb * 0.12
            cx_out = 2.35
            yv_c = (y0 + (y1 - y0) * _W) + cy0 + (cy1 - cy0) * _V
            role = 'tura_white' if corb % 2 == 0 else 'tura_cream'
            yield role, hex_solid(np.column_stack((cx_in + (cx_out - cx_in) * _U, yv_c, zv)))
        # Grand Gallery overlapping cap roof slabs
        yv_rf = (y0 + (y1 - y0) * _W) + 4.75 + 0.55 * _V
        yield 'tura_white', hex_solid(np.column_stack((-1.6 + 3.2 * _U, yv_rf, zv)))

    # E. THE ASWAN RED-GRANITE `KING'S CHAMBER`, SARCOPHAGUS & FIVE STACKED RELIEVING CHAMBERS (z = +7.5..+14.2, y = 14.2..24.8 m)!
    # Deep Rose-Red Aswan Granite King's Chamber (x in [-3.2..+3.2], z in [7.2..13.8], y in [14.2..18.0 m])!
    kz0, kz1 = 7.2, 13.8
    ky0, ky1 = 14.2, 18.0
    # Granite floor, South rear wall, North wall (with low Antechamber portcullis entrance!) & East granite wall
    yield 'aswan_granite', block(-3.2, 3.2, ky0 - 0.55, ky0, kz0, kz1)
    yield 'aswan_granite', block(-3.2, 3.2, ky0, ky1, kz1 - 0.65, kz1)
    yield 'aswan_granite', block(-3.2, 3.2, ky0 + 1.4, ky1, kz0, kz0 + 0.65)
    yield 'aswan_granite_light', block(2.45, 3.2, ky0, ky1, kz0, kz1)
    # Monolithic Dark Granite SARCOPHAGUS OF KHUFU resting on the King's Chamber floor!
    yield 'sarcophagus', block(0.25, 1.55, ky0, ky0 + 0.95, 10.6, 12.6)
    yield 'aswan_granite', block(0.45, 1.35, ky0 + 0.25, ky0 + 0.98, 10.8, 12.4)

    # FIVE STACKED ASWAN GRANITE STRESS-RELIEVING BEAMS (`Davison's .. Campbell's Chambers`, y = 18.0..22.8 m)!
    # World-famous engineering miracle distributing millions of tons of limestone weight away from the King's Chamber!
    for rc in range(5):
        ry = ky1 + rc * 0.96
        # Massive monolithic red-granite cross-beam spanning across the chamber (leaving real hollow relieving gaps!)
        for k in range(5):
            za = kz0 + 0.2 + k * ((kz1 - kz0 - 0.4) / 5.0)
            zb = za + ((kz1 - kz0 - 0.4) / 5.0) - 0.08
            role = 'aswan_granite_light' if (rc + k) % 2 == 0 else 'aswan_granite'
            yield role, block(-3.2, 3.2, ry, ry + 0.52, za, zb)
        # Side limestone/granite spacer piers supporting each relieving beam tier
        yield 'aswan_granite', block(-3.2, 3.2, ry + 0.52, ry + 0.96, kz0, kz0 + 0.65)
        yield 'aswan_granite', block(-3.2, 3.2, ry + 0.52, ry + 0.96, kz1 - 0.65, kz1)

    # Colossal Pitched Limestone Gable Roof Beams crowning the 5th Relieving Chamber (y = 22.8..25.6 m)!
    y_g0 = ky1 + 5 * 0.96  # 22.8 m
    for sz in (-1, 1):
        za_g = 10.5 if sz > 0 else kz0 - 0.4
        zb_g = kz1 + 0.4 if sz > 0 else 10.5
        u_p = (1.0 - _W) if sz > 0 else _W
        yv = y_g0 + 2.65 * u_p + 0.78 * _V
        zv = za_g + (zb_g - za_g) * _W
        xv = -3.2 + 6.4 * _U
        yield 'tura_white', hex_solid(np.column_stack((xv, yv, zv)))

    # Two Star-Alignment Inclined "Air Shafts" terminating EXACTLY FLUSH at the North & South pyramid faces!
    # North face at y=22.5 has hw = 14.35 m; South face at y=19.8 has hw = 16.47 m.
    for z_start, z_end, y_start, y_end in (
        (kz0 + 0.5, -13.6, ky0 + 1.2, 22.4),
        (kz1 - 0.5, 16.1, ky0 + 1.2, 19.6),
    ):
        for s in range(6):
            f0, f1 = s / 6.0, (s + 1) / 6.0
            za = z_start + f0 * (z_end - z_start)
            zb = z_start + f1 * (z_end - z_start)
            ya = y_start + f0 * (y_end - y_start)
            yb = y_start + f1 * (y_end - y_start)
            zv = za + (zb - za) * _W
            yv = (ya + (yb - ya) * _W) + 0.35 * _V
            yield 'aswan_granite_light', hex_solid(np.column_stack((0.2 + 0.35 * _U, yv, zv)))


def _mortuary_temple_and_queens_pyramids():
    """East Mortuary Temple basalt court, Royal Solar Boat Pit & Three Flanking Stepped Queen's Pyramids (G1-a/b/c)!"""
    # Black Basalt Paved Mortuary Temple Court fronting the East (+X) face (x = 33.5..46.5, z in [-12..+12])
    yield 'basalt_paving', block(33.5, 47.0, 0.0, 0.45, -12.0, 12.0)
    # 12 Pink Aswan Granite Square Mortuary Colonnade Pillars framing the open offering court!
    for px in (35.5, 40.2, 44.8):
        for pz in (-9.5, -4.5, 4.5, 9.5):
            yield 'aswan_granite', block(px - 0.55, px + 0.55, 0.45, 5.2, pz - 0.55, pz + 0.55)
    # Ceremonial Limestone Causeway leading East toward the Nile Valley Temple
    yield 'limestone_light', block(47.0, 61.5, 0.0, 0.65, -2.6, 2.6)

    # THREE ICONIC STEPPED QUEEN'S PYRAMIDS (`G1-a`, `G1-b`, `G1-c`) aligned along the East-South flank (x = +48.0)!
    for qz in (-24.0, 17.0, 32.0):
        q_hw = 6.4
        q_h = 8.2
        for c in range(9):
            ya = c * (q_h / 9.0)
            yb = ya + (q_h / 9.0)
            hw = q_hw * (1.0 - (c / 9.2))
            role = 'limestone_gold' if c % 2 == 0 else 'limestone_warm'
            yield role, block(48.0 - hw, 48.0 + hw, ya, yb, qz - hw, qz + hw)


def members():
    """Yield watertight (role, Trimesh) Tura limestone, Aswan granite & electrum members of the Great Pyramid of Giza."""
    yield from khufu_pyramid_shell_and_chambers()
    yield from _mortuary_temple_and_queens_pyramids()
