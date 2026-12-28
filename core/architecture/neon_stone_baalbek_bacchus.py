"""Temple of Bacchus & Megalithic Podium at Baalbek (Roman Heliopolis, Lebanon, 2nd c. CE).

Y-up, metres. Oriented with the monumental 33-step approach & octastyle east portico
facing +X (East). Features the 5.2 m dressed-limestone Roman podium with megalithic
Trilithon west foundation stones, 42 soaring 18.8 m octastyle peristyle Corinthian
columns (8 x 15) + inner pronaos colonnade, deeply recessed stone coffered peristyle
ambulatory ceilings, Baroque Roman-Syrian cella walls lined with engaged Corinthian
half-columns and two tiers of arched/pedimented cult niches, and the elevated West
Adyton baldachin shrine over a vaulted crypt.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    voussoir_arch,
)

POD_Y = 5.2
COL_H = 18.4
ENT_Y0 = POD_Y + COL_H  # 23.6 m
ENT_Y1 = 27.6           # cornice top
PED_TOP = 32.8          # pediment apex
# Peristyle footprint: 15 columns along X (-28..+28, bay=4.0 m) x 8 columns along Z (-14..+14, bay=4.0 m)
XS_PER = np.linspace(-28.0, 28.0, 15)
ZS_PER = np.linspace(-14.0, 14.0, 8)


def _corinthian_column(cx, cz, y0, h, r_bot, *, role_shaft='limestone_gold', sections=12, fluted=False):
    """Yield watertight Roman Corinthian column: square plinth, double-torus Attic base, 5-drum shaft, flutes & capital."""
    # Square plinth + molded Attic base
    yield 'limestone_light', block(cx - 1.38 * r_bot, cx + 1.38 * r_bot, y0, y0 + 0.45, cz - 1.38 * r_bot, cz + 1.38 * r_bot)
    yield 'limestone_warm', cylinder_y(1.26 * r_bot, y0 + 0.45, y0 + 0.85, cx, cz, sections=sections, r_top=1.08 * r_bot)
    # Five monumental golden-limestone column drums with gentle Roman entasis!
    h_shaft = h - 2.65
    r_top = 0.85 * r_bot
    core_scale = 0.88 if fluted else 1.0
    for d in range(5):
        f0, f1 = d / 5.0, (d + 1) / 5.0
        ya = y0 + 0.85 + f0 * h_shaft
        yb = y0 + 0.85 + f1 * h_shaft
        ra = core_scale * (r_bot + (r_top - r_bot) * f0 + 0.04 * r_bot * sin(pi * f0))
        rb = core_scale * (r_bot + (r_top - r_bot) * f1 + 0.04 * r_bot * sin(pi * f1))
        role = role_shaft if d % 2 == 0 else 'limestone_light'
        yield role, cylinder_y(ra, ya, yb, cx, cz, sections=sections, r_top=rb)
    # Sharp vertical Corinthian fluting fillets around outer perimeter of shaft (zero z-fighting with recessed core!)
    if fluted:
        n_fl = 18
        da = tau / n_fl
        for k in range(n_fl):
            a0 = k * da + 0.18 * da
            a1 = k * da + 0.82 * da
            r0_in, r0_out = 0.89 * r_bot, 1.00 * r_bot
            r1_in, r1_out = 0.89 * r_top, 1.00 * r_top
            r = (r0_in + (r1_in - r0_in) * _V) + ((r0_out - r0_in) + ((r1_out - r1_in) - (r0_out - r0_in)) * _V) * _U
            y = (y0 + 0.90) + (h_shaft - 0.10) * _V
            a = a0 + (a1 - a0) * _W
            yield role_shaft if k % 2 == 0 else 'limestone_light', hex_solid(np.column_stack((cx + r * np.cos(a), y, cz + r * np.sin(a))))
    # Flared Corinthian acanthus bell capital + corner volute abacus!
    yc = y0 + 0.85 + h_shaft
    yield 'limestone_warm', cylinder_y(r_top, yc, yc + 1.15, cx, cz, sections=sections, r_top=1.22 * r_bot)
    yield 'limestone_light', cylinder_y(1.22 * r_bot, yc + 1.15, yc + 1.48, cx, cz, sections=8, r_top=1.35 * r_bot)
    yield 'limestone_light', block(cx - 1.32 * r_bot, cx + 1.32 * r_bot, yc + 1.48, y0 + h, cz - 1.32 * r_bot, cz + 1.32 * r_bot)


def _podium_and_trilithon():
    """Colossal 5.2 m Roman podium, west megalithic Trilithon foundation course & 33-step east staircase!"""
    # Heliopolis sanctuary temenos plaza
    yield 'plaza', block(-44.0, 52.0, -1.2, 0.0, -28.0, 28.0)

    # Megalithic Western Trilithon Foundation Course (3 colossal 800-ton limestone monoliths along west base!)
    for k, za in enumerate((-15.6, -5.2, 5.2)):
        yield 'trilithon' if k % 2 == 0 else 'limestone_dark', block(-31.8, -29.6, 0.0, 3.6, za, za + 10.2)

    # Coursed Roman Ashlar Podium Walls wrapping around the temple (x in [-29.8, +29.8], z in [-15.8, +15.8])
    # Solid lower podium core + vaulted crypt chamber hollowed beneath the West Adyton!
    yield 'limestone_dark', block(-29.8, 29.8, 0.0, 0.85, -16.0, 16.0)  # projecting podium base plinth
    for c in range(4):
        ya = 0.85 + c * 0.92
        yb = ya + 0.92
        # Coursed ashlar North & South podium flanks
        for k in range(15):
            xa = -29.6 + k * (59.2 / 15.0)
            xb = xa + (59.2 / 15.0) - 0.03
            role = 'limestone_gold' if (c + k) % 2 == 0 else 'limestone_warm'
            yield role, block(xa, xb, ya, yb, -15.6, -13.6)
            yield role, block(xa, xb, ya, yb, 13.6, 15.6)
        # West podium face
        for k in range(8):
            za = -13.6 + k * (27.2 / 8.0)
            zb = za + (27.2 / 8.0) - 0.03
            yield 'limestone_warm' if (c + k) % 2 == 0 else 'limestone_gold', block(-29.6, -27.4, ya, yb, za, zb)
    # Interior podium masonry deck (leaving vaulted Adyton crypt at x in [-20..-11], z in [-5..+5], y in [0.85..4.4] hollow!)
    yield 'limestone_dark', block(-11.0, 29.6, 0.85, 4.55, -13.6, 13.6)
    yield 'limestone_dark', block(-27.4, -20.0, 0.85, 4.55, -13.6, 13.6)
    yield 'limestone_dark', block(-20.0, -11.0, 0.85, 4.55, -13.6, -5.2)
    yield 'limestone_dark', block(-20.0, -11.0, 0.85, 4.55, 5.2, 13.6)
    # Molded Podium Crowning Cornice & Styled Floor Stylobate (y = 4.55..5.20 m)
    yield 'limestone_light', block(-30.1, 30.1, 4.55, POD_Y, -16.1, 16.1)

    # Grand 3-Flight Ceremonial Eastern Staircase ascending from Plaza y=0.0 up to Portico Stylobate y=5.2 m!
    n_steps = 16
    for s in range(n_steps):
        sy = (s + 1) * (POD_Y / n_steps)
        sx0 = 30.0 + (n_steps - 1 - s) * 0.62
        yield 'limestone_light' if s % 2 == 0 else 'limestone_gold', block(sx0, sx0 + 0.66, 0.0, sy, -13.6, 13.6)
    # Flanking Monumental Ashlar Stair Cheek-Walls (Parotids) crowning the east approach!
    for side_z in (-1, 1):
        za, zb = (13.6, 16.1) if side_z > 0 else (-16.1, -13.6)
        yield 'limestone_warm', block(29.8, 40.4, 0.0, 4.6, za, zb)
        yield 'limestone_light', block(29.6, 40.6, 4.6, POD_Y + 0.35, za - 0.15, zb + 0.15)


def peristyle_and_coffered_ceiling():
    """42 octastyle Corinthian peristyle columns, 8 pronaos columns, richly coffered stone ceiling & pediments!"""
    # 1. OCTASTYLE PERISTYLE (8 x 15 = 42 giant 18.4 m fluted Corinthian columns around the perimeter!)
    for ix, px in enumerate(XS_PER):
        for iz, pz in enumerate(ZS_PER):
            if ix in (0, len(XS_PER) - 1) or iz in (0, len(ZS_PER) - 1):
                yield from _corinthian_column(float(px), float(pz), POD_Y, COL_H, 0.96, fluted=True)

    # Inner Deep Pronaos Colonnade (6 fluted + 2 unfluted inner porch columns at x = +24.0 & +20.0)!
    for pz in (-10.0, -6.0, -2.0, 2.0, 6.0, 10.0):
        yield from _corinthian_column(24.0, pz, POD_Y, COL_H, 0.92, fluted=True)
    for pz in (-10.0, 10.0):
        yield from _corinthian_column(20.0, pz, POD_Y, COL_H, 0.92, fluted=False)

    # 2. MULTI-REGISTER ROMAN CORINTHIAN ENTABLATURE (Architrave + Frieze + Dentil Cornice, y = 23.6..27.6 m)!
    # North & South long entablatures (14 bays each)
    for side_z in (-1, 1):
        ez = side_z * 14.0
        for ix in range(len(XS_PER) - 1):
            x0, x1 = float(XS_PER[ix]), float(XS_PER[ix + 1])
            yield 'limestone_light', block(x0, x1, ENT_Y0, ENT_Y0 + 1.25, ez - 1.10, ez + 1.10)  # 3-fascia architrave
            yield 'limestone_warm', block(x0, x1, ENT_Y0 + 1.25, ENT_Y0 + 2.55, ez - 1.02, ez + 1.02)  # carved frieze
            # Symmetrically projecting carved modillion cornice + rhythmic dentil blocks!
            yield 'limestone_light', block(x0, x1, ENT_Y0 + 2.55, ENT_Y1, ez - 1.55, ez + 1.55)
            for k_d in range(4):
                dx = x0 + (k_d + 0.5) * 1.0
                dz_out = ez + side_z * 1.35
                yield 'limestone_gold', block(dx - 0.24, dx + 0.24, ENT_Y0 + 2.55, ENT_Y0 + 3.05, dz_out - 0.24, dz_out + 0.24)
    # East & West pediment end entablatures
    for side_x in (-1, 1):
        ex = side_x * 28.0
        for iz in range(len(ZS_PER) - 1):
            z0, z1 = float(ZS_PER[iz]), float(ZS_PER[iz + 1])
            yield 'limestone_light', block(ex - 1.10, ex + 1.10, ENT_Y0, ENT_Y0 + 1.25, z0, z1)
            yield 'limestone_warm', block(ex - 1.02, ex + 1.02, ENT_Y0 + 1.25, ENT_Y0 + 2.55, z0, z1)
            yield 'limestone_light', block(ex - 1.45, ex + 1.45, ENT_Y0 + 2.55, ENT_Y1, z0, z1)

    # 3. FAMOUS BAALBEK CARVED COFFERED STONE PERISTYLE CEILING!
    # Spans continuously over the North, South & West peristyle aisles between outer columns and cella walls!
    # Each bay has a deeply recessed stone coffer frame + inner recessed rosette panel!
    y_cof0, y_cof1 = ENT_Y0 + 0.55, ENT_Y0 + 1.65
    # North & South ambulatory coffered ceiling bays (x from -24 to +20, z in [-14..-9.5] and [+9.5..+14])
    for side_z in (-1, 1):
        za, zb = (9.6, 13.6) if side_z > 0 else (-13.6, -9.6)
        zm = 0.5 * (za + zb)
        for ix in range(1, len(XS_PER) - 2):
            x0, x1 = float(XS_PER[ix]), float(XS_PER[ix + 1])
            xm = 0.5 * (x0 + x1)
            # Transverse & longitudinal stone coffer ribs framing a deeply recessed central coffer pocket!
            yield 'coffer_rib', block(x0, x0 + 0.55, y_cof0, y_cof1, za, zb)
            yield 'coffer_rib', block(x1 - 0.55, x1, y_cof0, y_cof1, za, zb)
            yield 'coffer_rib', block(x0 + 0.55, x1 - 0.55, y_cof0, y_cof1, za, za + 0.55)
            yield 'coffer_rib', block(x0 + 0.55, x1 - 0.55, y_cof0, y_cof1, zb - 0.55, zb)
            # Deeply recessed upper coffer ceiling lid + carved central stone rosette boss!
            yield 'coffer_recess', block(x0 + 0.52, x1 - 0.52, y_cof1 - 0.42, y_cof1 + 0.12, za + 0.52, zb - 0.52)
            yield 'limestone_gold', cylinder_y(0.55, y_cof1 - 0.65, y_cof1 - 0.38, xm, zm, sections=8, r_top=0.35)
    # West & East ambulatory coffered ceilings
    for side_x, xa, xb in ((-1, -27.4, -22.2), (1, 20.0, 27.4)):
        for iz in range(len(ZS_PER) - 1):
            z0, z1 = float(ZS_PER[iz]), float(ZS_PER[iz + 1])
            yield 'coffer_rib', block(xa, xb, y_cof0, y_cof1, z0, z0 + 0.52)
            yield 'coffer_rib', block(xa, xb, y_cof0, y_cof1, z1 - 0.52, z1)
            yield 'coffer_recess', block(xa + 0.45, xb - 0.45, y_cof1 - 0.42, y_cof1 + 0.12, z0 + 0.50, z1 - 0.50)

    # 4. MONUMENTAL EAST & WEST TRIANGULAR PEDIMENTS & PITCHED TERRACOTTA-TILED TEMPLE ROOF!
    # Stepped triangular pediment tympanum & raking cornice peaking cleanly at z = 0!
    n_ped = 12
    for side_x in (-1, 1):
        ex = side_x * 28.0
        for p in range(n_ped):
            f0, f1 = p / n_ped, (p + 1) / n_ped
            z_span = 15.2 * (1.0 - f0)
            z_next = 15.2 * (1.0 - f1)
            ya = ENT_Y1 + (PED_TOP - ENT_Y1) * f0
            yb = ENT_Y1 + (PED_TOP - ENT_Y1) * f1
            # Recessed tympanum triangle
            yield 'limestone_warm', block(ex - 0.65, ex + 0.65, ya, yb, -z_span + 0.5, z_span - 0.5)
            # Projecting raking sima cornice blocks on both slopes (left & right!)
            for sz in (-1, 1):
                z_lo, z_hi = min(sz * z_span, sz * z_next), max(sz * z_span, sz * z_next)
                yield 'limestone_light', block(ex - 1.35, ex + 1.35, ya, yb + 0.35, z_lo - 0.45, z_hi + 0.45)

    # Pitched Roman Marble/Terracotta Roof Slopes spanning cleanly between East & West pediments!
    n_rf = 10
    for r in range(n_rf):
        f0, f1 = r / n_rf, (r + 1) / n_rf
        z0 = 15.4 * (1.0 - f0)
        z1 = 15.4 * (1.0 - f1)
        y0_r = ENT_Y1 + (PED_TOP - ENT_Y1) * f0
        y1_r = ENT_Y1 + (PED_TOP - ENT_Y1) * f1
        for sz in (-1, 1):
            for bx in range(7):
                xa = -27.5 + bx * (55.0 / 7.0)
                xb = xa + (55.0 / 7.0) - 0.04
                # Sloped watertight roof tile strip
                z_a, z_b = (sz * z0, sz * z1) if sz > 0 else (sz * z1, sz * z0)
                u_up = _U if sz > 0 else (1.0 - _U)
                yv = (y0_r + (y1_r - y0_r) * u_up) + 0.55 * _V
                zv = z_a + (z_b - z_a) * _U
                xv = xa + (xb - xa) * _W
                role = 'roof_tile' if (r + bx) % 2 == 0 else 'roof_tile_dark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))


def cella_and_syrian_adyton():
    """Baroque Roman-Syrian Cella with 13 m portal, engaged Corinthian half-columns, 2-tier niches & elevated Adyton!"""
    # Cella exterior box: x in [-22.2, +16.4], z in [-9.6, +9.6], y in [POD_Y..ENT_Y0 + 0.6]
    cx0, cx1 = -22.2, 16.4
    cz_w = 9.4
    h_wall = COL_H + 0.4
    n_wc = 14
    dy_w = h_wall / n_wc

    # 1. North & South Monumental Coursed Ashlar Cella Walls (x in [-22.2, +16.4])
    n_bx = 18
    dx_w = (cx1 - cx0) / n_bx
    for side_z in (-1, 1):
        za, zb = (cz_w - 1.25, cz_w) if side_z > 0 else (-cz_w, -cz_w + 1.25)
        for c in range(n_wc):
            ya = POD_Y + c * dy_w
            yb = ya + dy_w
            for k in range(n_bx):
                xa = cx0 + k * dx_w
                xb = xa + dx_w - 0.03
                role = 'limestone_gold' if (c + k) % 3 == 0 else ('limestone_light' if (c + k) % 2 == 0 else 'limestone_warm')
                yield role, block(xa, xb, ya, yb, za, zb)
        # Signature Baalbek Interior Baroque Wall Articulation:
        # 7 tall engaged Corinthian half-columns framing 6 recessed arched + pedimented statue niches along each inner cella wall!
        xs_int = np.linspace(-18.5, 13.5, 7)
        zin = side_z * (cz_w - 1.45)
        for ix, px in enumerate(xs_int):
            # Tall plinth pedestal + engaged Corinthian half-column climbing inner cella wall!
            yield 'limestone_light', block(float(px) - 0.68, float(px) + 0.68, POD_Y, POD_Y + 2.4, zin - 0.65, zin + 0.65)
            yield 'limestone_gold', cylinder_y(0.48, POD_Y + 2.4, POD_Y + 13.8, float(px), zin, sections=10, r_top=0.42)
            yield 'limestone_light', block(float(px) - 0.65, float(px) + 0.65, POD_Y + 13.8, POD_Y + 15.0, zin - 0.62, zin + 0.62)
            # Projecting baroque broken entablature block over each engaged column
            yield 'limestone_light', block(float(px) - 0.85, float(px) + 0.85, POD_Y + 15.0, POD_Y + 16.4, zin - 0.82, zin + 0.82)
            if ix < len(xs_int) - 1:
                xm = 0.5 * (float(px) + float(xs_int[ix + 1]))
                # Lower recessed arched cult niche hood + upper triangular pedimented niche!
                for _, m in voussoir_arch(xm, POD_Y + 6.2, zin, 0.95, 1.32, 0.55, 7, axis='z'):
                    yield 'limestone_warm', m
                yield 'limestone_light', block(xm - 1.35, xm + 1.35, POD_Y + 9.2, POD_Y + 9.75, zin - 0.42, zin + 0.42)
                for tp in range(3):
                    hw_p = 1.35 * (1.0 - 0.30 * tp)
                    yield 'limestone_light' if tp % 2 == 0 else 'limestone_gold', block(
                        xm - hw_p, xm + hw_p, POD_Y + 12.8 + 0.38 * tp, POD_Y + 12.8 + 0.38 * (tp + 1), zin - 0.46, zin + 0.46
                    )

    # 2. West Cella Rear Wall (x = -22.2..-20.9) & Monumental 13-metre East Portal Wall (x = 15.0..16.4)!
    for c in range(n_wc):
        ya = POD_Y + c * dy_w
        yb = ya + dy_w
        for k in range(6):
            za = -8.2 + k * (16.4 / 6.0)
            zb = za + (16.4 / 6.0) - 0.03
            yield 'limestone_warm' if (c + k) % 2 == 0 else 'limestone_gold', block(cx0, cx0 + 1.25, ya, yb, za, zb)
    # East Cella Portal Wall with iconic colossal 13 m x 6.3 m richly molded Roman doorway!
    for side_z in (-1, 1):
        za, zb = (3.15, 8.2) if side_z > 0 else (-8.2, -3.15)
        for c in range(n_wc):
            ya = POD_Y + c * dy_w
            yield 'limestone_gold' if c % 2 == 0 else 'limestone_light', block(15.0, 16.4, ya, ya + dy_w, za, zb)
    # Colossal monolithic stepped stone door jambs & carved keystone lintel (y = POD_Y + 13.2..15.8 m)
    yield 'limestone_light', block(14.8, 16.7, POD_Y, POD_Y + 13.4, -3.55, -2.95)
    yield 'limestone_light', block(14.8, 16.7, POD_Y, POD_Y + 13.4, 2.95, 3.55)
    yield 'limestone_light', block(14.7, 16.8, POD_Y + 13.2, POD_Y + 15.2, -3.85, 3.85)
    yield 'limestone_gold', block(14.9, 16.5, POD_Y + 15.2, ENT_Y0 + 0.4, -3.15, 3.15)

    # 3. FAMOUS SYRIAN-ROMAN ELEVATED `ADYTON` (THALAMUS) BALDACHIN SHRINE at West End of Cella (x = -20.5..-10.5)!
    # Broad central stone staircase ascending from cella floor POD_Y up to elevated Adyton terrace (y = POD_Y + 3.4 m)!
    y_ad = POD_Y + 3.4
    for s in range(9):
        sy = POD_Y + (s + 1) * (3.4 / 9.0)
        sx0 = -10.5 - s * 0.48
        yield 'limestone_light' if s % 2 == 0 else 'limestone_gold', block(sx0 - 0.50, sx0, POD_Y, sy, -5.2, 5.2)
    # Elevated Adyton stone podium deck & flanking marble balustrades (x = -20.6..-14.6)
    yield 'limestone_warm', block(-20.6, -14.6, POD_Y, y_ad, -7.8, 7.8)
    yield 'limestone_light', block(-20.6, -14.4, y_ad - 0.35, y_ad + 0.12, -8.0, 8.0)
    # Four Soaring Free-Standing Corinthian Baldachin Columns supporting the Syrian-Roman Broken Pediment Shrine!
    for px in (-19.4, -15.4):
        for pz in (-3.6, 3.6):
            yield from _corinthian_column(px, pz, y_ad, 9.6, 0.54, role_shaft='limestone_light', sections=10)
    # Baldachin architrave & iconic Syrian arched/broken pediment crowning the sacred cult statue niche!
    yield 'limestone_light', block(-20.2, -14.6, y_ad + 9.6, y_ad + 10.65, -4.4, 4.4)
    for _, m in voussoir_arch(-15.4, y_ad + 10.4, 0.0, 2.4, 3.1, 1.35, 9, axis='x'):
        yield 'limestone_gold', m
    # Sacred Cult Pedestal inside the Adyton baldachin!
    yield 'limestone_light', block(-18.6, -16.6, y_ad, y_ad + 1.85, -1.2, 1.2)


def members():
    """Yield watertight (role, Trimesh) golden-limestone & terracotta members of the Temple of Bacchus at Baalbek."""
    yield from _podium_and_trilithon()
    yield from peristyle_and_coffered_ceiling()
    yield from cella_and_syrian_adyton()
