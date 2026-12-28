"""Palatine Chapel of Charlemagne at Aachen (792-805, Glass Choir 1414) — Carolingian Octagon, Spolia Columns & Imperial Throne.

Architectural heart of the Carolingian Renaissance (UNESCO World Heritage No. 3):
  - **8-Sided Inner Octagon inside a 16-Sided Two-Storey Outer Ambulatory**:
    Charlemagne & Odo of Metz's celebrated geometric transition from 8 giant
    central piers to 16 outer bays.
  - **Double-Tiered Antique Roman/Ravenna Spolia Marble Columns**: paired polished
    pink, green, and white marble columns stacked two storeys high inside each
    giant striped upper gallery arch, fronted by Charlemagne's cast-bronze
    openwork Carolingian railings (`Bronzegitter`).
  - **Golden Mosaic Octagonal Cloister Vault (`y = 22..31 m`)** above a windowed
    octagonal drum, with Frederick Barbarossa's massive gilded **Wheel Chandelier
    (`Barbarossaleuchter`)** suspended beneath the cupola.
  - **Charlemagne's White Marble Imperial Throne (`Konigsthron`)** elevated on
    six marble steps in the West Gallery overlooking the golden Octagon.
  - **Carolingian Westwerk Tower** with giant recessed niche on the west AND the
    luminous 1414 **Gothic Glass Choir Hall (`Chorhaus`)** radiating east!
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pinnacle,
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; Octagon centered at (0, y, 0), Westwerk z < -11, Glass Choir z > +11)
Y_FLOOR = 0.8
R_IN = 7.4          # Inner Octagon pier ring radius (~14.8 m diameter)
R_OUT = 13.8        # Outer 16-sided Hexadecagon ambulatory wall radius (~27.6 m diameter)
Y_GAL = 10.6        # Upper Imperial Gallery (`Hochmunster`) floor height
Y_DRUM0 = 19.6      # Octagonal clerestory drum base
Y_DOME0 = 24.4      # Golden mosaic octagonal cloister vault springer
Y_DOME1 = 31.8      # Golden mosaic vault crown
Y_ROOF0 = 24.8      # Steep Carolingian octagonal roof eave
Y_ROOF1 = 39.2      # Octagonal copper roof summit


def _round_arch_local(span, y_spr, z_pos, n=10):
    r = 0.5 * span
    return [(-r * cos(pi * k / n), y_spr + r * sin(pi * k / n), z_pos) for k in range(n + 1)]


def _carolingian_octagon_and_hexadecagon():
    """8-sided Inner Octagon, 16-sided Outer Ambulatory, Double-Tier Spolia Columns, Bronze Railings & Golden Cupola!"""
    # Monumental stepped circular/16-sided Imperial plaza plinth & geometric inlaid marble floor!
    yield "plinth", frustum(R_OUT + 4.0, R_OUT + 3.4, 0.0, Y_FLOOR, 0.0, 0.0, sections=16)
    yield "floor_light", frustum(R_OUT - 0.3, R_OUT - 0.3, Y_FLOOR, Y_FLOOR + 0.14, 0.0, 0.0, sections=16)
    # Inlaid octagonal marble star pavement at the center of Charlemagne's Octagon
    for k in range(8):
        a0 = k * tau / 8.0 + pi / 8.0
        a1 = (k + 1) * tau / 8.0 + pi / 8.0
        r_a, r_b = 1.6, R_IN - 0.8
        role = "floor_dark" if k % 2 == 0 else "marble_pink"
        yield role, hexa(
            (r_a * cos(a0), Y_FLOOR + 0.14, r_a * sin(a0)), (r_b * cos(a0), Y_FLOOR + 0.14, r_b * sin(a0)),
            (r_a * cos(a1), Y_FLOOR + 0.14, r_a * sin(a1)), (r_b * cos(a1), Y_FLOOR + 0.14, r_b * sin(a1)),
            (r_a * cos(a0), Y_FLOOR + 0.19, r_a * sin(a0)), (r_b * cos(a0), Y_FLOOR + 0.19, r_b * sin(a0)),
            (r_a * cos(a1), Y_FLOOR + 0.19, r_a * sin(a1)), (r_b * cos(a1), Y_FLOOR + 0.19, r_b * sin(a1)),
        )

    # 1. EIGHT MASSIVE STRIPED OCTAGON PIERS & DOUBLE-TIER SPOLIA MARBLE COLUMN ARCADES!
    for k in range(8):
        a0 = k * tau / 8.0 + pi / 8.0
        a1 = (k + 1) * tau / 8.0 + pi / 8.0
        am = 0.5 * (a0 + a1)
        px, pz = R_IN * cos(a0), R_IN * sin(a0)
        # Massive banded Carolingian pier rising from floor to drum base (y = 0.8..19.6 m)!
        for lvl in range(6):
            yl0 = Y_FLOOR + 0.14 + lvl * (Y_DRUM0 - Y_FLOOR - 0.14) / 6.0
            yl1 = Y_FLOOR + 0.14 + (lvl + 1) * (Y_DRUM0 - Y_FLOOR - 0.14) / 6.0
            yield "limestone" if lvl % 2 == 0 else "marble_pink", frustum(0.95, 0.92, yl0, yl1, px, pz, sections=8)
        yield "carving", frustum(1.05, 1.18, Y_GAL - 0.45, Y_GAL + 0.12, px, pz, sections=8)
        yield "carving", frustum(1.05, 1.22, Y_DRUM0 - 0.55, Y_DRUM0 + 0.15, px, pz, sections=8)

        # Each of the 8 Octagon Faces: Lower Striped Arch + Upper Double-Tier Spolia Screen + Bronze Railing + Clerestory Drum!
        w_in = 2.0 * R_IN * sin(pi / 8.0)   # ~5.66 m
        rf_in = R_IN * cos(pi / 8.0)        # ~6.84 m

        def _oct_face():
            # Ground-storey bold striped semicircular arch (alternating dark marble & cream stone voussoirs!)
            pts_lo = _round_arch_local(w_in - 1.2, Y_GAL - 2.6, rf_in, n=10)
            for j in range(10):
                yield from strut(pts_lo[j], pts_lo[j + 1], 0.78, 0.92, "floor_dark" if j % 2 == 0 else "marble_white", ref_normal=(0, 0, 1))
            # Continuous carved Carolingian gallery cornice entablature (`y = 10.1..10.9 m`)
            yield "carving", block(-0.5 * w_in, 0.5 * w_in, Y_GAL - 0.45, Y_GAL + 0.25, rf_in - 0.65, rf_in + 0.65)

            # CHARLEMAGNE'S CAST-BRONZE OPENWORK GALLERY RAILING (`Bronzegitter`, y = 10.85..12.15 m)!
            yield "bronze", block(-0.42 * w_in, 0.42 * w_in, Y_GAL + 0.25, Y_GAL + 0.42, rf_in - 0.42, rf_in - 0.24)
            yield "bronze", block(-0.42 * w_in, 0.42 * w_in, Y_GAL + 1.38, Y_GAL + 1.56, rf_in - 0.42, rf_in - 0.24)
            for jb in range(7):
                xb = -0.36 * w_in + jb * (0.72 * w_in / 6.0)
                yield "bronze", cylinder(0.055, Y_GAL + 0.40, Y_GAL + 1.40, xb, rf_in - 0.33, sections=6)
                if jb < 6:
                    xb2 = -0.36 * w_in + (jb + 1) * (0.72 * w_in / 6.0)
                    yield from strut((xb, Y_GAL + 0.45, rf_in - 0.33), (xb2, Y_GAL + 1.35, rf_in - 0.33), 0.045, 0.045, "bronze")

            # FAMOUS DOUBLE-TIERED ANTIQUE ROMAN/RAVENNA SPOLIA MARBLE COLUMNS inside the giant Upper Arch!
            # Lower spolia tier (`y = 10.85..14.6 m`) + intermediate lintel + Upper spolia tier (`y = 14.9..18.2 m`)!
            spolia_roles = ("marble_green", "marble_pink") if k % 2 == 0 else ("marble_pink", "marble_green")
            for idx_c, xc in enumerate((-0.17 * w_in, 0.17 * w_in)):
                # Lower tier spolia column + gilded Corinthian capital
                yield spolia_roles[idx_c], cylinder(0.22, Y_GAL + 0.3, 14.2, xc, rf_in, sections=10)
                yield "gold", frustum(0.22, 0.34, 14.15, 14.68, xc, rf_in, sections=8)
                # Upper tier spolia column rising directly into the striped arch intrados!
                yield spolia_roles[1 - idx_c], cylinder(0.19, 14.95, 17.65, xc, rf_in, sections=10)
                yield "gold", frustum(0.19, 0.30, 17.6, 18.08, xc, rf_in, sections=8)
            # Intermediate stone transom beam uniting the lower & upper spolia tiers
            yield "marble_white", block(-0.42 * w_in, 0.42 * w_in, 14.65, 15.00, rf_in - 0.28, rf_in + 0.28)
            # Giant striped semicircular Upper Gallery Arch enclosing both spolia tiers (`y = 16.5..19.4 m`)!
            pts_hi = _round_arch_local(w_in - 1.1, 16.4, rf_in, n=10)
            for j in range(10):
                yield from strut(pts_hi[j], pts_hi[j + 1], 0.82, 0.94, "floor_dark" if j % 2 == 0 else "marble_white", ref_normal=(0, 0, 1))
            yield "limestone", block(-0.5 * w_in, 0.5 * w_in, 18.8, Y_DRUM0 + 0.3, rf_in - 0.6, rf_in + 0.6)

            # OCTAGONAL CLERESTORY DRUM (`y = 19.6..24.8 m`) with round-arched golden/blue mosaic window!
            yield "travertine", block(-0.5 * w_in, -0.22 * w_in, Y_DRUM0, Y_ROOF0, rf_in - 0.55, rf_in + 0.55)
            yield "travertine", block(0.22 * w_in, 0.5 * w_in, Y_DRUM0, Y_ROOF0, rf_in - 0.55, rf_in + 0.55)
            yield "travertine", block(-0.24 * w_in, 0.24 * w_in, Y_DRUM0, Y_DRUM0 + 1.1, rf_in - 0.55, rf_in + 0.55)
            yield "travertine", block(-0.24 * w_in, 0.24 * w_in, Y_ROOF0 - 1.0, Y_ROOF0, rf_in - 0.55, rf_in + 0.55)
            yield "glass_gold" if k % 2 == 0 else "glass_blue", block(-0.22 * w_in, 0.22 * w_in, Y_DRUM0 + 1.0, Y_ROOF0 - 0.9, rf_in - 0.14, rf_in + 0.14)
            # Exterior drum corner pilasters & cornice moulding
            yield "carving", block(-0.52 * w_in, 0.52 * w_in, Y_ROOF0 - 0.45, Y_ROOF0 + 0.22, rf_in - 0.6, rf_in + 0.72)

        for role, m in rot_y(_oct_face(), am - 0.5 * pi):
            yield role, m

        # GOLDEN MOSAIC OCTAGONAL CLOISTER VAULT (`y = 24.4..31.8 m`) + STEEP OCTAGONAL COPPER TENT ROOF (`y = 24.8..39.2 m`)!
        for jc in range(6):
            t0, t1 = jc / 6.0, (jc + 1) / 6.0
            r0v = R_IN * cos(0.5 * pi * t0)
            r1v = max(0.32, R_IN * cos(0.5 * pi * t1))
            y0v = Y_DOME0 + (Y_DOME1 - Y_DOME0) * sin(0.5 * pi * t0)
            y1v = Y_DOME0 + (Y_DOME1 - Y_DOME0) * sin(0.5 * pi * t1)
            # Alternating golden Byzantine mosaic bands & imperial cobalt-blue starry medallion ring!
            role_v = "gold" if jc != 4 else "paint_blue"
            yield role_v, hexa(
                (r0v * cos(a0), y0v, r0v * sin(a0)), (r0v * cos(a1), y0v, r0v * sin(a1)),
                (r0v * cos(a0), y0v + 0.26, r0v * sin(a0)), (r0v * cos(a1), y0v + 0.26, r0v * sin(a1)),
                (r1v * cos(a0), y1v, r1v * sin(a0)), (r1v * cos(a1), y1v, r1v * sin(a1)),
                (r1v * cos(a0), y1v + 0.26, r1v * sin(a0)), (r1v * cos(a1), y1v + 0.26, r1v * sin(a1)),
            )
            # Steep octagonal faceted copper roof shell rising above the golden mosaic cupola!
            r0r = (R_IN + 0.9) * (1.0 - t0)
            r1r = max(0.28, (R_IN + 0.9) * (1.0 - t1))
            y0r = Y_ROOF0 + t0 * (Y_ROOF1 - Y_ROOF0)
            y1r = Y_ROOF0 + t1 * (Y_ROOF1 - Y_ROOF0)
            yield "copper", hexa(
                (r0r * cos(a0), y0r, r0r * sin(a0)), (r0r * cos(a1), y0r, r0r * sin(a1)),
                (r0r * cos(a0), y0r + 0.28, r0r * sin(a0)), (r0r * cos(a1), y0r + 0.28, r0r * sin(a1)),
                (r1r * cos(a0), y1r, r1r * sin(a0)), (r1r * cos(a1), y1r, r1r * sin(a1)),
                (r1r * cos(a0), y1r + 0.28, r1r * sin(a0)), (r1r * cos(a1), y1r + 0.28, r1r * sin(a1)),
            )
        # Golden mosaic corner vault rib accentuating all 8 facets of the interior cupola!
        pts_dr = [
            ((R_IN - 0.15) * cos(0.5 * pi * t) * cos(a0), Y_DOME0 + (Y_DOME1 - Y_DOME0) * sin(0.5 * pi * t), (R_IN - 0.15) * cos(0.5 * pi * t) * sin(a0))
            for t in np.linspace(0.0, 1.0, 7)
        ]
        yield from rib_chain(pts_dr, 0.24, 0.28, "gold")

    # Golden cupola roof lantern finial + gilt Imperial Orb & Cross (`y = 39.2..43.8 m`)!
    yield "gold", frustum(0.65, 0.45, Y_ROOF1 - 0.3, Y_ROOF1 + 1.6, 0.0, 0.0, sections=8)
    yield "gold", cylinder(0.12, Y_ROOF1 + 1.5, Y_ROOF1 + 4.6, 0.0, 0.0, sections=8)
    yield "gold", block(-1.1, 1.1, Y_ROOF1 + 3.2, Y_ROOF1 + 3.55, -0.14, 0.14)

    # 2. FREDERICK BARBAROSSA'S SUSPENDED GILDED WHEEL CHANDELIER (`Barbarossaleuchter`, 1165, 4.2 m diameter!)
    y_chan = 8.4
    r_chan = 2.65
    # Central iron-bronze suspension chain descending from the 31.8 m golden vault apex!
    yield "bronze", cylinder(0.08, y_chan + 2.2, Y_DOME1, 0.0, 0.0, sections=6)
    # 8 angled suspension chains radiating down to the 8-lobed gilded Wheel of the Heavenly Jerusalem!
    pts_ch = []
    for j in range(16):
        aj = j * tau / 16.0
        rj = r_chan * (1.05 if j % 2 == 0 else 0.90)
        pts_ch.append((rj * cos(aj), y_chan, rj * sin(aj)))
        if j % 2 == 0:
            yield from strut((0.0, y_chan + 2.3, 0.0), (rj * cos(aj), y_chan + 0.15, rj * sin(aj)), 0.05, 0.05, "gold")
            # 8 miniature gilded Jerusalem gate-towers perched around the chandelier hoop!
            yield "gold", frustum(0.18, 0.14, y_chan + 0.1, y_chan + 0.65, rj * cos(aj), rj * sin(aj), sections=6)
    yield from rib_chain(pts_ch, 0.14, 0.32, "gold", closed=True)

    # 3. 16-SIDED TWO-STOREY OUTER AMBULATORY (`HEXADECAGON`, r = 7.4..13.8 m, y = 0.8..19.8 m)!
    # Note: West face (a ~ -pi/2, z < 0) joins Westwerk; East face (a ~ +pi/2, z > 0) opens into the 1414 Glass Choir!
    for k in range(16):
        a0 = k * tau / 16.0
        a1 = (k + 1) * tau / 16.0
        am = 0.5 * (a0 + a1)
        ca, sa = cos(am), sin(am)
        # Skip outer wall panels where East Glass Choir (z > 10, |x| < 5.2) & Westwerk (z < -10, |x| < 5.6) connect!
        is_east_join = (sa > 0.88 and abs(ca) < 0.45)
        is_west_join = (sa < -0.88 and abs(ca) < 0.45)

        # Ambulatory Upper Gallery floor slab & vaulted lean-to copper ambulatory roof!
        r_a, r_b = R_IN + 0.45, R_OUT - 0.1
        yield "travertine", hexa(
            (r_a * cos(a0), Y_GAL - 0.35, r_a * sin(a0)), (r_b * cos(a0), Y_GAL - 0.35, r_b * sin(a0)),
            (r_a * cos(a1), Y_GAL - 0.35, r_a * sin(a1)), (r_b * cos(a1), Y_GAL - 0.35, r_b * sin(a1)),
            (r_a * cos(a0), Y_GAL, r_a * sin(a0)), (r_b * cos(a0), Y_GAL, r_b * sin(a0)),
            (r_a * cos(a1), Y_GAL, r_a * sin(a1)), (r_b * cos(a1), Y_GAL, r_b * sin(a1)),
        )
        # Ambulatory Vaulted Gallery Ceiling (`y = 18.6..19.2`) & Sloped Copper Ambulatory Roof (`y = 21.6 -> 18.8`)!
        yield "vault", hexa(
            (r_a * cos(a0), 19.6, r_a * sin(a0)), (r_b * cos(a0), 18.4, r_b * sin(a0)),
            (r_a * cos(a1), 19.6, r_a * sin(a1)), (r_b * cos(a1), 18.4, r_b * sin(a1)),
            (r_a * cos(a0), 19.9, r_a * sin(a0)), (r_b * cos(a0), 18.7, r_b * sin(a0)),
            (r_a * cos(a1), 19.9, r_a * sin(a1)), (r_b * cos(a1), 18.7, r_b * sin(a1)),
        )
        yield "copper", hexa(
            ((R_IN + 0.2) * cos(a0), 21.8, (R_IN + 0.2) * sin(a0)), ((R_OUT + 0.6) * cos(a0), 18.8, (R_OUT + 0.6) * sin(a0)),
            ((R_IN + 0.2) * cos(a1), 21.8, (R_IN + 0.2) * sin(a1)), ((R_OUT + 0.6) * cos(a1), 18.8, (R_OUT + 0.6) * sin(a1)),
            ((R_IN + 0.2) * cos(a0), 22.1, (R_IN + 0.2) * sin(a0)), ((R_OUT + 0.6) * cos(a0), 19.1, (R_OUT + 0.6) * sin(a0)),
            ((R_IN + 0.2) * cos(a1), 22.1, (R_IN + 0.2) * sin(a1)), ((R_OUT + 0.6) * cos(a1), 19.1, (R_OUT + 0.6) * sin(a1)),
        )
        if not (is_east_join or is_west_join):
            w_out = 2.0 * R_OUT * sin(pi / 16.0)
            rf_out = R_OUT * cos(pi / 16.0)
            def _hex_wall():
                # Ground & Gallery Carolingian masonry walls with paired round-arched windows & pilaster strips!
                yield "limestone", block(-0.5 * w_out, 0.5 * w_out, Y_FLOOR, 3.8, rf_out - 0.55, rf_out + 0.45)
                yield "limestone", block(-0.5 * w_out, -0.24 * w_out, 3.8, 19.0, rf_out - 0.55, rf_out + 0.45)
                yield "limestone", block(0.24 * w_out, 0.5 * w_out, 3.8, 19.0, rf_out - 0.55, rf_out + 0.45)
                yield "limestone", block(-0.25 * w_out, 0.25 * w_out, 8.6, 12.6, rf_out - 0.55, rf_out + 0.45)
                yield "limestone", block(-0.25 * w_out, 0.25 * w_out, 17.2, 19.0, rf_out - 0.55, rf_out + 0.45)
                yield "glass_blue", block(-0.23 * w_out, 0.23 * w_out, 3.9, 8.6, rf_out - 0.14, rf_out + 0.14)
                yield "glass_gold", block(-0.23 * w_out, 0.23 * w_out, 12.6, 17.2, rf_out - 0.14, rf_out + 0.14)
                yield "carving", block(-0.52 * w_out, 0.52 * w_out, 18.6, 19.15, rf_out - 0.5, rf_out + 0.62)
            for role, m in rot_y(_hex_wall(), am - 0.5 * pi):
                yield role, m

    # 4. CHARLEMAGNE'S MARBLE IMPERIAL THRONE (`Konigsthron`) on 6 white marble steps in the West Gallery (`x = 0, z = -10.2`)!
    zt = -10.2
    for ks in range(6):
        ys0 = Y_GAL + ks * 0.24
        yield "marble_white", block(-1.45, 1.45, Y_GAL, ys0 + 0.24, zt - 0.8, zt + 2.0 - ks * 0.28)
    y_th = Y_GAL + 6 * 0.24
    # Iconic four-slab Roman-spolia white marble throne box (backrest, two side arms, seat slab) on stone dais!
    yield "marble_white", block(-0.68, 0.68, y_th, y_th + 0.72, zt - 0.55, zt + 0.45)
    yield "marble_white", block(-0.74, -0.56, y_th, y_th + 1.45, zt - 0.58, zt + 0.48)
    yield "marble_white", block(0.56, 0.74, y_th, y_th + 1.45, zt - 0.58, zt + 0.48)
    yield "marble_white", block(-0.74, 0.74, y_th, y_th + 1.95, zt - 0.62, zt - 0.44)
    yield "gold", block(-0.56, 0.56, y_th + 0.72, y_th + 0.80, zt - 0.42, zt + 0.38)


def _westwerk_and_gothic_glass_choir():
    """Carolingian Westwerk Tower (`z = -18..-11`) AND the luminous 1414 Gothic Glass Choir Hall (`Chorhaus`, `z = +11..+27`)!"""
    # 1. CAROLINGIAN WESTWERK TOWER (z = -19.2..-11.8, x = -6.2..+6.2, rising to 54 m spire!)
    zw0, zw1 = -19.2, -12.4
    yield "plinth", block(-8.0, 8.0, 0.0, Y_FLOOR, zw0 - 2.0, -11.0)
    yield "limestone", block(-6.2, 6.2, Y_FLOOR, 24.5, zw0, zw1)
    # Giant semicircular sunken Carolingian West Niche & Bronze Wolf-Doors (`Wolfstur`)!
    yield "bronze", block(-2.2, 2.2, Y_FLOOR, 7.6, zw0 - 0.25, zw0 + 0.2)
    pts_wn = _round_arch_local(7.6, 15.0, zw0 - 0.15, n=10)
    yield from rib_chain(pts_wn, 0.72, 0.85, "carving", ref_normal=(0, 0, -1))
    yield "glass_gold", block(-2.4, 2.4, 11.0, 18.8, zw0 - 0.22, zw0 + 0.12)
    # Twin cylindrical Carolingian spiral-stair turrets flanking the Westwerk!
    for sx in (-1.0, 1.0):
        yield "travertine", cylinder(2.25, Y_FLOOR, 24.5, sx * 6.8, -15.8, sections=12)
        yield "copper", frustum(2.45, 0.12, 24.5, 31.2, sx * 6.8, -15.8, sections=12)
    # Upper Gothic-finished Westwerk Belfry & Steep Octagonal Copper Spire (`y = 24.5..55 m`)!
    yield "limestone", block(-4.4, 4.4, 24.5, 36.5, -18.2, -13.0)
    for fz in (-18.3, -12.9):
        yield from gothic_lancet_window(0.0, 26.2, fz, 5.2, 8.8, n_lancets=3, depth=0.38, axis="z", n_transoms=2, role_tracery="carving", glass_roles=("slate", "glass_gold"))
    yield "copper", frustum(4.8, 0.15, 36.5, 52.5, 0.0, -15.6, sections=8, phase=pi / 8.0)
    yield "gold", cylinder(0.10, 52.3, 55.2, 0.0, -15.6, sections=6)
    yield "gold", block(-0.85, 0.85, 53.8, 54.1, -15.72, -15.48)

    # 2. LUMINOUS 1414 GOTHIC GLASS CHOIR HALL ("GLASHAUS VON AACHEN", z = +12.4..+27.6, 27 m tall glass cage!)
    # Two straight glass bays (`z = 12.4..21.4`) + 5-sided polygonal stained-glass apse (`z = 21.4..27.4`)!
    hc = 5.4
    y_ch_eave = 27.2
    y_ch_ridge = 34.4
    yield "plinth", block(-hc - 2.6, hc + 2.6, 0.0, Y_FLOOR, 12.0, 29.5)
    yield "floor_light", block(-hc, hc, Y_FLOOR, Y_FLOOR + 0.14, 12.4, 22.0)

    ch_zs = (12.4, 16.9, 21.4)
    for z in ch_zs:
        for sx in (-1.0, 1.0):
            yield "buttress", block(sx * (hc + 0.5) - 0.55, sx * (hc + 0.5) + 0.55, Y_FLOOR, y_ch_eave + 1.0, z - 0.55, z + 0.55)
            yield from pinnacle(sx * (hc + 0.5), z, y_ch_eave + 1.0, shaft_h=1.8, spire_h=4.4, width=1.05, role_stone="limestone", role_trim="carving")
    for ib in range(2):
        za, zb = ch_zs[ib], ch_zs[ib + 1]
        zm = 0.5 * (za + zb)
        yield from quadripartite_vault(
            -hc, hc, za, zb, 21.5, 26.6,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=6, n_courses=4, rib_w=0.24, rib_h=0.28, web_t=0.18,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        for sx in (-1.0, 1.0):
            # 24 m-tall uninterrupted stained-glass wall ("Glass House of Aachen"!)
            yield "limestone", block(sx * hc - 0.35, sx * hc + 0.35, Y_FLOOR, 2.8, za + 0.4, zb - 0.4)
            yield from gothic_lancet_window(
                sx * hc, 2.8, zm, zb - za - 0.9, 23.4, n_lancets=3, depth=0.38, axis="x", n_transoms=5,
                role_tracery="carving", glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )
            yield "limestone", block(sx * hc - 0.35, sx * hc + 0.35, 26.1, y_ch_eave + 0.3, za, zb)
            # Steep copper Gothic choir roof
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (hc + 0.6) * (1.0 - t0), sx * (hc + 0.6) * (1.0 - t1)
                ya, yb = y_ch_eave + t0 * (y_ch_ridge - y_ch_eave), y_ch_eave + t1 * (y_ch_ridge - y_ch_eave)
                yield "copper", hexa(
                    (xa, ya, za), (xb, yb, za), (xa, ya + 0.24, za), (xb, yb + 0.24, za),
                    (xa, ya, zb), (xb, yb, zb), (xa, ya + 0.24, zb), (xb, yb + 0.24, zb),
                )

    # 5-Sided Polygonal Glass Apse (`z > 21.4`) housing Charlemagne's Golden Reliquary Shrine (`Karlsschrein`)!
    z_ap = 21.4
    n_ap = 5
    for k in range(n_ap):
        a0 = k * pi / n_ap
        a1 = (k + 1) * pi / n_ap
        am = 0.5 * (a0 + a1)
        w_f = 2.0 * hc * sin(0.5 * (a1 - a0))
        rf = hc * cos(0.5 * (a1 - a0))
        # Buttress & pinnacle at each polygonal apse corner
        if k > 0:
            bx, bz = (hc + 0.5) * cos(a0), z_ap + (hc + 0.5) * sin(a0)
            yield "buttress", frustum(0.62, 0.54, Y_FLOOR, y_ch_eave + 1.0, bx, bz, sections=6)
            yield from pinnacle(bx, bz, y_ch_eave + 1.0, shaft_h=1.8, spire_h=4.2, width=1.0, role_stone="limestone", role_trim="carving")
        def _ch_facet():
            yield "limestone", block(-0.5 * w_f, 0.5 * w_f, Y_FLOOR, 2.8, rf - 0.35, rf + 0.35)
            yield from gothic_lancet_window(0.0, 2.8, rf, w_f - 0.55, 23.4, n_lancets=2, depth=0.36, axis="z", n_transoms=5, role_tracery="carving", glass_roles=("glass_gold", "glass_red", "glass_blue"))
            yield "limestone", block(-0.5 * w_f, 0.5 * w_f, 26.1, y_ch_eave + 0.3, rf - 0.35, rf + 0.35)
        for role, m in rot_y(_ch_facet(), am - 0.5 * pi):
            m.vertices[:, 2] += z_ap
            yield role, m
        # Conical copper apse roof
        for jc in range(3):
            t0, t1 = jc / 3.0, (jc + 1) / 3.0
            r0r, r1r = (hc + 0.6) * (1.0 - t0), max(0.2, (hc + 0.6) * (1.0 - t1))
            y0r, y1r = y_ch_eave + t0 * (y_ch_ridge - y_ch_eave), y_ch_eave + t1 * (y_ch_ridge - y_ch_eave)
            yield "copper", hexa(
                (r0r * cos(a0), y0r, z_ap + r0r * sin(a0)), (r0r * cos(a1), y0r, z_ap + r0r * sin(a1)),
                (r0r * cos(a0), y0r + 0.24, z_ap + r0r * sin(a0)), (r0r * cos(a1), y0r + 0.24, z_ap + r0r * sin(a1)),
                (r1r * cos(a0), y1r, z_ap + r1r * sin(a0)), (r1r * cos(a1), y1r, z_ap + r1r * sin(a1)),
                (r1r * cos(a0), y1r + 0.24, z_ap + r1r * sin(a0)), (r1r * cos(a1), y1r + 0.24, z_ap + r1r * sin(a1)),
            )
    # Charlemagne's Golden Reliquary Shrine (`Karlsschrein`) gleaming inside the Glass Choir apse!
    yield "gold", block(-1.05, 1.05, Y_FLOOR + 0.14, Y_FLOOR + 1.65, z_ap - 1.6, z_ap + 1.6)
    yield "gold", frustum(1.45, 0.35, Y_FLOOR + 1.6, Y_FLOOR + 2.55, 0.0, z_ap, sections=4, phase=pi / 4.0)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Aachen Palatine Chapel."""
    yield from _carolingian_octagon_and_hexadecagon()
    yield from _westwerk_and_gothic_glass_choir()
