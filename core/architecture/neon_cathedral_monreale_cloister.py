"""Monreale Cathedral & Arab-Norman Cloister (1174-1189) — Polychrome Lava-Inlaid Apses, Golden Mosaic Nave & Fountain Cloister.

The supreme masterpiece of Arab-Norman-Byzantine architecture in Sicily (UNESCO World Heritage):
  - **Iconic Polychrome Lava-Inlaid Triple East Apses**: towering central and
    flanking semicircular apses woven with three stacked tiers of **interlaced
    pointed Arab-Norman blind arcades** inlaid in dark volcanic Etna lava
    (`slate`) and warm honey-gold Sicilian limestone (`travertine`) with
    geometric circular lava-star medallions!
  - **6,500 m^2 Byzantine Golden Mosaic Basilica Interior**: twin rows of
    antique Roman marble columns (`marble_pink`, `marble_green`) carrying
    elevated Sicilian **stilted pointed arches**, gilded clerestory mosaic
    walls, open painted & gilded timber tie-beam roof trusses, and the vast
    **Golden Mosaic Conch of Christ Pantocrator** in the East Apse!
  - **Twin-Column Arab-Norman Cloister & Corner Fountain Pavilion**: sunlit
    Sicilian quadrangle lined with paired slender marble twin-columns carrying
    pointed Arab arches, anchored by the celebrated projecting **Corner Fountain
    Pavilion** with its carved palm-shaft marble water column and courtyard greenery!
  - **Twin Fortified Norman West Towers** flanking the triple-arched West Portico.
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    pointed_arch_points,
    rib_chain,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up):
# - Basilica runs West (-Z = -22) to East (+Z = +16, triple inlaid apses z > +16)
# - Arab-Norman Twin-Column Cloister sits directly South (+X = +13..+35, z = -12..+10)
Y_FLOOR = 0.8
BAY_ZS = (-18.0, -13.0, -8.0, -3.0, 2.0, 7.0, 12.0)  # 6 monumental basilica nave bays!
HALF_N = 6.2        # 12.4 m wide Byzantine golden-mosaic nave
AISLE_X = 12.0      # Outer aisle walls
Y_COL_TOP = 9.4     # Antique marble column capital height
Y_STILT = 11.4      # Signature Sicilian-Arab stilt above capital before arch springs!
Y_ARC_TOP = 15.2    # Stilted pointed arcade crown
Y_EAVE = 24.4       # Open gilded timber truss tie-beam height
Y_RIDGE = 30.8      # Terracotta tiled basilica roof ridge
Z_APSE = 15.5       # Sanctuary apse spring line


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="z"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.3, y_cr - y_spr), n_half=n_half)
    if axis == "z":
        return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]
    return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]


def _polychrome_interlaced_apse(cx, cz, r_ap, y_top, n_facets=10, is_main=True):
    """Monreale's world-famous semicircular apse wrapped in interlaced volcanic-lava & golden-limestone blind arcades!"""
    # Semicircular limestone apse drum (`y = 0.8..y_top`) + golden Byzantine mosaic inner lining!
    for k in range(n_facets):
        a0, a1 = k * pi / n_facets, (k + 1) * pi / n_facets
        am = 0.5 * (a0 + a1)
        x0, z0 = cx + r_ap * cos(a0), cz + r_ap * sin(a0)
        x1, z1 = cx + r_ap * cos(a1), cz + r_ap * sin(a1)
        # Thick outer Sicilian honey-limestone drum wall
        yield "travertine", hexa(
            (cx + (r_ap - 0.9) * cos(a0), Y_FLOOR, cz + (r_ap - 0.9) * sin(a0)),
            (cx + (r_ap - 0.9) * cos(a1), Y_FLOOR, cz + (r_ap - 0.9) * sin(a1)),
            (x0, Y_FLOOR, z0), (x1, Y_FLOOR, z1),
            (cx + (r_ap - 0.9) * cos(a0), y_top, cz + (r_ap - 0.9) * sin(a0)),
            (cx + (r_ap - 0.9) * cos(a1), y_top, cz + (r_ap - 0.9) * sin(a1)),
            (x0, y_top, z0), (x1, y_top, z1),
        )
        # Glowing Byzantine Gold Mosaic inner apse cylinder wall!
        r_m = r_ap - 0.92
        yield "gold", hexa(
            (cx + (r_m - 0.14) * cos(a0), Y_FLOOR + 0.2, cz + (r_m - 0.14) * sin(a0)),
            (cx + (r_m - 0.14) * cos(a1), Y_FLOOR + 0.2, cz + (r_m - 0.14) * sin(a1)),
            (cx + r_m * cos(a0), Y_FLOOR + 0.2, cz + r_m * sin(a0)),
            (cx + r_m * cos(a1), Y_FLOOR + 0.2, cz + r_m * sin(a1)),
            (cx + (r_m - 0.14) * cos(a0), y_top - 4.2, cz + (r_m - 0.14) * sin(a0)),
            (cx + (r_m - 0.14) * cos(a1), y_top - 4.2, cz + (r_m - 0.14) * sin(a1)),
            (cx + r_m * cos(a0), y_top - 4.2, cz + r_m * sin(a0)),
            (cx + r_m * cos(a1), y_top - 4.2, cz + r_m * sin(a1)),
        )
        # **3 STACKED TIERS OF INTERLACED POINTED VOLCANIC-LAVA & LIMESTONE BLIND ARCADES** on the exterior apse!
        r_ext = r_ap + 0.12
        tiers = ((2.2, 8.6), (9.2, 15.6), (16.2, y_top - 1.2)) if is_main else ((2.2, 8.4), (9.0, y_top - 1.2))
        for it, (yt0, yt1) in enumerate(tiers):
            # Vertical dark Etna lava inlaid colonnette shaft at a0
            yield "slate", cylinder(0.11, yt0, yt1 - 1.8, cx + r_ext * cos(a0), cz + r_ext * sin(a0), sections=6)
            # Interlaced double-span pointed Arab-Norman blind arch in dark Etna lava crossing into adjacent bays!
            if k < n_facets - 1:
                a_end = (k + 2) * pi / n_facets
                a_mid = (k + 1) * pi / n_facets
                pts_il = [
                    (
                        cx + (r_ext + 0.06) * cos(a0 + t * (a_end - a0)),
                        yt1 - 1.9 + 1.85 * sin(pi * t),
                        cz + (r_ext + 0.06) * sin(a0 + t * (a_end - a0)),
                    )
                    for t in np.linspace(0.0, 1.0, 7)
                ]
                yield from rib_chain(pts_il, 0.16, 0.18, "slate" if (k + it) % 2 == 0 else "brick_header")
            # Geometric volcanic-lava circular medallion inlaid in the upper spandrel of each facet!
            ym = yt1 - 0.45
            yield "slate" if k % 2 == 0 else "brick_header", frustum(0.46, 0.46, ym - 0.35, ym + 0.35, cx + (r_ext + 0.04) * cos(am), cz + (r_ext + 0.04) * sin(am), sections=8)
        # Horizontal lava-inlaid geometric stringcourses wrapping the apse
        for ys in (8.8, 15.8) if is_main else (8.6,):
            yield from strut(
                (cx + (r_ap + 0.18) * cos(a0), ys, cz + (r_ap + 0.18) * sin(a0)),
                (cx + (r_ap + 0.18) * cos(a1), ys, cz + (r_ap + 0.18) * sin(a1)),
                0.28, 0.34, "slate",
            )
        # **BYZANTINE GOLDEN MOSAIC SEMI-DOME CONCH** (Pantocrator blue/red halo medallion inside main apse!) & Terracotta Conical Roof!
        for jc in range(4):
            t0, t1 = jc / 4.0, (jc + 1) / 4.0
            r0c, r1c = (r_ap - 0.9) * cos(0.5 * pi * t0), max(0.22, (r_ap - 0.9) * cos(0.5 * pi * t1))
            y0c = (y_top - 4.4) + 4.4 * sin(0.5 * pi * t0)
            y1c = (y_top - 4.4) + 4.4 * sin(0.5 * pi * t1)
            role_c = "paint_blue" if (is_main and jc == 2 and 3 <= k <= 6) else ("glass_red" if (is_main and jc == 3 and 4 <= k <= 5) else "gold")
            yield role_c, hexa(
                (cx + r0c * cos(a0), y0c, cz + r0c * sin(a0)), (cx + r0c * cos(a1), y0c, cz + r0c * sin(a1)),
                (cx + r0c * cos(a0), y0c + 0.22, cz + r0c * sin(a0)), (cx + r0c * cos(a1), y0c + 0.22, cz + r0c * sin(a1)),
                (cx + r1c * cos(a0), y1c, cz + r1c * sin(a0)), (cx + r1c * cos(a1), y1c, cz + r1c * sin(a1)),
                (cx + r1c * cos(a0), y1c + 0.22, cz + r1c * sin(a0)), (cx + r1c * cos(a1), y1c + 0.22, cz + r1c * sin(a1)),
            )
            # Terracotta conical apse roof
            r0r, r1r = (r_ap + 0.45) * (1.0 - t0), max(0.2, (r_ap + 0.45) * (1.0 - t1))
            y0r, y1r = y_top + t0 * 4.2, y_top + t1 * 4.2
            yield "terracotta", hexa(
                (cx + r0r * cos(a0), y0r, cz + r0r * sin(a0)), (cx + r0r * cos(a1), y0r, cz + r0r * sin(a1)),
                (cx + r0r * cos(a0), y0r + 0.24, cz + r0r * sin(a0)), (cx + r0r * cos(a1), y0r + 0.24, cz + r0r * sin(a1)),
                (cx + r1r * cos(a0), y1r, cz + r1r * sin(a0)), (cx + r1r * cos(a1), y1r, cz + r1r * sin(a1)),
                (cx + r1r * cos(a0), y1r + 0.24, cz + r1r * sin(a0)), (cx + r1r * cos(a1), y1r + 0.24, cz + r1r * sin(a1)),
            )


def _golden_mosaic_basilica_and_west_towers():
    """6-bay Golden-Mosaic Basilica with antique marble columns, stilted pointed arches, gilded timber roof & Norman West Towers!"""
    # Terraced golden Sicilian limestone plinth spanning BOTH Basilica & Cloister!
    yield "plinth", block(-16.5, 36.5, 0.0, Y_FLOOR, -25.5, 25.0)
    # Cosmatesque geometric Sicilian marble nave floor
    for ix in range(12):
        for iz in range(16):
            role = "floor_light" if (ix + iz) % 2 == 0 else "marble_pink"
            yield role, block(-12.0 + ix * 2.0, -10.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -18.0 + iz * 2.1, -15.9 + iz * 2.1)

    # 1. ANTIQUE ROMAN MARBLE COLONNADE & STILTED ARAB-NORMAN POINTED ARCADES (`y = 0.8..15.2 m`)!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            cx_c = sx * HALF_N
            # Polished antique granite/marble spolia shaft + gilded Corinthian capital + Arab stilt block!
            col_role = "marble_pink" if k % 2 == 0 else "marble_green"
            yield "marble_white", block(cx_c - 0.68, cx_c + 0.68, Y_FLOOR + 0.14, Y_FLOOR + 0.72, z - 0.68, z + 0.68)
            yield col_role, cylinder(0.46, Y_FLOOR + 0.68, Y_COL_TOP - 0.85, cx_c, z, sections=12)
            yield "gold", frustum(0.46, 0.68, Y_COL_TOP - 0.90, Y_COL_TOP, cx_c, z, sections=8)
            # Signature Sicilian-Arab high vertical STILT block (`y = 9.4..11.4 m`) lifting the pointed arch!
            yield "travertine", block(cx_c - 0.45, cx_c + 0.45, Y_COL_TOP, Y_STILT, z - 0.45, z + 0.45)

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        for sx in (-1.0, 1.0):
            # Sicilian-Arab Stilted Pointed Arcade Arch (`y = 11.4..15.2 m`)!
            pts_a = _arch_3d(za, zb, Y_STILT, Y_ARC_TOP, sx * HALF_N, n_half=5, axis="z")
            for j in range(len(pts_a) - 1):
                yield from strut(pts_a[j], pts_a[j + 1], 0.76, 0.86, "gold" if j % 2 == 0 else "travertine", ref_normal=(1, 0, 0))
            # GLOWING BYZANTINE GOLDEN MOSAIC NAVE CLERESTORY WALL (`y = 14.5..24.4 m`):
            # Outer Sicilian limestone skin (`x = sx*(HALF_N + 0.25)`) + Inner pure **GOLD MOSAIC** wall (`x = sx*(HALF_N - 0.25)`)!
            x_out, x_in = sorted((sx * HALF_N, sx * (HALF_N + 0.55)))
            yield "travertine", block(x_out, x_in, 14.2, Y_EAVE, za + 0.3, zm - 1.15)
            yield "travertine", block(x_out, x_in, 14.2, Y_EAVE, zm + 1.15, zb - 0.3)
            yield "travertine", block(x_out, x_in, 14.2, 18.2, zm - 1.2, zm + 1.2)
            yield "travertine", block(x_out, x_in, 22.8, Y_EAVE, zm - 1.2, zm + 1.2)
            # Inner glowing Byzantine Gold Mosaic lining facing into the Nave!
            xm0, xm1 = sorted((sx * (HALF_N - 0.38), sx * (HALF_N - 0.05)))
            yield "gold", block(xm0, xm1, 14.4, Y_EAVE - 0.1, za + 0.3, zm - 1.15)
            yield "gold", block(xm0, xm1, 14.4, Y_EAVE - 0.1, zm + 1.15, zb - 0.3)
            yield "gold", block(xm0, xm1, 14.4, 18.2, zm - 1.2, zm + 1.2)
            yield "gold", block(xm0, xm1, 22.8, Y_EAVE - 0.1, zm - 1.2, zm + 1.2)
            # Pointed Sicilian Clerestory Window
            yield "glass_gold" if ib % 2 == 0 else "glass_blue", block(sx * HALF_N - 0.14, sx * HALF_N + 0.14, 18.2, 22.8, zm - 1.12, zm + 1.12)
            # Side Aisle Outer Wall (with lower marble dado & gold mosaic upper zone) + Sloped Terracotta Roof!
            ox = sx * AISLE_X
            yield "travertine", block(ox - 0.45, ox + 0.45, Y_FLOOR, 6.2, za, zb)
            yield "travertine", block(ox - 0.45, ox + 0.45, 6.2, 13.8, za, zm - 1.05)
            yield "travertine", block(ox - 0.45, ox + 0.45, 6.2, 13.8, zm + 1.05, zb)
            yield "travertine", block(ox - 0.45, ox + 0.45, 11.4, 13.8, zm - 1.1, zm + 1.1)
            yield "glass_blue" if ib % 2 == 0 else "glass_gold", block(ox - 0.14, ox + 0.14, 6.4, 11.4, zm - 1.02, zm + 1.02)
            yield "terracotta", hexa(
                (sx * (HALF_N + 0.4), 16.5, za), (sx * (AISLE_X + 0.6), 13.6, za),
                (sx * (HALF_N + 0.4), 16.8, za), (sx * (AISLE_X + 0.6), 13.9, za),
                (sx * (HALF_N + 0.4), 16.5, zb), (sx * (AISLE_X + 0.6), 13.6, zb),
                (sx * (HALF_N + 0.4), 16.8, zb), (sx * (AISLE_X + 0.6), 13.9, zb),
            )
            # Terracotta pitched basilica nave roof (`y = 24.4..30.8 m`)
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.7) * (1.0 - t0), sx * (HALF_N + 0.7) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "terracotta", hexa(
                    (xa, ya, za), (xb, yb, za), (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                    (xa, ya, zb), (xb, yb, zb), (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                )
        # **OPEN PAINTED & GILDED ARAB-NORMAN TIMBER ROOF TRUSSES** visible directly from the nave floor!
        for z_tr in (za + 1.0, zm, zb - 1.0):
            yield "oak", block(-HALF_N, HALF_N, Y_EAVE - 0.25, Y_EAVE + 0.25, z_tr - 0.16, z_tr + 0.16)
            yield "gold", block(-HALF_N + 0.4, HALF_N - 0.4, Y_EAVE - 0.32, Y_EAVE - 0.20, z_tr - 0.10, z_tr + 0.10)
            yield "oak", block(-0.16, 0.16, Y_EAVE + 0.2, Y_RIDGE - 0.6, z_tr - 0.16, z_tr + 0.16)
            for sx_t in (-1.0, 1.0):
                yield from strut((sx_t * 3.2, Y_EAVE + 0.1, z_tr), (0.0, Y_RIDGE - 1.4, z_tr), 0.16, 0.20, "oak")
                yield from strut((sx_t * 5.6, Y_EAVE + 0.1, z_tr), (sx_t * 2.8, Y_EAVE + 3.2, z_tr), 0.15, 0.18, "gold")

    # 2. TWIN FORTIFIED NORMAN WEST TOWERS (`x = ±9.4, z = -20.6`) & THREE-ARCHED WEST PORTICO (`z = -23.5..-18.0`)!
    for sx in (-1.0, 1.0):
        tx, tz = sx * 9.4, -20.6
        tw = 3.2
        yield "travertine", block(tx - tw, tx + tw, Y_FLOOR, 33.5, tz - tw, tz + tw)
        # Lava-inlaid Norman stringcourses & paired pointed belfry arches
        for ys in (14.0, 22.5, 31.8):
            yield "slate", block(tx - tw - 0.2, tx + tw + 0.2, ys, ys + 0.45, tz - tw - 0.2, tz + tw + 0.2)
        for yw in (15.5, 24.5):
            yield "slate", block(tx - 1.4, tx - 0.3, yw, yw + 4.8, tz - tw - 0.18, tz - tw + 0.12)
            yield "slate", block(tx + 0.3, tx + 1.4, yw, yw + 4.8, tz - tw - 0.18, tz - tw + 0.12)
        # Low pyramidal Sicilian terracotta tower cap (left tower taller, right truncated historically!)
        cap_h = 5.8 if sx < 0 else 2.2
        yield "terracotta", frustum(tw * 1.15, 0.25, 33.4, 33.4 + cap_h, tx, tz, sections=4, phase=pi / 4.0)
    # Central West Front Wall with Interlaced Lava-Inlaid Arcade Gable & Triple-Arched Portico!
    yield "travertine", block(-6.2, 6.2, Y_FLOOR, Y_EAVE, -20.4, -18.0)
    # Two stacked horizontal bands of interlaced lava-inlaid pointed arches across the West Facade!
    for y_fa in (12.0, 17.8):
        for kf in range(6):
            xf0 = -5.6 + kf * 1.85
            yield "slate", cylinder(0.10, y_fa, y_fa + 2.8, xf0, -20.52, sections=6)
            if kf < 5:
                pts_wf = _arch_3d(xf0, xf0 + 3.7, y_fa + 2.6, y_fa + 4.4, -20.55, n_half=4, axis="x")
                yield from rib_chain(pts_wf, 0.16, 0.18, "slate" if kf % 2 == 0 else "brick_header", ref_normal=(0, 0, -1))
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        hw = 6.5 * (1.0 - t0)
        if hw > 0.35:
            yield "travertine", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.2, -20.4, -18.0)
    # 3-Arched West Portico (`z = -23.6..-20.4`) with Bonanno Pisano's famous Cast-Bronze Doors!
    yield "bronze", block(-2.0, 2.0, Y_FLOOR, 7.2, -20.6, -20.2)
    for px in (-4.8, -1.6, 1.6, 4.8):
        yield "marble_white", cylinder(0.32, Y_FLOOR + 0.14, 7.6, px, -23.4, sections=10)
    yield "travertine", block(-5.4, 5.4, 7.6, 9.6, -23.7, -20.3)
    yield "terracotta", block(-5.5, 5.5, 9.5, 10.1, -23.8, -20.3)


def _sanctuary_and_triple_inlaid_apses():
    """Open Sanctuary Crossing + Monreale's World-Famous Triple Polychrome Lava-Inlaid East Apses!"""
    # Open Sanctuary Side Walls & Golden Triumphal Arch (`z = 12.0..15.6`) — wide open inside to reveal the Golden Pantocrator Apse!
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * HALF_N, sx * AISLE_X))
        yield "travertine", block(x0, x1, Y_FLOOR, 18.0, 12.0, 15.6)
        yield "travertine", block(sx * (HALF_N + 0.4) - 0.5, sx * (HALF_N + 0.4) + 0.5, 18.0, Y_EAVE + 2.4, 12.0, 15.6)
    yield "gold", block(-HALF_N, HALF_N, 20.5, Y_EAVE + 2.4, 12.0, 15.4)
    yield "terracotta", block(-HALF_N - 0.5, HALF_N + 0.5, Y_EAVE + 2.4, Y_EAVE + 3.6, 12.0, 15.6)
    # Raised Marble Sanctuary Altar Platform & Royal Norman Throne (`z = 12.5..15.5`)
    yield "marble_white", block(-4.8, 4.8, Y_FLOOR + 0.14, Y_FLOOR + 0.95, 12.5, 16.5)
    yield "gold", block(-1.8, 1.8, Y_FLOOR + 0.95, Y_FLOOR + 2.2, 14.0, 15.6)
    # **CENTRAL COLOSSAL POLYCHROME LAVA-INLAID APSE** (`r = 6.0 m, y = 0.8..24.4 m`)
    yield from _polychrome_interlaced_apse(0.0, Z_APSE, r_ap=6.0, y_top=24.4, n_facets=10, is_main=True)
    # **TWIN FLANKING POLYCHROME LAVA-INLAID SIDE APSES** (`x = ±9.0, r = 3.2 m, y = 0.8..17.6 m`)
    for sx in (-1.0, 1.0):
        yield from _polychrome_interlaced_apse(sx * 9.0, Z_APSE, r_ap=3.2, y_top=17.6, n_facets=6, is_main=False)


def _arab_norman_twin_column_cloister():
    """Monreale's Celebrated Arab-Norman Twin-Column Cloister (`x = +13..+34, z = -12..+9`) & Corner Fountain Pavilion!"""
    cx0, cx1 = 13.0, 34.0
    cz0, cz1 = -12.0, 9.0
    w_walk = 3.4
    gx0, gx1 = cx0 + w_walk, cx1 - w_walk   # 16.4..30.6 (14.2 m sunny Sicilian garth!)
    gz0, gz1 = cz0 + w_walk, cz1 - w_walk   # -8.6..+5.6

    # Sunlit Sicilian cloister garden lawn, limestone cross-paths & Mediterranean cypresses!
    yield "travertine", block(cx0, cx1, Y_FLOOR, Y_FLOOR + 0.12, cz0, cz1)
    yield "foliage", block(gx0 + 0.2, gx1 - 0.2, Y_FLOOR + 0.08, Y_FLOOR + 0.18, gz0 + 0.2, gz1 - 0.2)
    yield "travertine", block(22.7, 24.3, Y_FLOOR + 0.14, Y_FLOOR + 0.24, gz0, gz1)
    yield "travertine", block(gx0, gx1, Y_FLOOR + 0.14, Y_FLOOR + 0.24, -2.3, -0.7)
    # 4 Tall slender Mediterranean Cypress Trees (`foliage`) framing the sunny cloister garden!
    for tx in (19.6, 27.4):
        for tz in (-5.4, 2.4):
            if tx < 21.0 and tz < -4.0:
                continue  # Keep Southwest corner clear for the projecting Corner Fountain Pavilion!
            yield "oak", cylinder(0.18, Y_FLOOR + 0.15, Y_FLOOR + 1.4, tx, tz, sections=6)
            yield "foliage", frustum(0.95, 0.16, Y_FLOOR + 1.2, Y_FLOOR + 7.2, tx, tz, sections=8)

    # Outer cloister enclosure walls on South (x=34), West (z=-12), East (z=+9)
    yield "travertine", block(cx1 - 0.45, cx1 + 0.35, Y_FLOOR, 6.2, cz0, cz1)
    yield "travertine", block(cx0, cx1, Y_FLOOR, 6.2, cz0 - 0.35, cz0 + 0.45)
    yield "travertine", block(cx0, cx1, Y_FLOOR, 6.2, cz1 - 0.45, cz1 + 0.35)
    # Terracotta sloped cloister walk roofs wrapping all 4 sides!
    yield "terracotta", block(cx0, gx0, 5.6, 6.3, cz0, cz1)
    yield "terracotta", block(gx1, cx1, 5.6, 6.3, cz0, cz1)
    yield "terracotta", block(cx0, cx1, 5.6, 6.3, cz0, gz0)
    yield "terracotta", block(cx0, cx1, 5.6, 6.3, gz1, cz1)

    # **PAIRED TWIN ARAB-NORMAN MOSAIC-INLAID MARBLE COLONNETTES** & Pointed Stilted Arches ringing all 4 sides of the Garth!
    n_bays = 12
    xs = np.linspace(gx0, gx1, n_bays + 1)
    zs = np.linspace(gz0, gz1, n_bays + 1)
    # Low carved marble parapet wall supporting the twin columns
    yield "marble_white", block(gx0 - 0.28, gx0 + 0.28, Y_FLOOR, Y_FLOOR + 0.95, gz0, gz1)
    yield "marble_white", block(gx1 - 0.28, gx1 + 0.28, Y_FLOOR, Y_FLOOR + 0.95, gz0, gz1)
    yield "marble_white", block(gx0, gx1, Y_FLOOR, Y_FLOOR + 0.95, gz0 - 0.28, gz0 + 0.28)
    yield "marble_white", block(gx0, gx1, Y_FLOOR, Y_FLOOR + 0.95, gz1 - 0.28, gz1 + 0.28)
    for k in range(n_bays + 1):
        # North (x=gx0) & South (x=gx1) twin-column arcades
        for x_col in (gx0, gx1):
            for off in (-0.18, 0.18):
                r_c = "marble_white" if (k % 2 == 0) else "gold"
                yield r_c, cylinder(0.11, Y_FLOOR + 0.95, 3.85, x_col + off, float(zs[k]), sections=6)
            yield "carving", block(x_col - 0.30, x_col + 0.30, 3.82, 4.18, float(zs[k]) - 0.24, float(zs[k]) + 0.24)
            if k < n_bays:
                pts_cl = _arch_3d(float(zs[k]), float(zs[k + 1]), 4.15, 5.45, x_col, n_half=4, axis="z")
                yield from rib_chain(pts_cl, 0.22, 0.32, "travertine" if k % 2 == 0 else "slate", ref_normal=(1, 0, 0))
        # West (z=gz0) & East (z=gz1) twin-column arcades
        for z_col in (gz0, gz1):
            for off in (-0.18, 0.18):
                r_c = "marble_pink" if (k % 2 == 0) else "marble_white"
                yield r_c, cylinder(0.11, Y_FLOOR + 0.95, 3.85, float(xs[k]), z_col + off, sections=6)
            yield "carving", block(float(xs[k]) - 0.24, float(xs[k]) + 0.24, 3.82, 4.18, z_col - 0.30, z_col + 0.30)
            if k < n_bays:
                pts_cl = _arch_3d(float(xs[k]), float(xs[k + 1]), 4.15, 5.45, z_col, n_half=4, axis="x")
                yield from rib_chain(pts_cl, 0.22, 0.32, "slate" if k % 2 == 0 else "travertine", ref_normal=(0, 0, 1))

    # **MONREALE'S FAMOUS PROJECTING CORNER FOUNTAIN PAVILION** (`x = 16.4..21.2, z = -8.6..-3.8`)!
    fx0, fx1 = gx0, gx0 + 4.8
    fz0, fz1 = gz0, gz0 + 4.8
    fxm, fzm = 0.5 * (fx0 + fx1), 0.5 * (fz0 + fz1)
    # Square open arcaded pavilion roofed in terracotta + twin marble corner columns
    for px in (fx0, fx1):
        for pz in (fz0, fz1):
            yield "marble_white", cylinder(0.18, Y_FLOOR + 0.15, 4.8, px, pz, sections=8)
    yield "travertine", block(fx0 - 0.2, fx1 + 0.2, 4.7, 5.4, fz0 - 0.2, fz1 + 0.2)
    yield "terracotta", frustum(3.6, 0.25, 5.35, 7.6, fxm, fzm, sections=4, phase=pi / 4.0)
    # Carved circular marble fountain basin filled with turquoise water + iconic sculpted palm-trunk marble water column!
    yield "marble_white", frustum(1.85, 1.95, Y_FLOOR + 0.15, Y_FLOOR + 1.05, fxm, fzm, sections=12)
    yield "water", frustum(1.62, 1.62, Y_FLOOR + 0.88, Y_FLOOR + 1.02, fxm, fzm, sections=12)
    yield "marble_white", cylinder(0.24, Y_FLOOR + 0.9, Y_FLOOR + 3.1, fxm, fzm, sections=10)
    yield "gold", frustum(0.32, 0.48, Y_FLOOR + 2.8, Y_FLOOR + 3.45, fxm, fzm, sections=10)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Monreale Cathedral & Cloister."""
    yield from _golden_mosaic_basilica_and_west_towers()
    yield from _sanctuary_and_triple_inlaid_apses()
    yield from _arab_norman_twin_column_cloister()
