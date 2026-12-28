"""St. Mark's Basilica (Basilica di San Marco, Venice, 1063-1420) — Five-Dome Greek-Cross & Mosaic Atrium.

Byzantine-Venetian Gothic masterwork on Piazza San Marco:
  - True **Five-Dome Greek-Cross** plan (central Ascension dome + four cardinal
    arm domes), each built with **authentic double-shell Venetian construction**:
    an inner golden-mosaic hemispherical pendentive dome pierced by 16 drum
    windows, capped by a tall timber-trussed bulbous lead cupola & gilt lantern.
  - Iconic **Five-Arch Marble West Facade**: five deeply-recessed polychrome-
    columned semicircular portals with golden mosaic lunettes, upper terrace
    balustrade bearing the **Four Gilded Bronze Horses**, five flamboyant
    Venetian-Gothic ogee gables, and six marble tabernacle spirelets.
  - Sumptuous golden-mosaic barrel-vaulted interior supported on four pierced
    tetrapylon piers, Cosmatesque marble pavement, marble **Iconostasis**
    apostle screen, and gilded **Pala d'Oro** high altar.
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    pinnacle,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; central dome at (0,0), 4 arm domes at ±14.8 m, West facade at z=-24.0)
ARM_D = 14.8
Y_FLOOR = 0.8
Y_GALLERY = 8.4
Y_SPRING = 14.8
Y_DRUM_BASE = 20.6
Y_IN_DOME_TOP = 28.4
Y_OUT_DOME_TOP = 38.8
Z_FAC = -23.8


def _venetian_double_dome(cx, cz, r_in=6.2, is_central=False):
    """Venetian double-shell dome: golden mosaic inner hemisphere + timber frame + tall bulbous lead outer cupola!"""
    scale_h = 1.12 if is_central else 1.0
    y_db = Y_DRUM_BASE + (1.2 if is_central else 0.0)
    y_dr_top = y_db + 3.2 * scale_h
    y_in_top = y_dr_top + r_in * 0.88
    y_out_base = y_dr_top - 0.6
    y_out_top = y_out_base + (12.8 if is_central else 10.6)

    # 1. Brick & Marble Cylindrical Drum pierced by 20 arched Byzantine clerestory windows!
    n_win = 20
    r_out = r_in + 0.85
    for k in range(n_win):
        a0 = k * tau / n_win
        a1 = (k + 1) * tau / n_win
        am = 0.5 * (a0 + a1)
        # Drum masonry pier between windows
        yield "travertine", regular_ring_block(r_in, r_out, y_db, y_dr_top, a0, a0 + 0.14, cx=cx, cz=cz)
        # Glowing golden mosaic drum window glazing
        yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(r_in + 0.25, r_in + 0.48, y_db + 0.45, y_dr_top - 0.55, a0 + 0.14, a1 - 0.02, cx=cx, cz=cz)
        # Drum sill & upper ring cornice
        yield "marble_white", regular_ring_block(r_in - 0.15, r_out + 0.25, y_db - 0.35, y_db + 0.45, a0, a1, cx=cx, cz=cz)
        yield "marble_white", regular_ring_block(r_in - 0.15, r_out + 0.35, y_dr_top - 0.55, y_dr_top + 0.20, a0, a1, cx=cx, cz=cz)

    # 2. INNER HEMISPHERICAL GOLDEN MOSAIC DOME (Byzantine gold tesserae & azure mosaic bands!)
    n_r = 9
    for k in range(n_win):
        a0, a1 = k * tau / n_win, (k + 1) * tau / n_win
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(n_r):
            t0, t1 = ir / n_r, (ir + 1) / n_r
            ra = max(0.35, r_in * cos(0.5 * pi * t0))
            rb = max(0.18, r_in * cos(0.5 * pi * t1))
            ya = y_dr_top + (y_in_top - y_dr_top) * sin(0.5 * pi * t0)
            yb = y_dr_top + (y_in_top - y_dr_top) * sin(0.5 * pi * t1)
            role = "paint_blue" if ir == 3 else "gold"
            yield role, hexa(
                (cx + ra * c0, ya, cz + ra * s0), (cx + (ra + 0.38) * c0, ya, cz + (ra + 0.38) * s0),
                (cx + rb * c0, yb, cz + rb * s0), (cx + (rb + 0.38) * c0, yb, cz + (rb + 0.38) * s0),
                (cx + ra * c1, ya, cz + ra * s1), (cx + (ra + 0.38) * c1, ya, cz + (ra + 0.38) * s1),
                (cx + rb * c1, yb, cz + rb * s1), (cx + (rb + 0.38) * c1, yb, cz + (rb + 0.38) * s1),
            )
    # Central Pantocrator golden mosaic medallion at inner dome zenith
    yield "gold", frustum(0.95, 0.85, y_in_top - 0.15, y_in_top + 0.25, cx, cz, sections=12)

    # 3. INTERIOR TIMBER TRUSS FRAMEWORK supporting the tall Venetian outer bulbous cupola!
    for k in range(8):
        a = k * tau / 8.0
        ca, sa = cos(a), sin(a)
        # Vertical king/queen posts & raking timber rafters rising above inner dome
        yield from strut(
            (cx + (r_in - 0.2) * ca, y_dr_top + 0.2, cz + (r_in - 0.2) * sa),
            (cx + 1.4 * ca, y_out_top - 0.8, cz + 1.4 * sa),
            0.24, 0.28, "timber",
        )
        yield from strut(
            (cx + 3.2 * ca, y_in_top - 0.5, cz + 3.2 * sa),
            (cx + 3.2 * ca, y_out_top - 3.6, cz + 3.2 * sa),
            0.20, 0.22, "timber",
        )

    # 4. OUTER BULBOUS VENETIAN LEAD-CLAD CUPOLA (distinctive slightly bulging oriental silhouette!)
    bulb_profile = [
        (0.00, 1.00),
        (0.14, 1.08),
        (0.32, 1.06),
        (0.52, 0.94),
        (0.70, 0.74),
        (0.86, 0.46),
        (1.00, 0.20),
    ]
    for k in range(n_win):
        a0, a1 = k * tau / n_win, (k + 1) * tau / n_win
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for j in range(len(bulb_profile) - 1):
            t0, f0 = bulb_profile[j]
            t1, f1 = bulb_profile[j + 1]
            ra = r_out * f0
            rb = r_out * f1
            ya = y_out_base + t0 * (y_out_top - y_out_base)
            yb = y_out_base + t1 * (y_out_top - y_out_base)
            yield "lead", hexa(
                (cx + (ra - 0.26) * c0, ya, cz + (ra - 0.26) * s0), (cx + ra * c0, ya, cz + ra * s0),
                (cx + (rb - 0.26) * c0, yb, cz + (rb - 0.26) * s0), (cx + rb * c0, yb, cz + rb * s0),
                (cx + (ra - 0.26) * c1, ya, cz + (ra - 0.26) * s1), (cx + ra * c1, ya, cz + ra * s1),
                (cx + (rb - 0.26) * c1, yb, cz + (rb - 0.26) * s1), (cx + rb * c1, yb, cz + rb * s1),
            )
        # Raised lead meridian standing-seam rib on exterior cupola
        if k % 2 == 0:
            rib_pts = [
                (cx + (r_out * f + 0.14) * c0, y_out_base + t * (y_out_top - y_out_base), cz + (r_out * f + 0.14) * s0)
                for t, f in bulb_profile
            ]
            yield from rib_chain(rib_pts, 0.18, 0.18, "marble_white")

    # 5. Openwork Venetian Lantern, Gilded Onion Bulb & Patriarchal Cross!
    r_lan = r_out * 0.22
    y_l0, y_l1 = y_out_top - 0.1, y_out_top + (3.6 if is_central else 3.0)
    yield "marble_white", frustum(r_lan * 1.15, r_lan * 1.10, y_l0, y_l0 + 0.45, cx, cz, sections=8)
    for k in range(8):
        a = k * tau / 8.0
        yield "marble_white", cylinder(0.11, y_l0 + 0.4, y_l1, cx + r_lan * 0.88 * cos(a), cz + r_lan * 0.88 * sin(a), sections=6)
    yield "gold", frustum(r_lan * 1.15, r_lan * 1.25, y_l1 - 0.1, y_l1 + 0.5, cx, cz, sections=8)
    yield "gold", frustum(r_lan * 1.18, 0.15, y_l1 + 0.45, y_l1 + 2.2, cx, cz, sections=8)
    # Venetian Double-Bar Patriarchal Cross
    yc = y_l1 + 2.1
    yield "gold", cylinder(0.08, yc, yc + 2.6, cx, cz, sections=6)
    yield "gold", block(cx - 0.72, cx + 0.72, yc + 1.2, yc + 1.38, cz - 0.08, cz + 0.08)
    yield "gold", block(cx - 0.48, cx + 0.48, yc + 1.85, yc + 2.02, cz - 0.08, cz + 0.08)


def _greek_cross_body_and_interior():
    """Four pierced tetrapylon piers, golden barrel vaults, five domes, Iconostasis, Pala d'Oro & Cosmatesque floor."""
    # Stepped Piazza San Marco marble plinth & opulent Cosmatesque geometric pavement
    yield "plinth", block(-26.5, 26.5, 0.0, Y_FLOOR, Z_FAC - 3.5, 25.5)
    for ix in range(14):
        for iz in range(14):
            xa, xb = -21.0 + ix * 3.0, -18.0 + ix * 3.0
            za, zb = -21.0 + iz * 3.0, -18.0 + iz * 3.0
            xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
            if (abs(xm) <= 11.2 and abs(zm) <= 21.2) or (abs(zm) <= 11.2 and abs(xm) <= 21.2) or (zm <= -9.2 and abs(xm) <= 16.2):
                role = "marble_white" if (ix + iz) % 2 == 0 else "marble_pink" if (ix * 3 + iz) % 4 == 0 else "marble_green" if (ix + iz * 2) % 3 == 0 else "floor_dark"
                yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)

    # 4 Pierced Tetrapylon Crossing Piers at (±7.4, ±7.4) (each composed of 4 linked square piers with open arched passages!)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            cx, cz = sx * 7.4, sz * 7.4
            for dx in (-1.45, 1.45):
                for dz in (-1.45, 1.45):
                    yield "marble_white", block(cx + dx - 0.85, cx + dx + 0.85, Y_FLOOR + 0.12, Y_GALLERY, cz + dz - 0.85, cz + dz + 0.85)
                    yield "marble_pink", block(cx + dx - 0.78, cx + dx + 0.78, Y_GALLERY, Y_SPRING, cz + dz - 0.78, cz + dz + 0.78)
            # Linking golden mosaic gallery & upper tetrapylon cap supporting the great barrel arches!
            yield "gold", block(cx - 2.35, cx + 2.35, Y_GALLERY - 0.35, Y_GALLERY + 0.45, cz - 2.35, cz + 2.35)
            yield "gold", block(cx - 2.45, cx + 2.45, Y_SPRING - 0.6, Y_DRUM_BASE + 0.6, cz - 2.45, cz + 2.45)

    # 4 Colossal Gilded Mosaic Barrel Vaults radiating from the central crossing to the 4 arm domes!
    for k in range(4):
        ang = k * 0.5 * pi
        def _barrel_local():
            # Spans X in [-5.8, +5.8], extending Z from 5.6 to 9.4!
            r_b = 5.8
            for j in range(10):
                a0, a1 = pi * j / 10.0, pi * (j + 1) / 10.0
                c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
                yield "gold" if j % 2 == 0 else "paint_blue", hexa(
                    (r_b * c0, Y_SPRING + r_b * s0, 5.4), ((r_b + 0.55) * c0, Y_SPRING + (r_b + 0.55) * s0, 5.4),
                    (r_b * c1, Y_SPRING + r_b * s1, 5.4), ((r_b + 0.55) * c1, Y_SPRING + (r_b + 0.55) * s1, 5.4),
                    (r_b * c0, Y_SPRING + r_b * s0, 9.6), ((r_b + 0.55) * c0, Y_SPRING + (r_b + 0.55) * s0, 9.6),
                    (r_b * c1, Y_SPRING + r_b * s1, 9.6), ((r_b + 0.55) * c1, Y_SPRING + (r_b + 0.55) * s1, 9.6),
                )
        yield from rot_y(_barrel_local(), ang)

    # Outer Marble-Revetted Basilica Enclosure Walls & Upper Gallery Colonnades framing the 4 Greek-Cross Arms!
    # North (-X), South (+X), East (+Z) marble-clad walls with Venetian blind arcades & round clerestory windows
    for ang in (0.0, 0.5 * pi, 1.5 * pi):
        def _arm_enclosure():
            # Built around +Z arm (x in [-11.4, +11.4], z in [7.4, 21.8])
            yield "marble_white", block(-11.4, 11.4, Y_FLOOR, Y_DRUM_BASE + 0.4, 21.2, 22.4)
            yield "marble_pink", block(-11.6, 11.6, 6.2, 8.2, 22.3, 22.55)
            yield "marble_green", block(-11.6, 11.6, 13.5, 14.8, 22.3, 22.55)
            # Side walls of arm + Venetian blind marble arcade columns & upper gallery balustrade
            for sx in (-1.0, 1.0):
                yield "marble_white", block(sx * 11.4 - 0.6, sx * 11.4 + 0.6, Y_FLOOR, Y_DRUM_BASE + 0.4, 9.4, 21.6)
                # Exterior Venetian polychrome marble colonnade relief along outer arm walls
                for ez in np.linspace(10.5, 20.5, 5):
                    yield "marble_green" if int(ez) % 2 == 0 else "marble_pink", cylinder(0.24, Y_FLOOR + 0.4, 12.2, sx * 12.15, ez, sections=8)
                    yield "gold", frustum(0.26, 0.36, 12.0, 12.5, sx * 12.15, ez, sections=8)
                # Interior lower polychrome marble colonnade screen supporting the upper gallery + carved balustrade!
                for cz_c in (11.2, 13.6, 16.0, 18.4):
                    yield "marble_green" if int(cz_c) % 2 == 0 else "marble_pink", cylinder(0.36, Y_FLOOR + 0.12, Y_GALLERY - 0.4, sx * 6.8, cz_c, sections=10)
                    yield "gold", frustum(0.40, 0.58, Y_GALLERY - 0.6, Y_GALLERY, sx * 6.8, cz_c, sections=8)
                yield "marble_white", block(sx * 6.8 - 0.35, sx * 6.8 + 0.35, Y_GALLERY, Y_GALLERY + 1.15, 10.0, 20.5)
            # Lead roof terrace deck around the arm dome drum
            yield "lead", block(-11.6, 11.6, Y_DRUM_BASE + 0.2, Y_DRUM_BASE + 0.75, 9.4, 22.4)
        yield from rot_y(_arm_enclosure(), ang)

    # West arm side walls & roof deck (connecting to the grand West Narthex Atrium at z = -23.8)
    for sx in (-1.0, 1.0):
        yield "marble_white", block(sx * 16.5 - 0.6, sx * 16.5 + 0.6, Y_FLOOR, Y_DRUM_BASE + 0.4, Z_FAC + 1.0, -9.0)
        yield "marble_pink", block(sx * 16.8 - 0.4, sx * 16.8 + 0.4, 6.2, 8.2, Z_FAC + 1.0, -9.0)
        yield "marble_green", block(sx * 16.8 - 0.4, sx * 16.8 + 0.4, 13.5, 14.8, Z_FAC + 1.0, -9.0)
    yield "lead", block(-16.8, 16.8, Y_DRUM_BASE + 0.2, Y_DRUM_BASE + 0.75, -21.2, -9.0)
    # Central crossing flat lead terrace deck surrounding the central Ascension Dome
    yield "lead", block(-11.4, 11.4, Y_DRUM_BASE + 0.2, Y_DRUM_BASE + 0.75, -9.4, 9.4)

    # THE FIVE VENETIAN DOUBLE-SHELL DOMES (1 Central + 4 Greek-Cross Arms)!
    yield from _venetian_double_dome(0.0, 0.0, r_in=6.6, is_central=True)
    for dx, dz in ((0.0, -ARM_D), (0.0, ARM_D), (-ARM_D, 0.0), (ARM_D, 0.0)):
        yield from _venetian_double_dome(dx, dz, r_in=5.5, is_central=False)

    # MARBLE ICONOSTASIS CHOIR SCREEN (z = +7.4) with 8 Veronese red marble columns, 14 gilt Apostles & Pala d'Oro!
    zi = 7.4
    yield "marble_white", block(-5.6, -1.4, Y_FLOOR + 0.12, Y_FLOOR + 1.65, zi - 0.35, zi + 0.35)
    yield "marble_white", block(1.4, 5.6, Y_FLOOR + 0.12, Y_FLOOR + 1.65, zi - 0.35, zi + 0.35)
    for ix in (-5.2, -3.8, -2.5, -1.45, 1.45, 2.5, 3.8, 5.2):
        yield "marble_pink", cylinder(0.20, Y_FLOOR + 1.60, Y_FLOOR + 5.6, ix, zi, sections=8)
        yield "gold", frustum(0.24, 0.34, Y_FLOOR + 5.45, Y_FLOOR + 5.85, ix, zi, sections=8)
    # Continuous marble architrave & 14 standing gilded Apostle statues + central Rood Crucifix!
    yield "marble_white", block(-5.8, 5.8, Y_FLOOR + 5.8, Y_FLOOR + 6.45, zi - 0.45, zi + 0.45)
    for k in range(12):
        ax = -5.0 + k * (10.0 / 11.0)
        if abs(ax) > 0.6:
            yield "gold", cylinder(0.16, Y_FLOOR + 6.45, Y_FLOOR + 8.0, ax, zi, sections=6)
    yield "gold", cylinder(0.10, Y_FLOOR + 6.45, Y_FLOOR + 9.8, 0.0, zi, sections=6)
    yield "gold", block(-0.85, 0.85, Y_FLOOR + 8.4, Y_FLOOR + 8.62, zi - 0.08, zi + 0.08)

    # Golden Pala d'Oro High Altar & Four-Columned Verde Antico Ciborio Baldachin behind Iconostasis (z = +13.5)!
    za_h = 13.5
    yield "marble_white", block(-3.2, 3.2, Y_FLOOR + 0.12, Y_FLOOR + 0.85, za_h - 2.4, za_h + 2.4)
    yield "gold", block(-2.2, 2.2, Y_FLOOR + 0.85, Y_FLOOR + 2.55, za_h - 0.7, za_h + 0.7)
    for sx in (-2.1, 2.1):
        for sz in (-1.6, 1.6):
            yield "marble_green", cylinder(0.22, Y_FLOOR + 0.85, Y_FLOOR + 6.4, sx, za_h + sz, sections=8)
    yield "gold", frustum(2.9, 1.2, Y_FLOOR + 6.4, Y_FLOOR + 8.2, 0.0, za_h, sections=4, phase=pi / 4.0)


def _venetian_west_facade_and_horses():
    """Five-arch polychrome-columned West Facade, Golden Mosaic Lunettes, Four Bronze Horses & Ogee Gothic Gables!"""
    zf = Z_FAC
    y_terrace = 12.6
    # 5 Great Semicircular Marble Portal Bays spanning x = -16.8 to +16.8!
    bay_xs = (-13.2, -6.8, 0.0, 6.8, 13.2)
    bay_ws = (5.4, 5.6, 7.2, 5.6, 5.4)

    # Continuous marble terrace deck & carved Venetian balustrade at y = 12.6 m (Loggia of the Horses!)
    yield "marble_white", block(-17.4, 17.4, y_terrace - 0.65, y_terrace + 0.15, zf - 2.6, zf + 2.2)
    for k in range(35):
        bx = -16.6 + k * (33.2 / 34.0)
        yield "marble_white", cylinder(0.09, y_terrace + 0.15, y_terrace + 1.35, bx, zf - 2.4, sections=6)
    yield "marble_white", block(-17.2, 17.2, y_terrace + 1.32, y_terrace + 1.56, zf - 2.55, zf - 2.22)

    # Six Dividing Marble Pier Clusters & Upper Venetian-Gothic Openwork Tabernacle Spirelets!
    pier_xs = (-16.6, -10.0, -3.8, 3.8, 10.0, 16.6)
    for px in pier_xs:
        yield "marble_white", block(px - 0.95, px + 0.95, Y_FLOOR, y_terrace - 0.5, zf - 2.2, zf + 1.2)
        # Double-tier clustered polychrome Byzantine marble shafts (pink, green, white) framing each portal!
        for tier_y0, tier_y1 in ((Y_FLOOR + 0.3, 6.2), (6.4, y_terrace - 0.8)):
            for dx_c in (-0.85, 0.0, 0.85):
                role_c = "marble_green" if dx_c == 0.0 else "marble_pink" if tier_y0 > 4 else "marble_white"
                yield role_c, cylinder(0.22, tier_y0, tier_y1, px + dx_c, zf - 2.35, sections=8)
                yield "gold", frustum(0.24, 0.34, tier_y1 - 0.35, tier_y1 + 0.08, px + dx_c, zf - 2.35, sections=8)
        # Upper Venetian-Gothic Openwork Marble Tabernacle Spirelet crowning each pier above the terrace (y = 12.6..27.2 m!)
        yield "marble_white", block(px - 0.72, px + 0.72, y_terrace, y_terrace + 8.6, zf - 1.4, zf + 0.6)
        yield from pinnacle(px, zf - 0.55, y_terrace + 8.6, shaft_h=2.4, spire_h=4.6, width=1.12, role_stone="marble_white", role_trim="gold")
        # Gilded saint statue tucked inside each marble tabernacle!
        yield "gold", cylinder(0.22, y_terrace + 8.8, y_terrace + 10.8, px, zf - 0.85, sections=6)

    # 5 Recessed Semicircular Mosaic Portals (Lower Tier) + 5 Soaring Venetian-Gothic Ogee Arch Gables (Upper Tier)!
    for ib, (bx, bw) in enumerate(zip(bay_xs, bay_ws)):
        is_main = (ib == 2)
        r_p = bw * 0.44
        y_spr = 6.8 if is_main else 6.2
        # Concentric carved marble & gold mosaic portal archivolts
        for ring in range(3):
            rr = r_p - ring * 0.36
            zr = zf - 2.1 + ring * 0.65
            pts = [(bx + rr * cos(pi * j / 12.0), y_spr + rr * sin(pi * j / 12.0), zr) for j in range(13)]
            yield from rib_chain(pts, 0.36, 0.48, "gold" if ring == 1 else "marble_white", ref_normal=(0, 0, 1))
        # Bronze doors & glowing Byzantine Golden Mosaic Lunette inside every portal arch!
        yield "bronze", block(bx - r_p * 0.62, bx + r_p * 0.62, Y_FLOOR, y_spr, zf + 0.1, zf + 0.5)
        yield "gold", block(bx - r_p * 0.82, bx + r_p * 0.82, y_spr, y_spr + r_p * 0.85, zf + 0.05, zf + 0.42)
        yield "paint_blue", block(bx - r_p * 0.45, bx + r_p * 0.45, y_spr + 0.4, y_spr + r_p * 0.62, zf - 0.02, zf + 0.12)

        # Upper Tier (y = 12.6..25.5 m): Giant Semicircular Golden Mosaic Arch crowned by Flamboyant Venetian Ogee Gable!
        r_u = bw * 0.46
        y_u_spr = y_terrace + (4.2 if is_main else 3.2)
        y_ogee_apex = y_u_spr + r_u + (4.4 if is_main else 3.4)
        # Backing golden mosaic lunette wall (or central glass loggia window for main bay!)
        if is_main:
            yield "glass_gold", block(bx - r_u * 0.88, bx + r_u * 0.88, y_terrace + 0.2, y_u_spr + r_u * 0.82, zf + 0.15, zf + 0.45)
        else:
            yield "gold", block(bx - r_u * 0.90, bx + r_u * 0.90, y_terrace + 0.2, y_u_spr + r_u * 0.85, zf + 0.10, zf + 0.55)
            yield "paint_red" if ib % 2 == 0 else "paint_blue", block(bx - r_u * 0.55, bx + r_u * 0.55, y_terrace + 1.8, y_u_spr + r_u * 0.45, zf + 0.0, zf + 0.15)
        # Semicircular upper arch moulding
        u_pts = [(bx + r_u * cos(pi * j / 12.0), y_u_spr + r_u * sin(pi * j / 12.0), zf - 0.35) for j in range(13)]
        yield from rib_chain(u_pts, 0.45, 0.62, "marble_white", ref_normal=(0, 0, 1))
        # Iconic Undulating Venetian Flamboyant OGEE GABLE cresting above each arch (S-curve meeting sharp finial!)
        ogee_pts = []
        for s in range(13):
            u = -1.0 + 2.0 * s / 12.0
            au = abs(u)
            # S-curve ogee arch height: convex at bottom, concave inflecting sharply up to pointed apex at u=0!
            f_og = (1.0 - au) ** 1.6 + 0.22 * sin(pi * (1.0 - au))
            ogee_pts.append((bx + u * (r_u + 0.55), y_u_spr + 0.6 + (y_ogee_apex - y_u_spr - 0.6) * f_og, zf - 0.55))
        yield from rib_chain(ogee_pts, 0.36, 0.52, "marble_white", ref_normal=(0, 0, 1))
        # Sculpted foliage crockets & crowning Winged Lion / Saint golden finial atop every ogee gable!
        for p_c in ogee_pts[1:-1:2]:
            yield "marble_white", block(p_c[0] - 0.16, p_c[0] + 0.16, p_c[1] + 0.20, p_c[1] + 0.72, zf - 0.72, zf - 0.38)
        yield "gold", frustum(0.42, 0.12, y_ogee_apex, y_ogee_apex + (2.6 if is_main else 1.8), bx, zf - 0.55, sections=8)

    # THE FOUR GILDED BRONZE HORSES OF SAN MARCO (Quadriga) standing proudly on the central loggia balustrade!
    for hx in (-2.25, -0.75, 0.75, 2.25):
        hy0 = y_terrace + 1.56
        hz = zf - 2.05
        # Sculpted horse torso, arched neck/head, and 4 legs in gleaming gilded bronze!
        yield "gold", block(hx - 0.28, hx + 0.28, hy0 + 0.85, hy0 + 1.48, hz - 0.62, hz + 0.62)
        yield "gold", hexa(
            (hx - 0.22, hy0 + 1.30, hz - 0.58), (hx + 0.22, hy0 + 1.30, hz - 0.58),
            (hx - 0.18, hy0 + 2.15, hz - 0.92), (hx + 0.18, hy0 + 2.15, hz - 0.92),
            (hx - 0.22, hy0 + 1.30, hz - 0.22), (hx + 0.22, hy0 + 1.30, hz - 0.22),
            (hx - 0.18, hy0 + 2.15, hz - 0.52), (hx + 0.18, hy0 + 2.15, hz - 0.52),
        )
        for lx in (-0.18, 0.18):
            for lz in (-0.42, 0.42):
                yield "gold", cylinder(0.08, hy0, hy0 + 0.90, hx + lx, hz + lz, sections=6)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of St. Mark's Basilica."""
    yield from _greek_cross_body_and_interior()
    yield from _venetian_west_facade_and_horses()
