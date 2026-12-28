"""Basílica de la Sagrada Família (Barcelona, Antoni Gaudí, 1882-) — Nativity Towers & Branching Tree-Column Nave.

Antoni Gaudí's revolutionary organic Catalan Modernisme cathedral:
  - **Four Soaring Parabolic Nativity Bell Towers** (78-86 m): quadratic-
    tapered Montjuïc sandstone towers pierced by vertical geometric louver
    slits, linked by three sculpted organic cave-grotto portals crowned by
    tall cypress-tree pinnacles, and topped by iconic **polychrome Venetian-
    mosaic (*trencadís*) geometric crystal finials** (*Sanctus-Hosanna-Excelsis*).
  - **Interior Forest of Inclined Branching Tree Columns**: polygonal trunks
    of Egyptian red porphyry, dark basalt, and pale granite rising to ellipsoidal
    capital knots before splitting outward into **4-branch diagonal stone
    limbs** carrying Gaudí's ceiling.
  - **Perforated Hyperboloid Star-Flower Vaults**: sunlit scalloped stone
    ceiling vaults pierced by glowing circular stained-glass oculus skylights
    and bordered by rainbow-spectrum stained-glass aisle walls.
  - **Towering Central Tower of Jesus Christ** (112 m) rising behind the
    crossing crowned by its gleaming four-armed 3D golden cross!
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    regular_ring_block,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; Nativity Facade at z=-16, Tree-Column Nave behind to z=+18)
Z_NAT = -16.0
NAVE_ZS = (-10.0, -3.0, 4.0, 11.0, 18.0)
HALF_N = 7.4
AISLE_X = 14.8
Y_FLOOR = 0.8
Y_BRANCH = 18.5     # Ellipsoidal tree-column branching knot height!
Y_VAULT = 31.5      # Perforated hyperboloid star-flower ceiling height!
Y_ROOF = 33.8
Y_JESUS_TOP = 108.0


def _gaudi_parabolic_bell_tower(cx, cz, y0, y_top, r0=3.1, color_seed=0):
    """Gaudí's iconic parabolic tapered perforated bell tower crowned by polychrome *trencadís* mosaic finial!"""
    y_pin0 = y_top - 11.5
    n_rings = 14
    n_ribs = 12
    # 1. Tapered Parabolic Perforated Sandstone Shaft (y0 -> y_pin0) with vertical geometric louver slots!
    for j in range(n_rings):
        t0, t1 = j / n_rings, (j + 1) / n_rings
        ya = y0 + t0 * (y_pin0 - y0)
        yb = y0 + t1 * (y_pin0 - y0)
        # Authentic Gaudí parabolic-catenary taper: curves gracefully inward toward top!
        ra = r0 * (1.0 - 0.56 * (t0 ** 1.35))
        rb = r0 * (1.0 - 0.56 * (t1 ** 1.35))
        for k in range(n_ribs):
            a0 = k * tau / n_ribs
            a1 = a0 + 0.52 * (tau / n_ribs)  # Leave vertical dark acoustic louver slots between ribs!
            c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
            t_w = 0.52
            yield "travertine" if j % 2 == 0 else "limestone", hexa(
                (cx + (ra - t_w) * c0, ya, cz + (ra - t_w) * s0), (cx + ra * c0, ya, cz + ra * s0),
                (cx + (rb - t_w) * c0, yb, cz + (rb - t_w) * s0), (cx + rb * c0, yb, cz + rb * s0),
                (cx + (ra - t_w) * c1, ya, cz + (ra - t_w) * s1), (cx + ra * c1, ya, cz + ra * s1),
                (cx + (rb - t_w) * c1, yb, cz + (rb - t_w) * s1), (cx + rb * c1, yb, cz + rb * s1),
            )
        # Horizontal stone acoustic louver baffle ring every 2nd tier!
        if j % 2 == 1:
            yield "carving", frustum(ra + 0.12, ra + 0.12, ya - 0.18, ya + 0.22, cx, cz, sections=12)

    # Internal spiral-staircase core cylinder visible through the louver perforations!
    yield "granite", cylinder(r0 * 0.28, y0, y_pin0 - 1.0, cx, cz, sections=10)

    # 2. Iconic Polychrome Venetian-Mosaic (*Trencadís*) Geometric Crystal Finial (y_pin0 -> y_top)!
    mosaic_cycle = ("gold", "glass_red", "glass_blue", "glass_emerald", "marble_white")
    r_p = r0 * 0.46
    # Sculpted scalloped bishop's mitre base + faceted mosaic pyramid + spherical mosaic crystal crown!
    for j in range(5):
        t0, t1 = j / 5.0, (j + 1) / 5.0
        ya = y_pin0 + t0 * 7.6
        yb = y_pin0 + t1 * 7.6
        ra = r_p * (1.12 - 0.65 * t0)
        rb = r_p * (1.12 - 0.65 * t1)
        role = mosaic_cycle[(j + color_seed) % len(mosaic_cycle)]
        yield role, frustum(ra, rb, ya, yb, cx, cz, sections=8, phase=pi / 8.0)
        # Projecting geometric mosaic star nodules around each finial ring
        if j in (1, 3):
            for k in range(4):
                a = k * 0.5 * pi + j * 0.25 * pi
                nx, nz = cx + (ra + 0.22) * cos(a), cz + (ra + 0.22) * sin(a)
                yield mosaic_cycle[(k + j + color_seed) % len(mosaic_cycle)], frustum(0.32, 0.08, ya, ya + 1.15, nx, nz, sections=6)
    # Crowning Polychrome Mosaic Sphere & Starburst Cross!
    y_orb = y_pin0 + 8.6
    yield "gold", frustum(0.88, 0.88, y_orb - 0.6, y_orb + 0.6, cx, cz, sections=10)
    yield mosaic_cycle[color_seed % len(mosaic_cycle)], frustum(0.75, 0.12, y_orb + 0.55, y_top, cx, cz, sections=8)
    yield "gold", block(cx - 0.85, cx + 0.85, y_orb - 0.14, y_orb + 0.14, cz - 0.14, cz + 0.14)
    yield "gold", block(cx - 0.14, cx + 0.14, y_orb - 0.14, y_orb + 0.14, cz - 0.85, cz + 0.85)


def _gaudi_tree_column(x, z, y0, y_knot, y_cap, r_trunk=0.72, trunk_role="marble_pink", branch_spread=3.4):
    """Gaudí's iconic inclined double-twisted branching stone tree column splitting into 4 diagonal limbs!"""
    # Fluted polygonal base & rising helical-twisted trunk (built as 6 rotated polygonal frustums!)
    yield "granite", frustum(r_trunk * 1.28, r_trunk * 1.12, y0, y0 + 1.4, x, z, sections=12)
    n_tw = 6
    for j in range(n_tw):
        t0, t1 = j / n_tw, (j + 1) / n_tw
        ya = y0 + 1.3 + t0 * (y_knot - y0 - 1.8)
        yb = y0 + 1.3 + t1 * (y_knot - y0 - 1.8)
        ra = r_trunk * (1.0 - 0.12 * t0)
        rb = r_trunk * (1.0 - 0.12 * t1)
        yield trunk_role, frustum(ra, rb, ya, yb, x, z, sections=10, phase=j * 0.22)
    # Sculpted Ellipsoidal Branching Knot Capital (where trunk splits into forest limbs!)
    yield "marble_white", frustum(r_trunk * 0.92, r_trunk * 1.45, y_knot - 0.65, y_knot + 0.25, x, z, sections=12)
    yield "gold", frustum(r_trunk * 1.45, r_trunk * 1.25, y_knot + 0.25, y_knot + 0.85, x, z, sections=12)
    # 4 Inclined Diagonal Stone Tree Limbs fanning upward to support the perforated hyperboloid vaults!
    for k in range(4):
        a = k * 0.5 * pi + 0.25 * pi
        bx, bz = x + branch_spread * cos(a), z + branch_spread * sin(a)
        yield from strut((x, y_knot + 0.45, z), (bx, y_cap, bz), 0.54, 0.54, "limestone")
        # Secondary sub-branch twigs near the hyperboloid vault springer
        for da in (-0.32, 0.32):
            sx, sz = x + (branch_spread * 1.18) * cos(a + da), z + (branch_spread * 1.18) * sin(a + da)
            mx, mz = x + (branch_spread * 0.55) * cos(a), z + (branch_spread * 0.55) * sin(a)
            yield from strut((mx, 0.5 * (y_knot + y_cap) + 0.5, mz), (sx, y_cap, sz), 0.34, 0.34, "marble_white")


def _hyperboloid_star_vault(cx, cz, y_bot, y_top, r_outer=3.6, r_oculus=1.05):
    """Gaudí's perforated hyperboloid star-flower skylight vault glowing with colored glass & gold ribs!"""
    n_p = 12
    # Concave flaring hyperboloid stone petal funnel opening to a glowing stained-glass oculus!
    for k in range(n_p):
        a0, a1 = k * tau / n_p, (k + 1) * tau / n_p
        c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
        for ir in range(3):
            t0, t1 = ir / 3.0, (ir + 1) / 3.0
            r0 = r_outer * (1.0 - t0) + r_oculus * t0
            r1 = r_outer * (1.0 - t1) + r_oculus * t1
            # Concave hyperboloid flare upward toward the skylight oculus
            y0 = y_bot + (y_top - y_bot) * (t0 ** 1.4)
            y1 = y_bot + (y_top - y_bot) * (t1 ** 1.4)
            role = "marble_white" if (k + ir) % 2 == 0 else "carving"
            yield role, hexa(
                (cx + r0 * c0, y0, cz + r0 * s0), (cx + r1 * c0, y1, cz + r1 * s0),
                (cx + r0 * c0, y0 + 0.24, cz + r0 * s0), (cx + r1 * c0, y1 + 0.24, cz + r1 * s0),
                (cx + r0 * c1, y0, cz + r0 * s1), (cx + r1 * c1, y1, cz + r1 * s1),
                (cx + r0 * c1, y0 + 0.24, cz + r0 * s1), (cx + r1 * c1, y1 + 0.24, cz + r1 * s1),
            )
    # Gilded mosaic skylight ring & glowing stained-glass hyperboloid oculus!
    ring_pts = [(cx + r_oculus * cos(k * tau / 12.0), y_top - 0.05, cz + r_oculus * sin(k * tau / 12.0)) for k in range(12)]
    yield from rib_chain(ring_pts, 0.22, 0.26, "gold", closed=True)
    yield "glass_gold", frustum(r_oculus * 0.92, r_oculus * 0.92, y_top + 0.05, y_top + 0.22, cx, cz, sections=12)


def _nativity_facade_and_four_towers():
    """Four soaring Parabolic Nativity Bell Towers, triple organic grotto portals & Tree of Life Cypress pinnacle!"""
    zf = Z_NAT
    # Broad Barcelona stone plinth & inlaid geometric marble forest floor
    yield "plinth", block(-AISLE_X - 4.0, AISLE_X + 4.0, 0.0, Y_FLOOR, zf - 6.0, NAVE_ZS[-1] + 5.0)
    for ix in range(12):
        for iz in range(12):
            role = "marble_white" if (ix + iz) % 2 == 0 else "travertine" if (ix + iz) % 3 else "floor_dark"
            yield role, block(-15.0 + ix * 2.5, -12.5 + ix * 2.5, Y_FLOOR, Y_FLOOR + 0.12, -15.0 + iz * 2.8, -12.2 + iz * 2.8)

    # FOUR ICONIC PARABOLIC NATIVITY BELL TOWERS (Inner pair taller at 86 m, Outer pair at 78 m!)
    tower_specs = [
        (-13.6, 77.5, 2.85, 0),  # Outer left (St. Barnabas)
        (-5.6, 85.5, 3.10, 1),   # Inner left (St. Jude)
        (5.6, 85.5, 3.10, 2),    # Inner right (St. Simon)
        (13.6, 77.5, 2.85, 3),   # Outer right (St. Matthias)
    ]
    for tx, th, tr, cseed in tower_specs:
        # Solid organic base pedestal anchoring each parabolic tower
        yield "travertine", frustum(tr + 0.45, tr + 0.10, Y_FLOOR, 24.0, tx, zf, sections=12)
        yield from _gaudi_parabolic_bell_tower(tx, zf, 23.5, th, r0=tr, color_seed=cseed)

    # Triple Sculptural Organic Nativity Portals (Hope left, Charity center, Faith right) with parabolic gables!
    for idx_p, (px, pw, ph) in enumerate(((-9.6, 4.4, 21.5), (0.0, 6.4, 28.5), (9.6, 4.4, 21.5))):
        # Organic parabolic portal arch & dripping sculptural grotto gable!
        n_a = 12
        pts = [(px + (0.5 * pw) * (-1.0 + 2.0 * j / n_a), 2.5 + (ph - 9.0) * (1.0 - (-1.0 + 2.0 * j / n_a) ** 2), zf - 1.8) for j in range(n_a + 1)]
        yield from rib_chain(pts, 0.72, 1.45, "travertine", ref_normal=(0, 0, 1))
        # Tall organic parabolic gable spire crowning each portal!
        yield "carving", frustum(pw * 0.42, 0.25, ph - 8.5, ph + 5.5, px, zf - 1.4, sections=8)
        # Bronze foliage portal doors & central sculpted trumeau palm column
        yield "bronze", block(px - pw * 0.34, px + pw * 0.34, Y_FLOOR, 7.6, zf - 0.6, zf - 0.1)
        yield "carving", cylinder(0.24, Y_FLOOR, 7.8, px, zf - 1.0, sections=8)
        # Facade masonry wall connecting towers behind portals
        yield "travertine", block(px - pw * 0.55, px + pw * 0.55, ph - 8.0, ph + 1.5, zf - 0.8, zf + 1.0)
    # Iconic Green Venetian-Mosaic Cypress Tree of Life & White Doves Pinnacle between the central Nativity Towers!
    yield "foliage", frustum(1.45, 0.18, 33.5, 42.5, 0.0, zf - 1.2, sections=10)
    yield "gold", frustum(0.35, 0.08, 42.2, 44.8, 0.0, zf - 1.2, sections=8)
    for k in range(6):
        a = k * tau / 6.0
        yield "marble_white", block(0.85 * cos(a) - 0.18, 0.85 * cos(a) + 0.18, 35.5 + k * 0.9, 36.0 + k * 0.9, zf - 1.2 + 0.85 * sin(a) - 0.18, zf - 1.2 + 0.85 * sin(a) + 0.18)


def _branching_tree_nave_and_central_tower():
    """Interior forest of branching tree columns, perforated hyperboloid star vaults, rainbow glass & Tower of Jesus Christ!"""
    # 1. INTERIOR FOREST OF BRANCHING TREE COLUMNS (4 central red-porphyry giants + 8 pale-granite aisle trees!)
    for iz, z in enumerate(NAVE_ZS[:-1]):
        zm = z + 3.5
        for sx in (-1.0, 1.0):
            # Colossal Central Nave Tree Column (red porphyry & basalt trunk splitting at y=18.5 m into 4 branches!)
            t_role = "marble_pink" if iz % 2 == 0 else "floor_dark"
            yield from _gaudi_tree_column(sx * HALF_N, zm, Y_FLOOR + 0.12, Y_BRANCH, Y_VAULT - 1.2, r_trunk=0.82, trunk_role=t_role, branch_spread=3.4)
            # Outer Aisle Tree Column (warm Montjuïc limestone trunk splitting into 4 aisle branches!)
            yield from _gaudi_tree_column(sx * (AISLE_X - 2.6), zm, Y_FLOOR + 0.12, Y_BRANCH - 3.0, Y_VAULT - 4.2, r_trunk=0.58, trunk_role="travertine", branch_spread=2.4)

        # 2. PERFORATED HYPERBOLOID STAR-FLOWER VAULT CEILING (Central nave + both aisles!)
        yield from _hyperboloid_star_vault(0.0, zm, Y_VAULT - 2.2, Y_VAULT + 0.8, r_outer=4.2, r_oculus=1.25)
        for sx in (-1.0, 1.0):
            yield from _hyperboloid_star_vault(sx * 10.6, zm, Y_VAULT - 5.2, Y_VAULT - 2.4, r_outer=3.2, r_oculus=0.90)

        # 3. RAINBOW-SPECTRUM STAINED-GLASS NAVE FLANK WALLS (cool blue/green on East, fiery red/gold on West — authentic Gaudí!)
        for sx in (-1.0, 1.0):
            ox = sx * AISLE_X
            g_palette = ("glass_blue", "glass_emerald", "glass_violet") if sx < 0 else ("glass_red", "glass_gold", "glass_red")
            yield "travertine", block(ox - 0.65, ox + 0.65, Y_FLOOR, 4.2, z + 0.4, z + 6.6)
            yield from gothic_lancet_window(ox, 4.2, zm, 5.6, 22.0, n_lancets=3, depth=0.52, axis="x", n_transoms=6, glass_roles=g_palette)
            yield "travertine", block(ox - 0.65, ox + 0.65, 26.2, Y_VAULT - 1.5, z + 0.4, z + 6.6)
            # Sculpted organic exterior buttress pier topped by polychrome mosaic fruit pinnacle!
            yield "travertine", frustum(1.05, 0.82, Y_FLOOR, Y_VAULT - 0.5, ox + sx * 0.5, z, sections=8)
            yield "gold" if iz % 2 == 0 else "glass_emerald", frustum(0.75, 0.14, Y_VAULT - 0.5, Y_VAULT + 4.8, ox + sx * 0.5, z, sections=8)

    # Sloped stone hyperboloid nave roof cap & clerestory gables tying seamlessly into Nativity Facade!
    for sx in (-1.0, 1.0):
        yield "travertine", hexa(
            (sx * (HALF_N + 0.6), Y_ROOF - 1.2, Z_NAT + 0.4), (0.0, Y_ROOF + 2.0, Z_NAT + 0.4),
            (sx * (HALF_N + 0.6), Y_ROOF - 0.8, Z_NAT + 0.4), (0.0, Y_ROOF + 2.4, Z_NAT + 0.4),
            (sx * (HALF_N + 0.6), Y_ROOF - 1.2, NAVE_ZS[-1]), (0.0, Y_ROOF + 2.0, NAVE_ZS[-1]),
            (sx * (HALF_N + 0.6), Y_ROOF - 0.8, NAVE_ZS[-1]), (0.0, Y_ROOF + 2.4, NAVE_ZS[-1]),
        )

    # 4. TOWERING CENTRAL TOWER OF JESUS CHRIST (108 m!) rising at crossing (0, +11.0) crowned by 3D 4-Armed Golden Cross!
    cz_j = 11.0
    # 12-sided tapered parabolic stone tower drum (y = 31.6..98.0 m) seated solidly on crossing roof!
    yield from _gaudi_parabolic_bell_tower(0.0, cz_j, 31.6, 98.0, r0=6.6, color_seed=0)
    # Iconic 3D Four-Armed Luminous Golden Cross of Jesus Christ soaring to 108 m!
    y_cr0 = 97.5
    yield "gold", frustum(1.45, 0.85, y_cr0 - 1.0, y_cr0 + 2.2, 0.0, cz_j, sections=8)
    yield "gold", cylinder(0.72, y_cr0 + 1.8, Y_JESUS_TOP, 0.0, cz_j, sections=8)
    yield "gold", block(-3.8, 3.8, y_cr0 + 4.8, y_cr0 + 6.2, cz_j - 0.65, cz_j + 0.65)
    yield "gold", block(-0.65, 0.65, y_cr0 + 4.8, y_cr0 + 6.2, cz_j - 3.8, cz_j + 3.8)
    # 4 Evangelist Flanking Towers ringing the Tower of Jesus Christ at (±8.5, 11 ± 6.5)!
    for idx_e, (ex, ez) in enumerate(((-8.2, 5.5), (8.2, 5.5), (-8.2, 16.5), (8.2, 16.5))):
        yield from _gaudi_parabolic_bell_tower(ex, ez, 32.0, 74.0, r0=2.55, color_seed=idx_e + 1)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Sagrada Família."""
    yield from _nativity_facade_and_four_towers()
    yield from _branching_tree_nave_and_central_tower()
