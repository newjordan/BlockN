"""Great Mosque of Cordoba Double-Tier Polychrome Horseshoe-Arch Forest (Umayyad Al-Andalus, 785-988 CE).

Y-up, metres. Centered on the hypostyle prayer hall.
Patio de los Naranjos (courtyard) & Umayyad minaret lie to the North (-Z);
9 parallel longitudinal polychrome horseshoe-arch aisles march southward toward
the Qibla wall (+Z), culminating in Al-Hakam II's interlaced polylobed Maqsura,
8-rib intersecting star vault, and golden Byzantine-mosaic horseshoe Mihrab.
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
    voussoir_arch,
)

N_AISLES = 11         # 11 parallel prayer aisles across X
AISLE_W = 5.2         # 57.2 m total prayer hall width
N_BAYS = 8            # 8 hypostyle bays deep along Z (plus Maqsura/Qibla bay!)
BAY_L = 4.6
HALL_Z0 = -6.0        # Arcade opening onto Patio de los Naranjos
HALL_Z1 = HALL_Z0 + N_BAYS * BAY_L  # +30.8 m
QIBLA_Z = HALL_Z1 + BAY_L           # +35.4 m


def ablaq_horseshoe_arch(cx, cy, cz, r_in, r_out, depth, n, *, axis='x', horseshoe=True):
    """Alternating crimson-brick and cream-limestone (ablaq) radial voussoir arch.

    When horseshoe=True, sweeps 216 degrees (-18 deg to +198 deg) for authentic Umayyad pinch!
    """
    a0 = -0.10 * pi if horseshoe else 0.0
    a1 = 1.10 * pi if horseshoe else pi
    half = depth * 0.5
    da = (a1 - a0) / n
    for i in range(n):
        t0 = a0 + i * da
        t1 = a0 + (i + 1) * da
        r = r_in + (r_out - r_in) * _U
        ang = t0 + (t1 - t0) * _V
        s = -half + depth * _W
        u = r * np.cos(ang)
        v = r * np.sin(ang)
        if axis == 'x':
            verts = np.column_stack((cx + s, cy + v, cz + u))
        else:
            verts = np.column_stack((cx + u, cy + v, cz + s))
        role = 'ablaq_red' if i % 2 == 0 else 'ablaq_white'
        yield role, hex_solid(verts)


def _double_tier_hypostyle_forest():
    """Iconic Cordoba double-tier polychrome horseshoe & semicircular arch forest across 9 aisles x 7 bays."""
    # Marble prayer-hall pavement & stepped perimeter base
    hw = 0.5 * N_AISLES * AISLE_W  # 24.3 m
    yield 'plinth', block(-hw - 2.4, hw + 2.4, -1.2, -0.3, -29.0, QIBLA_Z + 3.0)
    yield 'marble_floor', block(-hw - 1.2, hw + 1.2, -0.3, 0.0, HALL_Z0 - 0.5, QIBLA_Z + 0.5)

    # 8 interior longitudinal arcade lines separating the 9 parallel prayer aisles
    arcade_xs = [-hw + (k + 1) * AISLE_W for k in range(N_AISLES - 1)]
    col_zs = [HALL_Z0 + j * BAY_L for j in range(N_BAYS + 1)]
    shaft_roles = ('marble_rose', 'jasper_dark', 'marble_grey', 'marble_cream')

    for ix, ax in enumerate(arcade_xs):
        # Skip the central Maqsura opening right in front of the Mihrab (middle 2 columns on final bay)
        for iz, az in enumerate(col_zs):
            # 1. Reused Roman/Visigothic marble column shaft (y = 0..3.6 m) + carved capital + rolled modillion
            srole = shaft_roles[(ix + iz) % len(shaft_roles)]
            yield 'limestone_light', block(ax - 0.36, ax + 0.36, 0.0, 0.25, az - 0.36, az + 0.36)
            yield srole, cylinder_y(0.24, 0.25, 3.15, ax, az, sections=12, r_top=0.22)
            yield 'capital', cylinder_y(0.23, 3.15, 3.65, ax, az, sections=10, r_top=0.35)
            yield 'limestone_light', block(ax - 0.38, ax + 0.38, 3.65, 3.92, az - 0.38, az + 0.38)
            # Authentic Cordoban stepped modillion scroll brackets supporting the upper pier!
            yield 'carving', block(ax - 0.32, ax + 0.32, 3.92, 4.38, az - 0.52, az + 0.52)

            # 2. Upper square limestone pier rising above each column (y = 4.38..7.65 m)
            yield 'limestone', block(ax - 0.34, ax + 0.34, 4.38, 7.65, az - 0.36, az + 0.36)
            yield 'limestone_light', block(ax - 0.42, ax + 0.42, 7.38, 7.68, az - 0.44, az + 0.44)

        # Double-tier arches spanning each bay along Z!
        for j in range(N_BAYS):
            zc = 0.5 * (col_zs[j] + col_zs[j + 1])
            # LOWER TIER: true 216-degree striped red-and-white HORSESHOE bracing arch (y_center = 4.65)!
            yield from ablaq_horseshoe_arch(ax, 4.68, zc, 1.92, 2.52, 0.56, 13, axis='x', horseshoe=True)
            # UPPER TIER: striped red-and-white SEMICIRCULAR arch carrying the aisle roof wall (y_spring = 7.65)!
            yield from ablaq_horseshoe_arch(ax, 7.65, zc, 1.94, 2.58, 0.64, 11, axis='x', horseshoe=False)
            # Spandrel wall masonry above upper semicircular arch up to aisle gutter beam (y = 10.2..11.2)
            yield 'limestone', block(ax - 0.32, ax + 0.32, 9.75, 11.15, col_zs[j], col_zs[j + 1])

        # Final Maqsura bay (HALL_Z1 .. QIBLA_Z) bridged by tall semicircular ablaq arch
        zc_m = 0.5 * (HALL_Z1 + QIBLA_Z)
        yield from ablaq_horseshoe_arch(ax, 4.68, zc_m, 1.92, 2.52, 0.56, 13, axis='x', horseshoe=True)
        yield from ablaq_horseshoe_arch(ax, 7.65, zc_m, 1.94, 2.58, 0.64, 11, axis='x', horseshoe=False)
        yield 'limestone', block(ax - 0.32, ax + 0.32, 9.75, 11.15, HALL_Z1, QIBLA_Z)

    # Eleven parallel pitched terracotta-tiled gabled roofs crowning the 11 hypostyle prayer aisles!
    # Leave the central Maqsura dome bay (aisle 5, z > HALL_Z1 - 2.0) open for Al-Hakam II's Star Vault!
    for k in range(N_AISLES):
        x0 = -hw + k * AISLE_W
        x1 = x0 + AISLE_W
        xm = 0.5 * (x0 + x1)
        z_roof_end = HALL_Z1 - 1.2 if k == N_AISLES // 2 else QIBLA_Z + 0.4
        # Left & right pitched roof slopes meeting at ridge y = 13.0 m
        for side in (-1, 1):
            xa, xb = (xm, x1) if side > 0 else (x0, xm)
            y_r = (13.0 - 1.85 * _U) if side > 0 else (11.15 + 1.85 * _U)
            yield 'terracotta' if k % 2 == 0 else 'terracotta_warm', hex_solid(np.column_stack((
                xa + (xb - xa) * _U, y_r + 0.36 * _V, (HALL_Z0 - 0.5) + (z_roof_end - HALL_Z0 + 0.5) * _W
            )))
        # Decorative carved timber-and-stone gable end at courtyard arcade (-Z)
        yield 'limestone_light', block(x0 + 0.2, x1 - 0.2, 11.0, 11.55, HALL_Z0 - 0.65, HALL_Z0 + 0.1)


def al_hakam_ribbed_star_vault_and_mihrab():
    """Al-Hakam II's Maqsura interlaced polylobed screen, 8-rib intersecting star vault, and golden mosaic Mihrab!"""
    # Centered directly in front of the Qibla wall on the central axis: x in [-4.6, +4.6], z in [19.0, 28.2]
    # Note: spans across central aisle (x = ±2.7) and flanking bays cleanly!
    cx, cz = 0.0, 0.5 * (HALL_Z1 + QIBLA_Z)  # (0, 25.9)
    half = 3.2  # 6.4 x 6.4 m soaring Maqsura square lantern!
    y_spring = 9.2
    y_vault_top = 15.8

    # 1. Maqsura Interlaced Polylobed (Multifoil) Screen Arch facing North (-Z) into the central nave!
    for sx in (-1.2, 0.0, 1.2):
        yield from ablaq_horseshoe_arch(sx, 5.4, HALL_Z1 - 0.4, 1.55, 2.02, 0.52, 9, axis='z', horseshoe=True)
    yield 'gold', block(-2.9, 2.9, 7.6, 8.35, HALL_Z1 - 0.72, HALL_Z1 - 0.05)

    # 2. Raised Square Clerestory Drum Lantern carrying Al-Hakam II's 8-Rib Intersecting Star Vault (y = 9.2..13.5)
    for side in range(4):
        def drum_side():
            # Solid corner piers + 3 arched clerestory windows on each side of the lantern drum!
            yield 'limestone_light', block(-half, -half + 1.0, y_spring, y_spring + 4.4, half - 0.7, half)
            yield 'limestone_light', block(half - 1.0, half, y_spring, y_spring + 4.4, half - 0.7, half)
            for bx in (-1.4, 0.0, 1.4):
                yield 'limestone', block(bx - 0.25, bx + 0.25, y_spring, y_spring + 3.2, half - 0.65, half)
            yield 'gold', block(-half, half, y_spring + 3.2, y_spring + 4.4, half - 0.72, half)
        yield from rotate_y(drum_side(), side * 0.5 * pi, shift=(cx, 0.0, cz))

    # 3. AUTHENTIC 8-RIB INTERSECTING CALIPHATE STAR VAULT!
    # Four pairs of parallel crossing stone ribs (rotated at 0°, 45°, 90°, 135° — forming an 8-pointed octagon star!)
    # Each rib is an offset semicircular stone arch skipping the center so an open 8-pointed star oculus sits at crown!
    rib_offset = 1.42  # offset from vault center -> crossing ribs weave a crisp 8-pointed star around r = 1.42 m!
    r_rib = half - 0.25
    for k in range(4):
        ang = k * pi / 4
        def parallel_rib_pair():
            for sz in (-1, 1):
                yield from voussoir_arch(
                    0.0, y_spring + 2.2, sz * rib_offset,
                    r_rib - 0.45, r_rib + 0.08, 0.36, 13,
                    axis='z', role='vault_rib', keystone_role='gold'
                )
        yield from rotate_y(parallel_rib_pair(), ang, shift=(cx, 0.0, cz))

    # 4. Scalloped Golden Byzantine-Mosaic Melon Cupola crowning the central star vault (y = 14.4..17.6 m)!
    n_lobes = 8
    n_r = 6
    phis = np.linspace(0.0, 0.46 * pi, n_r + 1)
    for j in range(n_r):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, yy0 = 2.65 * cos(p0), 2.85 * sin(p0)
        r1, yy1 = 2.65 * cos(p1), 2.85 * sin(p1)
        for i in range(n_lobes * 2):
            a0 = i * tau / (n_lobes * 2)
            a1 = (i + 1) * tau / (n_lobes * 2)
            # Alternating fluted scallop depth for authentic melon cupola texture
            bulge = 0.22 if i % 2 == 0 else 0.0
            yield 'gold' if i % 2 == 0 else 'mosaic_blue', dome_course_block(
                cx, 14.4, cz,
                r0 + bulge * cos(p0), yy0, r0 + (0.45 + bulge) * cos(p0), yy0 + 0.45 * sin(p0),
                r1 + bulge * cos(p1), yy1, r1 + (0.45 + bulge) * cos(p1), yy1 + 0.45 * sin(p1),
                a0, a1,
            )
    # Exterior tiled lantern roof cap & golden yamur finial
    yield 'terracotta', cylinder_y(3.45, 13.6, 15.8, cx, cz, sections=8, r_top=2.35)
    yield 'gold', cylinder_y(0.16, 17.2, 19.6, cx, cz, sections=10, r_top=0.05)
    yield 'gold', cylinder_y(0.36, 17.8, 18.2, cx, cz, sections=10, r_top=0.25)

    # 5. ICONIC GOLDEN BYZANTINE-MOSAIC HORSESHOE MIHRAB PORTAL on the Qibla Wall (z = QIBLA_Z)!
    # Rectangular alfiz frame + golden mosaic horseshoe voussoirs + recessed octagonal prayer niche!
    yield 'gold', block(-2.5, 2.5, 0.0, 7.6, QIBLA_Z - 0.32, QIBLA_Z + 0.25)
    yield 'mosaic_blue', block(-2.1, 2.1, 5.8, 7.1, QIBLA_Z - 0.38, QIBLA_Z - 0.22)
    # Carved marble colonnettes flanking the deep horseshoe Mihrab aperture
    for sx in (-1, 1):
        yield 'marble_rose', cylinder_y(0.20, 0.0, 3.0, sx * 1.15, QIBLA_Z - 0.25, sections=10)
    # Radial golden-and-cobalt Byzantine mosaic horseshoe arch around Mihrab niche
    yield from ablaq_horseshoe_arch(0.0, 3.65, QIBLA_Z - 0.28, 1.15, 1.88, 0.55, 13, axis='z', horseshoe=True)
    # Deep octagonal hollowed Mihrab prayer chamber projecting behind Qibla wall (z = QIBLA_Z..QIBLA_Z + 2.6)
    yield 'limestone', block(-2.2, -1.35, 0.0, 7.8, QIBLA_Z, QIBLA_Z + 2.6)
    yield 'limestone', block(1.35, 2.2, 0.0, 7.8, QIBLA_Z, QIBLA_Z + 2.6)
    yield 'limestone', block(-2.2, 2.2, 0.0, 7.8, QIBLA_Z + 2.0, QIBLA_Z + 2.8)
    yield 'gold', block(-1.35, 1.35, 0.0, 0.45, QIBLA_Z, QIBLA_Z + 2.0)


def _fortress_walls_patio_and_minaret():
    """Crenellated Andalusi perimeter walls with swallowtail merlons, Patio de los Naranjos & Umayyad minaret."""
    hw = 0.5 * N_AISLES * AISLE_W  # 24.3 m
    z_north = -27.0  # North wall of Patio de los Naranjos
    wall_h = 11.4

    # Crenellated perimeter enclosure walls (East +X, West -X, South Qibla +Z, North Courtyard -Z)
    # East & West walls with exterior rectangular buttresses & stepped Andalusi swallowtail merlons!
    for sx in (-1, 1):
        xa, xb = (hw, hw + 1.35) if sx > 0 else (-hw - 1.35, -hw)
        yield 'limestone', block(xa, xb, 0.0, wall_h, z_north, QIBLA_Z + 1.2)
        # Exterior buttress piers every 5.4 m
        for bz in np.linspace(z_north + 2.0, QIBLA_Z, 10):
            bx0, bx1 = (hw + 1.35, hw + 2.15) if sx > 0 else (-hw - 2.15, -hw - 1.35)
            yield 'limestone_warm', block(bx0, bx1, 0.0, wall_h - 0.6, float(bz) - 0.75, float(bz) + 0.75)
        # Stepped Andalusi swallowtail battlements crowning wall parapet
        for mz in np.linspace(z_north + 0.8, QIBLA_Z + 0.4, 24):
            yield 'limestone_light', block(xa + 0.15, xb - 0.15, wall_h, wall_h + 0.65, float(mz) - 0.55, float(mz) + 0.55)
            yield 'limestone_light', block(xa + 0.20, xb - 0.20, wall_h + 0.65, wall_h + 1.15, float(mz) - 0.30, float(mz) + 0.30)

    # South Qibla exterior wall (leaving central Mihrab doorway open into the Mihrab chamber)
    yield 'limestone', block(-hw - 1.35, -1.4, 0.0, wall_h, QIBLA_Z, QIBLA_Z + 1.35)
    yield 'limestone', block(1.4, hw + 1.35, 0.0, wall_h, QIBLA_Z, QIBLA_Z + 1.35)
    yield 'limestone', block(-1.6, 1.6, 7.6, wall_h, QIBLA_Z, QIBLA_Z + 1.35)
    for mx in np.linspace(-hw, hw, 20):
        yield 'limestone_light', block(float(mx) - 0.55, float(mx) + 0.55, wall_h, wall_h + 0.65, QIBLA_Z + 0.15, QIBLA_Z + 1.2)
        yield 'limestone_light', block(float(mx) - 0.30, float(mx) + 0.30, wall_h + 0.65, wall_h + 1.15, QIBLA_Z + 0.20, QIBLA_Z + 1.15)

    # North Courtyard Wall (z = z_north) with grand Puerta del Perdon entrance arch & courtyard cloister arcade!
    yield 'limestone', block(-hw - 1.35, -3.2, 0.0, 9.2, z_north - 1.35, z_north)
    yield 'limestone', block(3.2, hw + 1.35, 0.0, 9.2, z_north - 1.35, z_north)
    yield from ablaq_horseshoe_arch(0.0, 4.4, z_north - 0.68, 2.4, 3.2, 1.35, 11, axis='z', horseshoe=True)
    yield 'limestone', block(-3.4, 3.4, 7.4, 9.2, z_north - 1.35, z_north)

    # Patio de los Naranjos (Courtyard of Orange Trees, z = z_north..HALL_Z0)
    yield 'courtyard', block(-hw, hw, -0.3, 0.0, z_north, HALL_Z0)
    # Central octagonal marble ablution fountain & irrigation water channels!
    yield 'marble_floor', cylinder_y(3.2, 0.0, 0.85, 0.0, -15.5, sections=8)
    yield 'water', cylinder_y(2.7, 0.35, 0.78, 0.0, -15.5, sections=8)
    yield 'marble_floor', cylinder_y(0.65, 0.78, 1.85, 0.0, -15.5, sections=10, r_top=0.28)
    # Rhythmic orchard grid of Andalusi orange trees in stone-curbed beds + flanking courtyard horseshoe cloisters!
    for sx in (-1, 1):
        cx_cl = sx * (hw - 3.6)
        for j in range(4):
            zc = z_north + 2.6 + j * 4.6
            yield 'limestone_light', cylinder_y(0.24, 0.0, 3.6, cx_cl, zc - 2.3, sections=10)
            yield from ablaq_horseshoe_arch(cx_cl, 4.4, zc, 1.85, 2.35, 0.52, 11, axis='x', horseshoe=True)
        yield 'terracotta', block(min(cx_cl, sx * hw), max(cx_cl, sx * hw), 6.8, 7.35, z_north, HALL_Z0)
    for tx in (-17.5, -9.5, 9.5, 17.5):
        for tz in (-22.0, -16.5, -11.0):
            yield 'limestone_light', block(tx - 0.7, tx + 0.7, 0.0, 0.38, tz - 0.7, tz + 0.7)
            yield 'trunk', cylinder_y(0.24, 0.38, 2.5, tx, tz, sections=8, r_top=0.18)
            yield 'foliage', cylinder_y(1.55, 2.3, 4.8, tx, tz, sections=10, r_top=0.95)

    # Tall Square Umayyad Stone Minaret Tower rising beside the North Gate (x = -5.5, z = z_north - 0.5)
    mx, mz = -6.8, z_north - 0.2
    mh = 27.5
    mw = 3.2
    for c in range(11):
        ya = c * 2.0
        yield 'limestone' if c % 2 == 0 else 'limestone_warm', block(mx - mw, mx + mw, ya, ya + 2.0, mz - mw, mz + mw)
    # Paired horseshoe belfry openings & projecting corbelled gallery balcony (y = 22.0..23.5)
    yield 'limestone_light', block(mx - mw - 0.55, mx + mw + 0.55, 21.8, 22.7, mz - mw - 0.55, mz + mw + 0.55)
    yield 'limestone', block(mx - mw + 0.8, mx + mw - 0.8, 22.7, 26.8, mz - mw + 0.8, mz + mw - 0.8)
    # Crowning ribbed stone minaret cupola & gilded 3-orb yamur finial!
    yield 'terracotta', cylinder_y(2.35, 26.8, 29.2, mx, mz, sections=12, r_top=0.45)
    yield 'gold', cylinder_y(0.14, 29.2, 32.0, mx, mz, sections=8, r_top=0.05)
    for gy, gr in ((29.7, 0.44), (30.5, 0.34), (31.2, 0.24)):
        yield 'gold', cylinder_y(gr, gy, gy + 0.42, mx, mz, sections=10, r_top=gr * 0.7)


def members():
    """Yield watertight (role, Trimesh) polychrome masonry members of the Great Mosque of Cordoba."""
    yield from _double_tier_hypostyle_forest()
    yield from al_hakam_ribbed_star_vault_and_mihrab()
    yield from _fortress_walls_patio_and_minaret()
