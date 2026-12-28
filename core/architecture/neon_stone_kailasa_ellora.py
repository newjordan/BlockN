"""Kailasa Temple at Ellora Monolithic Rock-Cut Dravidian Vimana (Rashtrakuta India, c. 756-773 CE).

Y-up, metres. Longitudinal temple axis along X (West rock-cut Gopuram entrance at -X,
Nandi Mandapa & twin Dhvajastambha victory pillars, 16-pillar Sabha Mandapa, and
31 m pyramidal Dravidian Vimana rising over the sculpted elephant Gajapitha plinth at +X),
all carved top-down inside a sheer U-shaped excavated Deccan basalt cliff pit with
multi-story rock-cut perimeter cloisters.
"""
from math import cos, pi, sin, tau

import numpy as np

from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    ring_wedge,
    rotate_y,
)

VIMANA_CX = 14.5
PLINTH_TOP_Y = 7.6
VIMANA_TOP_Y = 31.8
CLIFF_TOP_Y = 31.0


def _dravidian_aedicule(cx, cz, y0, w, d, h, *, barrel=True):
    """Miniature Dravidian sala (barrel-vaulted) or kuta (domed) roof shrine for hara garlands."""
    yield 'basalt_light', block(cx - w * 0.45, cx + w * 0.45, y0, y0 + h * 0.55, cz - d * 0.45, cz + d * 0.45)
    yield 'carving', block(cx - w * 0.52, cx + w * 0.52, y0 + h * 0.55, y0 + h * 0.72, cz - d * 0.52, cz + d * 0.52)
    if barrel:
        yield 'basalt_light', block(cx - w * 0.42, cx + w * 0.42, y0 + h * 0.72, y0 + h * 0.96, cz - d * 0.36, cz + d * 0.36)
        yield 'carving', block(cx - w * 0.25, cx + w * 0.25, y0 + h * 0.96, y0 + h * 1.15, cz - d * 0.14, cz + d * 0.14)
    else:
        yield 'basalt_light', cylinder_y(min(w, d) * 0.44, y0 + h * 0.72, y0 + h * 1.12, cx, cz, sections=8, r_top=0.14)


def _sculpted_elephant(cx, cz, y0, facing='-z', scale=1.0):
    """Monolithic sculpted basalt elephant caryatid supporting the Gajapitha plinth."""
    def canonical():
        s = scale
        # Body barrel, 4 stout legs, projecting trunk & sculpted ear flaps facing -Z
        yield 'carving', block(-0.62 * s, 0.62 * s, 0.75 * s, 2.05 * s, -0.95 * s, 0.95 * s)
        for sx in (-0.42 * s, 0.42 * s):
            for sz in (-0.65 * s, 0.65 * s):
                yield 'basalt_light', block(sx - 0.20 * s, sx + 0.20 * s, 0.0, 0.85 * s, sz - 0.20 * s, sz + 0.20 * s)
        # Head dome + twin curved tusks + descending trunk
        yield 'basalt_light', block(-0.48 * s, 0.48 * s, 1.15 * s, 2.25 * s, -1.45 * s, -0.75 * s)
        yield 'carving', block(-0.16 * s, 0.16 * s, 0.28 * s, 1.45 * s, -1.72 * s, -1.28 * s)
        for sx in (-0.32 * s, 0.32 * s):
            yield 'carving', block(sx - 0.07 * s, sx + 0.07 * s, 0.85 * s, 1.35 * s, -1.78 * s, -1.35 * s)

    rot_map = {'-z': 0.0, '+z': pi, '+x': -0.5 * pi, '-x': 0.5 * pi}
    yield from rotate_y(canonical(), rot_map[facing], shift=(cx, y0, cz))


def dravidian_vimana_tower(cx, cz, y_base, r_base, n_tiers=4, *, hollow=True):
    """Monumental Rashtrakuta Dravidian pyramidal Vimana shikara with hara aedicule garlands & octagonal stupi dome."""
    # 1. Sanctum Cell (Garbhagriha, y_base..y_base + 5.6 m) with hollow inner chamber & Shiva Lingam!
    cella_h = 5.6
    y_w1 = y_base + cella_h
    r_in = r_base * 0.44 if hollow else 0.0
    # Molded adhishthana base plinth
    yield 'basalt_dark', block(cx - r_base * 1.08, cx + r_base * 1.08, y_base, y_base + 0.85, cz - r_base * 1.08, cz + r_base * 1.08)
    if hollow:
        # Hollow cella perimeter walls with West doorway opening toward the Sabha Mandapa (-X)!
        yield 'basalt', block(cx - r_base, cx + r_base, y_base + 0.85, y_w1, cz + r_in, cz + r_base)
        yield 'basalt', block(cx - r_base, cx + r_base, y_base + 0.85, y_w1, cz - r_base, cz - r_in)
        yield 'basalt', block(cx + r_in, cx + r_base, y_base + 0.85, y_w1, cz - r_in, cz + r_in)
        yield 'basalt', block(cx - r_base, cx - r_in, y_base + 0.85, y_w1, cz - r_in, cz - 1.35)
        yield 'basalt', block(cx - r_base, cx - r_in, y_base + 0.85, y_w1, cz + 1.35, cz + r_in)
        yield 'basalt_light', block(cx - r_base, cx - r_in, y_base + 4.2, y_w1, cz - 1.45, cz + 1.45)
        # Sacred carved stone Shiva Lingam & Yoni pedestal inside the hollow Garbhagriha sanctuary!
        yield 'carving', cylinder_y(1.25, y_base + 0.85, y_base + 1.65, cx, cz, sections=12)
        yield 'gold', cylinder_y(0.48, y_base + 1.65, y_base + 3.25, cx, cz, sections=12, r_top=0.42)
    else:
        yield 'basalt', block(cx - r_base, cx + r_base, y_base + 0.85, y_w1, cz - r_base, cz + r_base)

    # Projecting sculpted Dravidian cornice (kapota) with recessed wall pilasters around cella
    for sx in (-1, 1):
        for k in range(3):
            pos = (-0.7 + k * 0.7) * r_base
            yield 'basalt_light', block(cx + pos - 0.38, cx + pos + 0.38, y_base + 0.85, y_w1,
                                        cz + sx * (r_base - 0.1) - 0.25, cz + sx * (r_base - 0.1) + 0.25)
            yield 'basalt_light', block(cx + sx * (r_base - 0.1) - 0.25, cx + sx * (r_base - 0.1) + 0.25,
                                        y_base + 0.85, y_w1, cz + pos - 0.38, cz + pos + 0.38)
    yield 'carving', block(cx - r_base * 1.12, cx + r_base * 1.12, y_w1 - 0.45, y_w1 + 0.35, cz - r_base * 1.12, cz + r_base * 1.12)

    # 2. Stepped Pyramidal Dravidian Shikara Superstructure (n_tiers receding tala stories ringed by hara shrines!)
    y_cur = y_w1 + 0.35
    for tier in range(n_tiers):
        sc = 0.86 - tier * (0.52 / max(1, n_tiers))
        r_t = r_base * sc
        th = 3.35 - tier * 0.28
        # Recessed shadowy dado & projecting talas cornice
        yield 'basalt_dark', block(cx - r_t * 0.86, cx + r_t * 0.86, y_cur, y_cur + th * 0.48, cz - r_t * 0.86, cz + r_t * 0.86)
        yield 'basalt', block(cx - r_t, cx + r_t, y_cur + th * 0.48, y_cur + th, cz - r_t, cz + r_t)
        yield 'carving', block(cx - r_t * 1.06, cx + r_t * 1.06, y_cur + th - 0.35, y_cur + th + 0.12, cz - r_t * 1.06, cz + r_t * 1.06)
        # Authentic Dravidian HARA garland: 4 corner domed KUTA shrines + 4 axial barrel-vaulted SALA shrines per tier!
        sz_a = max(1.0, r_t * 0.38)
        for sx in (-1, 1):
            for sz in (-1, 1):
                yield from _dravidian_aedicule(cx + sx * r_t * 0.94, cz + sz * r_t * 0.94,
                                               y_cur + th * 0.22, sz_a, sz_a, th * 1.08, barrel=False)
        for sx in (-1, 1):
            yield from _dravidian_aedicule(cx + sx * r_t * 0.96, cz, y_cur + th * 0.22, sz_a * 0.9, sz_a * 1.65, th * 1.08, barrel=True)
            yield from _dravidian_aedicule(cx, cz + sx * r_t * 0.96, y_cur + th * 0.22, sz_a * 1.65, sz_a * 0.9, th * 1.08, barrel=True)
        y_cur += th

    # 3. Carved Octagonal Griva Neck, Octagonal Bell-Shaped SHIKHARA Dome & Golden Kalasha Finial!
    r_griva = r_base * 0.30
    yield 'basalt_dark', cylinder_y(r_griva, y_cur, y_cur + 1.35, cx, cz, sections=8)
    y_dom = y_cur + 1.35
    # Octagonal bulbous Dravidian cupola dome (6 latitude rings x 8 faces)
    phis = np.linspace(0.0, 0.46 * pi, 7)
    for j in range(6):
        p0, p1 = float(phis[j]), float(phis[j + 1])
        r0, yy0 = (r_griva * 1.32) * cos(p0), 2.8 * sin(p0)
        r1, yy1 = (r_griva * 1.32) * cos(p1), 2.8 * sin(p1)
        for i in range(8):
            a0, a1 = i * tau / 8 + pi / 8, (i + 1) * tau / 8 + pi / 8
            yield 'basalt_light' if j % 2 == 0 else 'carving', dome_course_block(
                cx, y_dom, cz,
                max(0.25, r0 - 0.5), yy0, r0, yy0,
                max(0.25, r1 - 0.5), yy1, r1, yy1,
                a0, a1,
            )
    y_fin = y_dom + 2.75
    yield 'gold', cylinder_y(0.55, y_fin - 0.1, y_fin + 0.65, cx, cz, sections=10, r_top=0.25)
    yield 'gold', cylinder_y(0.24, y_fin + 0.65, y_fin + 2.05, cx, cz, sections=10, r_top=0.06)


def _kailasa_monolithic_complex():
    """Elephant Gajapitha plinth, Main Vimana + 5 Parivara shrines, Sabha Mandapa, Nandi Mandapa, twin pillars & Gopuram!"""
    # 1. MONOLITHIC ELEPHANT-CARYATID PLINTH (Gajapitha, x = -6.0..+24.5, z = -12.8..+12.8, y = 0.0..7.6 m)
    yield 'basalt_dark', block(-6.2, 24.8, 0.0, 1.4, -13.0, 13.0)
    yield 'basalt', block(-5.6, 24.2, 1.4, 6.6, -12.4, 12.4)
    yield 'basalt_light', block(-6.0, 24.6, 6.6, PLINTH_TOP_Y, -12.8, 12.8)
    # 24 Sculpted Stone Elephants ringing the Gajapitha plinth carrying the temple mountain!
    for ex in np.linspace(-3.5, 22.0, 8):
        yield from _sculpted_elephant(float(ex), -12.6, 1.4, facing='-z', scale=1.18)
        yield from _sculpted_elephant(float(ex), 12.6, 1.4, facing='+z', scale=1.18)
    for ez in np.linspace(-9.2, 9.2, 5):
        yield from _sculpted_elephant(24.4, float(ez), 1.4, facing='+x', scale=1.18)
    for ez in (-9.0, -5.2, 5.2, 9.0):
        yield from _sculpted_elephant(-5.8, ez, 1.4, facing='-x', scale=1.18)

    # 2. MAIN 31 m PYRAMIDAL DRAVIDIAN VIMANA + 5 Subsidiary Parivara Corner Shrines atop the Gajapitha!
    yield from dravidian_vimana_tower(VIMANA_CX, 0.0, PLINTH_TOP_Y, 6.2, n_tiers=4, hollow=True)
    for px, pz in ((21.2, -9.2), (21.2, 9.2), (21.5, 0.0), (8.6, -9.8), (8.6, 9.8)):
        yield from dravidian_vimana_tower(px, pz, PLINTH_TOP_Y, 2.35, n_tiers=2, hollow=False)

    # 3. GRAND 16-PILLAR SABHA MANDAPA ASSEMBLY HALL (x = -5.2..+7.8, z = -7.8..+7.8, y = 7.6..15.2)
    y_m0 = PLINTH_TOP_Y
    y_m1 = y_m0 + 6.2
    # 16 Carved Rashtrakuta Monolithic Stone Pillars (4 x 4 grid)
    m_xs = np.linspace(-4.2, 6.8, 4)
    m_zs = np.linspace(-6.4, 6.4, 4)
    for mx in m_xs:
        for mz in m_zs:
            yield 'basalt_light', block(float(mx) - 0.58, float(mx) + 0.58, y_m0, y_m0 + 0.85, float(mz) - 0.58, float(mz) + 0.58)
            yield 'basalt', block(float(mx) - 0.42, float(mx) + 0.42, y_m0 + 0.85, y_m1 - 0.85, float(mz) - 0.42, float(mz) + 0.42)
            yield 'carving', block(float(mx) - 0.68, float(mx) + 0.68, y_m1 - 0.85, y_m1, float(mz) - 0.68, float(mz) + 0.68)
    # Sculpted Sabha Mandapa flat lotus roof with corner parapets & miniature flanking porches!
    yield 'basalt_light', block(-5.4, 8.2, y_m1, y_m1 + 0.95, -8.0, 8.0)
    yield 'carving', block(-5.8, 8.4, y_m1 + 0.95, y_m1 + 1.55, -8.3, 8.3)
    # Stepped twin staircases climbing from sunken courtyard floor (y=0) up onto Sabha Mandapa terrace (y=7.6)!
    for sz in (-1, 1):
        for s in range(14):
            ya = s * (PLINTH_TOP_Y / 14)
            za = sz * (8.2 + (14 - s) * 0.34)
            yield 'basalt_light', block(-7.6, -4.4, ya, ya + PLINTH_TOP_Y / 14, min(za, sz * 8.2), max(za, sz * 8.2))

    # 4. ROCK-CUT UPPER BRIDGE & TWO-STORY NANDI MANDAPA PAVILION (x = -15.5, z = 0.0)
    yield 'basalt_light', block(-11.8, -5.2, PLINTH_TOP_Y - 0.8, PLINTH_TOP_Y, -2.2, 2.2)
    yield 'carving', block(-11.8, -5.2, PLINTH_TOP_Y, PLINTH_TOP_Y + 0.85, -2.2, -1.75)
    yield 'carving', block(-11.8, -5.2, PLINTH_TOP_Y, PLINTH_TOP_Y + 0.85, 1.75, 2.2)
    # Nandi Mandapa lower solid plinth + upper open-pillared shrine pavilion housing sacred bull Nandi!
    nx = -15.5
    yield 'basalt_dark', block(nx - 4.0, nx + 4.0, 0.0, PLINTH_TOP_Y, -4.0, 4.0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            yield 'basalt_light', block(nx + sx * 3.1 - 0.45, nx + sx * 3.1 + 0.45, PLINTH_TOP_Y, PLINTH_TOP_Y + 5.2,
                                        sz * 3.1 - 0.45, sz * 3.1 + 0.45)
    # Sculpted stone Bull Nandi facing East (+X) toward Shiva's Garbhagriha!
    yield 'carving', block(nx - 1.6, nx + 1.6, PLINTH_TOP_Y, PLINTH_TOP_Y + 1.85, -1.0, 1.0)
    yield 'basalt_light', block(nx + 0.8, nx + 2.1, PLINTH_TOP_Y + 1.2, PLINTH_TOP_Y + 2.6, -0.65, 0.65)
    # Tiered Dravidian roof over Nandi Mandapa
    yield 'basalt', block(nx - 4.3, nx + 4.3, PLINTH_TOP_Y + 5.2, PLINTH_TOP_Y + 6.2, -4.3, 4.3)
    yield 'carving', block(nx - 3.0, nx + 3.0, PLINTH_TOP_Y + 6.2, PLINTH_TOP_Y + 7.6, -3.0, 3.0)
    yield 'basalt_light', cylinder_y(1.85, PLINTH_TOP_Y + 7.6, PLINTH_TOP_Y + 9.4, nx, 0.0, sections=8, r_top=0.45)

    # 5. TWIN 16-METRE MONOLITHIC VICTORY PILLARS (Dhvajastambhas) & Life-Size Courtyard Elephants!
    for sz in (-1, 1):
        pz = sz * 9.8
        yield 'basalt_dark', block(nx - 1.6, nx + 1.6, 0.0, 2.2, pz - 1.6, pz + 1.6)
        for seg in range(6):
            ya = 2.2 + seg * 2.0
            w = 1.05 - seg * 0.06
            yield 'basalt_light' if seg % 2 == 0 else 'carving', block(nx - w, nx + w, ya, ya + 2.0, pz - w, pz + w)
        yield 'carving', block(nx - 1.35, nx + 1.35, 14.2, 15.2, pz - 1.35, pz + 1.35)
        yield 'gold', cylinder_y(0.65, 15.2, 16.8, nx, pz, sections=8, r_top=0.14)  # golden trident finial
        # Life-size freestanding monolithic basalt courtyard elephant beside each victory pillar!
        yield from _sculpted_elephant(nx - 4.2, sz * 12.8, 0.0, facing='-x', scale=1.85)

    # 6. WESTERN TWO-STORY ROCK-CUT GOPURAM ENTRANCE GATEWAY (x = -26.5)
    gx = -26.5
    yield 'basalt', block(gx - 2.2, gx + 2.2, 0.0, 9.8, -21.5, -2.6)
    yield 'basalt', block(gx - 2.2, gx + 2.2, 0.0, 9.8, 2.6, 21.5)
    yield 'basalt_light', block(gx - 2.4, gx + 2.4, 6.4, 10.6, -3.2, 3.2)
    # Barrel-vaulted Dravidian sala roof crowning the West Gopuram gateway!
    yield 'carving', block(gx - 2.6, gx + 2.6, 10.6, 12.2, -5.8, 5.8)
    yield 'basalt_light', block(gx - 1.8, gx + 1.8, 12.2, 14.6, -5.2, 5.2)
    yield 'gold', block(gx - 0.25, gx + 0.25, 14.6, 15.4, -4.4, 4.4)
    # Rock-cut bridge linking West Gopuram upper gallery to Nandi Mandapa
    yield 'basalt_light', block(gx + 2.2, nx - 4.0, PLINTH_TOP_Y - 0.8, PLINTH_TOP_Y, -2.0, 2.0)


def _deccan_basalt_cliff_pit_and_cloisters():
    """Sheer U-shaped 31m Deccan basalt hillside pit excavated top-down with 2-story rock-cut perimeter cloisters!"""
    # Excavated basalt courtyard floor (x = -34..+46, z = -34..+34, y = -1.4..0.0)
    yield 'pit_floor', block(-34.0, 46.0, -1.4, 0.0, -34.0, 34.0)

    # Rock-cut perimeter cloister colonnades carved into the base of North (-Z), South (+Z), and East (+X) cliffs!
    # Floor y = 0..1.0, rock-cut pillars y = 1.0..5.2, entablature y = 5.2..6.2!
    for sz in (-1, 1):
        zc = sz * 21.4
        yield 'basalt_dark', block(-24.0, 32.0, 0.0, 0.9, min(zc, sz * 25.0), max(zc, sz * 25.0))
        for px in np.linspace(-22.0, 30.0, 14):
            yield 'basalt_light', block(float(px) - 0.42, float(px) + 0.42, 0.9, 5.6, zc - 0.42, zc + 0.42)
        yield 'basalt', block(-24.0, 32.0, 5.6, 6.6, min(zc - 0.5, sz * 25.0), max(zc + 0.5, sz * 25.0))
    for pz in np.linspace(-19.0, 19.0, 10):
        yield 'basalt_light', block(31.2, 32.1, 0.9, 5.6, float(pz) - 0.42, float(pz) + 0.42)
    yield 'basalt', block(31.0, 35.5, 5.6, 6.6, -22.0, 22.0)

    # Sheer Stratified Deccan Basalt Cliff Walls rising from y = 0 to y = 31 m on North, South, and East sides!
    # Slopes naturally downward toward the West (-X) hillside entry!
    strata = ('cliff_a', 'cliff_b', 'cliff_c', 'cliff_d', 'cliff_b', 'cliff_a')
    n_s = 46
    dy = CLIFF_TOP_Y / n_s
    for k in range(n_s):
        ya = k * dy
        yb = ya + dy
        x_west_lim = -27.5 + max(0.0, (ya - 13.0) * 1.15)
        z_inner = 21.8 if ya >= 6.5 else 25.0
        xs = np.linspace(x_west_lim, 45.5, 19)
        for sz in (-1, 1):
            for ix in range(18):
                xa, xb = float(xs[ix]), float(xs[ix + 1])
                if xb - xa < 0.4:
                    continue
                zin = sz * (z_inner + 0.25 * cos(ix * 0.9 + k * 0.30))
                zout = sz * (34.2 + 0.45 * sin(k * 0.35 + ix))
                za, zb = min(zin, zout), max(zin, zout)
                yield strata[(k + ix) % len(strata)], block(xa, xb, ya, yb, za, zb)

        x_inner = 31.8 if ya >= 6.5 else 35.2
        zs = np.linspace(-22.2, 22.2, 13)
        for iz in range(12):
            za, zb = float(zs[iz]), float(zs[iz + 1])
            xin = x_inner + 0.25 * sin(iz * 1.1 + k * 0.30)
            xout = 45.5 + 0.45 * cos(k * 0.30 + iz)
            yield strata[(k + iz + 1) % len(strata)], block(xin, xout, ya, yb, za, zb)


def members():
    """Yield watertight (role, Trimesh) Deccan basalt monolithic members of Kailasa Temple, Ellora."""
    yield from _kailasa_monolithic_complex()
    yield from _deccan_basalt_cliff_pit_and_cloisters()
