"""Siena Cathedral (Duomo di Siena) — Zebra-Striped Polychrome Facade, Hexagonal Dome & Campanile (1215-1382).

Tuscan Romanesque-Gothic masterpiece famed for its alternating horizontal white
Carrara and dark green-black Prato marble (*bicromia*) striping inside and out:
  - Giovanni Pisano's triple-gabled West Facade with three deeply-splayed
    round-arched portals, central rose window framed by marble niches, golden
    mosaic gable tympana, and twin pinnacled corner turrets.
  - Three-aisled vaulted nave with zebra-striped clustered piers, papal bust
    cornice medallions, starry azure-and-gold vaults, and inlaid marble pavement.
  - Rare **Hexagonal Crossing** crowned by a 12-sided arcaded marble drum,
    ribbed ovoid lead cupola with starry gilded interior, and marble lantern.
  - Iconic 64 m **Zebra-Striped Campanile** whose belfry openings widen upward
    progressively from 1-light (*monofora*) to 6-light (*esaphora*) per face.
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pinnacle,
    pointed_arch_points,
    quadripartite_vault,
    regular_ring_block,
    rib_chain,
    rose_window,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; West facade at z=-18, hexagonal crossing at z=+10)
BAY_ZS = (-18.0, -12.0, -6.0, 0.0, 6.0)
CROSS_Z = 12.0
HALF_N = 6.2
AISLE_X = 12.2
Y_FLOOR = 0.8
Y_ARCADE = 11.4
Y_VAULT_SPR = 17.8
Y_VAULT_CR = 23.6
Y_NAVE_EAVE = 24.4
Y_NAVE_RIDGE = 30.8
Y_DOME_BASE = 24.0
Y_DOME_SPRING = 32.8
Y_DOME_TOP = 44.2

CAMP_X = 16.4
CAMP_Z = 10.0
CAMP_HW = 3.8
CAMP_TOP = 55.5


def _striped_wall(x0, x1, y0, y1, z0, z1, course_h=0.68):
    """Alternating horizontal white Carrara & dark Prato green-black marble masonry courses."""
    y = y0
    idx = int(round(y0 / course_h))
    while y < y1 - 1e-4:
        yn = min(y + course_h, y1)
        role = "marble_white" if idx % 3 != 0 else "floor_dark"
        yield role, block(x0, x1, y, yn, z0, z1)
        y = yn
        idx += 1


def _striped_pier(x, z, y0, y1, r=0.82):
    """Siena's unmistakable zebra-striped banded cylindrical/clustered nave pier!"""
    yield "marble_white", frustum(r * 1.25, r * 1.15, y0, y0 + 0.8, x, z, sections=8, phase=pi / 8.0)
    y = y0 + 0.8
    idx = 0
    step = 0.62
    while y < y1 - 0.95:
        yn = min(y + step, y1 - 0.9)
        role = "marble_white" if idx % 2 == 0 else "floor_dark"
        yield role, cylinder(r, y, yn, x, z, sections=12)
        y = yn
        idx += 1
    # Foliated marble capital & square abacus
    yield "carving", frustum(r * 1.02, r * 1.38, y1 - 0.92, y1 - 0.18, x, z, sections=8, phase=pi / 8.0)
    yield "marble_white", block(x - r * 1.22, x + r * 1.22, y1 - 0.20, y1 + 0.12, z - r * 1.22, z + r * 1.22)


def _west_triple_gable_facade():
    """Giovanni Pisano's polychrome triple-gabled West Facade with round portals, rose window & gold mosaic gables!"""
    zf = BAY_ZS[0]
    # Broad stepped marble parvis & cathedral podium
    yield "plinth", block(-AISLE_X - 3.0, CAMP_X + CAMP_HW + 2.6, 0.0, 0.40, zf - 5.5, CROSS_Z + 12.0)
    yield "marble_white", block(-AISLE_X - 2.2, CAMP_X + CAMP_HW + 2.0, 0.40, Y_FLOOR, zf - 4.2, CROSS_Z + 11.2)
    # Inlaid geometric marble floor across nave & crossing
    for ix in range(10):
        for iz in range(12):
            role = "marble_white" if (ix + iz) % 2 == 0 else "marble_pink" if (ix + iz) % 3 == 0 else "floor_dark"
            yield role, block(-12.0 + ix * 2.4, -9.6 + ix * 2.4, Y_FLOOR, Y_FLOOR + 0.12, -17.5 + iz * 3.1, -14.4 + iz * 3.1)

    # Four monumental facade buttress piers crowned by soaring octagonal Gothic pinnacled turrets!
    for idx_p, bx in enumerate((-AISLE_X - 0.6, -HALF_N - 0.3, HALF_N + 0.3, AISLE_X + 0.6)):
        is_outer = idx_p in (0, 3)
        h_top = 24.5 if is_outer else 29.8
        yield from _striped_wall(bx - 1.05, bx + 1.05, Y_FLOOR, h_top, zf - 1.85, zf + 0.85, course_h=0.72)
        yield from pinnacle(bx, zf - 0.75, h_top, shaft_h=3.2, spire_h=5.2, width=1.45 if is_outer else 1.28, role_stone="marble_white", role_trim="marble_pink")

    # Three Deeply-Splayed Romanesque-Gothic Round Portals crowned by Steep Carved Pediment Gables!
    portal_specs = [
        (-9.4, 3.6, 8.8),   # Left aisle portal
        (0.0, 5.2, 10.8),   # Central main portal
        (9.4, 3.6, 8.8),    # Right aisle portal
    ]
    for px, p_span, p_top in portal_specs:
        # Concentric semicircular Tuscan archivolts (alternating white & green-black marble!)
        for ring in range(4):
            r_rad = 0.5 * p_span - ring * 0.36
            z_r = zf - 1.7 + ring * 0.48
            y_spr = p_top - r_rad - 1.2
            pts = [(px + r_rad * cos(pi * j / 12.0), y_spr + r_rad * sin(pi * j / 12.0), z_r) for j in range(13)]
            yield from rib_chain(pts, 0.38, 0.48, "marble_white" if ring % 2 == 0 else "floor_dark", ref_normal=(0, 0, 1))
            # Jamb colonnettes flanking doorway
            for sx in (-1.0, 1.0):
                yield "marble_pink" if ring % 2 else "marble_white", cylinder(0.18, Y_FLOOR, y_spr, px + sx * r_rad, z_r, sections=8)
        # Solid zebra-striped facade backing spandrel behind & flanking each portal up to cornice (y = 14.0)
        hw_d = 0.5 * p_span - 1.45
        b_hw = 5.4 if px == 0.0 else 2.9
        yield from _striped_wall(px - b_hw, px - hw_d, Y_FLOOR, 13.8, zf - 0.55, zf + 0.55, course_h=0.68)
        yield from _striped_wall(px + hw_d, px + b_hw, Y_FLOOR, 13.8, zf - 0.55, zf + 0.55, course_h=0.68)
        yield from _striped_wall(px - hw_d, px + hw_d, p_top - 1.5, 13.8, zf - 0.55, zf + 0.55, course_h=0.68)
        # Bronze portal doors & gilded mosaic lunette tympanum
        yield "bronze", block(px - hw_d, px + hw_d, Y_FLOOR, p_top - 3.0, zf + 0.1, zf + 0.45)
        yield "gold", block(px - hw_d, px + hw_d, p_top - 3.0, p_top - 1.4, zf + 0.05, zf + 0.40)
        # Steep sculpted triangular gablet crowning each portal (signature Pisano motif!)
        yield from rib_chain(
            [(px - p_span * 0.62, p_top - 1.6, zf - 1.95), (px, p_top + 2.8, zf - 1.95), (px + p_span * 0.62, p_top - 1.6, zf - 1.95)],
            0.34, 0.45, "marble_white", ref_normal=(0, 0, 1),
        )
        yield "gold", hexa(
            (px - p_span * 0.46, p_top - 1.2, zf - 1.7), (px + p_span * 0.46, p_top - 1.2, zf - 1.7),
            (px - 0.12, p_top + 2.1, zf - 1.7), (px + 0.12, p_top + 2.1, zf - 1.7),
            (px - p_span * 0.46, p_top - 1.2, zf - 1.4), (px + p_span * 0.46, p_top - 1.2, zf - 1.4),
            (px - 0.12, p_top + 2.1, zf - 1.4), (px + 0.12, p_top + 2.1, zf - 1.4),
        )

    # Horizontal carved sculpture gallery cornice at y = 14.2 (separating lower Pisano zone from upper mosaic gables!)
    yield "marble_white", block(-AISLE_X - 1.4, AISLE_X + 1.4, 13.8, 14.6, zf - 2.2, zf + 0.9)
    yield "marble_pink", block(-AISLE_X - 1.0, AISLE_X + 1.0, 14.6, 15.6, zf - 1.2, zf + 0.8)

    # Upper Central Zone: Monumental Siena Rose Window (r = 3.85 m centered at y = 21.6) framed by carved marble niches!
    rose_cy = 21.6
    rose_r = 3.85
    # Square niche-framed marble surround around the circular rose
    for k in range(24):
        a0, a1 = k * tau / 24.0, (k + 1) * tau / 24.0
        x0, y0 = rose_r * cos(a0), rose_cy + rose_r * sin(a0)
        x1, y1 = rose_r * cos(a1), rose_cy + rose_r * sin(a1)
        ox0 = max(-5.6, min(5.6, (rose_r + 2.4) * cos(a0)))
        oy0 = max(15.6, min(28.0, rose_cy + (rose_r + 2.4) * sin(a0)))
        ox1 = max(-5.6, min(5.6, (rose_r + 2.4) * cos(a1)))
        oy1 = max(15.6, min(28.0, rose_cy + (rose_r + 2.4) * sin(a1)))
        if abs(ox0 - x0) + abs(oy0 - y0) > 0.08 and abs(ox1 - x1) + abs(oy1 - y1) > 0.08:
            yield "marble_white" if k % 2 == 0 else "marble_pink", hexa(
                (x0, y0, zf - 0.9), (ox0, oy0, zf - 0.9),
                (x1, y1, zf - 0.9), (ox1, oy1, zf - 0.9),
                (x0, y0, zf + 0.7), (ox0, oy0, zf + 0.7),
                (x1, y1, zf + 0.7), (ox1, oy1, zf + 0.7),
            )
    yield from rose_window(
        0.0, rose_cy, zf - 0.15, radius=rose_r, depth=0.58, axis="z", n_spokes=12,
        glass_roles=("glass_gold", "glass_blue", "glass_red", "glass_emerald"),
    )
    # Solid white-and-pink marble spandrel corners around the circular rose (filling out to x = ±5.8, y = 15.6..28.2)
    for sx in (-1.0, 1.0):
        yield "marble_white", block(sx * 4.4 if sx > 0 else -5.9, 5.9 if sx > 0 else -4.4, 15.6, 28.0, zf - 0.5, zf + 0.55)
    yield "marble_white", block(-5.9, 5.9, 15.6, 17.8, zf - 0.5, zf + 0.55)
    yield "marble_white", block(-5.9, 5.9, 25.4, 28.2, zf - 0.5, zf + 0.55)
    # Side aisle upper striped walls flanking the rose
    for sx in (-1.0, 1.0):
        xa, xb = (HALF_N + 0.7, AISLE_X - 0.4) if sx > 0 else (-AISLE_X + 0.4, -HALF_N - 0.7)
        yield from _striped_wall(xa, xb, 14.6, 20.6, zf - 0.8, zf + 0.7, course_h=0.72)

    # THREE SOARING GOLDEN-MOSAIC TRIANGULAR FACADE GABLES (The crowning icon of Siena!)
    gable_specs = [
        (-9.4, 2.7, 20.6, 26.8),   # Left aisle golden mosaic gable
        (0.0, 5.8, 28.0, 36.2),    # Central towering Coronation-of-the-Virgin mosaic gable!
        (9.4, 2.7, 20.6, 26.8),    # Right aisle golden mosaic gable
    ]
    for gx, g_hw, gy0, gy1 in gable_specs:
        # Golden mosaic tympanum field with azure star accent
        for j in range(6):
            t0, t1 = j / 6.0, (j + 1) / 6.0
            w0 = g_hw * (1.0 - t0)
            w1 = max(0.18, g_hw * (1.0 - t1))
            ya, yb = gy0 + t0 * (gy1 - gy0), gy0 + t1 * (gy1 - gy0)
            yield "gold" if j != 2 else "paint_blue", hexa(
                (gx - w0, ya, zf - 0.85), (gx + w0, ya, zf - 0.85),
                (gx - w1, yb, zf - 0.85), (gx + w1, yb, zf - 0.85),
                (gx - w0, ya, zf + 0.55), (gx + w0, ya, zf + 0.55),
                (gx - w1, yb, zf + 0.55), (gx + w1, yb, zf + 0.55),
            )
        # Sculpted white marble crocketed raking gable coping & crowning statue finial!
        yield from rib_chain(
            [(gx - g_hw - 0.25, gy0, zf - 1.05), (gx, gy1 + 0.4, zf - 1.05), (gx + g_hw + 0.25, gy0, zf - 1.05)],
            0.46, 0.65, "marble_white", ref_normal=(0, 0, 1),
        )
        yield "gold", frustum(0.32, 0.08, gy1 + 0.3, gy1 + 2.4, gx, zf - 0.9, sections=8)


def _zebra_striped_nave():
    """Three-aisled zebra-striped nave with banded piers, papal-bust frieze, starry azure vaults & terracotta roof."""
    for z in BAY_ZS:
        for sx in (-1.0, 1.0):
            # Zebra-striped main nave arcade pier
            yield from _striped_pier(sx * HALF_N, z, Y_FLOOR + 0.12, Y_ARCADE, r=0.80)
            # Outer aisle buttress pilaster
            yield from _striped_wall(
                sx * (AISLE_X + 0.1) - 0.55, sx * (AISLE_X + 0.1) + 0.55,
                Y_FLOOR, 15.8, z - 0.55, z + 0.55, course_h=0.72,
            )

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Starry azure & gold high quadripartite nave vault!
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="gold", role_web="paint_blue", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.26, rib_h=0.32, web_t=0.18,
            include_transverse=(ib == 0, True), include_ridge=False,
        )
        for sx in (-1.0, 1.0):
            # Zebra-banded semicircular nave arcade arch (alternating white & dark marble voussoirs!)
            r_a = 0.5 * (zb - za)
            pts_a = [(sx * HALF_N, Y_ARCADE + r_a * sin(pi * j / 10.0), zm - r_a * cos(pi * j / 10.0)) for j in range(11)]
            for j in range(10):
                yield from strut(pts_a[j], pts_a[j + 1], 0.62, 0.74, "marble_white" if j % 2 == 0 else "floor_dark", ref_normal=(1, 0, 0))
            # Striped spandrel wall & Siena's famous Terracotta Papal Bust Cornice Frieze (y = 14.8..16.2)!
            yield from _striped_wall(sx * HALF_N - 0.35, sx * HALF_N + 0.35, Y_ARCADE + 2.6, 16.0, za + 0.4, zb - 0.4, course_h=0.68)
            yield "marble_white", block(sx * HALF_N - 0.52, sx * HALF_N + 0.52, 15.8, 16.3, za + 0.3, zb - 0.3)
            for kb in range(5):
                bz = za + 0.8 + kb * 1.1
                yield "carving", frustum(0.24, 0.20, 15.1, 15.75, sx * (HALF_N - 0.44), bz, sections=6)
            # Clerestory Gothic lancet stained-glass bay (y = 16.3..22.8)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.15), 16.3, zm, 4.4, 6.4, n_lancets=3, depth=0.38, axis="x",
                n_transoms=2, glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield from _striped_wall(sx * HALF_N - 0.35, sx * HALF_N + 0.35, 22.6, Y_NAVE_EAVE, za + 0.4, zb - 0.4, course_h=0.68)
            # Side aisle vault, striped exterior aisle wall & terracotta lean-to roof
            xa_a, xb_a = (HALF_N, AISLE_X) if sx > 0 else (-AISLE_X, -HALF_N)
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_ARCADE, Y_ARCADE + 3.2,
                role_rib="gold", role_web="paint_blue", role_boss="gold",
                n_seg=6, n_courses=4, rib_w=0.18, rib_h=0.22, web_t=0.15,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            yield from _striped_wall(sx * AISLE_X - 0.38, sx * AISLE_X + 0.38, Y_FLOOR, 15.6, za + 0.45, zb - 0.45, course_h=0.72)
            yield "terracotta", hexa(
                (sx * (HALF_N + 0.4), 17.6, za), (sx * (AISLE_X + 0.5), 15.2, za),
                (sx * (HALF_N + 0.4), 17.9, za), (sx * (AISLE_X + 0.5), 15.5, za),
                (sx * (HALF_N + 0.4), 17.6, zb), (sx * (AISLE_X + 0.5), 15.2, zb),
                (sx * (HALF_N + 0.4), 17.9, zb), (sx * (AISLE_X + 0.5), 15.5, zb),
            )
            # Pitched Tuscan terracotta nave roof
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa = sx * (HALF_N + 0.65) * (1.0 - t0)
                xb = sx * (HALF_N + 0.65) * (1.0 - t1)
                ya = Y_NAVE_EAVE + t0 * (Y_NAVE_RIDGE - Y_NAVE_EAVE)
                yb = Y_NAVE_EAVE + t1 * (Y_NAVE_RIDGE - Y_NAVE_EAVE)
                yield "terracotta", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                )


def _hexagonal_crossing_and_dome():
    """Rare Hexagonal Crossing piers, 12-sided arcaded striped drum, ribbed lead cupola & gilded lantern!"""
    cz = CROSS_Z
    r_hex = 9.2
    # 6 Colossal Zebra-Striped Hexagonal Crossing Piers supporting the irregular 6-sided crossing!
    for k in range(6):
        ang = k * pi / 3.0 + pi / 6.0
        px, pz = r_hex * cos(ang), cz + r_hex * sin(ang)
        yield from _striped_pier(px, pz, Y_FLOOR + 0.12, Y_DOME_BASE, r=1.18)

    # 6 Monumental Crossing Arches & Hexagonal-to-Dodecagonal Transition Ring!
    for k in range(6):
        a0 = k * pi / 3.0 + pi / 6.0
        a1 = (k + 1) * pi / 3.0 + pi / 6.0
        p0 = (r_hex * cos(a0), cz + r_hex * sin(a0))
        p1 = (r_hex * cos(a1), cz + r_hex * sin(a1))
        pts = [
            (p0[0] + t * (p1[0] - p0[0]), 16.5 + 6.8 * sin(pi * t), p0[1] + t * (p1[1] - p0[1]))
            for t in np.linspace(0.0, 1.0, 9)
        ]
        yield from rib_chain(pts, 1.15, 1.35, "marble_white")

    # 12-Sided Striped Marble Drum with Upper Open Colonnette Loggia Gallery (y = 24.0..32.8 m)!
    r_drum = 8.4
    for k in range(12):
        a0 = k * tau / 12.0
        a1 = (k + 1) * tau / 12.0
        am = 0.5 * (a0 + a1)
        # Striped lower drum band (y = 24.0..28.2)
        for ic in range(6):
            ya = Y_DOME_BASE + ic * 0.70
            yield "marble_white" if ic % 2 == 0 else "floor_dark", regular_ring_block(r_drum - 0.95, r_drum, ya, ya + 0.70, a0, a1, cx=0.0, cz=cz)
        # Open exterior & interior arcaded drum loggia (y = 28.2..32.4) with glowing clerestory windows!
        yield "marble_white", regular_ring_block(r_drum - 0.9, r_drum - 0.25, 28.2, 32.4, a0, a0 + 0.12, cx=0.0, cz=cz)
        yield "glass_gold" if k % 2 == 0 else "glass_blue", regular_ring_block(r_drum - 0.65, r_drum - 0.45, 28.4, 32.0, a0 + 0.12, a1 - 0.04, cx=0.0, cz=cz)
        # Slender exterior marble loggia colonnettes wrapping the drum
        for sub in (0.25, 0.75):
            ac = a0 + sub * (a1 - a0)
            yield "marble_white", cylinder(0.14, 28.2, 32.2, (r_drum + 0.15) * cos(ac), cz + (r_drum + 0.15) * sin(ac), sections=8)
        yield "marble_white", regular_ring_block(r_drum - 1.0, r_drum + 0.55, 32.2, Y_DOME_SPRING + 0.2, a0, a1, cx=0.0, cz=cz)

    # Ribbed Lead-Clad Ovoid Cupola with Starry Blue & Gold Coffered Interior (y = 32.8..44.2 m)!
    n_r = 9
    for k in range(12):
        a0 = k * tau / 12.0
        a1 = (k + 1) * tau / 12.0
        for ir in range(n_r):
            t0, t1 = ir / n_r, (ir + 1) / n_r
            # Ovoid dome curve from r=8.2 to oculus r=2.0
            r0 = 2.0 + 6.2 * cos(0.5 * pi * t0)
            r1 = 2.0 + 6.2 * cos(0.5 * pi * t1)
            y0 = Y_DOME_SPRING + (Y_DOME_TOP - Y_DOME_SPRING) * sin(0.5 * pi * t0)
            y1 = Y_DOME_SPRING + (Y_DOME_TOP - Y_DOME_SPRING) * sin(0.5 * pi * t1)
            c0, s0 = cos(a0), sin(a0)
            c1, s1 = cos(a1), sin(a1)
            # Outer lead dome cladding
            yield "lead", hexa(
                ((r0 - 0.35) * c0, y0, cz + (r0 - 0.35) * s0), (r0 * c0, y0, cz + r0 * s0),
                ((r1 - 0.35) * c0, y1, cz + (r1 - 0.35) * s0), (r1 * c0, y1, cz + r1 * s0),
                ((r0 - 0.35) * c1, y0, cz + (r0 - 0.35) * s1), (r0 * c1, y0, cz + r0 * s1),
                ((r1 - 0.35) * c1, y1, cz + (r1 - 0.35) * s1), (r1 * c1, y1, cz + r1 * s1),
            )
            # Inner starry blue & gold dome shell
            ri0, ri1 = r0 - 0.85, r1 - 0.85
            yield "paint_blue" if ir % 2 == 0 else "gold", hexa(
                ((ri0 - 0.25) * c0, y0, cz + (ri0 - 0.25) * s0), (ri0 * c0, y0, cz + ri0 * s0),
                ((ri1 - 0.25) * c0, y1, cz + (ri1 - 0.25) * s0), (ri1 * c0, y1, cz + ri1 * s0),
                ((ri0 - 0.25) * c1, y0, cz + (ri0 - 0.25) * s1), (ri0 * c1, y0, cz + ri0 * s1),
                ((ri1 - 0.25) * c1, y1, cz + (ri1 - 0.25) * s1), (ri1 * c1, y1, cz + ri1 * s1),
            )
        # Exterior white marble dome rib & interior gold rib
        rib_ext = [((2.1 + 6.35 * cos(0.5 * pi * t)) * cos(a0), Y_DOME_SPRING + (Y_DOME_TOP - Y_DOME_SPRING) * sin(0.5 * pi * t), cz + (2.1 + 6.35 * cos(0.5 * pi * t)) * sin(a0)) for t in np.linspace(0.0, 1.0, 10)]
        yield from rib_chain(rib_ext, 0.34, 0.32, "marble_white")

    # Classical Marble Lantern & Gilded Orb crowning Siena's Hexagonal Dome (y = 44.2..52.8 m)!
    yield "marble_white", frustum(2.45, 2.35, Y_DOME_TOP - 0.2, Y_DOME_TOP + 1.0, 0.0, cz, sections=12)
    for k in range(8):
        a = k * tau / 8.0
        yield "marble_white", cylinder(0.18, Y_DOME_TOP + 1.0, Y_DOME_TOP + 5.2, 2.0 * cos(a), cz + 2.0 * sin(a), sections=8)
    yield "glass_gold", frustum(1.75, 1.75, Y_DOME_TOP + 1.2, Y_DOME_TOP + 4.8, 0.0, cz, sections=8)
    yield "marble_white", frustum(2.35, 0.25, Y_DOME_TOP + 5.2, Y_DOME_TOP + 7.4, 0.0, cz, sections=8)
    yield "gold", frustum(0.45, 0.45, Y_DOME_TOP + 7.4, Y_DOME_TOP + 8.3, 0.0, cz, sections=10)
    yield "gold", cylinder(0.08, Y_DOME_TOP + 8.2, Y_DOME_TOP + 9.6, 0.0, cz, sections=6)

    # Short Eastern Choir & Transept Wings enclosing the Hexagonal Crossing
    yield from _striped_wall(-11.5, 11.5, Y_FLOOR, 23.0, cz + r_hex + 0.5, cz + r_hex + 1.5, course_h=0.72)
    yield "terracotta", block(-11.8, 11.8, 23.0, 24.0, cz + r_hex - 2.0, cz + r_hex + 1.8)
    for sx in (-1.0, 1.0):
        yield from _striped_wall(sx * 12.2 - 0.5, sx * 12.2 + 0.5, Y_FLOOR, 23.0, cz - 5.5, cz + r_hex + 0.5, course_h=0.72)


def _zebra_campanile():
    """Siena's iconic 64 m Zebra-Striped Campanile with windows widening upward from 1-light to 6-light per face!"""
    cx, cz = CAMP_X, CAMP_Z
    hw = CAMP_HW
    # Solid zebra-striped base up to y = 16.5 m
    yield from _striped_wall(cx - hw, cx + hw, Y_FLOOR, 16.5, cz - hw, cz + hw, course_h=0.68)

    # 6 Stacked Belfry Storeys (y = 16.5 to 54.9 m, each 6.4 m tall) with n = 1, 2, 3, 4, 5, 6 arched openings per face!
    for lvl in range(6):
        n_open = lvl + 1
        y0 = 16.5 + lvl * 6.4
        y1 = y0 + 6.4
        # Moulded white marble cornice stringcourse between every storey
        yield "marble_white", block(cx - hw - 0.28, cx + hw + 0.28, y0 - 0.20, y0 + 0.25, cz - hw - 0.28, cz + hw + 0.28)
        # 4 corner piers of this storey (striped white & dark marble!)
        pier_w = max(0.75, 2.15 - lvl * 0.24)
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                xa = cx + sx * (hw - pier_w * 0.5) - pier_w * 0.5
                xb = xa + pier_w
                za = cz + sz * (hw - pier_w * 0.5) - pier_w * 0.5
                zb = za + pier_w
                yield from _striped_wall(xa, xb, y0 + 0.25, y1 - 0.20, za, zb, course_h=0.66)
        # Spandrel lintels & progressive n-light mullioned arcade openings on all 4 faces!
        win_span = 2.0 * (hw - pier_w)
        for face in range(4):
            ang = face * 0.5 * pi

            def _camp_face():
                # Local Z = +hw face spanning X in [-hw+pier_w, +hw-pier_w]
                yield from _striped_wall(-0.5 * win_span, 0.5 * win_span, y0 + 0.25, y0 + 1.5, hw - 0.72, hw, course_h=0.62)
                yield from _striped_wall(-0.5 * win_span, 0.5 * win_span, y1 - 1.3, y1 - 0.2, hw - 0.72, hw, course_h=0.55)
                # Dark recessed belfry shadow chamber behind mullions
                yield "slate", block(-0.5 * win_span + 0.1, 0.5 * win_span - 0.1, y0 + 1.5, y1 - 1.3, hw - 0.95, hw - 0.55)
                # (n_open - 1) slender marble colonnettes dividing the n_open arched lights!
                if n_open > 1:
                    step_x = win_span / n_open
                    for m in range(1, n_open):
                        mx = -0.5 * win_span + m * step_x
                        yield "marble_white", cylinder(0.11, y0 + 1.5, y1 - 1.3, mx, hw - 0.30, sections=8)
                # Small round arcade arches crowning each opening
                step_x = win_span / n_open
                for m in range(n_open):
                    mx = -0.5 * win_span + (m + 0.5) * step_x
                    r_a = min(0.45 * step_x, 0.65)
                    pts = [(mx + r_a * cos(pi * j / 6.0), y1 - 1.9 + r_a * sin(pi * j / 6.0), hw - 0.22) for j in range(7)]
                    yield from rib_chain(pts, 0.16, 0.28, "marble_white", ref_normal=(0, 0, 1))

            for role, m in rot_y(_camp_face(), ang):
                m.vertices += np.array([cx, 0.0, cz])
                yield role, m

    # Crowning Campanile Cornice, 4 Corner Pyramid Turrets & Central Octagonal Pyramid Spire (y = 54.9..65.5 m!)
    y_top = 16.5 + 6 * 6.4  # 54.9 m
    yield "marble_white", block(cx - hw - 0.45, cx + hw + 0.45, y_top - 0.2, y_top + 0.7, cz - hw - 0.45, cz + hw + 0.45)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            yield "marble_white", frustum(1.05, 0.12, y_top + 0.65, y_top + 4.8, cx + sx * (hw - 0.6), cz + sz * (hw - 0.6), sections=4, phase=pi / 4.0)
    yield "marble_white", frustum(hw * 0.92, 0.15, y_top + 0.65, y_top + 9.4, cx, cz, sections=8, phase=pi / 8.0)
    yield "gold", frustum(0.32, 0.08, y_top + 9.3, y_top + 11.2, cx, cz, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Duomo di Siena."""
    yield from _west_triple_gable_facade()
    yield from _zebra_striped_nave()
    yield from _hexagonal_crossing_and_dome()
    yield from _zebra_campanile()
