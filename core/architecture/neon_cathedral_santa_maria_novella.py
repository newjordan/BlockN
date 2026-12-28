"""Basilica of Santa Maria Novella, Florence (1279-1470) — Alberti's Polychrome Marble Volute Facade & Dominican Gothic Nave.

Leon Battista Alberti's revolutionary Renaissance facade harmonizing classical proportion with Florentine Gothic:
  - **Alberti's Iconic Green-and-White Polychrome Marble Facade (`1456-1470`)**:
    constructed in Carrara white marble (`marble_white`) and dark Prato green
    serpentine (`marble_green`) on strict `1:1` and `1:2` harmonic squares:
      1. **Giant Polychrome Marble S-Volute Scrolls** (the architectural
         invention that defined European church facades for the next 400 years!),
         bridging the wide lower aisle zone seamlessly to the upper temple front.
      2. **Classical Pedimented Temple Front** with bold horizontal inlaid
         attic frieze, central rose window, and carved golden Medici sun emblem
         in the triangular tympanum.
      3. **Florentine Gothic Pointed Marble Blind Arcades (`Avelli` tombs)**
         integrated harmoniously across the lower storey around Alberti's
         triumphal classical central doorway!
  - **Dominican Florentine Gothic Ribbed Nave (`5` bays)**: tall octagonal
    compound piers carrying broad striped green-and-white Florentine transverse
    arches, quadripartite ribbed vaults, and a luminous lancet East Choir
    (Ghirlandaio's *Cappella Tornabuoni*).
  - **Slender 69 m Florentine *Campanile* Bell Tower** with stacked Romanesque
    *bifora/trifora* arches and a steep terracotta pyramid spire!
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    clustered_pier,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pointed_arch_points,
    quadripartite_vault,
    rib_chain,
    rose_window,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up; Alberti Facade at z = -22.0, 5-bay Nave z = -20..+10, Campanile at x = -13.5, z = +10.0)
Y_FLOOR = 0.8
Z_FAC = -22.0
HALF_N = 6.2         # 12.4 m wide Florentine Dominican nave
AISLE_X = 12.4       # 24.8 m total facade width (Alberti's exact 1:1 harmonic square: 24.8 m wide x 24.8 m high!)
Y_ATTIC0 = 12.4      # Exact midpoint of Alberti's 1:1 square (`12.4 m`)
Y_ATTIC1 = 14.4      # Bold polychrome inlaid marble attic band (`y = 12.4..14.4`)
Y_PED0 = 21.8        # Classical triangular pediment base
Y_PED1 = 26.2        # Classical pediment apex
BAY_ZS = (-20.0, -14.0, -8.0, -2.0, 4.0, 10.0)
Y_ARCADE = 13.4
Y_VAULT_SPR = 16.5
Y_VAULT_CR = 23.0
Y_EAVE = 23.8
Y_RIDGE = 29.2


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="z"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.3, y_cr - y_spr), n_half=n_half)
    if axis == "z":
        return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]
    return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]


def _alberti_polychrome_volute_facade():
    """Leon Battista Alberti's 1470 Carrara-White & Prato-Green Marble Facade with Giant S-Volute Scrolls & Classical Pediment!"""
    # Florentine limestone piazza plinth & checkered marble nave floor
    yield "plinth", block(-19.0, 16.5, 0.0, Y_FLOOR, -26.0, 17.5)
    for ix in range(12):
        for iz in range(15):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-12.0 + ix * 2.0, -10.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -20.0 + iz * 2.0, -18.0 + iz * 2.0)

    # 1. LOWER STOREY (`y = 0.8..12.4 m`, `x = -12.4..+12.4 m`): Florentine Gothic *Avelli* Tomb Arcades + Alberti's Classical Portal!
    yield "marble_white", block(-AISLE_X, AISLE_X, Y_FLOOR, Y_ATTIC0, Z_FAC, Z_FAC + 1.8)
    # 4 Giant Prato-Green Corinthian Columns & Zebra-Striped Corner Piers organizing the lower storey!
    for cx_col in (-12.1, -3.4, 3.4, 12.1):
        if abs(cx_col) > 10.0:
            # Signature Florentine zebra-striped green-and-white square corner piers!
            for lvl in range(8):
                yl0 = Y_FLOOR + lvl * ((Y_ATTIC0 - Y_FLOOR) / 8.0)
                yl1 = Y_FLOOR + (lvl + 1) * ((Y_ATTIC0 - Y_FLOOR) / 8.0)
                yield "marble_green" if lvl % 2 == 0 else "marble_white", block(cx_col - 0.65, cx_col + 0.65, yl0, yl1, Z_FAC - 0.55, Z_FAC + 0.4)
        else:
            yield "marble_green", cylinder(0.42, Y_FLOOR + 0.6, Y_ATTIC0 - 1.1, cx_col, Z_FAC - 0.35, sections=12)
            yield "gold", frustum(0.42, 0.58, Y_ATTIC0 - 1.15, Y_ATTIC0 - 0.45, cx_col, Z_FAC - 0.35, sections=8)
    # Central Classical Triumphal Entrance Portal (`x = -2.8..+2.8`, deep coffered arch + dark oak doors)!
    yield "oak", block(-2.1, 2.1, Y_FLOOR, 7.6, Z_FAC - 0.12, Z_FAC + 0.45)
    pts_cp = [(-2.6 * cos(pi * j / 8.0), 7.4 + 2.6 * sin(pi * j / 8.0), Z_FAC - 0.25) for j in range(9)]
    yield from rib_chain(pts_cp, 0.45, 0.52, "marble_green", ref_normal=(0, 0, -1))
    # 6 Pointed Gothic Green-and-White Marble *Avelli* Tomb Niche Arcades flanking the central portal (`3` left, `3` right)!
    for ax in (-10.0, -7.8, -5.6, 5.6, 7.8, 10.0):
        yield "marble_green", block(ax - 0.85, ax + 0.85, Y_FLOOR + 0.2, Y_FLOOR + 1.4, Z_FAC - 0.32, Z_FAC + 0.05)
        pts_av = _arch_3d(ax - 0.9, ax + 0.9, 5.8, 8.6, Z_FAC - 0.25, n_half=4, axis="x")
        yield from rib_chain(pts_av, 0.22, 0.28, "marble_green", ref_normal=(0, 0, -1))
        # Inlaid geometric green marble rectangular panels above each Gothic tomb arcade
        yield "marble_green", block(ax - 0.72, ax + 0.72, 9.2, 11.2, Z_FAC - 0.16, Z_FAC + 0.05)
        yield "marble_white", block(ax - 0.45, ax + 0.45, 9.6, 10.8, Z_FAC - 0.22, Z_FAC - 0.08)

    # 2. ALBERTI'S BOLD HORIZONTAL POLYCHROME INLAID ATTIC BAND (`y = 12.4..14.4 m`) uniting old Gothic base & new Renaissance top!
    yield "marble_white", block(-AISLE_X - 0.35, AISLE_X + 0.35, Y_ATTIC0 - 0.3, Y_ATTIC1 + 0.3, Z_FAC - 0.6, Z_FAC + 1.8)
    for k in range(11):
        xk = -10.8 + k * 2.16
        # Alternating dark green marble inlaid squares & golden-rimmed Rucellai sail emblems along the attic band!
        yield "marble_green", block(xk - 0.72, xk + 0.72, Y_ATTIC0 + 0.25, Y_ATTIC1 - 0.25, Z_FAC - 0.70, Z_FAC - 0.50)
        yield "gold", frustum(0.36, 0.36, Y_ATTIC0 + 0.55, Y_ATTIC1 - 0.55, xk, Z_FAC - 0.72, sections=8)

    # 3. UPPER CLASSICAL TEMPLE FRONT (`x = -6.2..+6.2, y = 14.4..21.8 m`) WITH CENTRAL ROSE WINDOW & PILASTERS!
    yield "marble_white", block(-HALF_N, HALF_N, Y_ATTIC1, Y_PED0, Z_FAC, Z_FAC + 1.8)
    # 4 Green-Inlaid Classical Pilasters framing the upper temple front!
    for px in (-5.6, -2.8, 2.8, 5.6):
        yield "marble_green", block(px - 0.38, px + 0.38, Y_ATTIC1 + 0.1, Y_PED0 - 0.3, Z_FAC - 0.35, Z_FAC + 0.1)
        yield "gold", block(px - 0.46, px + 0.46, Y_PED0 - 0.55, Y_PED0 - 0.1, Z_FAC - 0.42, Z_FAC + 0.15)
    # Central Florentine Gothic Rose Window (`r = 2.25 m`, centered at `y = 18.1 m`) shining proud on the front marble face!
    yield from rose_window(
        0.0, 18.1, Z_FAC - 0.18, 2.25, n_spokes=12, depth=0.45, axis="z",
        role_tracery="marble_green", glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_violet"),
    )
    # Inlaid geometric green marble rectangular panels in the outer temple bays (`x = ±4.2`)
    for sx in (-1.0, 1.0):
        yield "marble_green", block(sx * 4.2 - 0.85, sx * 4.2 + 0.85, 15.6, 20.6, Z_FAC - 0.18, Z_FAC + 0.05)
        yield "marble_white", block(sx * 4.2 - 0.55, sx * 4.2 + 0.55, 16.2, 20.0, Z_FAC - 0.24, Z_FAC - 0.05)

    # 4. **ALBERTI'S REVOLUTIONARY GIANT POLYCHROME MARBLE S-VOLUTE SCROLLS** (`|x| = 6.2..12.4, y = 14.4..21.6 m`)!
    # Smoothly curving classical S-curve masonry scrolls inlaid with giant green-marble spiral circular medallions!
    for sx in (-1.0, 1.0):
        n_sc = 12
        pts_scroll = []
        for j in range(n_sc + 1):
            t = j / n_sc
            # Graceful cosine S-curve dropping from (6.2, 21.6) down to (12.2, 14.5)
            x_s = sx * (HALF_N + t * (AISLE_X - HALF_N - 0.15))
            y_s = Y_ATTIC1 + 0.2 + 0.5 * (Y_PED0 - Y_ATTIC1 - 0.2) * (1.0 + cos(pi * t))
            pts_scroll.append((x_s, y_s, Z_FAC + 0.6))
            if j < n_sc:
                t_n = (j + 1) / n_sc
                x_n = sx * (HALF_N + t_n * (AISLE_X - HALF_N - 0.15))
                y_n = Y_ATTIC1 + 0.2 + 0.5 * (Y_PED0 - Y_ATTIC1 - 0.2) * (1.0 + cos(pi * t_n))
                xa_b, xb_b = sorted((x_s, x_n))
                # Solid white marble scroll spandrel filling beneath the S-curve down to the attic cornice!
                yield "marble_white", block(xa_b, xb_b, Y_ATTIC1, min(y_s, y_n), Z_FAC + 0.05, Z_FAC + 1.4)
        # Bold dark Prato-green marble S-scroll cornice moulding tracing the outer edge of the giant volute!
        yield from rib_chain(pts_scroll, 0.52, 1.55, "marble_green", ref_normal=(0, 0, -1))
        # Iconic Large Inlaid Circular Prato-Green Spiral Scroll Medallion (`Volute Eye`) on each giant S-scroll!
        vx, vy = sx * 9.1, 16.6
        pts_eye = [(vx + 1.45 * cos(a * tau / 16.0), vy + 1.45 * sin(a * tau / 16.0), Z_FAC - 0.15) for a in range(16)]
        yield from rib_chain(pts_eye, 0.34, 0.30, "marble_green", closed=True, ref_normal=(0, 0, -1))
        yield "gold", frustum(0.52, 0.52, vy - 0.45, vy + 0.45, vx, Z_FAC - 0.18, sections=8)

    # 5. CLASSICAL TRIANGULAR PEDIMENT (`y = 21.8..26.4 m`) WITH GOLDEN RENAISSANCE SUN EMBLEM!
    yield "marble_white", block(-HALF_N - 0.6, HALF_N + 0.6, Y_PED0 - 0.3, Y_PED0 + 0.55, Z_FAC - 0.75, Z_FAC + 1.8)
    for k in range(7):
        t0, t1 = k / 7.0, (k + 1) / 7.0
        hw = (HALF_N + 0.2) * (1.0 - t0)
        if hw > 0.3:
            yield "marble_white", block(-hw, hw, Y_PED0 + 0.4 + t0 * (Y_PED1 - Y_PED0), Y_PED0 + 0.4 + t1 * (Y_PED1 - Y_PED0) + 0.2, Z_FAC, Z_FAC + 1.7)
    for sx in (-1.0, 1.0):
        pts_p = [(sx * (HALF_N + 0.6) * (1.0 - t), Y_PED0 + 0.3 + t * (Y_PED1 - Y_PED0 + 0.4), Z_FAC - 0.55) for t in np.linspace(0.0, 1.0, 7)]
        yield from rib_chain(pts_p, 0.48, 0.72, "marble_green")
    # Gleaming Golden Renaissance Sun Medallion in the center of the triangular pediment + bronze cross finial!
    yield "gold", frustum(1.05, 1.05, Y_PED0 + 1.5, Y_PED0 + 2.9, 0.0, Z_FAC - 0.18, sections=12)
    yield "gold", cylinder(0.11, Y_PED1 + 0.4, Y_PED1 + 2.8, 0.0, Z_FAC + 0.4, sections=6)
    yield "gold", block(-0.75, 0.75, Y_PED1 + 1.85, Y_PED1 + 2.12, Z_FAC + 0.28, Z_FAC + 0.52)


def _dominican_gothic_nave_and_campanile():
    """5-bay Florentine Dominican Gothic ribbed nave with striped green-white vault ribs + soaring 69 m Campanile Bell Tower!"""
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Tall slender Florentine Gothic compound piers (`y = 0.8..13.4 m`)
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.68, n_shafts=4, r_shaft=0.20,
                role_stone="travertine", role_shaft="marble_white", role_cap="carving",
            )
            yield "travertine", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, Y_ARCADE, Y_VAULT_SPR, z - 0.35, z + 0.35)
            yield "buttress", block(sx * (AISLE_X + 0.25) - 0.45, sx * (AISLE_X + 0.25) + 0.45, Y_FLOOR, 14.5, z - 0.55, z + 0.55)

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Signature Florentine Dominican Ribbed Vaults with dark Prato-green & white painted transverse & diagonal ribs!
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="marble_green" if ib % 2 == 0 else "carving", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.30, rib_h=0.36, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=False,
        )
        for sx in (-1.0, 1.0):
            # Broad Florentine striped green-and-white pointed arcade arches!
            pts_a = _arch_3d(za, zb, Y_ARCADE, Y_ARCADE + 3.4, sx * HALF_N, n_half=5, axis="z")
            for j in range(len(pts_a) - 1):
                yield from strut(pts_a[j], pts_a[j + 1], 0.68, 0.78, "marble_green" if j % 2 == 0 else "marble_white", ref_normal=(1, 0, 0))
            # Tuscan clerestory wall with circular Florentine oculus windows (`occhi`, y = 18.2..21.8 m)!
            yield "travertine", block(sx * HALF_N - 0.42, sx * HALF_N + 0.42, Y_ARCADE + 2.4, Y_EAVE, za + 0.3, zb - 0.3)
            yield "glass_gold" if ib % 2 == 0 else "glass_blue", frustum(1.25, 1.25, 18.4, 21.0, sx * HALF_N, zm, sections=10)
            # Side Aisle Vaults & Outer Wall with tall Florentine lancet windows
            xa_a, xb_a = sorted((sx * HALF_N, sx * AISLE_X))
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_ARCADE - 1.5, 14.5,
                role_rib="marble_green", role_web="vault", role_boss="gold",
                n_seg=4, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            ox = sx * AISLE_X
            yield "travertine", block(ox - 0.45, ox + 0.45, Y_FLOOR, 4.2, za + 0.4, zb - 0.4)
            yield from gothic_lancet_window(ox, 4.2, zm, zb - za - 1.4, 9.2, n_lancets=2, depth=0.38, axis="x", n_transoms=2, role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"))
            yield "travertine", block(ox - 0.45, ox + 0.45, 13.4, 15.2, za, zb)
            # Low-pitched Tuscan Terracotta Aisle & Nave Roofs!
            yield "terracotta", hexa(
                (sx * (HALF_N + 0.4), 17.5, za), (sx * (AISLE_X + 0.6), 14.8, za),
                (sx * (HALF_N + 0.4), 17.8, za), (sx * (AISLE_X + 0.6), 15.1, za),
                (sx * (HALF_N + 0.4), 17.5, zb), (sx * (AISLE_X + 0.6), 14.8, zb),
                (sx * (HALF_N + 0.4), 17.8, zb), (sx * (AISLE_X + 0.6), 15.1, zb),
            )
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.7) * (1.0 - t0), sx * (HALF_N + 0.7) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "terracotta", hexa(
                    (xa, ya, za), (xb, yb, za), (xa, ya + 0.26, za), (xb, yb + 0.26, za),
                    (xa, ya, zb), (xb, yb, zb), (xa, ya + 0.26, zb), (xb, yb + 0.26, zb),
                )
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.25, Y_EAVE + 0.58, zm - 0.16, zm + 0.16)

    # Short Nave-to-Alberti-Facade roof connector (`z = -21.8..-20.0`) & East Ghirlandaio Choir (`Cappella Tornabuoni`, `z = 10..15`)!
    ze = BAY_ZS[-1]
    yield "travertine", block(-AISLE_X, AISLE_X, Y_FLOOR, 15.2, ze - 0.4, ze + 0.6)
    yield "travertine", block(-HALF_N - 0.4, HALF_N + 0.4, 15.2, Y_EAVE, ze + 3.8, ze + 4.8)
    yield "travertine", block(-HALF_N - 0.4, -HALF_N + 0.4, Y_FLOOR, Y_EAVE, ze, ze + 4.8)
    yield "travertine", block(HALF_N - 0.4, HALF_N + 0.4, Y_FLOOR, Y_EAVE, ze, ze + 4.8)
    # Famous Triple-Lancet Ghirlandaio Choir Stained Glass Window (`Cappella Tornabuoni`)!
    yield from gothic_lancet_window(0.0, 4.0, ze + 4.4, 7.2, 16.5, n_lancets=3, depth=0.42, axis="z", n_transoms=4, role_tracery="carving", glass_roles=("glass_red", "glass_gold", "glass_blue"))
    yield "gold", block(-2.2, 2.2, Y_FLOOR + 0.14, Y_FLOOR + 1.5, ze + 1.2, ze + 2.6)
    for sx in (-1.0, 1.0):
        yield "terracotta", hexa(
            (sx * (HALF_N + 0.7), Y_EAVE, ze), (0.0, Y_RIDGE, ze), (sx * (HALF_N + 0.7), Y_EAVE + 0.26, ze), (0.0, Y_RIDGE + 0.26, ze),
            (sx * (HALF_N + 0.7), Y_EAVE, ze + 4.8), (0.0, Y_RIDGE, ze + 4.8), (sx * (HALF_N + 0.7), Y_EAVE + 0.26, ze + 4.8), (0.0, Y_RIDGE + 0.26, ze + 4.8),
        )

    # **SLENDER 69 m FLORENTINE ROMANESQUE-GOTHIC CAMPANILE BELL TOWER** (`x = -13.2, z = +10.8`)!
    cx_t, cz_t = -13.2, 10.8
    tw = 3.2
    yield "travertine", block(cx_t - tw, cx_t + tw, Y_FLOOR, 51.0, cz_t - tw, cz_t + tw)
    for sy in (22.0, 32.0, 41.5, 50.6):
        yield "marble_green", block(cx_t - tw - 0.25, cx_t + tw + 0.25, sy, sy + 0.5, cz_t - tw - 0.25, cz_t + tw + 0.25)
    # Stacked Romanesque bifora & trifora arched belfry openings on all 4 faces!
    for face in range(4):
        def _camp_face():
            for yw, n_op in ((33.5, 2), (43.0, 3)):
                for k in range(n_op):
                    off = (k - 0.5 * (n_op - 1)) * 1.45
                    yield "slate", block(off - 0.42, off + 0.42, yw, yw + 5.6, tw - 0.05, tw + 0.16)
                    yield "marble_white", cylinder(0.09, yw, yw + 5.2, off + 0.55 if k < n_op - 1 else off - 0.55, tw + 0.18, sections=6)
        for role, m in rot_y(_camp_face(), face * 0.5 * pi):
            m.vertices[:, 0] += cx_t
            m.vertices[:, 2] += cz_t
            yield role, m
    # Steep Terracotta Florentine Pyramid Spire (`y = 51.0..66.5 m`) + 4 Corner Gables + Golden Cross (`69.2 m`)!
    yield "terracotta", frustum(tw * 1.25, 0.14, 51.0, 66.5, cx_t, cz_t, sections=4, phase=pi / 4.0)
    yield "gold", cylinder(0.10, 66.3, 69.2, cx_t, cz_t, sections=6)
    yield "gold", block(cx_t - 0.85, cx_t + 0.85, 67.8, 68.1, cz_t - 0.12, cz_t + 0.12)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Basilica of Santa Maria Novella."""
    yield from _alberti_polychrome_volute_facade()
    yield from _dominican_gothic_nave_and_campanile()
