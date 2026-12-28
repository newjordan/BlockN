"""Duomo di Milano (Milan Cathedral) — Candoglia Marble Spire Forest, Five-Aisled Nave & Madonnina Tiburio (1386-1813).

Italy's grandest Flamboyant Gothic marble cathedral in pale pink-white Candoglia marble:
  - Colossal five-aisled stepped pyramidal hall-church section (central nave +
    double stepped side aisles) with giant octagonal piers crowned by sculpted
    tabernacle statue-niche capitals.
  - Walkable terraced white-marble roof galleries bristling with a dense forest
    of 60+ crocketed Flamboyant marble spires (*guglie*), openwork double-tier
    flying buttresses, and lacy roof balustrades.
  - Iconic broad stepped triangular West Facade with five portals, six buttress
    spires, and Flamboyant traceried windows.
  - Octagonal two-tier crossing **Tiburio** lantern with 8 perimeter spires and
    Francesco Croce's soaring filigree **Guglia Maggiore** crowned by the
    gleaming golden **Madonnina**.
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
    pointed_arch_y,
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; West facade at z = -18, 5 nave bays + crossing at z = +12 + apse)
BAY_ZS = (-18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0)
CROSS_Z = 12.0
HALF_N = 8.2        # Central nave half-width (16.4 m)
AISLE1_X = 15.6     # Inner aisle pier line
AISLE2_X = 22.8     # Outer aisle wall line (45.6 m wide five-aisled cathedral!)

Y_FLOOR = 0.8
Y_OUT_VAULT = 19.6
Y_IN_VAULT = 28.4
Y_NAVE_SPR = 29.0
Y_NAVE_CR = 39.6
Y_NAVE_ROOF = 40.6
Y_NAVE_APEX = 46.8
Y_TIB_TOP = 55.2
Y_MADONNINA = 78.5


def _tabernacle_pier(x, z, y0, y_cap, r=1.05):
    """Milan Duomo's signature octagonal Candoglia marble pier crowned by an 8-statue Gothic tabernacle capital!"""
    yield "marble_white", frustum(r * 1.28, r * 1.18, y0, y0 + 1.4, x, z, sections=8, phase=pi / 8.0)
    yield "marble_pink", frustum(r, r * 0.96, y0 + 1.4, y_cap - 4.2, x, z, sections=8, phase=pi / 8.0)
    # 8 attached vertical marble fillets along pier arrises
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        yield "marble_white", cylinder(0.14, y0 + 1.3, y_cap - 4.0, x + r * cos(a), z + r * sin(a), sections=6)
    # Iconic Giant Milanese Tabernacle Capital Ring (8 miniature gothic statue niches + gilt statues!)
    yt0 = y_cap - 4.2
    yield "marble_white", frustum(r * 1.15, r * 1.25, yt0, yt0 + 0.55, x, z, sections=8, phase=pi / 8.0)
    for k in range(8):
        a = k * tau / 8.0
        nx, nz = x + (r + 0.16) * cos(a), z + (r + 0.16) * sin(a)
        yield "gold" if k % 2 == 0 else "marble_white", cylinder(0.16, yt0 + 0.55, yt0 + 2.8, nx, nz, sections=6)
        yield "carving", frustum(0.26, 0.06, yt0 + 2.8, yt0 + 3.9, nx, nz, sections=6)
    yield "marble_white", frustum(r * 1.22, r * 1.32, y_cap - 0.45, y_cap + 0.15, x, z, sections=8, phase=pi / 8.0)


def _marble_spire(x, z, y0, shaft_h=3.2, spire_h=6.8, w=0.95):
    """Slender Flamboyant Candoglia marble spire (*guglia*) with crockets & crowning marble saint statue!"""
    yield from pinnacle(
        x, z, y0, shaft_h=shaft_h, spire_h=spire_h, width=w,
        role_stone="marble_pink", role_trim="marble_white",
    )
    # Standing marble saint statue atop every single Milan spire!
    ys = y0 + shaft_h + spire_h
    yield "marble_white", cylinder(w * 0.16, ys, ys + 1.45, x, z, sections=6)


def _podium_and_five_aisles():
    """Stepped marble piazza podium, five-aisled pier forest, vaulted aisles, high vaults & walkable marble terraces."""
    # Broad stepped marble plinth & inlaid geometric marble nave floor
    yield "plinth", block(-AISLE2_X - 3.0, AISLE2_X + 3.0, 0.0, 0.40, BAY_ZS[0] - 4.0, BAY_ZS[-1] + 10.0)
    yield "marble_white", block(-AISLE2_X - 2.2, AISLE2_X + 2.2, 0.40, Y_FLOOR, BAY_ZS[0] - 3.0, BAY_ZS[-1] + 9.0)
    for ix in range(14):
        for iz in range(12):
            role = "marble_white" if (ix + iz) % 2 == 0 else "marble_pink" if (ix + iz) % 3 else "floor_dark"
            yield role, block(-21.0 + ix * 3.0, -18.0 + ix * 3.0, Y_FLOOR, Y_FLOOR + 0.12, -18.0 + iz * 3.0, -15.0 + iz * 3.0)

    # Five-aisled pier grid & bristling forest of exterior & terrace marble spires!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Central nave giant tabernacle piers (at x = ±HALF_N)
            yield from _tabernacle_pier(sx * HALF_N, z, Y_FLOOR + 0.12, Y_NAVE_SPR, r=1.08)
            # Inner aisle tall tabernacle piers (at x = ±AISLE1_X)
            yield from _tabernacle_pier(sx * AISLE1_X, z, Y_FLOOR + 0.12, Y_IN_VAULT - 2.8, r=0.86)
            # Massive stepped outer Candoglia marble buttress piers (at x = ±AISLE2_X)
            bx = sx * (AISLE2_X + 0.75)
            yield "marble_pink", block(bx - 1.25, bx + 1.25, Y_FLOOR, Y_OUT_VAULT + 2.4, z - 0.85, z + 0.85)
            yield "marble_white", block(bx - 1.38, bx + 1.38, Y_OUT_VAULT + 2.0, Y_OUT_VAULT + 2.6, z - 0.96, z + 0.96)
            # FOREST OF MARBLE SPIRES (*GUGLIE*) — three stepped tiers of spires per bay line on EACH side!!
            # Tier 1: Outer aisle buttress spire (rising from y = 22.0 to 33.5 m!)
            yield from _marble_spire(bx, z, Y_OUT_VAULT + 2.5, shaft_h=3.2, spire_h=6.8, w=1.05)
            # Tier 2: Inner aisle terrace intermediate spire (rising from y = 30.8 to 42.0 m!)
            ix_s = sx * AISLE1_X
            yield "marble_pink", block(ix_s - 0.82, ix_s + 0.82, Y_IN_VAULT, Y_IN_VAULT + 3.2, z - 0.72, z + 0.72)
            yield from _marble_spire(ix_s, z, Y_IN_VAULT + 3.1, shaft_h=3.0, spire_h=6.4, w=0.95)
            # Tier 3: High nave clerestory cornice spire (rising from y = 41.2 to 51.5 m!)
            nx_s = sx * (HALF_N + 0.35)
            yield "marble_pink", block(nx_s - 0.72, nx_s + 0.72, Y_NAVE_ROOF - 1.0, Y_NAVE_ROOF + 1.6, z - 0.65, z + 0.65)
            yield from _marble_spire(nx_s, z, Y_NAVE_ROOF + 1.5, shaft_h=2.8, spire_h=6.0, w=0.88)

            # Openwork Double-Tier Flamboyant Marble Flying Buttresses leaping across both stepped aisles!
            # Outer flyer (AISLE2 -> AISLE1)
            pts_f1 = [
                (bx - sx * 0.8 + t * (ix_s - (bx - sx * 0.8)), 22.2 + t * (29.2 - 22.2) + 1.6 * sin(pi * t), z)
                for t in np.linspace(0.0, 1.0, 8)
            ]
            yield from rib_chain(pts_f1, 0.55, 0.72, "marble_white", ref_normal=(0, 0, 1))
            # Inner flyer (AISLE1 -> NAVE CLERESTORY)
            pts_f2 = [
                (ix_s - sx * 0.5 + t * (nx_s - (ix_s - sx * 0.5)), 31.2 + t * (39.4 - 31.2) + 1.6 * sin(pi * t), z)
                for t in np.linspace(0.0, 1.0, 8)
            ]
            yield from rib_chain(pts_f2, 0.55, 0.72, "marble_white", ref_normal=(0, 0, 1))
            # Lacy marble cresting along top of each flyer!
            for p_c in pts_f2[1:-1:2]:
                yield "marble_white", frustum(0.20, 0.05, p_c[1] + 0.35, p_c[1] + 1.35, p_c[0], z, sections=4)

    # Vaulted Five-Aisled Bays, Walkable Stepped Marble Roof Terraces & Clerestory Windows!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        is_crossing = (ib == 4)  # Crossing bay centered at z = 9..15? Wait: BAY_ZS[4]=6, [5]=12 -> Crossing is bays around z=12!

        # Central Nave High Ribbed Vault (skip crossing bay directly under octagonal Tiburio lantern!)
        if ib != 4:
            yield from quadripartite_vault(
                -HALF_N, HALF_N, za, zb, Y_NAVE_SPR, Y_NAVE_CR,
                role_rib="marble_white", role_web="vault", role_boss="gold",
                n_seg=8, n_courses=5, rib_w=0.30, rib_h=0.36, web_t=0.22,
                include_transverse=(ib == 0, True), include_ridge=True,
            )
            # Walkable Stepped Pale-Pink Candoglia Marble Nave Roof Terraces (NO dark slate!)
            for sx in (-1.0, 1.0):
                for jc in range(5):
                    t0, t1 = jc / 5.0, (jc + 1) / 5.0
                    xa = sx * (HALF_N + 0.6) * (1.0 - t0)
                    xb = sx * (HALF_N + 0.6) * (1.0 - t1)
                    ya = Y_NAVE_ROOF + t0 * (Y_NAVE_APEX - Y_NAVE_ROOF)
                    yb = Y_NAVE_ROOF + t1 * (Y_NAVE_APEX - Y_NAVE_ROOF)
                    yield "marble_white" if jc % 2 == 0 else "marble_pink", hexa(
                        (xa, ya, za), (xb, yb, za),
                        (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                        (xa, ya, zb), (xb, yb, zb),
                        (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                    )
                # Lacy Flamboyant Marble Cresting Balustrade along roof terrace edge
                yield "marble_white", block(sx * (HALF_N + 0.45) - 0.14, sx * (HALF_N + 0.45) + 0.14, Y_NAVE_ROOF, Y_NAVE_ROOF + 1.45, za + 0.6, zb - 0.6)

        for sx in (-1.0, 1.0):
            # Inner Aisle Vault (y = 22..28.4) + Inner Marble Roof Terrace + Small Stepped Clerestory Window
            xa_i, xb_i = (HALF_N, AISLE1_X) if sx > 0 else (-AISLE1_X, -HALF_N)
            yield from quadripartite_vault(
                xa_i, xb_i, za, zb, 22.8, Y_IN_VAULT,
                role_rib="marble_white", role_web="vault", role_boss="carving",
                n_seg=6, n_courses=4, rib_w=0.22, rib_h=0.28, web_t=0.18,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            # Walkable white marble terrace roof over inner aisle
            yield "marble_pink", hexa(
                (sx * HALF_N, Y_IN_VAULT + 2.6, za), (sx * AISLE1_X, Y_IN_VAULT + 0.5, za),
                (sx * HALF_N, Y_IN_VAULT + 2.9, za), (sx * AISLE1_X, Y_IN_VAULT + 0.8, za),
                (sx * HALF_N, Y_IN_VAULT + 2.6, zb), (sx * AISLE1_X, Y_IN_VAULT + 0.5, zb),
                (sx * HALF_N, Y_IN_VAULT + 2.9, zb), (sx * AISLE1_X, Y_IN_VAULT + 0.8, zb),
            )
            # High Nave Clerestory 3-light stained-glass bay (y = 31.4..39.0)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.2), 31.4, zm, 4.8, 7.6, n_lancets=3, depth=0.40, axis="x",
                n_transoms=3, glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "marble_pink", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, 38.8, Y_NAVE_ROOF + 0.4, za + 0.5, zb - 0.5)

            # Outer Aisle Vault (y = 14..19.6) + Outer Marble Roof Terrace + Tall Flamboyant Outer Wall Window!
            xa_o, xb_o = (AISLE1_X, AISLE2_X) if sx > 0 else (-AISLE2_X, -AISLE1_X)
            yield from quadripartite_vault(
                xa_o, xb_o, za, zb, 14.4, Y_OUT_VAULT,
                role_rib="marble_white", role_web="vault", role_boss="carving",
                n_seg=6, n_courses=4, rib_w=0.20, rib_h=0.26, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            yield "marble_pink", hexa(
                (sx * AISLE1_X, Y_OUT_VAULT + 2.8, za), (sx * AISLE2_X, Y_OUT_VAULT + 0.8, za),
                (sx * AISLE1_X, Y_OUT_VAULT + 3.1, za), (sx * AISLE2_X, Y_OUT_VAULT + 1.1, za),
                (sx * AISLE1_X, Y_OUT_VAULT + 2.8, zb), (sx * AISLE2_X, Y_OUT_VAULT + 0.8, zb),
                (sx * AISLE1_X, Y_OUT_VAULT + 3.1, zb), (sx * AISLE2_X, Y_OUT_VAULT + 1.1, zb),
            )
            # Mid-tier stained-glass window between inner & outer aisle roofs (y = 22.8..28.2)
            yield from gothic_lancet_window(
                sx * (AISLE1_X + 0.2), 22.8, zm, 4.6, 5.4, n_lancets=3, depth=0.38, axis="x",
                n_transoms=2, glass_roles=("glass_gold", "glass_blue", "glass_red"),
            )
            # Tall Flamboyant Outer Wall Window (y = 4.2..18.4 m!)
            ox = sx * AISLE2_X
            yield "marble_pink", block(ox - 0.4, ox + 0.4, Y_FLOOR, 4.2, za + 0.6, zb - 0.6)
            yield "marble_pink", block(ox - 0.4, ox + 0.4, 18.2, Y_OUT_VAULT + 1.6, za + 0.6, zb - 0.6)
            yield "marble_white", block(ox - 0.55, ox + 0.55, Y_OUT_VAULT + 1.3, Y_OUT_VAULT + 2.2, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(
                ox, 4.2, zm, 4.5, 13.8, n_lancets=3, depth=0.42, axis="x", n_transoms=5,
                glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )


def _stepped_marble_west_facade():
    """Milan Duomo's unmistakable broad stepped triangular Candoglia marble West Facade with 6 spires & 5 portals."""
    zf = BAY_ZS[0]
    # Stepped triangular silhouette height y(x) climbing linearly from 21.8 m at x=±23.2 to 47.4 m at x=0!
    def _fac_top(x_abs):
        return 47.4 - (47.4 - 21.6) * min(x_abs / (AISLE2_X + 0.6), 1.0)

    # 6 Colossal Vertical Buttress Piers dividing the 5 facade bays & crowned by soaring marble spires!
    pier_xs = (-AISLE2_X, -AISLE1_X, -HALF_N, HALF_N, AISLE1_X, AISLE2_X)
    for px in pier_xs:
        ht = _fac_top(abs(px))
        yield "marble_pink", block(px - 1.15, px + 1.15, Y_FLOOR, ht + 1.2, zf - 1.85, zf + 0.8)
        yield "marble_white", block(px - 1.28, px + 1.28, ht + 0.8, ht + 1.4, zf - 1.98, zf + 0.85)
        yield from _marble_spire(px, zf - 0.9, ht + 1.4, shaft_h=3.6, spire_h=7.4, w=1.18)

    # Five bays: bronze portals below, Renaissance/Gothic pedimented windows, tall upper Flamboyant tracery & lacy raking gable!
    bays = [
        (-AISLE2_X, -AISLE1_X),
        (-AISLE1_X, -HALF_N),
        (-HALF_N, HALF_N),
        (HALF_N, AISLE1_X),
        (AISLE1_X, AISLE2_X),
    ]
    for ib, (xa, xb) in enumerate(bays):
        xm = 0.5 * (xa + xb)
        bw = xb - xa - 2.3
        # Solid lower marble facade wall flanking bronze portal
        p_w = 4.2 if ib == 2 else 2.8
        p_h = 8.4 if ib == 2 else 6.2
        yield "marble_pink", block(xa + 1.1, xm - p_w * 0.5, Y_FLOOR, p_h + 1.2, zf - 0.8, zf + 0.6)
        yield "marble_pink", block(xm + p_w * 0.5, xb - 1.1, Y_FLOOR, p_h + 1.2, zf - 0.8, zf + 0.6)
        # Sculpted Bronze Cathedral Doors & classical pediment hood
        yield "bronze", block(xm - p_w * 0.48, xm + p_w * 0.48, Y_FLOOR, p_h, zf - 0.3, zf + 0.3)
        yield "marble_white", block(xm - p_w * 0.65, xm + p_w * 0.65, p_h, p_h + 1.15, zf - 1.2, zf + 0.6)
        # Middle storey marble masonry + tall Flamboyant Gothic stained-glass facade window!
        win_h = 15.5 if ib == 2 else 11.2 if ib in (1, 3) else 7.6
        y_w0 = p_h + 2.4
        yield "marble_pink", block(xa + 1.1, xb - 1.1, p_h + 1.1, y_w0, zf - 0.8, zf + 0.6)
        yield from gothic_lancet_window(
            xm, y_w0, zf - 0.15, min(bw * 0.78, 7.6), win_h,
            n_lancets=5 if ib == 2 else 3, depth=0.52, axis="z",
            n_transoms=5 if ib == 2 else 3,
            glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_violet"),
        )
        # Upper triangular stepped marble gable spandrel & lacy marble cornice coping!
        y_w1 = y_w0 + win_h
        for j in range(4):
            u0 = xa + 1.0 + j * ((xb - xa - 2.0) / 4.0)
            u1 = u0 + (xb - xa - 2.0) / 4.0
            t_y0, t_y1 = _fac_top(abs(u0)), _fac_top(abs(u1))
            if min(t_y0, t_y1) > y_w1 + 0.2:
                yield "marble_pink", hexa(
                    (u0, y_w1 - 0.3, zf - 0.85), (u1, y_w1 - 0.3, zf - 0.85),
                    (u0, t_y0, zf - 0.85), (u1, t_y1, zf - 0.85),
                    (u0, y_w1 - 0.3, zf + 0.65), (u1, y_w1 - 0.3, zf + 0.65),
                    (u0, t_y0, zf + 0.65), (u1, t_y1, zf + 0.65),
                )
            # Lacy raking marble gable cresting pinnacle along roofline!
            yield "marble_white", frustum(0.35, 0.08, 0.5 * (t_y0 + t_y1), 0.5 * (t_y0 + t_y1) + 2.4, 0.5 * (u0 + u1), zf - 0.45, sections=4)

    # Central Apex Facade Spire at (0, 47.4, zf)!
    yield from _marble_spire(0.0, zf - 0.5, 47.4, shaft_h=2.8, spire_h=6.2, w=1.10)


def _octagonal_tiburio_and_madonnina():
    """Octagonal Crossing Tiburio Lantern, 8 perimeter spires, filigree Guglia Maggiore & Golden Madonnina (78.5 m!)."""
    cz = 9.0  # Center of crossing bay (BAY_ZS[4]=6 to BAY_ZS[5]=12 -> center z = 9.0!)
    r_tib = 7.6
    y_t0 = 38.5
    y_t1 = Y_TIB_TOP  # 55.2 m

    # 8-sided Marble Tiburio Lantern Drum with 8 corner turret spires & 8 tall Flamboyant windows!
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        am = 0.5 * (a0 + a1)
        x0, z0 = r_tib * cos(a0), cz + r_tib * sin(a0)
        x1, z1 = r_tib * cos(a1), cz + r_tib * sin(a1)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        # Corner Tiburio pier + soaring perimeter spire!
        bx, bz = (r_tib + 0.65) * cos(a0), cz + (r_tib + 0.65) * sin(a0)
        yield "marble_pink", frustum(1.05, 0.92, y_t0 - 1.5, y_t1, bx, bz, sections=8, phase=pi / 8.0)
        yield from _marble_spire(bx, bz, y_t1, shaft_h=3.2, spire_h=6.6, w=0.92)
        # Flying marble buttress strut bracing the central Guglia Maggiore spire from each Tiburio corner!
        yield from strut(
            (bx * 0.96, y_t1 - 0.5, bz),
            (3.1 * cos(a0), y_t1 + 6.4, cz + 3.1 * sin(a0)),
            0.42,
            0.55,
            "marble_white",
        )

        # Tiburio faceted lantern wall & 3-light stained-glass window
        def _tib_face():
            yield "marble_pink", block(-fw * 0.52, fw * 0.52, y_t0, y_t0 + 2.6, -0.55, 0.55)
            yield from gothic_lancet_window(
                0.0, y_t0 + 2.6, 0.0, fw * 0.80, 11.4, n_lancets=3, depth=0.45, axis="z",
                n_transoms=4, glass_roles=("glass_gold", "glass_blue", "glass_red"),
            )
            yield "marble_pink", block(-fw * 0.52, fw * 0.52, y_t1 - 2.4, y_t1, -0.55, 0.55)
            yield "marble_white", block(-fw * 0.56, fw * 0.56, y_t1 - 0.4, y_t1 + 0.45, -0.72, 0.72)

        for role, m in rot_y(_tib_face(), am - 0.5 * pi):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m

        # Octagonal Star Vault capping the Tiburio interior at y = 53.6
        yield from rib_chain(
            [(r_tib * (1.0 - t) * cos(a0), y_t1 - 5.2 + 3.8 * sin(0.5 * pi * t), cz + r_tib * (1.0 - t) * sin(a0)) for t in np.linspace(0.0, 1.0, 6)],
            0.24, 0.30, "marble_white",
        )

    # Stepped octagonal marble Tiburio roof & Francesco Croce's Filigree 'Guglia Maggiore' (y = 55.2 to 74.8 m)!
    yield "marble_white", frustum(r_tib + 0.2, 3.4, y_t1 - 0.2, y_t1 + 3.8, 0.0, cz, sections=8, phase=pi / 8.0)
    # Openwork octagonal spiral-staircase Great Spire Drum (y = 59.0 to 67.5 m)
    y_g0, y_g1 = y_t1 + 3.8, y_t1 + 12.2
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        yield "marble_white", cylinder(0.26, y_g0, y_g1, 2.75 * cos(a), cz + 2.75 * sin(a), sections=8)
        yield from pinnacle(3.05 * cos(a), cz + 3.05 * sin(a), y_g1 - 0.2, shaft_h=1.2, spire_h=2.8, width=0.52, role_stone="marble_pink", role_trim="marble_white")
    yield "marble_white", frustum(3.15, 2.85, y_g1 - 0.3, y_g1 + 0.5, 0.0, cz, sections=8, phase=pi / 8.0)
    # Crocketed Needle Spire ascending to 75.0 m!
    y_sp0, y_sp1 = y_g1 + 0.5, 74.8
    yield "marble_pink", frustum(2.45, 0.28, y_sp0, y_sp1, 0.0, cz, sections=8, phase=pi / 8.0)
    for ci in range(8):
        t = (ci + 0.5) / 8.5
        cy = y_sp0 + 0.4 + t * (y_sp1 - y_sp0 - 0.8)
        cr = 2.45 * (1 - t) + 0.28 * t
        for k in range(8):
            a = k * tau / 8.0 + pi / 8.0
            yield "marble_white", block((cr + 0.14) * cos(a) - 0.14, (cr + 0.14) * cos(a) + 0.14, cy - 0.12, cy + 0.18, cz + (cr + 0.14) * sin(a) - 0.14, cz + (cr + 0.14) * sin(a) + 0.14)

    # THE GLEAMING GOLDEN 'MADONNINA' STATUE crowning Milan Cathedral at y = 74.8..79.2 m!
    yield "gold", frustum(0.65, 0.42, y_sp1 - 0.1, y_sp1 + 0.9, 0.0, cz, sections=8)
    yield "gold", frustum(0.45, 0.30, y_sp1 + 0.9, y_sp1 + 3.2, 0.0, cz, sections=10)
    yield "gold", frustum(0.28, 0.18, y_sp1 + 3.2, y_sp1 + 4.1, 0.0, cz, sections=10)
    # Outstretched golden arms & halo
    yield "gold", block(-0.92, 0.92, y_sp1 + 2.35, y_sp1 + 2.65, cz - 0.18, cz + 0.18)

    # Polygonal Flamboyant East Apse behind z = BAY_ZS[-1] (z = 18.0) with 3 colossal Flamboyant choir windows!
    z_apse = BAY_ZS[-1]
    angs = np.linspace(-0.5 * pi, 0.5 * pi, 6)
    r_ap = HALF_N + 0.2
    for k in range(5):
        a0, a1 = angs[k], angs[k + 1]
        am = 0.5 * (a0 + a1)
        x0, z0 = r_ap * sin(a0), z_apse + r_ap * cos(a0)
        x1, z1 = r_ap * sin(a1), z_apse + r_ap * cos(a1)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        if 0 < k < 5:
            bx, bz = (r_ap + 0.9) * sin(a0), z_apse + (r_ap + 0.9) * cos(a0)
            yield "marble_pink", frustum(0.95, 0.82, Y_FLOOR, Y_NAVE_ROOF + 1.0, bx, bz, sections=6)
            yield from _marble_spire(bx, bz, Y_NAVE_ROOF + 1.0, shaft_h=2.8, spire_h=6.2, w=0.90)

        def _apse_wall():
            yield "marble_pink", block(-fw * 0.52, fw * 0.52, Y_FLOOR, 5.2, -0.45, 0.45)
            yield from gothic_lancet_window(
                0.0, 5.2, 0.0, fw * 0.80, 31.0, n_lancets=3, depth=0.48, axis="z", n_transoms=8,
                glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_violet"),
            )
            yield "marble_pink", block(-fw * 0.52, fw * 0.52, 36.2, Y_NAVE_ROOF + 0.8, -0.45, 0.45)

        for role, m in rot_y(_apse_wall(), -am):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m
        # Conical marble roof over apse
        yield "marble_white", hexa(
            (0.2 * sin(a0), Y_NAVE_APEX, z_apse + 0.2 * cos(a0)),
            ((r_ap + 0.5) * sin(a0), Y_NAVE_ROOF + 0.6, z_apse + (r_ap + 0.5) * cos(a0)),
            (0.2 * sin(a0), Y_NAVE_APEX + 0.3, z_apse + 0.2 * cos(a0)),
            ((r_ap + 0.5) * sin(a0), Y_NAVE_ROOF + 0.9, z_apse + (r_ap + 0.5) * cos(a0)),
            (0.2 * sin(a1), Y_NAVE_APEX, z_apse + 0.2 * cos(a1)),
            ((r_ap + 0.5) * sin(a1), Y_NAVE_ROOF + 0.6, z_apse + (r_ap + 0.5) * cos(a1)),
            (0.2 * sin(a1), Y_NAVE_APEX + 0.3, z_apse + 0.2 * cos(a1)),
            ((r_ap + 0.5) * sin(a1), Y_NAVE_ROOF + 0.9, z_apse + (r_ap + 0.5) * cos(a1)),
        )


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Duomo di Milano."""
    yield from _podium_and_five_aisles()
    yield from _stepped_marble_west_facade()
    yield from _octagonal_tiburio_and_madonnina()
