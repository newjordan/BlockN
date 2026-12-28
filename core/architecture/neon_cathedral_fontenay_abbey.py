"""Abbey of Fontenay, Burgundy (1139-1147) — Cistercian Pointed Barrel-Vaulted Abbey Church, Cloister, Chapter House & Forge.

Oldest preserved Cistercian monastery in the world (UNESCO World Heritage), built under St. Bernard of Clairvaux:
  - **Austere Pure-Geometry Cistercian Abbey Church**: zero stone bell towers
    (per St. Bernard's 1157 Rule), crowned only by a modest timber roof fleche.
  - **Continuous Pointed Barrel Vault (`Voute en Berceau Brise`)** with heavy
    transverse stone diaphragm arches over the 7-bay Burgundian limestone nave.
  - **Transverse Pointed Barrel-Vaulted Side Aisles**: Fontenay's famous
    structural innovation — perpendicular side-aisle barrel vaults acting as
    continuous internal stone buttresses neutralizing central vault thrust!
  - **Flat Square Bernardine East Sanctuary** illuminated by Fontenay's iconic
    double-triad of six round-arched windows (`3` lower + `3` upper Trinity lights).
  - **Complete Monastic Ensemble**: Romanesque twin-column Cloister Quadrangle
    around a lush herb garth, vaulted Chapter House (`Salle Capitulaire`),
    Monks' Dormitory with chestnut timber roof, and the medieval **Hydraulic
    Iron Forge** beside a flowing mill-race stream with wooden waterwheel!
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    pointed_arch_points,
    quadripartite_vault,
    rib_chain,
    strut,
)

# Primary coordinates (metres, Y-up):
# - Abbey Church runs West (z = -24) -> Flat Square East Sanctuary (z = +16)
# - Romanesque Cloister Quadrangle sits South (+X = +11..+31, z = -16..+4)
# - Chapter House & Dormitory wing extends East of Cloister (x = +11..+31, z = +4..+14)
# - Hydraulic Forge & Mill-Race Stream sit South of Cloister (x = +11..+31, z = -22..-17)
Y_FLOOR = 0.8
BAY_ZS = (-22.0, -17.0, -12.0, -7.0, -2.0, 3.0, 8.0)  # 6 pure Cistercian nave bays!
HALF_N = 4.6         # 9.2 m clear Cistercian nave span
AISLE_X = 9.8        # Outer church aisle wall
Y_ARCADE = 8.4
Y_VAULT_SPR = 10.6
Y_VAULT_CR = 16.8
Y_EAVE = 17.6
Y_RIDGE = 23.2


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="x"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.3, y_cr - y_spr), n_half=n_half)
    if axis == "x":
        return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]
    return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]


def _cistercian_abbey_church():
    """7-bay Burgundian limestone Abbey Church: pointed barrel vault, transverse aisle barrel vaults & Bernardine East Sanctuary!"""
    # Terraced Burgundian golden-ochre limestone valley plinth embracing the entire monastery
    yield "plinth", block(-14.5, 34.5, 0.0, Y_FLOOR, -26.5, 20.5)
    # Warm pale Cistercian limestone flagstone church floor
    for ix in range(10):
        for iz in range(18):
            role = "floor_light" if (ix + iz) % 2 == 0 else "travertine"
            yield role, block(-9.8 + ix * 1.96, -7.84 + ix * 1.96, Y_FLOOR, Y_FLOOR + 0.12, -22.0 + iz * 2.0, -20.0 + iz * 2.0)

    # 1. CRUCIFORM CISTERCIAN PIERS & TRANSVERSE DIAPHRAGM ARCHES (`BAY_ZS`)!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Austere cruciform Burgundian limestone pier with engaged half-columns & flat waterleaf capitals!
            px = sx * HALF_N
            yield "travertine", block(px - 0.65, px + 0.65, Y_FLOOR + 0.12, Y_ARCADE, z - 0.65, z + 0.65)
            yield "limestone", cylinder(0.30, Y_FLOOR + 0.2, Y_VAULT_SPR, px - sx * 0.62, z, sections=10)
            yield "carving", block(px - 0.85, px + 0.85, Y_ARCADE - 0.35, Y_ARCADE + 0.08, z - 0.85, z + 0.85)
            yield "carving", block(px - sx * 0.62 - 0.42, px - sx * 0.62 + 0.42, Y_VAULT_SPR - 0.35, Y_VAULT_SPR + 0.1, z - 0.42, z + 0.42)
            # Outer aisle masonry pilaster buttress (no flying buttresses — transverse aisle vaults absorb all thrust!)
            yield "buttress", block(sx * (AISLE_X + 0.25) - 0.45, sx * (AISLE_X + 0.25) + 0.45, Y_FLOOR, 12.2, z - 0.55, z + 0.55)
            # Transverse stone diaphragm wall separating the perpendicular side-aisle barrel vaults!
            x_a0, x_a1 = sorted((sx * (HALF_N + 0.55), sx * (AISLE_X - 0.35)))
            yield "travertine", block(x_a0, x_a1, Y_ARCADE, 12.6, z - 0.32, z + 0.32)
        # Bold pointed transverse diaphragm arch spanning the central nave pointed barrel vault!
        pts_tr = _arch_3d(-HALF_N, HALF_N, Y_VAULT_SPR, Y_VAULT_CR - 0.05, z, n_half=6, axis="x")
        yield from rib_chain(pts_tr, 0.52, 0.58, "carving", ref_normal=(0, 0, 1))

    # 2. CONTINUOUS POINTED BARREL VAULT (`Voute en Berceau Brise`) & TRANSVERSE BARREL-VAULTED SIDE AISLES!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Continuous Pointed Stone Barrel Vault over the central nave (`y = 10.6..16.8 m`)!
        pts_bv = _arch_3d(-HALF_N, HALF_N, Y_VAULT_SPR, Y_VAULT_CR, za, n_half=6, axis="x")
        for j in range(len(pts_bv) - 1):
            p0, p1 = pts_bv[j], pts_bv[j + 1]
            yield "vault", hexa(
                (p0[0], p0[1], za), (p1[0], p1[1], za), (p0[0], p0[1] + 0.28, za), (p1[0], p1[1] + 0.28, za),
                (p0[0], p0[1], zb), (p1[0], p1[1], zb), (p0[0], p0[1] + 0.28, zb), (p1[0], p1[1] + 0.28, zb),
            )
        for sx in (-1.0, 1.0):
            # Pointed Ground Arcade Arch opening into the perpendicular side aisle!
            pts_a = _arch_3d(za, zb, Y_ARCADE, Y_ARCADE + 2.8, sx * HALF_N, n_half=5, axis="z")
            yield from rib_chain(pts_a, 0.65, 0.72, "travertine", ref_normal=(1, 0, 0))
            yield "travertine", block(sx * HALF_N - 0.42, sx * HALF_N + 0.42, Y_ARCADE + 1.8, Y_VAULT_SPR + 0.5, za + 0.3, zb - 0.3)
            # **FONTENAY'S ICONIC TRANSVERSE POINTED BARREL VAULT** spanning perpendicular across the side aisle (za..zb)!
            x_in, x_out = sorted((sx * HALF_N, sx * AISLE_X))
            pts_tv = _arch_3d(za + 0.2, zb - 0.2, Y_ARCADE + 0.1, 12.2, x_in, n_half=5, axis="z")
            for j in range(len(pts_tv) - 1):
                q0, q1 = pts_tv[j], pts_tv[j + 1]
                yield "vault", hexa(
                    (x_in, q0[1], q0[2]), (x_in, q1[1], q1[2]), (x_in, q0[1] + 0.22, q0[2]), (x_in, q1[1] + 0.22, q1[2]),
                    (x_out, q0[1], q0[2]), (x_out, q1[1], q1[2]), (x_out, q0[1] + 0.22, q0[2]), (x_out, q1[1] + 0.22, q1[2]),
                )
            # Outer Aisle Stone Wall with pure Grisaille/Alabaster round-arched Cistercian lancet window!
            ox = sx * AISLE_X
            yield "travertine", block(ox - 0.48, ox + 0.48, Y_FLOOR, 4.2, za + 0.4, zb - 0.4)
            yield "travertine", block(ox - 0.48, ox + 0.48, 4.2, 12.4, za + 0.4, zm - 0.95)
            yield "travertine", block(ox - 0.48, ox + 0.48, 4.2, 12.4, zm + 0.95, zb - 0.4)
            yield "travertine", block(ox - 0.48, ox + 0.48, 9.6, 12.4, zm - 1.0, zm + 1.0)
            yield "glass_gold", block(ox - 0.12, ox + 0.12, 4.3, 9.6, zm - 0.92, zm + 0.92)
            # Warm Burgundian Terracotta-Tiled Aisle & Nave Roofs!
            yield "terracotta", hexa(
                (sx * (HALF_N + 0.4), 15.2, za), (sx * (AISLE_X + 0.6), 12.1, za),
                (sx * (HALF_N + 0.4), 15.5, za), (sx * (AISLE_X + 0.6), 12.4, za),
                (sx * (HALF_N + 0.4), 15.2, zb), (sx * (AISLE_X + 0.6), 12.1, zb),
                (sx * (HALF_N + 0.4), 15.5, zb), (sx * (AISLE_X + 0.6), 12.4, zb),
            )
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.7) * (1.0 - t0), sx * (HALF_N + 0.7) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "terracotta", hexa(
                    (xa, ya, za), (xb, yb, za), (xa, ya + 0.24, za), (xb, yb + 0.24, za),
                    (xa, ya, zb), (xb, yb, zb), (xa, ya + 0.24, zb), (xb, yb + 0.24, zb),
                )
        # Chestnut roof tie-beam & king-post truss above the pointed barrel vault!
        yield "oak", block(-HALF_N, HALF_N, Y_EAVE + 0.25, Y_EAVE + 0.55, zm - 0.16, zm + 0.16)
        yield "oak", block(-0.16, 0.16, Y_EAVE + 0.5, Y_RIDGE - 0.4, zm - 0.16, zm + 0.16)

    # 3. TRANSEPTS & FLAT SQUARE BERNARDINE EAST SANCTUARY (`z = 8.0..15.5`) WITH ICONIC 6-WINDOW DOUBLE-TRIAD!
    # Transept arms (`|x| = 4.6..13.5, z = 8.0..13.2`) + flat square Sanctuary (`|x| <= 4.6, z = 13.2..17.6`)!
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * HALF_N, sx * 13.4))
        yield "travertine", block(x0, x1, Y_FLOOR, Y_EAVE - 1.4, 8.0, 9.0)
        yield "travertine", block(x0, x1, Y_FLOOR, Y_EAVE - 1.4, 12.4, 13.4)
        tx = sx * 13.4
        yield "travertine", block(tx - 0.5, tx + 0.5, Y_FLOOR, Y_EAVE - 1.4, 8.0, 13.4)
        for k in range(4):
            t0, t1 = k / 4.0, (k + 1) / 4.0
            hw = 2.7 * (1.0 - t0)
            if hw > 0.25:
                yield "travertine", block(tx - 0.5, tx + 0.5, (Y_EAVE - 1.4) + t0 * 4.2, (Y_EAVE - 1.4) + t1 * 4.2 + 0.15, 10.7 - hw, 10.7 + hw)
        for sz in (-1.0, 1.0):
            yield "terracotta", hexa(
                (x0, Y_EAVE - 1.4, 10.7 + sz * 3.0), (x0, Y_EAVE + 2.8, 10.7),
                (x0, Y_EAVE - 1.15, 10.7 + sz * 3.0), (x0, Y_EAVE + 3.05, 10.7),
                (x1, Y_EAVE - 1.4, 10.7 + sz * 3.0), (x1, Y_EAVE + 2.8, 10.7),
                (x1, Y_EAVE - 1.15, 10.7 + sz * 3.0), (x1, Y_EAVE + 3.05, 10.7),
            )
    # Flat Square Bernardine Sanctuary (`z = 8.0..17.5`) + **ICONIC DOUBLE-TRIAD OF 6 ROUND-ARCHED EAST WINDOWS**!
    yield "travertine", block(-HALF_N - 0.5, -HALF_N + 0.4, Y_FLOOR, Y_EAVE - 1.2, 13.0, 17.6)
    yield "travertine", block(HALF_N - 0.4, HALF_N + 0.5, Y_FLOOR, Y_EAVE - 1.2, 13.0, 17.6)
    yield "travertine", block(-HALF_N - 0.5, HALF_N + 0.5, Y_FLOOR, 4.2, 17.0, 17.8)
    yield "travertine", block(-HALF_N - 0.5, HALF_N + 0.5, 9.2, 10.6, 17.0, 17.8)
    yield "travertine", block(-HALF_N - 0.5, HALF_N + 0.5, 14.4, Y_EAVE - 0.8, 17.0, 17.8)
    for xw_p in (-4.4, -1.65, 1.65, 4.4):
        yield "travertine", block(xw_p - 0.55, xw_p + 0.55, 4.2, 14.4, 17.0, 17.8)
    # 3 Lower + 3 Upper Round-Arched Trinity Windows illuminating the austere Bernardine Stone Altar!
    for xw in (-2.9, 0.0, 2.9):
        yield "glass_gold", block(xw - 0.85, xw + 0.85, 4.3, 9.1, 17.25, 17.55)
        yield "glass_gold", block(xw - 0.78, xw + 0.78, 10.7, 14.3, 17.25, 17.55)
    for sx in (-1.0, 1.0):
        yield "terracotta", hexa(
            (sx * (HALF_N + 0.7), Y_EAVE - 1.2, 8.0), (0.0, Y_RIDGE - 1.0, 8.0),
            (sx * (HALF_N + 0.7), Y_EAVE - 0.95, 8.0), (0.0, Y_RIDGE - 0.75, 8.0),
            (sx * (HALF_N + 0.7), Y_EAVE - 1.2, 17.8), (0.0, Y_RIDGE - 1.0, 17.8),
            (sx * (HALF_N + 0.7), Y_EAVE - 0.95, 17.8), (0.0, Y_RIDGE - 0.75, 17.8),
        )
    # Austere Carved Limestone High Altar + Modest Wooden Cistercian Crossing Fleche (`St. Bernard forbade stone towers!`)!
    yield "marble_white", block(-1.6, 1.6, Y_FLOOR + 0.14, Y_FLOOR + 1.35, 14.2, 15.6)
    yield "oak", frustum(0.85, 0.75, Y_RIDGE - 1.2, Y_RIDGE + 2.6, 0.0, 10.5, sections=6)
    yield "slate", frustum(0.88, 0.08, Y_RIDGE + 2.5, Y_RIDGE + 7.2, 0.0, 10.5, sections=6)

    # 4. AUSTERE CISTERCIAN WEST FRONT (`z = -22.0`) with 7 Symbolic Round-Arched Windows & Simple Portal!
    zw = BAY_ZS[0]
    yield "travertine", block(-AISLE_X, AISLE_X, Y_FLOOR, 12.4, zw - 0.6, zw + 0.4)
    yield "travertine", block(-HALF_N - 0.4, HALF_N + 0.4, 12.4, Y_EAVE, zw - 0.6, zw + 0.4)
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        hw = (HALF_N + 0.5) * (1.0 - t0)
        if hw > 0.3:
            yield "travertine", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.2, zw - 0.6, zw + 0.4)
    yield "oak", block(-1.8, 1.8, Y_FLOOR, 6.2, zw - 0.72, zw + 0.1)
    for wx in (-2.4, 0.0, 2.4):
        yield "glass_gold", block(wx - 0.65, wx + 0.65, 9.2, 13.8, zw - 0.72, zw - 0.42)
        yield "glass_gold", block(wx - 0.55, wx + 0.55, 15.0, 18.2, zw - 0.72, zw - 0.42)


def _cloister_chapter_house_and_hydraulic_forge():
    """Romanesque Twin-Column Cloister Quadrangle, Vaulted Chapter House & Dormitory, plus Medieval Hydraulic Iron Forge!"""
    # 1. ROMANESQUE CISTERCIAN CLOISTER QUADRANGLE (`x = +10.2..+30.2, z = -15.0..+5.0`)!
    cx0, cx1 = 10.2, 30.2
    cz0, cz1 = -15.0, 5.0
    w_walk = 3.2
    gx0, gx1 = cx0 + w_walk, cx1 - w_walk   # 13.4..27.0 (13.6 m serene herb garth)
    gz0, gz1 = cz0 + w_walk, cz1 - w_walk   # -11.8..+1.8

    yield "travertine", block(cx0, cx1, Y_FLOOR, Y_FLOOR + 0.12, cz0, cz1)
    yield "foliage", block(gx0 + 0.2, gx1 - 0.2, Y_FLOOR + 0.08, Y_FLOOR + 0.18, gz0 + 0.2, gz1 - 0.2)
    yield "travertine", block(19.5, 20.9, Y_FLOOR + 0.14, Y_FLOOR + 0.22, gz0, gz1)
    yield "travertine", block(gx0, gx1, Y_FLOOR + 0.14, Y_FLOOR + 0.22, -5.7, -4.3)
    # Central Octagonal Monastic Stone Laver Basin (`Lavabo`) filled with spring water!
    yield "travertine", frustum(1.85, 1.95, Y_FLOOR + 0.15, Y_FLOOR + 1.05, 20.2, -5.0, sections=8)
    yield "water", frustum(1.60, 1.60, Y_FLOOR + 0.88, Y_FLOOR + 1.02, 20.2, -5.0, sections=8)
    # 4 Clipped monastic herb garden cypresses
    for tx in (16.4, 24.0):
        for tz in (-8.6, -1.4):
            yield "oak", cylinder(0.16, Y_FLOOR + 0.15, Y_FLOOR + 1.0, tx, tz, sections=6)
            yield "foliage", frustum(0.95, 0.22, Y_FLOOR + 0.9, Y_FLOOR + 3.4, tx, tz, sections=8)

    # Terracotta sloped cloister walk roofs + Outer West/South/East cloister walls!
    yield "travertine", block(cx1 - 0.45, cx1 + 0.35, Y_FLOOR, 5.8, cz0, cz1)
    yield "travertine", block(cx0, cx1, Y_FLOOR, 5.8, cz0 - 0.35, cz0 + 0.45)
    yield "terracotta", block(cx0, gx0, 5.2, 5.9, cz0, cz1)
    yield "terracotta", block(gx1, cx1, 5.2, 5.9, cz0, cz1)
    yield "terracotta", block(cx0, cx1, 5.2, 5.9, cz0, gz0)
    yield "terracotta", block(cx0, cx1, 5.2, 5.9, gz1, cz1)

    # Romanesque Paired Twin-Column Cloister Arcades (`8` bays per side with broad semicircular Cistercian arches!)
    n_b = 8
    xs = np.linspace(gx0, gx1, n_b + 1)
    zs = np.linspace(gz0, gz1, n_b + 1)
    yield "travertine", block(gx0 - 0.25, gx0 + 0.25, Y_FLOOR, Y_FLOOR + 0.95, gz0, gz1)
    yield "travertine", block(gx1 - 0.25, gx1 + 0.25, Y_FLOOR, Y_FLOOR + 0.95, gz0, gz1)
    yield "travertine", block(gx0, gx1, Y_FLOOR, Y_FLOOR + 0.95, gz0 - 0.25, gz0 + 0.25)
    yield "travertine", block(gx0, gx1, Y_FLOOR, Y_FLOOR + 0.95, gz1 - 0.25, gz1 + 0.25)
    for k in range(n_b + 1):
        for xc in (gx0, gx1):
            for off in (-0.17, 0.17):
                yield "limestone", cylinder(0.11, Y_FLOOR + 0.95, 3.6, xc + off, float(zs[k]), sections=6)
            yield "carving", block(xc - 0.28, xc + 0.28, 3.55, 3.88, float(zs[k]) - 0.22, float(zs[k]) + 0.22)
            if k < n_b:
                mid_z = 0.5 * (float(zs[k]) + float(zs[k + 1]))
                r_a = 0.5 * (float(zs[k + 1]) - float(zs[k]))
                pts_r = [(xc, 3.88 + r_a * sin(pi * j / 6.0), mid_z - r_a * cos(pi * j / 6.0)) for j in range(7)]
                yield from rib_chain(pts_r, 0.24, 0.34, "travertine", ref_normal=(1, 0, 0))
        for zc in (gz0, gz1):
            for off in (-0.17, 0.17):
                yield "limestone", cylinder(0.11, Y_FLOOR + 0.95, 3.6, float(xs[k]), zc + off, sections=6)
            yield "carving", block(float(xs[k]) - 0.22, float(xs[k]) + 0.22, 3.55, 3.88, zc - 0.28, zc + 0.28)
            if k < n_b:
                mid_x = 0.5 * (float(xs[k]) + float(xs[k + 1]))
                r_a = 0.5 * (float(xs[k + 1]) - float(xs[k]))
                pts_r = [(mid_x - r_a * cos(pi * j / 6.0), 3.88 + r_a * sin(pi * j / 6.0), zc) for j in range(7)]
                yield from rib_chain(pts_r, 0.24, 0.34, "travertine", ref_normal=(0, 0, 1))

    # 2. VAULTED CHAPTER HOUSE (`Salle Capitulaire`) & GREAT MONKS' DORMITORY WING (`x = +13.5..+31.0, z = +5.0..+14.5`)!
    dx0, dx1 = 13.5, 31.0
    dz0, dz1 = 5.0, 14.5
    yield "travertine", block(dx0, dx1, Y_FLOOR, 12.6, dz1 - 0.6, dz1 + 0.4)
    yield "travertine", block(dx1 - 0.6, dx1 + 0.4, Y_FLOOR, 12.6, dz0, dz1)
    yield "travertine", block(dx0, dx1, 6.2, 12.6, dz0 - 0.4, dz0 + 0.4)
    # Vaulted Chapter House ground storey with 6 columns & quadripartite groin vaults (`y = 0.8..6.2 m`)!
    for ix in range(3):
        xa, xb = dx0 + ix * 5.6, dx0 + (ix + 1) * 5.6
        yield "limestone", cylinder(0.32, Y_FLOOR + 0.12, 5.2, xa + 2.8, 9.75, sections=8)
        yield from quadripartite_vault(xa, xb, dz0 + 0.4, dz1 - 0.4, 3.8, 6.0, role_rib="carving", role_web="vault", role_boss="travertine", n_seg=4, n_courses=2, rib_w=0.18, rib_h=0.22, web_t=0.16, include_ridge=False)
    # Dormitory floor slab + Steep Terracotta Roof housing Fontenay's famous 15th-c. Chestnut Dormitory Roof!
    yield "oak", block(dx0, dx1, 6.1, 6.45, dz0, dz1)
    for k in range(5):
        t0, t1 = k / 5.0, (k + 1) / 5.0
        hw = 4.9 * (1.0 - t0)
        if hw > 0.3:
            yield "travertine", block(dx1 - 0.5, dx1 + 0.35, 12.6 + t0 * 4.8, 12.6 + t1 * 4.8 + 0.15, 9.75 - hw, 9.75 + hw)
    for sz in (-1.0, 1.0):
        yield "terracotta", hexa(
            (dx0, 12.5, 9.75 + sz * 5.2), (dx0, 17.5, 9.75), (dx0, 12.75, 9.75 + sz * 5.2), (dx0, 17.75, 9.75),
            (dx1 + 0.5, 12.5, 9.75 + sz * 5.2), (dx1 + 0.5, 17.5, 9.75), (dx1 + 0.5, 12.75, 9.75 + sz * 5.2), (dx1 + 0.5, 17.75, 9.75),
        )

    # 3. MEDIEVAL CISTERCIAN HYDRAULIC IRON FORGE (`La Forge`, `x = +12..+30, z = -23..-17`) + MILL-RACE STREAM & WATERWHEEL!
    fx0, fx1 = 12.5, 29.5
    fz0, fz1 = -22.5, -17.5
    yield "travertine", block(fx0, fx1, Y_FLOOR, 6.8, fz0, fz1)
    for sz in (-1.0, 1.0):
        yield "terracotta", hexa(
            (fx0 - 0.3, 6.8, -20.0 + sz * 2.9), (fx0 - 0.3, 9.8, -20.0),
            (fx0 - 0.3, 7.05, -20.0 + sz * 2.9), (fx0 - 0.3, 10.05, -20.0),
            (fx1 + 0.3, 6.8, -20.0 + sz * 2.9), (fx1 + 0.3, 9.8, -20.0),
            (fx1 + 0.3, 7.05, -20.0 + sz * 2.9), (fx1 + 0.3, 10.05, -20.0),
        )
    # Stone Forge Chimney Stack (`y = 6.8..13.5 m`)!
    yield "brick_header", block(fx0 + 2.0, fx0 + 3.6, 6.8, 13.2, -20.8, -19.2)
    # Flowing Monastic Mill-Race Stream Channel (`water`) + Wooden Overshot Waterwheel powering the Cistercian trip-hammers!
    yield "water", block(10.5, 33.5, Y_FLOOR - 0.05, Y_FLOOR + 0.14, -25.2, -22.8)
    wx, wy, wz = 21.0, Y_FLOOR + 2.2, -23.1
    pts_wh = [(wx + 1.85 * cos(j * tau / 16.0), wy + 1.85 * sin(j * tau / 16.0), wz) for j in range(16)]
    yield from rib_chain(pts_wh, 0.22, 0.55, "oak", closed=True, ref_normal=(0, 0, -1))
    for k in range(8):
        a = k * tau / 8.0
        yield from strut((wx, wy, wz), (wx + 1.82 * cos(a), wy + 1.82 * sin(a), wz), 0.14, 0.22, "oak", ref_normal=(0, 0, -1))


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Abbey of Fontenay."""
    yield from _cistercian_abbey_church()
    yield from _cloister_chapter_house_and_hydraulic_forge()
