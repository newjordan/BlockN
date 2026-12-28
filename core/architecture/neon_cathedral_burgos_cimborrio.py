"""Burgos Cathedral — Plateresque Openwork Star-Vaulted Cimborrio & Twin Filigree West Spires (1221-1568).

Crowning masterwork of Castilian Gothic & Spanish Plateresque craft:
  - Juan de Vallejo's octagonal crossing **Cimborrio** lantern (1568), crowned
    by 8 soaring openwork corner turret pinnacles and spanning the crossing
    with an **8-pointed pierced openwork stone-lace Star Vault** (*bóveda
    estrellada calada*) formed by interlaced rotated rib squares letting
    daylight stream through the stone lacework.
  - Hans of Cologne's iconic **Twin Pierced Filigree West Spires** (*agujas
    caladas*, 74 m) built as open geometric stone tracery lattices of crocketed
    corner ribs, horizontal rings, and diagonal X-tracery struts.
  - Sculpted West Facade with triple portals, Castilian Star Rose Window, and
    Gallery of Kings; three-aisled vaulted nave with tierceron star vaults,
    carved oak *Coro* stalls, and towering gilded Spanish *Retablo Mayor*.
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    clustered_pier,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pinnacle,
    pointed_arch_points,
    quadripartite_vault,
    rib_chain,
    rose_window,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; West facade at z=-16, Cimborrio crossing at z=+10)
BAY_ZS = (-16.0, -10.0, -4.0, 2.0)
CROSS_Z = 9.0
HALF_N = 5.8
AISLE_X = 11.4
TOWER_X = 9.2
TOWER_HW = 3.8

Y_FLOOR = 0.8
Y_ARCADE = 11.2
Y_VAULT_SPR = 17.6
Y_VAULT_CR = 23.8
Y_NAVE_EAVE = 24.4
Y_NAVE_RIDGE = 30.8
Y_TOWER_TOP = 41.5
Y_SPIRE_TOP = 73.5
Y_CIMB_BASE = 24.5
Y_CIMB_STAR = 40.5
Y_CIMB_TOP = 47.5


def _openwork_filigree_spire(cx, cz, y0, y1, r_base, n_tiers=10):
    """Hans of Cologne's pierced openwork stone-lace Gothic spire (*aguja calada*) — transparent tracery pyramid!"""
    r_top = 0.28
    # 8 main crocketed corner meridian ribs sweeping cleanly from y0 to y1
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        pts = [
            (cx + (r_base * (1 - t) + r_top * t) * cos(a), y0 + t * (y1 - y0), cz + (r_base * (1 - t) + r_top * t) * sin(a))
            for t in np.linspace(0.0, 1.0, n_tiers + 1)
        ]
        yield from rib_chain(pts, 0.24, 0.26, "carving")
        # Carved crocket lugs climbing all 8 filigree spire arrises!
        for j in range(n_tiers):
            t = (j + 0.5) / n_tiers
            cy = y0 + t * (y1 - y0)
            cr = r_base * (1 - t) + r_top * t
            lx, lz = cx + (cr + 0.18) * cos(a), cz + (cr + 0.18) * sin(a)
            yield "carving", block(lx - 0.14, lx + 0.14, cy - 0.12, cy + 0.20, lz - 0.14, lz + 0.14)

    # Pierced horizontal tracery rings & diagonal X-lattice filigree struts on all 8 open faces!
    for j in range(n_tiers):
        t0, t1 = j / n_tiers, (j + 1) / n_tiers
        ya, yb = y0 + t0 * (y1 - y0), y0 + t1 * (y1 - y0)
        ra = r_base * (1 - t0) + r_top * t0
        rb = r_base * (1 - t1) + r_top * t1
        # Horizontal pierced tracery ring at tier j
        ring_pts = [(cx + ra * cos(k * tau / 8.0 + pi / 8.0), ya, cz + ra * sin(k * tau / 8.0 + pi / 8.0)) for k in range(8)]
        yield from rib_chain(ring_pts, 0.16, 0.18, "tracery", closed=True)
        # Diagonal X-tracery lattice struts across each open facet (transparent stone lace!)
        for k in range(8):
            a0 = k * tau / 8.0 + pi / 8.0
            a1 = (k + 1) * tau / 8.0 + pi / 8.0
            p00 = (cx + ra * cos(a0), ya, cz + ra * sin(a0))
            p01 = (cx + ra * cos(a1), ya, cz + ra * sin(a1))
            p10 = (cx + rb * cos(a0), yb, cz + rb * sin(a0))
            p11 = (cx + rb * cos(a1), yb, cz + rb * sin(a1))
            yield from strut(p00, p11, 0.11, 0.13, "tracery")
            yield from strut(p01, p10, 0.11, 0.13, "tracery")

    # Crowning gilded Spanish fleur-de-lis finial & cross
    yield "gold", frustum(0.45, 0.12, y1 - 0.2, y1 + 1.8, cx, cz, sections=8)
    yield "gold", cylinder(0.08, y1 + 1.5, y1 + 3.6, cx, cz, sections=6)
    yield "gold", block(cx - 0.72, cx + 0.72, y1 + 2.55, y1 + 2.75, cz - 0.08, cz + 0.08)


def _west_facade_and_filigree_spires():
    """Santa María West Facade with triple portals, Castilian Rose, Gallery of Kings & twin 74 m filigree spires!"""
    zf = BAY_ZS[0]
    # Broad warm Castilian limestone podium & checkered pavement
    yield "plinth", block(-15.5, 15.5, 0.0, Y_FLOOR, zf - 5.0, CROSS_Z + 14.0)
    for ix in range(10):
        for iz in range(12):
            xa, xb = -11.0 + ix * 2.2, -8.8 + ix * 2.2
            za, zb = -15.5 + iz * 2.8, -12.7 + iz * 2.8
            xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
            if zm <= 2.2 or abs(xm) <= HALF_N + 0.5:
                role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
                yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)

    # Central West Facade Bay (between twin towers, x in [-5.4, +5.4]):
    # 1. Triple splayed Gothic portals at ground level (central Royal Portal + flanking tower portals)
    for px, pw, ph in ((-TOWER_X, 3.6, 8.2), (0.0, 5.2, 10.6), (TOWER_X, 3.6, 8.2)):
        for ring in range(3):
            sp = pw - ring * 0.65
            rs = 3.2 - ring * 0.35
            zr = zf - 1.4 + ring * 0.48
            arc = pointed_arch_points(sp, rs, n_half=6)
            yield from rib_chain([(px + u, ph - rs - 0.8 + y, zr) for u, y in arc], 0.34, 0.44, "carving", ref_normal=(0, 0, 1))
        hw = pw * 0.34
        yield "oak", block(px - hw, px + hw, Y_FLOOR, ph - 3.6, zf - 0.1, zf + 0.35)
        yield "carving", block(px - hw - 0.4, px + hw + 0.4, ph - 3.6, ph - 1.2, zf - 0.2, zf + 0.45)

    # Lower central spandrel walls & Castilian Star-of-David West Rose Window (y = 14.5..23.5 m)!
    yield "ashlar", block(-5.6, -2.5, Y_FLOOR, 13.8, zf - 0.6, zf + 0.6)
    yield "ashlar", block(2.5, 5.6, Y_FLOOR, 13.8, zf - 0.6, zf + 0.6)
    yield "ashlar", block(-5.6, 5.6, 10.2, 14.4, zf - 0.6, zf + 0.6)
    yield "carving", block(-13.4, 13.4, 13.8, 14.5, zf - 1.6, zf + 0.8)
    # Rose surround frame + Rose Window (r = 3.75 m at y = 18.8)
    rose_cy, rose_r = 18.8, 3.75
    for sx in (-1.0, 1.0):
        yield "ashlar", block(sx * 3.8 if sx > 0 else -5.6, 5.6 if sx > 0 else -3.8, 14.4, 23.6, zf - 0.6, zf + 0.6)
    yield "ashlar", block(-5.6, 5.6, 22.4, 24.4, zf - 0.6, zf + 0.6)
    yield from rose_window(
        0.0, rose_cy, zf - 0.1, radius=rose_r, depth=0.52, axis="z", n_spokes=12,
        glass_roles=("glass_gold", "glass_red", "glass_blue", "glass_violet"),
    )

    # Upper Royal Gallery of Castilian Kings (y = 24.4..30.2) & Pierced Stone Balustrade Bridge connecting both towers!
    yield "carving", block(-5.8, 5.8, 24.0, 24.6, zf - 1.2, zf + 0.7)
    for k in range(8):
        kx = -4.5 + k * (9.0 / 7.0)
        yield "shaft", cylinder(0.14, 24.6, 29.2, kx, zf - 0.6, sections=6)
        if k < 7:
            yield "marble_white", cylinder(0.24, 24.8, 28.0, kx + 0.64, zf - 0.35, sections=6)
            arc = pointed_arch_points(1.26, 0.75, n_half=4)
            yield from rib_chain([(kx + 0.64 + u, 28.8 + y, zf - 0.6) for u, y in arc], 0.16, 0.28, "carving", ref_normal=(0, 0, 1))
    yield "carving", block(-5.8, 5.8, 29.5, 30.2, zf - 1.0, zf + 0.7)
    # Iconic openwork stone balustrade with carved 'PULCHRA ES ET DECORA' parapet & central Virgin statue pinnacle!
    for k in range(11):
        bx = -4.8 + k * 0.96
        yield "tracery", block(bx - 0.08, bx + 0.08, 30.2, 32.0, zf - 0.8, zf - 0.5)
    yield "carving", block(-5.6, 5.6, 31.9, 32.3, zf - 0.9, zf - 0.4)
    yield from pinnacle(0.0, zf - 0.65, 32.3, shaft_h=1.8, spire_h=4.2, width=0.95, role_stone="carving", role_trim="gold")

    # TWIN WEST BELL TOWERS (x = ±TOWER_X, y = 0.8..41.5) + HANS OF COLOGNE'S TWIN 74 m FILIGREE SPIRES!!
    tz_c = zf + 3.4
    for sx in (-1.0, 1.0):
        tx = sx * TOWER_X
        # Lower & upper square tower shafts with corner buttresses & paired Gothic windows
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                cbx = tx + cx_s * TOWER_HW
                cbz = tz_c + cz_s * TOWER_HW
                yield "buttress", block(cbx - 0.85, cbx + 0.85, Y_FLOOR, Y_TOWER_TOP + 0.8, cbz - 0.85, cbz + 0.85)
                # Corner tower pinnacle framing the base of each filigree spire!
                yield from pinnacle(cbx, cbz, Y_TOWER_TOP + 0.6, shaft_h=2.8, spire_h=6.2, width=1.05, role_stone="carving", role_trim="limestone")

        # Tower masonry walls & paired belfry lancets across 3 storeys
        for y_st0, y_st1 in ((14.4, 24.4), (24.4, 32.8), (32.8, Y_TOWER_TOP)):
            yield "carving", block(tx - TOWER_HW - 0.5, tx + TOWER_HW + 0.5, y_st1 - 0.35, y_st1 + 0.25, tz_c - TOWER_HW - 0.5, tz_c + TOWER_HW + 0.5)
            for face_ax, fpos in (("z", tz_c - TOWER_HW), ("z", tz_c + TOWER_HW), ("x", tx - TOWER_HW), ("x", tx + TOWER_HW)):
                if face_ax == "z":
                    yield "ashlar", block(tx - TOWER_HW, tx + TOWER_HW, y_st0, y_st0 + 1.4, fpos - 0.45, fpos + 0.45)
                    yield "ashlar", block(tx - TOWER_HW, tx + TOWER_HW, y_st1 - 1.4, y_st1, fpos - 0.45, fpos + 0.45)
                    yield from gothic_lancet_window(
                        tx, y_st0 + 1.4, fpos, 4.8, y_st1 - y_st0 - 2.8, n_lancets=2, depth=0.45, axis="z",
                        n_transoms=3, glass_roles=("glass_blue", "glass_gold") if y_st0 < 30 else ("slate", "oak"),
                    )
                else:
                    yield "ashlar", block(fpos - 0.45, fpos + 0.45, y_st0, y_st0 + 1.4, tz_c - TOWER_HW, tz_c + TOWER_HW)
                    yield "ashlar", block(fpos - 0.45, fpos + 0.45, y_st1 - 1.4, y_st1, tz_c - TOWER_HW, tz_c + TOWER_HW)
                    yield from gothic_lancet_window(
                        fpos, y_st0 + 1.4, tz_c, 4.8, y_st1 - y_st0 - 2.8, n_lancets=2, depth=0.45, axis="x",
                        n_transoms=3, glass_roles=("glass_blue", "glass_gold") if y_st0 < 30 else ("slate", "oak"),
                    )
        # Ground storey tower sides
        yield "ashlar", block(tx - TOWER_HW - 0.4, tx + TOWER_HW + 0.4, Y_FLOOR, 14.4, tz_c - TOWER_HW, tz_c + TOWER_HW)
        # Pierced openwork tower parapet crowning the belfry at Y_TOWER_TOP
        for k in range(8):
            a = k * tau / 8.0
            yield "tracery", cylinder(0.14, Y_TOWER_TOP, Y_TOWER_TOP + 2.2, tx + 3.6 * cos(a), tz_c + 3.6 * sin(a), sections=6)
        # HANS OF COLOGNE'S SOARING OPENWORK FILIGREE SPIRE (*AGUJA CALADA*, 41.5 -> 73.5 m!)
        yield from _openwork_filigree_spire(tx, tz_c, Y_TOWER_TOP + 0.2, Y_SPIRE_TOP, r_base=3.45, n_tiers=10)


def _nave_choir_and_retablo():
    """Three-aisled Spanish Gothic nave with star vaults, carved oak Coro, and towering gilded Retablo Mayor!"""
    for z in BAY_ZS[1:]:
        for sx in (-1.0, 1.0):
            yield from clustered_pier(sx * HALF_N, z, Y_FLOOR + 0.12, Y_ARCADE, r_core=0.58, n_shafts=6, r_shaft=0.14)
            yield from clustered_pier(sx * (HALF_N - 0.1), z, Y_ARCADE, Y_VAULT_SPR, r_core=0.28, n_shafts=3, r_shaft=0.09)
            yield "buttress", block(sx * (AISLE_X + 0.6) - 0.9, sx * (AISLE_X + 0.6) + 0.9, Y_FLOOR, 21.5, z - 0.6, z + 0.6)
            yield from pinnacle(sx * (AISLE_X + 0.6), z, 21.5, shaft_h=1.8, spire_h=3.6, width=0.95)
            # Sweeping flying buttress across aisle
            pts = [
                (sx * (AISLE_X + 0.2) + t * (sx * (HALF_N + 0.3) - sx * (AISLE_X + 0.2)), 16.5 + t * 5.8 + 1.4 * sin(pi * t), z)
                for t in np.linspace(0.0, 1.0, 8)
            ]
            yield from rib_chain(pts, 0.45, 0.58, "buttress", ref_normal=(0, 0, 1))

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        if ib > 0:
            # High nave ribbed star vault with gilded bosses
            yield from quadripartite_vault(
                -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
                role_rib="rib", role_web="vault", role_boss="gold",
                n_seg=8, n_courses=5, rib_w=0.24, rib_h=0.30, web_t=0.18,
                include_transverse=(True, True), include_ridge=True,
            )
            for sx in (-1.0, 1.0):
                arc = pointed_arch_points(zb - za, 3.0, n_half=6)
                yield from rib_chain([(sx * HALF_N, Y_ARCADE + y, zm + u) for u, y in arc], 0.48, 0.62, "carving", ref_normal=(1, 0, 0))
                yield "ashlar", block(sx * HALF_N - 0.32, sx * HALF_N + 0.32, Y_ARCADE + 2.4, 15.6, za + 0.4, zb - 0.4)
                yield from gothic_lancet_window(
                    sx * (HALF_N + 0.18), 15.6, zm, 4.4, 7.6, n_lancets=3, depth=0.38, axis="x",
                    n_transoms=3, glass_roles=("glass_gold", "glass_red", "glass_blue"),
                )
                yield "ashlar", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, 23.0, Y_NAVE_EAVE, za + 0.4, zb - 0.4)
                # Side aisle vault, wall & warm Castilian terracotta roof
                xa_a, xb_a = (HALF_N, AISLE_X) if sx > 0 else (-AISLE_X, -HALF_N)
                yield from quadripartite_vault(
                    xa_a, xb_a, za, zb, Y_ARCADE, 14.4,
                    role_rib="rib", role_web="vault", role_boss="carving",
                    n_seg=5, n_courses=3, rib_w=0.18, rib_h=0.22, web_t=0.15,
                    include_transverse=(True, True), include_ridge=False,
                )
                yield "ashlar", block(sx * AISLE_X - 0.35, sx * AISLE_X + 0.35, Y_FLOOR, 14.8, za + 0.45, zb - 0.45)
                yield "terracotta", hexa(
                    (sx * (HALF_N + 0.4), 16.4, za), (sx * (AISLE_X + 0.4), 14.4, za),
                    (sx * (HALF_N + 0.4), 16.7, za), (sx * (AISLE_X + 0.4), 14.7, za),
                    (sx * (HALF_N + 0.4), 16.4, zb), (sx * (AISLE_X + 0.4), 14.4, zb),
                    (sx * (HALF_N + 0.4), 16.7, zb), (sx * (AISLE_X + 0.4), 14.7, zb),
                )
                # Pitched terracotta nave roof
                for jc in range(4):
                    t0, t1 = jc / 4.0, (jc + 1) / 4.0
                    xa = sx * (HALF_N + 0.6) * (1.0 - t0)
                    xb = sx * (HALF_N + 0.6) * (1.0 - t1)
                    ya, yb = Y_NAVE_EAVE + t0 * (Y_NAVE_RIDGE - Y_NAVE_EAVE), Y_NAVE_EAVE + t1 * (Y_NAVE_RIDGE - Y_NAVE_EAVE)
                    yield "terracotta", hexa(
                        (xa, ya, za), (xb, yb, za),
                        (xa, ya + 0.25, za), (xb, yb + 0.25, za),
                        (xa, ya, zb), (xb, yb, zb),
                        (xa, ya + 0.25, zb), (xb, yb + 0.25, zb),
                    )
        # Carved dark oak Spanish *Coro* enclosure in the middle of the nave (z = -9.5..-1.0)!
        if ib == 1:
            for sx in (-1.0, 1.0):
                yield "oak", block(sx * 3.8 - 0.35, sx * 3.8 + 0.35, Y_FLOOR + 0.12, Y_FLOOR + 4.4, za + 0.5, zb + 1.5)
                yield "gold", block(sx * 3.8 - 0.42, sx * 3.8 + 0.42, Y_FLOOR + 4.3, Y_FLOOR + 4.65, za + 0.4, zb + 1.6)

    # Eastern Capilla Mayor & Monumental Gilded Spanish Plateresque *Retablo Mayor* (z = +18.0)!
    z_ret = CROSS_Z + 9.2
    yield "ashlar", block(-HALF_N - 0.5, HALF_N + 0.5, Y_FLOOR, Y_NAVE_EAVE, z_ret + 0.6, z_ret + 1.5)
    yield "terracotta", block(-HALF_N - 0.6, HALF_N + 0.6, Y_NAVE_EAVE, Y_NAVE_EAVE + 1.0, CROSS_Z + 6.5, z_ret + 1.6)
    # Towering 3-tier golden carved altar Retablo filling the entire eastern sanctuary!
    for tier in range(3):
        yt0 = Y_FLOOR + 1.2 + tier * 4.4
        yt1 = yt0 + 4.2
        yield "gold", block(-4.4, 4.4, yt0, yt1, z_ret - 0.35, z_ret + 0.45)
        for ix in range(5):
            rx = -3.6 + ix * 1.8
            yield "paint_red" if (ix + tier) % 2 == 0 else "paint_blue", block(rx - 0.55, rx + 0.55, yt0 + 0.4, yt1 - 0.6, z_ret - 0.48, z_ret - 0.32)
            yield "gold", cylinder(0.14, yt0, yt1, rx - 0.82, z_ret - 0.50, sections=6)
    yield "gold", frustum(2.2, 0.15, Y_FLOOR + 14.4, Y_FLOOR + 18.2, 0.0, z_ret, sections=4, phase=pi / 4.0)


def _plateresque_cimborrio_star_vault():
    """Juan de Vallejo's octagonal Plateresque Cimborrio Crossing Lantern with 8-Pointed Openwork Star Vault!"""
    cz = CROSS_Z
    r_c = 6.9
    # 4 Colossal Cylindrical Plateresque Crossing Piers supporting the massive pendentive arches!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            px, pz = sx * 5.8, cz + sz * 5.8
            yield "limestone", frustum(1.45, 1.38, Y_FLOOR, Y_FLOOR + 1.8, px, pz, sections=12)
            yield "limestone", cylinder(1.28, Y_FLOOR + 1.7, Y_CIMB_BASE - 1.2, px, pz, sections=16)
            for ry in (6.5, 12.5, 18.5):
                yield "carving", cylinder(1.36, ry, ry + 0.45, px, pz, sections=16)
            yield "carving", frustum(1.32, 1.62, Y_CIMB_BASE - 1.3, Y_CIMB_BASE + 0.3, px, pz, sections=12)

    # 4 Great Crossing Arches & Flanking Short Transept Stubs
    for k in range(4):
        ang = k * 0.5 * pi
        def _c_arch():
            arc = pointed_arch_points(11.6, 5.2, n_half=7)
            yield from rib_chain([(u, 18.2 + y, 5.8) for u, y in arc], 1.15, 1.45, "carving", ref_normal=(0, 0, 1))
        for role, m in rot_y(_c_arch(), ang):
            m.vertices[:, 2] += cz
            yield role, m

    # Octagonal Two-Tier Plateresque Cimborrio Lantern Drum (y = 24.5..47.5 m) with 8 Openwork Corner Turret Pinnacles!
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a1 = a0 + pi / 4.0
        am = 0.5 * (a0 + a1)
        x0, z0 = r_c * cos(a0), cz + r_c * sin(a0)
        x1, z1 = r_c * cos(a1), cz + r_c * sin(a1)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        # Soaring Octagonal Corner Plateresque Turret Spire (8 iconic needle pinnacles framing the Cimborrio!)
        bx, bz = (r_c + 0.75) * cos(a0), cz + (r_c + 0.75) * sin(a0)
        yield "carving", frustum(0.95, 0.85, Y_CIMB_BASE, Y_CIMB_TOP, bx, bz, sections=8, phase=pi / 8.0)
        yield from _openwork_filigree_spire(bx, bz, Y_CIMB_TOP, Y_CIMB_TOP + 11.2, r_base=0.88, n_tiers=5)

        # Two-Tier Richly Fenestrated Plateresque Lantern Wall (Lower Renaissance balustrade + Upper double windows!)
        def _cimb_face():
            # Tier 1: Plateresque arcaded gallery + stained glass (y = 24.5..35.0)
            yield "carving", block(-fw * 0.54, fw * 0.54, Y_CIMB_BASE, Y_CIMB_BASE + 1.8, -0.58, 0.58)
            yield from gothic_lancet_window(
                0.0, Y_CIMB_BASE + 1.8, 0.0, fw * 0.82, 8.6, n_lancets=2, depth=0.46, axis="z",
                n_transoms=3, glass_roles=("glass_gold", "glass_blue", "glass_red"),
            )
            yield "carving", block(-fw * 0.56, fw * 0.56, 34.8, 36.2, -0.72, 0.72)
            # Tier 2: Sunlit upper lantern clerestory illuminating the Openwork Star Vault (y = 36.2..45.2)!
            yield from gothic_lancet_window(
                0.0, 36.2, 0.0, fw * 0.82, 8.8, n_lancets=2, depth=0.44, axis="z",
                n_transoms=3, glass_roles=("glass_gold", "glass_blue"),
            )
            yield "carving", block(-fw * 0.56, fw * 0.56, 45.0, Y_CIMB_TOP, -0.68, 0.68)
            # Pierced Plateresque cresting crown parapet (y = 47.5..49.6)
            for j in range(5):
                u = -fw * 0.36 + j * (fw * 0.18)
                yield "carving", block(u - 0.10, u + 0.10, Y_CIMB_TOP, Y_CIMB_TOP + 1.65, 0.25, 0.50)
            yield "gold", block(-fw * 0.52, fw * 0.52, Y_CIMB_TOP + 1.55, Y_CIMB_TOP + 1.85, 0.20, 0.55)

        for role, m in rot_y(_cimb_face(), am - 0.5 * pi):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m

    # =========================================================================
    # THE CROWN JEWEL: JUAN DE VALLEJO'S 8-POINTED OPENWORK STONE-LACE STAR VAULT!
    # Two interlaced rotated squares of soaring arched stone ribs spanning the octagon
    # (connecting vertex k to vertex k+2 -> 8-pointed Mudéjar-Gothic Star!) with
    # pierced tracery rosettes so daylight pours RIGHT THROUGH the vaulted star!
    # =========================================================================
    r_sv = r_c - 0.35
    y_sv0 = Y_CIMB_STAR      # 40.5 m springing
    y_sv_top = Y_CIMB_TOP - 1.2  # 46.3 m star crown!

    # 1. Two interlaced rotated squares of curved vault ribs (connecting k -> k+2 around octagon!)
    for k in range(8):
        a0 = k * pi / 4.0 - pi / 8.0
        a2 = ((k + 2) % 8) * pi / 4.0 - pi / 8.0
        p0 = np.array([r_sv * cos(a0), y_sv0, cz + r_sv * sin(a0)])
        p1 = np.array([r_sv * cos(a2), y_sv0, cz + r_sv * sin(a2)])
        pts = []
        for s in range(11):
            t = s / 10.0
            pos = p0 + t * (p1 - p0)
            pos[1] = y_sv0 + (y_sv_top - y_sv0) * sin(pi * t)
            pts.append(tuple(pos))
        yield from rib_chain(pts, 0.32, 0.42, "carving")
        # Gilded intrados bead under every star rib
        pts_g = [(x, y - 0.22, z) for x, y, z in pts]
        yield from rib_chain(pts_g, 0.14, 0.14, "gold")

    # 2. Inner 8-pointed Star Ring & Radiating Rib Spokes into the Central Gilded Lantern Crown Boss!
    r_inner_star = r_sv * 0.46
    for k in range(8):
        a = k * pi / 4.0 - pi / 8.0
        am = a + pi / 8.0
        # Radial rib from octagon corner to central star boss
        pts_r = [
            (r_sv * (1.0 - t) * cos(a), y_sv0 + (y_sv_top + 0.6 - y_sv0) * sin(0.5 * pi * t), cz + r_sv * (1.0 - t) * sin(a))
            for t in np.linspace(0.0, 1.0, 8)
        ]
        yield from rib_chain(pts_r, 0.24, 0.30, "rib")
        # Pierced stone-lace star tracery struts inside each of the 8 star points (transparent openwork!)
        p_tip = (r_sv * 0.82 * cos(am), y_sv0 + 2.8, cz + r_sv * 0.82 * sin(am))
        p_hub = (r_inner_star * cos(a), y_sv_top - 0.4, cz + r_inner_star * sin(a))
        p_hub2 = (r_inner_star * cos(a + pi / 4.0), y_sv_top - 0.4, cz + r_inner_star * sin(a + pi / 4.0))
        yield from strut(p_tip, p_hub, 0.14, 0.18, "tracery")
        yield from strut(p_tip, p_hub2, 0.14, 0.18, "tracery")
        # Gilded star intersection boss at each of the 8 inner star vertices!
        yield "gold", frustum(0.30, 0.24, y_sv_top - 0.65, y_sv_top - 0.15, p_hub[0], p_hub[2], sections=8)

    # Central Gilded Star Keystone Boss & Glazed Skylight Lantern Roof above the Openwork Star Vault!
    yield "gold", frustum(0.75, 0.55, y_sv_top + 0.15, y_sv_top + 0.85, 0.0, cz, sections=8)
    # Luminous glass skylight lantern cap directly above the openwork stone star!
    for k in range(8):
        a0, a1 = k * pi / 4.0 - pi / 8.0, (k + 1) * pi / 4.0 - pi / 8.0
        yield "glass_gold", hexa(
            (0.4 * cos(a0), Y_CIMB_TOP + 2.4, cz + 0.4 * sin(a0)),
            ((r_c - 0.2) * cos(a0), Y_CIMB_TOP - 0.1, cz + (r_c - 0.2) * sin(a0)),
            (0.4 * cos(a0), Y_CIMB_TOP + 2.55, cz + 0.4 * sin(a0)),
            ((r_c - 0.2) * cos(a0), Y_CIMB_TOP + 0.05, cz + (r_c - 0.2) * sin(a0)),
            (0.4 * cos(a1), Y_CIMB_TOP + 2.4, cz + 0.4 * sin(a1)),
            ((r_c - 0.2) * cos(a1), Y_CIMB_TOP - 0.1, cz + (r_c - 0.2) * sin(a1)),
            (0.4 * cos(a1), Y_CIMB_TOP + 2.55, cz + 0.4 * sin(a1)),
            ((r_c - 0.2) * cos(a1), Y_CIMB_TOP + 0.05, cz + (r_c - 0.2) * sin(a1)),
        )


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Burgos Cathedral."""
    yield from _west_facade_and_filigree_spires()
    yield from _nave_choir_and_retablo()
    yield from _plateresque_cimborrio_star_vault()
