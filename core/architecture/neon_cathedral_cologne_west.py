"""Cologne Cathedral (Kölner Dom, 1248-1880) — Twin 122 m Openwork Rayonnant Spires, Wimperg Gables & Nave.

The ultimate climax of German High-Gothic verticality and Rayonnant stone lace:
  - **Colossal Twin 5-Storey West Towers** (122 m): deeply splayed sculptural
    portals crowned by towering acute crocketed *Wimperg* gables, 20 m-tall
    4-light tower tracery windows, louvered belfry chambers, octagonal
    flying-buttressed lantern drums, and 36 m **pierced openwork stone-lace
    spires (*Maßwerkhelme*)** topped by iconic giant *Kreuzblume* finials.
  - Monumental 6-light Central West Window & steep openwork West Gable bridging
    the twin towers.
  - Five-aisled High-Gothic vaulted nave (38 m vault crown) braced by double-
    leap flying buttresses, steep dark slate roof, and crossing flèche.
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
    strut,
)

# Primary dimensions (metres, Y-up; West front at z=-18, twin towers centered at (±13.6, -12.5))
Z_FAC = -18.0
TOWER_X = 13.6
TOWER_Z = -12.2
TOWER_HW = 6.0
HALF_N = 6.8
AISLE1_X = 13.2
AISLE2_X = 19.6
NAVE_ZS = (-6.0, 0.0, 6.0, 12.0, 18.0)

Y_FLOOR = 0.8
Y_ST1 = 23.0
Y_ST2 = 45.0
Y_ST3 = 67.5
Y_OCT_TOP = 85.0
Y_SPIRE_TOP = 117.5  # + 5.5 m giant Kreuzblume finial -> 123 m!
Y_VAULT_SPR = 27.5
Y_VAULT_CR = 37.5
Y_NAVE_EAVE = 38.0
Y_NAVE_RIDGE = 52.5


def _wimperg_gable(cx, y0, y_apex, z, half_w, depth=0.52, role="carving"):
    """Acute crocketed German High-Gothic *Wimperg* triangular gablet with crocket lugs & finial."""
    yield from rib_chain(
        [(cx - half_w, y0, z), (cx, y_apex, z), (cx + half_w, y0, z)],
        0.42, depth, role, ref_normal=(0, 0, 1),
    )
    # Crocket lugs ascending both raking slopes
    for sgn in (-1.0, 1.0):
        for k in range(5):
            t = (k + 0.5) / 5.5
            gx = cx + sgn * half_w * (1.0 - t)
            gy = y0 + t * (y_apex - y0)
            yield role, block(gx - 0.16, gx + 0.16, gy + 0.15, gy + 0.55, z - 0.18, z + 0.18)
    # Pierced vertical tracery mullions inside the Wimperg triangle
    for kx in (-0.45, 0.0, 0.45):
        mx = cx + kx * half_w
        my_top = y0 + (1.0 - abs(kx)) * (y_apex - y0) - 0.4
        if my_top > y0 + 0.6:
            yield "tracery", block(mx - 0.09, mx + 0.09, y0 + 0.2, my_top, z - 0.12, z + 0.12)
    # Crowning finial fleur-de-lis
    yield role, frustum(0.32, 0.06, y_apex - 0.1, y_apex + 2.4, cx, z, sections=6)


def _cologne_openwork_spire(cx, cz, y0, y1, r_base, n_tiers=12):
    """Colossal 36 m German Rayonnant pierced openwork stone-lace spire (*Maßwerkhelm*) + giant Kreuzblume!"""
    r_top = 0.42
    # 8 heavy crocketed corner spire ribs
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        pts = [
            (cx + (r_base * (1 - t) + r_top * t) * cos(a), y0 + t * (y1 - y0), cz + (r_base * (1 - t) + r_top * t) * sin(a))
            for t in np.linspace(0.0, 1.0, n_tiers + 1)
        ]
        yield from rib_chain(pts, 0.34, 0.38, "limestone")
        # Bold Gothic crockets marching all the way up all 8 edges!
        for j in range(n_tiers):
            t = (j + 0.5) / n_tiers
            cy = y0 + t * (y1 - y0)
            cr = r_base * (1 - t) + r_top * t
            lx, lz = cx + (cr + 0.28) * cos(a), cz + (cr + 0.28) * sin(a)
            yield "carving", block(lx - 0.18, lx + 0.18, cy - 0.14, cy + 0.28, lz - 0.18, lz + 0.18)

    # 12 tiers of pierced horizontal tracery rings & X-lattice stone-lace struts (transparent sky-filled spire!)
    for j in range(n_tiers):
        t0, t1 = j / n_tiers, (j + 1) / n_tiers
        ya, yb = y0 + t0 * (y1 - y0), y0 + t1 * (y1 - y0)
        ra = r_base * (1 - t0) + r_top * t0
        rb = r_base * (1 - t1) + r_top * t1
        ring_pts = [(cx + ra * cos(k * tau / 8.0 + pi / 8.0), ya, cz + ra * sin(k * tau / 8.0 + pi / 8.0)) for k in range(8)]
        yield from rib_chain(ring_pts, 0.22, 0.24, "tracery", closed=True)
        for k in range(8):
            a0 = k * tau / 8.0 + pi / 8.0
            a1 = (k + 1) * tau / 8.0 + pi / 8.0
            p00 = (cx + ra * cos(a0), ya, cz + ra * sin(a0))
            p01 = (cx + ra * cos(a1), ya, cz + ra * sin(a1))
            p10 = (cx + rb * cos(a0), yb, cz + rb * sin(a0))
            p11 = (cx + rb * cos(a1), yb, cz + rb * sin(a1))
            yield from strut(p00, p11, 0.14, 0.16, "tracery")
            yield from strut(p01, p10, 0.14, 0.16, "tracery")

    # Cologne's Iconic Colossal *Kreuzblume* (Giant 5.5 m Carved Stone Cruciform Finial Flower!)
    yield "carving", cylinder(0.32, y1 - 0.2, y1 + 4.8, cx, cz, sections=8)
    for ky, arm in ((y1 + 1.4, 1.55), (y1 + 3.1, 1.20)):
        yield "carving", block(cx - arm, cx + arm, ky - 0.25, ky + 0.32, cz - 0.26, cz + 0.26)
        yield "carving", block(cx - 0.26, cx + 0.26, ky - 0.25, ky + 0.32, cz - arm, cz + arm)
    yield "gold", frustum(0.45, 0.08, y1 + 4.6, y1 + 6.2, cx, cz, sections=8)


def _twin_west_towers_and_facade():
    """Twin 123 m Rayonnant West Towers, triple Wimperg portals, giant central West Window & openwork spires!"""
    zf = Z_FAC
    # Broad cathedral plateau plinth & nave pavement
    yield "plinth", block(-AISLE2_X - 3.6, AISLE2_X + 3.6, 0.0, Y_FLOOR, zf - 5.5, NAVE_ZS[-1] + 2.5)
    for ix in range(12):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-18.0 + ix * 3.0, -15.0 + ix * 3.0, Y_FLOOR, Y_FLOOR + 0.12, -16.0 + iz * 2.8, -13.2 + iz * 2.8)

    # 1. CENTRAL WEST BAY (between twin towers, x in [-7.6, +7.6]):
    #    - Colossal Splayed St. Peter's Central Portal + towering acute Wimperg gable
    #    - Giant 6-light Rayonnant West Lancet Window (y = 23..46 m!)
    #    - Steep Crocketed Openwork Central West Gable (y = 46..63 m!)
    for ring in range(4):
        sp = 9.4 - ring * 1.15
        rs = 6.2 - ring * 0.55
        zr = zf - 2.2 + ring * 0.65
        arc = pointed_arch_points(sp, rs, n_half=7)
        yield from rib_chain([(u, 11.2 + y, zr) for u, y in arc], 0.52, 0.65, "carving" if ring % 2 == 0 else "limestone", ref_normal=(0, 0, 1))
        for sx in (-1.0, 1.0):
            yield "limestone", block(sx * (0.5 * sp + 0.2) - 0.4, sx * (0.5 * sp + 0.2) + 0.4, Y_FLOOR, 11.4, zr - 0.35, zr + 0.35)
    yield "bronze", block(-2.4, 2.4, Y_FLOOR, 8.6, zf + 0.3, zf + 0.7)
    yield "ashlar", block(-7.6, -4.6, Y_FLOOR, Y_ST1, zf - 0.6, zf + 0.8)
    yield "ashlar", block(4.6, 7.6, Y_FLOOR, Y_ST1, zf - 0.6, zf + 0.8)
    yield "ashlar", block(-4.8, 4.8, 17.0, Y_ST1, zf - 0.6, zf + 0.8)
    yield from _wimperg_gable(0.0, 14.5, 25.5, zf - 2.45, 5.2, depth=0.65)
    # Giant 6-light Central West Window (22.5 m tall!)
    yield from gothic_lancet_window(
        0.0, Y_ST1, zf - 0.1, 11.4, 21.8, n_lancets=6, depth=0.62, axis="z",
        n_transoms=6, glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
    )
    yield "ashlar", block(-7.6, 7.6, 44.5, 46.8, zf - 0.6, zf + 0.8)
    # Steep Crocketed Central West Gable soaring to y = 63.5 m!
    yield from _wimperg_gable(0.0, 46.4, 62.5, zf - 0.65, 7.4, depth=0.72)

    # 2. TWIN COLOSSAL 5-STOREY RAYONNANT WEST TOWERS (x = ±13.6, soaring to 123 m!)
    for sx in (-1.0, 1.0):
        tx = sx * TOWER_X
        tz = TOWER_Z
        # 4 Massive Stepped Corner Buttress Piers climbing all 3 square storeys (y = 0.8..67.5)
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                bx = tx + cx_s * TOWER_HW
                bz = tz + cz_s * TOWER_HW
                for y0, y1, hw in ((Y_FLOOR, Y_ST1, 1.65), (Y_ST1, Y_ST2, 1.45), (Y_ST2, Y_ST3, 1.25)):
                    yield "buttress", block(bx - hw, bx + hw, y0, y1, bz - hw, bz + hw)
                    yield "carving", block(bx - hw - 0.12, bx + hw + 0.12, y1 - 0.4, y1 + 0.15, bz - hw - 0.12, bz + hw + 0.12)
                # Soaring corner pinnacle turret framing the octagonal drum transition (y = 67.5..83.5 m!)
                yield from pinnacle(bx, bz, Y_ST3, shaft_h=5.2, spire_h=11.0, width=1.85)
                # Diagonal flying buttress leaping from each corner turret into the octagonal lantern drum!
                yield from strut(
                    (bx - cx_s * 0.6, Y_ST3 + 4.5, bz - cz_s * 0.6),
                    (tx + cx_s * 3.8, Y_ST3 + 11.5, tz + cz_s * 3.8),
                    0.55, 0.72, "carving",
                )

        # Flanking Tower Portal + Wimperg Gable on the West front (Storey 1)
        yield from _wimperg_gable(tx, 12.2, 22.8, zf - 1.45, 4.4, depth=0.55)
        yield "bronze", block(tx - 1.8, tx + 1.8, Y_FLOOR, 7.6, zf - 0.2, zf + 0.3)

        # Square Tower Storeys 1, 2, 3 on all 4 faces: giant 4-light Rayonnant tracery windows + Wimperg gables!
        for y0, y1, is_belfry in ((Y_FLOOR, Y_ST1, False), (Y_ST1, Y_ST2, False), (Y_ST2, Y_ST3, True)):
            g_roles = ("slate", "oak") if is_belfry else ("glass_blue", "glass_gold", "glass_red")
            for face_ax, fpos in (("z", tz - TOWER_HW), ("z", tz + TOWER_HW), ("x", tx - TOWER_HW), ("x", tx + TOWER_HW)):
                if face_ax == "z":
                    yield "ashlar", block(tx - TOWER_HW, tx + TOWER_HW, y0, y0 + 2.4, fpos - 0.6, fpos + 0.6)
                    yield "ashlar", block(tx - TOWER_HW, tx + TOWER_HW, y1 - 2.4, y1, fpos - 0.6, fpos + 0.6)
                    if y0 > 10.0 or fpos > tz:
                        yield from gothic_lancet_window(
                            tx, y0 + 2.4, fpos, 8.2, y1 - y0 - 4.8, n_lancets=4, depth=0.58, axis="z",
                            n_transoms=5, glass_roles=g_roles,
                        )
                    if is_belfry:
                        # Giant crowning Wimperg gablet on North/South/West/East belfry faces!
                        yield from _wimperg_gable(tx, y1 - 3.0, y1 + 6.8, fpos + (0.65 if fpos > tz else -0.65), 4.4, depth=0.52)
                else:
                    yield "ashlar", block(fpos - 0.6, fpos + 0.6, y0, y0 + 2.4, tz - TOWER_HW, tz + TOWER_HW)
                    yield "ashlar", block(fpos - 0.6, fpos + 0.6, y1 - 2.4, y1, tz - TOWER_HW, tz + TOWER_HW)
                    yield from gothic_lancet_window(
                        fpos, y0 + 2.4, tz, 8.2, y1 - y0 - 4.8, n_lancets=4, depth=0.58, axis="x",
                        n_transoms=5, glass_roles=g_roles,
                    )

        # Storey 4: Pierced Octagonal Transition Lantern Drum (y = 67.5..85.0 m, R = 5.1 m) with 8 corner pinnacles!
        r_oct = 5.0
        for k in range(8):
            a0 = k * pi / 4.0 - pi / 8.0
            a1 = a0 + pi / 4.0
            am = 0.5 * (a0 + a1)
            px, pz = tx + r_oct * cos(a0), tz + r_oct * sin(a0)
            yield "buttress", frustum(0.85, 0.74, Y_ST3 - 0.5, Y_OCT_TOP, px, pz, sections=8, phase=pi / 8.0)
            yield from pinnacle(px, pz, Y_OCT_TOP, shaft_h=2.0, spire_h=4.6, width=0.92)
            # Open belfry traceried arch between octagonal drum piers
            x0, z0 = tx + r_oct * cos(a0), tz + r_oct * sin(a0)
            x1, z1 = tx + r_oct * cos(a1), tz + r_oct * sin(a1)
            fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
            mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            # Simple vertical mullions inside the open octagonal drum face
            for frac in (0.33, 0.67):
                ux = x0 + frac * (x1 - x0)
                uz = z0 + frac * (z1 - z0)
                yield "tracery", cylinder(0.14, Y_ST3 + 1.5, Y_OCT_TOP - 2.0, ux, uz, sections=6)
            yield from strut((x0, Y_OCT_TOP - 1.2, z0), (x1, Y_OCT_TOP - 1.2, z1), 0.55, 1.4, "carving")

        # Storey 5: COLOSSAL 36 m PIERCED OPENWORK STONE-LACE SPIRE (*Maßwerkhelm*) + GIANT *Kreuzblume*!
        yield from _cologne_openwork_spire(tx, tz, Y_OCT_TOP, Y_SPIRE_TOP, r_base=4.85, n_tiers=12)


def _five_aisled_high_gothic_nave():
    """Soaring 38 m-vault five-aisled High-Gothic nave, double-leap flying buttresses, slate roof & crossing flèche."""
    for z in NAVE_ZS:
        for sx in (-1.0, 1.0):
            # Tall slender High-Gothic nave compound pier & intermediate aisle pier
            yield from clustered_pier(sx * HALF_N, z, Y_FLOOR + 0.12, Y_VAULT_SPR, r_core=0.62, n_shafts=8, r_shaft=0.14, annulet_ys=(13.5, 20.0))
            yield from clustered_pier(sx * AISLE1_X, z, Y_FLOOR + 0.12, 14.5, r_core=0.45, n_shafts=4, r_shaft=0.12)
            # Outer buttress pier & intermediate buttress pier crowned by bristling German pinnacles!
            bx = sx * (AISLE2_X + 1.0)
            ix = sx * AISLE1_X
            yield "buttress", block(bx - 1.3, bx + 1.3, Y_FLOOR, 27.5, z - 0.72, z + 0.72)
            yield from pinnacle(bx, z, 27.5, shaft_h=2.8, spire_h=5.2, width=1.30)
            yield "buttress", block(ix - 0.72, ix + 0.72, 16.0, 32.5, z - 0.62, z + 0.62)
            yield from pinnacle(ix, z, 32.5, shaft_h=2.4, spire_h=4.6, width=1.05)
            # Double-tier, double-leap flying buttresses bracing the soaring 38 m Cologne nave vaults!
            for y_a, y_b, x0, x1 in (
                (20.5, 26.8, bx - sx * 0.8, ix),
                (25.2, 31.4, bx - sx * 0.8, ix),
                (26.8, 33.4, ix, sx * (HALF_N + 0.3)),
                (31.4, 37.6, ix, sx * (HALF_N + 0.3)),
            ):
                pts = [(x0 + t * (x1 - x0), y_a + t * (y_b - y_a) + 1.3 * sin(pi * t), z) for t in np.linspace(0.0, 1.0, 7)]
                yield from rib_chain(pts, 0.45, 0.56, "buttress", ref_normal=(0, 0, 1))

    for ib in range(len(NAVE_ZS) - 1):
        za, zb = NAVE_ZS[ib], NAVE_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Soaring 37.5 m-crown High-Gothic ribbed stone vault!
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="rib", role_web="vault", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.28, rib_h=0.36, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=False,
        )
        for sx in (-1.0, 1.0):
            # Arcade arch, glazed Rayonnant triforium & soaring clerestory stained glass (y = 20..36 m!)
            arc = pointed_arch_points(zb - za, 3.6, n_half=6)
            yield from rib_chain([(sx * HALF_N, 13.8 + y, zm + u) for u, y in arc], 0.50, 0.64, "carving", ref_normal=(1, 0, 0))
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.18), 18.2, zm, 4.8, 17.8, n_lancets=4, depth=0.44, axis="x",
                n_transoms=6, glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )
            yield "ashlar", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, 36.0, Y_NAVE_EAVE + 0.4, za + 0.4, zb - 0.4)
            # Double side-aisle vaults, outer wall windows & slate roofs
            for xa_r, xb_r in ((HALF_N, AISLE1_X), (AISLE1_X, AISLE2_X)):
                xa, xb = (xa_r, xb_r) if sx > 0 else (-xb_r, -xa_r)
                yield from quadripartite_vault(
                    xa, xb, za, zb, 13.5, 17.2,
                    role_rib="rib", role_web="vault", role_boss="carving",
                    n_seg=5, n_courses=3, rib_w=0.18, rib_h=0.24, web_t=0.14,
                    include_transverse=(ib == 0, True), include_ridge=False,
                )
            ox = sx * AISLE2_X
            yield "ashlar", block(ox - 0.38, ox + 0.38, Y_FLOOR, 3.4, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(ox, 3.4, zm, 4.4, 12.6, n_lancets=3, depth=0.38, axis="x", n_transoms=4, glass_roles=("glass_blue", "glass_gold", "glass_red"))
            yield "ashlar", block(ox - 0.38, ox + 0.38, 16.0, 17.8, za + 0.5, zb - 0.5)
            yield "slate", hexa(
                (sx * (HALF_N + 0.4), 20.6, za), (sx * (AISLE2_X + 0.4), 17.4, za),
                (sx * (HALF_N + 0.4), 20.9, za), (sx * (AISLE2_X + 0.4), 17.7, za),
                (sx * (HALF_N + 0.4), 20.6, zb), (sx * (AISLE2_X + 0.4), 17.4, zb),
                (sx * (HALF_N + 0.4), 20.9, zb), (sx * (AISLE2_X + 0.4), 17.7, zb),
            )
            # Steep dark slate nave roof (y = 38..52.5 m)
            for jc in range(5):
                t0, t1 = jc / 5.0, (jc + 1) / 5.0
                xa, xb = sx * (HALF_N + 0.65) * (1.0 - t0), sx * (HALF_N + 0.65) * (1.0 - t1)
                ya, yb = Y_NAVE_EAVE + t0 * (Y_NAVE_RIDGE - Y_NAVE_EAVE), Y_NAVE_EAVE + t1 * (Y_NAVE_RIDGE - Y_NAVE_EAVE)
                yield "slate", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.25, za), (xb, yb + 0.25, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.25, zb), (xb, yb + 0.25, zb),
                )

    # Slender Iron-and-Lead Crossing Flèche (*Vierungsturm*) rising behind the twin towers at z = +16.0!
    fz = 16.0
    yield "lead", frustum(2.1, 1.8, Y_NAVE_RIDGE - 1.5, Y_NAVE_RIDGE + 7.5, 0.0, fz, sections=8, phase=pi / 8.0)
    yield "lead", frustum(1.65, 0.12, Y_NAVE_RIDGE + 7.5, Y_NAVE_RIDGE + 34.0, 0.0, fz, sections=8, phase=pi / 8.0)
    yield "gold", frustum(0.42, 0.08, Y_NAVE_RIDGE + 33.8, Y_NAVE_RIDGE + 37.5, 0.0, fz, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Cologne Cathedral."""
    yield from _twin_west_towers_and_facade()
    yield from _five_aisled_high_gothic_nave()
