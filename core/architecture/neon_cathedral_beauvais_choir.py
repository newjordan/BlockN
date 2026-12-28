"""Beauvais Cathedral Choir (1225-1272, rebuilt 1284) — Tallest Gothic Vault in History (48.5 m) & Double-Leap Giant Flyers.

The absolute structural zenith of French High-Gothic vertical audacity:
  - **48.5 m Vault Crown Height** over a `14.4 m` choir span (`3.37:1` height-to-width
    ratio — the tallest Gothic masonry vault ever constructed!).
  - **Colossal Triple-Tier, Double-Leap Flying Buttresses**: two successive masonry
    arcs leaping across BOTH the inner (`7.2..14.4 m`) and outer (`14.4..21.6 m`)
    ambulatory aisles at three stacked vertical tiers (`y = 21..46 m`), anchored by
    two towering ranks of freestanding pinnacled buttress piers.
  - **Historic Structural Iron/Bronze Tie-Rods (`tirants`)**: horizontal tension
    rods clamping the outer flyers and intermediate piers against wind sway.
  - **Wall-of-Light Rayonnant Choir & 7-Sided Radiating Chevet**: `21 m`-tall
    ground arcades with post-1284 intermediate reinforcing piers, glazed triforium,
    `18 m`-tall clerestory windows, and 7 polygonal radiating apse chapels.
  - **Iconic Unfinished West Transept Closing Wall**: Beauvais's legendary abrupt
    western masonry curtain where the nave was never built.
"""
from math import cos, pi, sin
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
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; West unfinished closing wall at z = -14.0, 4-bay Choir z = -14..+10, 7-sided Chevet z > +10)
Y_FLOOR = 0.8
BAY_ZS = (-14.0, -8.0, -2.0, 4.0, 10.0)
Z_APSE = 10.0
HALF_C = 7.2        # 14.4 m clear choir span -> 48.5 / 14.4 = 3.37:1 vertical ratio!
MID_X = 14.4        # Intermediate buttress pier rank (between inner & outer aisles)
OUT_X = 21.6        # Colossal outer flying-buttress abutment pier rank
Y_ARCADE = 20.8     # World-record 20.8 m tall ground arcade!
Y_TRIF0 = 22.0
Y_TRIF1 = 28.0
Y_VAULT_SPR = 34.5
Y_VAULT_CR = 48.5   # Tallest Gothic stone vault in history (48.5 m)!
Y_EAVE = 49.5
Y_RIDGE = 64.0


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="z"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.4, y_cr - y_spr), n_half=n_half)
    if axis == "z":
        return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]
    return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]


def _choir_bays_and_double_leap_flyers():
    """4 soaring choir bays with 48.5 m ribbed vaults, double aisles, triple-tier double-leap flyers & tie-rods!"""
    # Terraced Picardy limestone plinth & checkered choir floor
    yield "plinth", block(-OUT_X - 3.0, OUT_X + 3.0, 0.0, Y_FLOOR, -18.0, Z_APSE + OUT_X + 3.0)
    for ix in range(14):
        for iz in range(14):
            cx = -13.0 + ix * 2.0
            cz = -13.0 + iz * 2.4
            if abs(cx) <= MID_X - 0.5 and (cz <= Z_APSE or np.hypot(cx, cz - Z_APSE) <= MID_X - 0.5):
                role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
                yield role, block(cx - 1.0, cx + 1.0, Y_FLOOR, Y_FLOOR + 0.14, cz - 1.2, cz + 1.2)

    # Pier & Double-Leap Triple-Tier Flying Buttress Ranks at every choir bay line!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # 1. Soaring 20.8 m Main Choir Clustered Pier + continuous upper vaulting shafts to 34.5 m
            yield from clustered_pier(
                sx * HALF_C, z, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.88, n_shafts=8, r_shaft=0.20,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
                annulet_ys=(8.0, 15.0),
            )
            yield from clustered_pier(
                sx * (HALF_C - 0.14), z, Y_ARCADE, Y_VAULT_SPR,
                r_core=0.38, n_shafts=3, r_shaft=0.13,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            # 2. Towering Intermediate Buttress Pier (x = ±14.4 m) rising from floor to y = 44.5 m + Pinnacle!
            mx = sx * MID_X
            yield from clustered_pier(
                mx, z, Y_FLOOR + 0.14, 21.5,
                r_core=0.78, n_shafts=4, r_shaft=0.20,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            yield "buttress", block(mx - 1.15, mx + 1.15, 21.5, 44.5, z - 0.72, z + 0.72)
            yield from pinnacle(mx, z, 44.5, shaft_h=3.0, spire_h=6.8, width=1.65, role_stone="limestone", role_trim="carving")

            # 3. Colossal Outer Abutment Buttress Pier (x = ±21.6 m) rising to y = 40.5 m + Giant Pinnacle!
            ox = sx * OUT_X
            yield "buttress", block(ox - 1.45, ox + 1.45, Y_FLOOR, 22.0, z - 0.92, z + 0.92)
            yield "buttress", block(ox - 1.25, ox + 1.25, 22.0, 40.5, z - 0.80, z + 0.80)
            yield from pinnacle(ox, z, 40.5, shaft_h=3.2, spire_h=7.2, width=1.85, role_stone="limestone", role_trim="carving")

            # 4. TRIPLE-TIER, DOUBLE-LEAP GIANT FLYING BUTTRESSES (inner leap 14.4->7.2 & outer leap 21.6->14.4)!
            for tier, (y_out_lo, y_mid, y_in_hi) in enumerate(((22.5, 26.8, 31.8), (30.5, 35.0, 39.8), (37.5, 42.2, 46.8))):
                # Outer leap: Outer Abutment Pier (21.6) -> Intermediate Pier (14.4)
                pts_out = [
                    (ox + t * (mx - ox), y_out_lo + t * (y_mid - y_out_lo) + 1.35 * sin(pi * t), z)
                    for t in np.linspace(0.0, 1.0, 7)
                ]
                yield from rib_chain(pts_out, 0.56, 0.74, "buttress", ref_normal=(0, 0, 1))
                # Inner leap: Intermediate Pier (14.4) -> High Clerestory Pier (7.2)
                pts_in = [
                    (mx + t * (sx * (HALF_C + 0.35) - mx), y_mid + t * (y_in_hi - y_mid) + 1.35 * sin(pi * t), z)
                    for t in np.linspace(0.0, 1.0, 7)
                ]
                yield from rib_chain(pts_in, 0.56, 0.74, "buttress", ref_normal=(0, 0, 1))
                # Openwork stone colonnette arcade spandrels bracing the upper & middle flyers!
                if tier >= 1:
                    for frac in (0.28, 0.52, 0.76):
                        x_sp = mx + frac * (sx * (HALF_C + 0.35) - mx)
                        y_sp0 = y_mid + frac * (y_in_hi - y_mid) + 1.35 * sin(pi * frac) - 0.1
                        yield "carving", cylinder(0.11, y_sp0 - 3.6, y_sp0, x_sp, z, sections=6)
            # 5. HISTORIC BRONZE/IRON STRUCTURAL TIE-RODS (`tirants`) clamping outer & intermediate flyers against wind sway!
            for yt_rod in (26.5, 34.5, 41.8):
                x0_r, x1_r = sorted((sx * (HALF_C + 0.5), ox))
                yield "bronze", block(x0_r, x1_r, yt_rod - 0.08, yt_rod + 0.08, z - 0.08, z + 0.08)

    # 4 Vaulted High Choir Bays + Post-1284 Intermediate Reinforcing Piers + Double Aisles
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # WORLD-RECORD 48.5 m RIBBED HIGH CHOIR VAULT!
        yield from quadripartite_vault(
            -HALF_C, HALF_C, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.34, rib_h=0.40, web_t=0.22,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        # Post-1284 Sexpartite Intermediate Transverse Rib bisecting each high vault bay!
        pts_mid = _arch_3d(-HALF_C, HALF_C, Y_VAULT_SPR, Y_VAULT_CR, zm, n_half=6, axis="x")
        yield from rib_chain(pts_mid, 0.24, 0.28, "carving", ref_normal=(0, 0, 1))
        for sx in (-1.0, 1.0):
            # Post-1284 Intermediate Slender Reinforcing Pier subdividing the daring 1225 arcade!
            yield from clustered_pier(
                sx * HALF_C, zm, Y_FLOOR + 0.14, Y_ARCADE - 1.2,
                r_core=0.42, n_shafts=4, r_shaft=0.12,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            # Twin ultra-steep lancet ground arcade arches flanking the reinforcing pier!
            for z0_s, z1_s in ((za, zm), (zm, zb)):
                pts_a = _arch_3d(z0_s, z1_s, Y_ARCADE - 1.2, Y_ARCADE + 2.4, sx * HALF_C, n_half=5, axis="z")
                yield from rib_chain(pts_a, 0.56, 0.68, "carving", ref_normal=(1, 0, 0))
            yield "limestone", block(sx * HALF_C - 0.36, sx * HALF_C + 0.36, Y_ARCADE + 1.0, Y_TRIF0, za + 0.3, zb - 0.3)
            # Continuous Glazed Rayonnant Triforium Gallery (y = 22.0..28.0 m)
            yield from gothic_lancet_window(
                sx * (HALF_C + 0.15), Y_TRIF0, zm, zb - za - 0.9, Y_TRIF1 - Y_TRIF0,
                n_lancets=4, depth=0.36, axis="x", n_transoms=1,
                role_tracery="carving", glass_roles=("glass_gold", "glass_blue"),
            )
            # COLOSSAL 18 m-TALL CLERESTORY WALL-OF-LIGHT WINDOWS (y = 28.0..46.8 m)!
            yield from gothic_lancet_window(
                sx * (HALF_C + 0.18), Y_TRIF1, zm, zb - za - 0.9, 18.8,
                n_lancets=4, depth=0.44, axis="x", n_transoms=4,
                role_tracery="carving", glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )
            yield "limestone", block(sx * HALF_C - 0.36, sx * HALF_C + 0.36, 46.6, Y_EAVE + 0.5, za, zb)
            # Inner Aisle Vaults (7.2..14.4 m, y = 14.5..21.0 m) + Sloped Slate Roof
            xa_in, xb_in = sorted((sx * HALF_C, sx * MID_X))
            yield from quadripartite_vault(
                xa_in, xb_in, za, zb, 14.5, 20.6,
                role_rib="carving", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            # Outer Side Chapel Wall & Stained Glass Window along x = ±14.4 m (outer aisle open porch/chapel wall)
            ox_w = sx * MID_X
            yield "limestone", block(ox_w - 0.42, ox_w + 0.42, Y_FLOOR, 4.0, za + 0.6, zb - 0.6)
            yield from gothic_lancet_window(
                ox_w, 4.0, zm, zb - za - 1.4, 15.2, n_lancets=3, depth=0.42, axis="x", n_transoms=3,
                role_tracery="carving", glass_roles=("glass_red", "glass_blue", "glass_gold"),
            )
            yield "limestone", block(ox_w - 0.42, ox_w + 0.42, 19.2, 21.8, za, zb)
            yield "slate", hexa(
                (sx * (HALF_C + 0.4), 22.8, za), (sx * (MID_X + 0.6), 21.2, za),
                (sx * (HALF_C + 0.4), 23.1, za), (sx * (MID_X + 0.6), 21.5, za),
                (sx * (HALF_C + 0.4), 22.8, zb), (sx * (MID_X + 0.6), 21.2, zb),
                (sx * (HALF_C + 0.4), 23.1, zb), (sx * (MID_X + 0.6), 21.5, zb),
            )
            # Steep Slate High Choir Roof soaring from 49.5 m eave to 64.0 m ridge!
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_C + 0.7) * (1.0 - t0), sx * (HALF_C + 0.7) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "slate", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.30, za), (xb, yb + 0.30, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.30, zb), (xb, yb + 0.30, zb),
                )
        # Oak timber roof truss tie-beam & king-post above the 48.5 m vault!
        yield "timber", block(-HALF_C, HALF_C, Y_EAVE + 0.35, Y_EAVE + 0.70, zm - 0.18, zm + 0.18)
        yield "timber", block(-0.18, 0.18, Y_EAVE + 0.65, Y_RIDGE - 0.5, zm - 0.18, zm + 0.18)


def _chevet_apse_and_unfinished_west_wall():
    """7-Sided Radiating Apse Chevet with radial triple-tier flyers + iconic Unfinished West Closing Wall!"""
    # 1. 7-SIDED RADIATING POLYGONAL APSE CHEVET centered at (0, y, Z_APSE = +10.0)!
    n_sides = 7
    r_in = HALF_C
    r_mid = MID_X
    r_out = OUT_X
    apse_angles = [k * pi / n_sides for k in range(n_sides + 1)]  # 0 (+X) through pi/2 (+Z) to pi (-X)

    # Radial apse piers, intermediate ambulatory piers, outer flyer piers & triple-tier radial flying buttresses!
    for k, a in enumerate(apse_angles):
        ca, sa = cos(a), sin(a)
        if 0 < k < n_sides:
            # Main apse pier
            yield from clustered_pier(
                r_in * ca, Z_APSE + r_in * sa, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.72, n_shafts=6, r_shaft=0.18,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            yield from clustered_pier(
                (r_in - 0.12) * ca, Z_APSE + (r_in - 0.12) * sa, Y_ARCADE, Y_VAULT_SPR,
                r_core=0.34, n_shafts=3, r_shaft=0.11,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            # Intermediate radial pier + pinnacle
            mx, mz = r_mid * ca, Z_APSE + r_mid * sa
            yield "buttress", frustum(1.12, 1.02, Y_FLOOR, 44.0, mx, mz, sections=6)
            yield from pinnacle(mx, mz, 44.0, shaft_h=2.8, spire_h=6.2, width=1.55, role_stone="limestone", role_trim="carving")
            # Outer radial abutment pier + giant pinnacle
            ox, oz = r_out * ca, Z_APSE + r_out * sa
            yield "buttress", frustum(1.38, 1.18, Y_FLOOR, 40.0, ox, oz, sections=6)
            yield from pinnacle(ox, oz, 40.0, shaft_h=3.0, spire_h=6.6, width=1.72, role_stone="limestone", role_trim="carving")
            # Radial Triple-Tier Double-Leap Flying Buttresses!
            for y_out_lo, y_mid, y_in_hi in ((22.5, 26.8, 31.8), (30.5, 35.0, 39.8), (37.5, 42.2, 46.8)):
                pts_o = [
                    ((r_out + t * (r_mid - r_out)) * ca, y_out_lo + t * (y_mid - y_out_lo) + 1.2 * sin(pi * t), Z_APSE + (r_out + t * (r_mid - r_out)) * sa)
                    for t in np.linspace(0.0, 1.0, 7)
                ]
                yield from rib_chain(pts_o, 0.50, 0.68, "buttress")
                pts_i = [
                    ((r_mid + t * (r_in + 0.35 - r_mid)) * ca, y_mid + t * (y_in_hi - y_mid) + 1.2 * sin(pi * t), Z_APSE + (r_mid + t * (r_in + 0.35 - r_mid)) * sa)
                    for t in np.linspace(0.0, 1.0, 7)
                ]
                yield from rib_chain(pts_i, 0.50, 0.68, "buttress")
            # Radial structural bronze tie-rod
            yield from strut((r_in * ca, 34.5, Z_APSE + r_in * sa), (ox, 34.5, oz), 0.14, 0.14, "bronze")
            # Radial rib climbing into the 48.5 m polygonal apse vault keystone!
            pts_vr = [
                (r_in * (1.0 - t) * ca, Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * sin(0.5 * pi * t), Z_APSE + r_in * (1.0 - t) * sa)
                for t in np.linspace(0.0, 1.0, 8)
            ]
            yield from rib_chain(pts_vr, 0.30, 0.36, "carving")

    # 7 Radiating Polygonal Apse Facets: Clerestory Windows, Triforium, Vault Severies, Radiating Chapels & Conical Slate Roof!
    yield "gold", frustum(0.85, 0.65, Y_VAULT_CR - 0.45, Y_VAULT_CR + 0.25, 0.0, Z_APSE, sections=8)
    for k in range(n_sides):
        a0, a1 = apse_angles[k], apse_angles[k + 1]
        am = 0.5 * (a0 + a1)
        w_in = 2.0 * r_in * sin(0.5 * (a1 - a0))
        rf_in = r_in * cos(0.5 * (a1 - a0))

        def _apse_facet():
            # Triforium + 18 m Clerestory stained-glass wall on this apse facet
            yield from gothic_lancet_window(0.0, Y_TRIF0, rf_in, w_in - 0.55, Y_TRIF1 - Y_TRIF0, n_lancets=2, depth=0.32, axis="z", n_transoms=1, role_tracery="carving", glass_roles=("glass_gold", "glass_blue"))
            yield from gothic_lancet_window(0.0, Y_TRIF1, rf_in, w_in - 0.55, 18.6, n_lancets=2, depth=0.38, axis="z", n_transoms=4, role_tracery="carving", glass_roles=("glass_red", "glass_blue", "glass_gold"))
            yield "limestone", block(-0.5 * w_in, 0.5 * w_in, 46.5, Y_EAVE + 0.5, rf_in - 0.35, rf_in + 0.35)
            # Radiating Polygonal Apse Chapel protruding outward between r_mid and r_mid + 3.2!
            w_ch = 2.0 * r_mid * sin(0.5 * (a1 - a0)) * 0.84
            rf_ch = r_mid * cos(0.5 * (a1 - a0)) + 2.4
            yield "limestone", block(-0.5 * w_ch, 0.5 * w_ch, Y_FLOOR, 3.8, rf_ch - 0.45, rf_ch + 0.45)
            yield from gothic_lancet_window(0.0, 3.8, rf_ch, w_ch - 0.7, 14.4, n_lancets=2, depth=0.40, axis="z", n_transoms=3, role_tracery="carving", glass_roles=("glass_blue", "glass_red", "glass_gold"))
            yield "limestone", block(-0.5 * w_ch, 0.5 * w_ch, 18.2, 20.5, rf_ch - 0.45, rf_ch + 0.45)
            # Conical chapel roof
            yield "slate", hexa(
                (-0.52 * w_ch, 20.4, rf_ch + 0.4), (0.52 * w_ch, 20.4, rf_ch + 0.4),
                (-0.52 * w_ch, 20.7, rf_ch + 0.4), (0.52 * w_ch, 20.7, rf_ch + 0.4),
                (-0.42 * w_ch, 23.0, rf_ch - 3.0), (0.42 * w_ch, 23.0, rf_ch - 3.0),
                (-0.42 * w_ch, 23.3, rf_ch - 3.0), (0.42 * w_ch, 23.3, rf_ch - 3.0),
            )
        for role, m in rot_y(_apse_facet(), am - 0.5 * pi):
            m.vertices[:, 2] += Z_APSE
            yield role, m

        # Polygonal High Apse Vault Webs & Conical Slate Apse Roof!
        for jc in range(4):
            t0, t1 = jc / 4.0, (jc + 1) / 4.0
            r0v, r1v = r_in * (1.0 - t0), max(0.25, r_in * (1.0 - t1))
            y0v = Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * sin(0.5 * pi * t0)
            y1v = Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * sin(0.5 * pi * t1)
            yield "vault", hexa(
                (r0v * cos(a0), y0v, Z_APSE + r0v * sin(a0)), (r0v * cos(a1), y0v, Z_APSE + r0v * sin(a1)),
                (r0v * cos(a0), y0v + 0.22, Z_APSE + r0v * sin(a0)), (r0v * cos(a1), y0v + 0.22, Z_APSE + r0v * sin(a1)),
                (r1v * cos(a0), y1v, Z_APSE + r1v * sin(a0)), (r1v * cos(a1), y1v, Z_APSE + r1v * sin(a1)),
                (r1v * cos(a0), y1v + 0.22, Z_APSE + r1v * sin(a0)), (r1v * cos(a1), y1v + 0.22, Z_APSE + r1v * sin(a1)),
            )
            r0r, r1r = (r_in + 0.7) * (1.0 - t0), max(0.22, (r_in + 0.7) * (1.0 - t1))
            y0r = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE)
            y1r = Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
            yield "slate", hexa(
                (r0r * cos(a0), y0r, Z_APSE + r0r * sin(a0)), (r0r * cos(a1), y0r, Z_APSE + r0r * sin(a1)),
                (r0r * cos(a0), y0r + 0.30, Z_APSE + r0r * sin(a0)), (r0r * cos(a1), y0r + 0.30, Z_APSE + r0r * sin(a1)),
                (r1r * cos(a0), y1r, Z_APSE + r1r * sin(a0)), (r1r * cos(a1), y1r, Z_APSE + r1r * sin(a1)),
                (r1r * cos(a0), y1r + 0.30, Z_APSE + r1r * sin(a0)), (r1r * cos(a1), y1r + 0.30, Z_APSE + r1r * sin(a1)),
            )
    # Gilt bronze apse roof finial crowning the 64 m east roof cone!
    yield "gold", frustum(0.32, 0.08, Y_RIDGE - 0.2, Y_RIDGE + 4.8, 0.0, Z_APSE, sections=8)
    yield "gold", block(-1.1, 1.1, Y_RIDGE + 3.4, Y_RIDGE + 3.75, Z_APSE - 0.14, Z_APSE + 0.14)

    # 2. ICONIC UNFINISHED WEST CLOSING WALL (z = -14.0): abrupt stone & timber-braced masonry wall where the nave was never built!
    zw = BAY_ZS[0]
    yield "limestone", block(-MID_X, MID_X, Y_FLOOR, 21.6, zw - 0.8, zw + 0.2)
    yield "limestone", block(-HALF_C - 0.4, HALF_C + 0.4, 21.6, Y_EAVE, zw - 0.8, zw + 0.2)
    # Giant raking buttresses & dark oak bracing beams shoring up the unfinished West Wall!
    for sx in (-4.8, 0.0, 4.8):
        yield "buttress", block(sx - 0.72, sx + 0.72, Y_FLOOR, 36.0, zw - 2.3, zw - 0.7)
        yield "timber", block(sx - 0.28, sx + 0.28, Y_FLOOR + 2.0, 46.5, zw - 1.15, zw - 0.75)
    # West gable closing the 64 m steep slate roof cleanly
    for k in range(7):
        t0, t1 = k / 7.0, (k + 1) / 7.0
        hw = (HALF_C + 0.4) * (1.0 - t0)
        y0, y1 = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
        if hw > 0.35:
            yield "limestone", block(-hw, hw, y0, y1 + 0.2, zw - 0.8, zw + 0.2)
    # Great West High Altar Baldachin & Chancel Screen inside the soaring 48.5 m choir!
    yield "gold", block(-2.4, 2.4, Y_FLOOR + 0.14, Y_FLOOR + 1.4, Z_APSE - 1.2, Z_APSE + 1.2)
    for ax in (-2.2, 2.2):
        for az in (Z_APSE - 1.0, Z_APSE + 1.0):
            yield "gold", cylinder(0.18, Y_FLOOR + 1.3, Y_FLOOR + 9.2, ax, az, sections=8)
    yield "gold", frustum(3.2, 0.4, Y_FLOOR + 9.0, Y_FLOOR + 12.8, 0.0, Z_APSE, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Beauvais Cathedral Choir."""
    yield from _choir_bays_and_double_leap_flyers()
    yield from _chevet_apse_and_unfinished_west_wall()
