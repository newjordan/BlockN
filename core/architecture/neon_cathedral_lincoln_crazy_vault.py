"""Lincoln Cathedral (1192-1311) — St. Hugh's Asymmetric 'Crazy Vault', Screen West Front & Triple-Tower Minster.

One of the supreme experimental laboratories of English Gothic vault engineering:
  - **St. Hugh's Choir Asymmetric "Crazy Vault" (`1192`)**: the world's first
    tierceron-and-ridge-rib stone vault — featuring Lincoln's celebrated
    **syncopated asymmetrical triradial ribs**, where alternating left and
    right vault severies strike the continuous central ridge rib at staggered
    one-third / two-thirds bay offsets!
  - **Colossal Triple-Tower Silhouette**: the monumental `83 m` Central Broad
    Tower (tallest building in the world 1311-1549 before its spire fell)
    flanked by twin `63 m` West Towers soaring above the wide **Early-English
    Arcaded Screen West Front** with three cavernous Norman portal recesses.
  - **Double-Layered Syncopated Choir Wall Arcading**: staggered overlapping
    lancet arcades on Purbeck marble shafts lining the choir aisles.
  - **Great East Eight-Light Angel Choir Window** & Bishop's Eye Transept Rose.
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
    pinnacle,
    pointed_arch_points,
    quadripartite_vault,
    rib_chain,
    rose_window,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up):
# - Wide Screen West Front & Twin 63 m West Towers at z = -22.0
# - 5-bay St. Hugh's Choir / Nave z = -18..+12 (featuring the Asymmetric "Crazy Vault"!)
# - 83 m Central Broad Crossing Tower & Transepts at z = +18.0
Y_FLOOR = 0.8
BAY_ZS = (-18.0, -12.0, -6.0, 0.0, 6.0, 12.0)
CROSS_Z = 18.0
HALF_N = 5.6
AISLE_X = 11.8
Y_ARCADE = 11.4
Y_TRIF1 = 15.8
Y_VAULT_SPR = 17.6
Y_VAULT_CR = 25.0
Y_EAVE = 26.0
Y_RIDGE = 33.8
Y_WEST_T = 57.5      # Twin West Towers parapet (~63.5 m to pinnacle tips)
Y_BROAD_T = 76.0     # Colossal Central Broad Tower parapet (~83.5 m to pinnacle tips!)


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="z"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.3, y_cr - y_spr), n_half=n_half)
    if axis == "z":
        return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]
    return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]


def _st_hugh_crazy_vault_bay(za, zb, ib):
    """Lincoln's world-famous 1192 Asymmetric 'Crazy Vault' bay!

    Unlike standard symmetrical diagonal vaults, St. Hugh's Vault springs THREE ribs from
    each side pier to STAGGERED asymmetric points along the continuous central ridge rib:
      - Left (-X) springer at za fans to z = za + 1/3*L and z = za + 2/3*L,
      - Right (+X) springer at za fans to z = za + 1/6*L and z = za + 1/2*L (syncopated!)
    creating Lincoln's unmistakable diagonal asymmetrical rib dance!
    """
    L = zb - za
    # 1. Coursed limestone vault shell (severies) curving cleanly from walls (-HALF_N, +HALF_N) to crown Y_VAULT_CR
    n_u = 6
    for sx in (-1.0, 1.0):
        for ju in range(n_u):
            t0, t1 = ju / n_u, (ju + 1) / n_u
            x0, x1 = sx * HALF_N * (1.0 - t0), sx * HALF_N * (1.0 - t1)
            y0 = Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * sin(0.5 * pi * t0)
            y1 = Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * sin(0.5 * pi * t1)
            yield "vault", hexa(
                (x0, y0, za), (x1, y1, za), (x0, y0 + 0.22, za), (x1, y1 + 0.22, za),
                (x0, y0, zb), (x1, y1, zb), (x0, y0 + 0.22, zb), (x1, y1 + 0.22, zb),
            )

    # 2. World's FIRST Continuous Longitudinal Ridge Rib (`x = 0, y = Y_VAULT_CR - 0.12`)!
    yield "gold", block(-0.16, 0.16, Y_VAULT_CR - 0.30, Y_VAULT_CR + 0.05, za, zb)

    # 3. Bold Transverse Arch separating bays
    if ib == 0:
        pts_t0 = _arch_3d(-HALF_N, HALF_N, Y_VAULT_SPR, Y_VAULT_CR - 0.05, za, n_half=6, axis="x")
        yield from rib_chain(pts_t0, 0.30, 0.36, "carving", ref_normal=(0, 0, 1))
    pts_t1 = _arch_3d(-HALF_N, HALF_N, Y_VAULT_SPR, Y_VAULT_CR - 0.05, zb, n_half=6, axis="x")
    yield from rib_chain(pts_t1, 0.30, 0.36, "carving", ref_normal=(0, 0, 1))

    # 4. **ST. HUGH'S SIGNATURE ASYMMETRIC SYNCOPATED TRIRADIAL RIBS**!
    # Left (-X) & Right (+X) springers aim at STAGGERED asymmetric ridge bosses (`z_boss_L` vs `z_boss_R`)!
    z_l1 = za + 0.32 * L
    z_l2 = za + 0.68 * L
    z_r1 = za + 0.18 * L
    z_r2 = za + 0.82 * L
    z_mid = za + 0.50 * L

    # Gilded carved foliate bosses marking every staggered asymmetric rib intersection along the central ridge!
    for zb_boss in (z_r1, z_l1, z_mid, z_l2, z_r2):
        yield "gold", frustum(0.32, 0.22, Y_VAULT_CR - 0.42, Y_VAULT_CR - 0.05, 0.0, zb_boss, sections=8)

    def _curved_rib(x_start, z_start, z_ridge_target, role="carving"):
        pts = []
        for s in np.linspace(0.0, 1.0, 8):
            x_s = x_start * (1.0 - s)
            z_s = z_start + (z_ridge_target - z_start) * s
            y_s = Y_VAULT_SPR + (Y_VAULT_CR - 0.12 - Y_VAULT_SPR) * sin(0.5 * pi * s)
            pts.append((x_s, y_s, z_s))
        yield from rib_chain(pts, 0.24, 0.28, role)

    # Left (-X) asymmetric triradial fan: (za -> z_l1, z_mid) & (zb -> z_l2, z_mid)!
    yield from _curved_rib(-HALF_N, za, z_l1, "carving")
    yield from _curved_rib(-HALF_N, za, z_mid, "travertine")
    yield from _curved_rib(-HALF_N, zb, z_l2, "carving")
    yield from _curved_rib(-HALF_N, zb, z_mid, "travertine")

    # Right (+X) staggered out-of-phase triradial fan: (za -> z_r1, z_l2) & (zb -> z_r2, z_l1)!
    # Notice how right-hand ribs cross diagonally to OPPOSITE staggered ridge bosses — the iconic "Crazy Vault" asymmetry!
    yield from _curved_rib(HALF_N, za, z_r1, "carving")
    yield from _curved_rib(HALF_N, za, z_l2, "travertine")
    yield from _curved_rib(HALF_N, zb, z_r2, "carving")
    yield from _curved_rib(HALF_N, zb, z_l1, "travertine")


def _choir_nave_and_syncopated_aisles():
    """5-bay Early-English Choir/Nave with St. Hugh's Crazy Vault, Purbeck shafts, syncopated arcading & flyers!"""
    # Lincolnshire honey-limestone plinth & checkered nave floor
    yield "plinth", block(-22.5, 22.5, 0.0, Y_FLOOR, -26.5, CROSS_Z + 12.5)
    for ix in range(12):
        for iz in range(16):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-12.0 + ix * 2.0, -10.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -18.0 + iz * 2.1, -15.9 + iz * 2.1)

    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Early-English Clustered Pier with dark detached Purbeck-marble shafts (`slate` colonnettes around honey limestone core!)
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.72, n_shafts=8, r_shaft=0.15,
                role_stone="travertine", role_shaft="slate", role_cap="carving",
                annulet_ys=(5.5, 8.5),
            )
            yield from clustered_pier(
                sx * (HALF_N - 0.12), z, Y_ARCADE, Y_VAULT_SPR,
                r_core=0.28, n_shafts=3, r_shaft=0.10,
                role_stone="travertine", role_shaft="slate", role_cap="carving",
            )
            # Outer buttress pier, pinnacle & flying buttress supporting St. Hugh's Crazy Vault!
            bx = sx * (AISLE_X + 0.9)
            yield "buttress", block(bx - 0.72, bx + 0.72, Y_FLOOR, 20.5, z - 0.65, z + 0.65)
            yield from pinnacle(bx, z, 20.5, shaft_h=1.8, spire_h=4.2, width=1.15, role_stone="travertine", role_trim="carving")
            pts_f = [(bx + t * (sx * (HALF_N + 0.3) - bx), 17.5 + t * 5.8 + 0.95 * sin(pi * t), z) for t in np.linspace(0.0, 1.0, 7)]
            yield from rib_chain(pts_f, 0.38, 0.48, "buttress", ref_normal=(0, 0, 1))

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # **ST. HUGH'S ASYMMETRIC CRAZY VAULT**!
        yield from _st_hugh_crazy_vault_bay(za, zb, ib)
        for sx in (-1.0, 1.0):
            pts_a = _arch_3d(za, zb, Y_ARCADE, Y_ARCADE + 3.6, sx * HALF_N, n_half=5, axis="z")
            yield from rib_chain(pts_a, 0.62, 0.72, "carving", ref_normal=(1, 0, 0))
            yield "travertine", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, Y_ARCADE + 2.2, Y_ARCADE + 3.0, za + 0.3, zb - 0.3)
            # Early-English Gallery Triforium with dark Purbeck colonnettes (`y = 14.4..16.8`)
            for kt in range(5):
                zt = za + 0.6 + kt * ((zb - za - 1.2) / 4.0)
                yield "slate", cylinder(0.11, Y_ARCADE + 3.0, Y_TRIF1 + 1.0, sx * (HALF_N - 0.08), zt, sections=6)
            yield "travertine", block(sx * HALF_N - 0.38, sx * HALF_N + 0.38, Y_TRIF1 + 0.9, Y_VAULT_SPR, za, zb)
            # Triple-Lancet Early-English Clerestory Window (`y = 17.6..25.2`)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.16), Y_VAULT_SPR, zm, zb - za - 1.0, 7.6,
                n_lancets=3, depth=0.38, axis="x", n_transoms=2,
                role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "travertine", block(sx * HALF_N - 0.38, sx * HALF_N + 0.38, 25.0, Y_EAVE + 0.3, za, zb)
            # Side Aisle Vault + **SYNCOPATED DOUBLE-LAYERED CHOIR WALL ARCADING** on Purbeck shafts!
            xa_a, xb_a = sorted((sx * HALF_N, sx * AISLE_X))
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_ARCADE, 14.5,
                role_rib="carving", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.20, rib_h=0.24, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            ox = sx * AISLE_X
            yield "travertine", block(ox - 0.45, ox + 0.45, Y_FLOOR, 4.4, za + 0.4, zb - 0.4)
            # Staggered double-layer syncopated Purbeck dado arcading along inner aisle wall (`y = 1.0..4.3`)!
            for ks in range(4):
                z_front = za + 0.75 + ks * 1.5
                z_back = za + 1.50 + ks * 1.5
                yield "slate", cylinder(0.08, Y_FLOOR + 0.2, 4.1, ox - sx * 0.52, z_front, sections=6)
                if z_back < zb - 0.3:
                    yield "carving", cylinder(0.08, Y_FLOOR + 0.2, 4.1, ox - sx * 0.36, z_back, sections=6)
            yield from gothic_lancet_window(ox, 4.4, zm, zb - za - 1.1, 9.6, n_lancets=3, depth=0.40, axis="x", n_transoms=2, role_tracery="carving", glass_roles=("glass_gold", "glass_blue", "glass_red"))
            yield "travertine", block(ox - 0.45, ox + 0.45, 14.0, 15.8, za, zb)
            # Lead aisle roof & steep lead nave roof
            yield "lead", hexa(
                (sx * (HALF_N + 0.4), 18.2, za), (sx * (AISLE_X + 0.5), 15.5, za),
                (sx * (HALF_N + 0.4), 18.5, za), (sx * (AISLE_X + 0.5), 15.8, za),
                (sx * (HALF_N + 0.4), 18.2, zb), (sx * (AISLE_X + 0.5), 15.5, zb),
                (sx * (HALF_N + 0.4), 18.5, zb), (sx * (AISLE_X + 0.5), 15.8, zb),
            )
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.65) * (1.0 - t0), sx * (HALF_N + 0.65) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "lead", hexa(
                    (xa, ya, za), (xb, yb, za), (xa, ya + 0.24, za), (xb, yb + 0.24, za),
                    (xa, ya, zb), (xb, yb, zb), (xa, ya + 0.24, zb), (xb, yb + 0.24, zb),
                )
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.3, Y_EAVE + 0.60, zm - 0.16, zm + 0.16)


def _screen_west_front_and_triple_towers():
    """Lincoln's Monumental 40 m-Wide Screen West Front, Twin 63 m West Towers, Transept Rose & 83 m Central Broad Tower!"""
    # 1. WIDE EARLY-ENGLISH ARCADED SCREEN WEST FRONT (`x = -19.5..+19.5`, `z = -24.0..-21.5`)!
    zw = -22.5
    yield "travertine", block(-19.5, 19.5, Y_FLOOR, 25.0, zw - 1.2, zw + 1.0)
    # Three cavernous sunken Norman portal recesses (Central recess 19 m tall + twin side recesses 15 m tall!)
    for px, pw, ph in ((0.0, 6.2, 18.5), (-8.8, 4.4, 14.5), (8.8, 4.4, 14.5)):
        yield "oak", block(px - 0.42 * pw, px + 0.42 * pw, Y_FLOOR, 8.2, zw - 1.32, zw - 0.7)
        pts_nr = _arch_3d(px - 0.5 * pw, px + 0.5 * pw, ph - 4.2, ph, zw - 1.32, n_half=5, axis="x")
        yield from rib_chain(pts_nr, 0.55, 0.65, "carving", ref_normal=(0, 0, -1))
        if px == 0.0:
            yield from gothic_lancet_window(0.0, 9.2, zw - 1.22, 4.8, 8.2, n_lancets=3, depth=0.35, axis="z", n_transoms=2, role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"))
    # Stacked Early-English blind-arcade screen tiers & flanking corner octagonal screen turrets (`x = ±19.5`)!
    for y_ar in (16.5, 20.8):
        for ka in range(19):
            xa = -18.0 + ka * 2.0
            if abs(xa) > 3.2:
                yield "carving", cylinder(0.11, y_ar, y_ar + 3.2, xa, zw - 1.35, sections=6)
    for sx in (-1.0, 1.0):
        yield "travertine", frustum(1.45, 1.32, Y_FLOOR, 27.5, sx * 19.5, zw, sections=8)
        yield from pinnacle(sx * 19.5, zw, 27.5, shaft_h=2.0, spire_h=6.8, width=1.65, role_stone="travertine", role_trim="carving")
    # Central West Gable rising cleanly behind the Screen Wall to close the nave roof!
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        hw = 6.2 * (1.0 - t0)
        if hw > 0.35:
            yield "travertine", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.2, zw - 1.0, -18.0)

    # 2. TWIN 63 m WEST TOWERS (`x = ±8.8, z = -19.2`, rising behind the wide Screen West Front!)
    for sx in (-1.0, 1.0):
        tx, tz = sx * 8.8, -19.2
        tw = 3.8
        yield "travertine", block(tx - tw, tx + tw, Y_FLOOR, Y_WEST_T, tz - tw, tz + tw)
        for sy in (26.0, 41.5, Y_WEST_T - 0.5):
            yield "carving", block(tx - tw - 0.35, tx + tw + 0.35, sy, sy + 0.6, tz - tw - 0.35, tz + tw + 0.35)
        for face in range(4):
            def _wt_face():
                for y0, y1 in ((27.5, 40.5), (43.0, Y_WEST_T - 1.5)):
                    yield from gothic_lancet_window(0.0, y0, tw + 0.06, 4.6, y1 - y0, n_lancets=2, depth=0.35, axis="z", n_transoms=3, role_tracery="carving", glass_roles=("slate", "oak"))
            for role, m in rot_y(_wt_face(), face * 0.5 * pi):
                m.vertices[:, 0] += tx
                m.vertices[:, 2] += tz
                yield role, m
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                yield from pinnacle(tx + cx_s * tw, tz + cz_s * tw, Y_WEST_T, shaft_h=1.8, spire_h=4.4, width=1.15, role_stone="travertine", role_trim="carving")

    # 3. GROUNDED TRANSEPTS (WITH DEAN'S EYE & BISHOP'S EYE ROSE WINDOWS!) + **83 m COLOSSAL CENTRAL BROAD TOWER** (`z = +18.0`)!
    cz = CROSS_Z
    chw = 6.2
    for sx in (-1.0, 1.0):
        x_in, x_out = sorted((sx * HALF_N, sx * 16.5))
        yield "travertine", block(x_in, x_out, Y_FLOOR, Y_EAVE, cz - chw, cz - chw + 1.1)
        yield "travertine", block(x_in, x_out, Y_FLOOR, Y_EAVE, cz + chw - 1.1, cz + chw)
        tx_end = sx * 16.5
        yield "travertine", block(tx_end - 0.55, tx_end + 0.55, Y_FLOOR, Y_EAVE, cz - chw, cz + chw)
        # **DEAN'S EYE & BISHOP'S EYE TRANSEPT ROSE WINDOWS** (`r = 3.8 m`)!
        yield from rose_window(tx_end + sx * 0.35, 16.5, cz, 3.65, n_spokes=12, depth=0.45, axis="x", role_tracery="carving", glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"))
        for k in range(5):
            t0, t1 = k / 5.0, (k + 1) / 5.0
            hw = chw * (1.0 - t0)
            if hw > 0.35:
                yield "travertine", block(tx_end - 0.55, tx_end + 0.55, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.2, cz - hw, cz + hw)
        for sz in (-1.0, 1.0):
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                za_r, zb_r = cz + sz * (chw + 0.3) * (1.0 - t0), cz + sz * (chw + 0.3) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "lead", hexa(
                    (x_in, ya, za_r), (x_in, yb, zb_r), (x_in, ya + 0.24, za_r), (x_in, yb + 0.24, zb_r),
                    (x_out, ya, za_r), (x_out, yb, zb_r), (x_out, ya + 0.24, za_r), (x_out, yb + 0.24, zb_r),
                )
    # Solid East Angel Choir Bay closing the east side of the Central Crossing (`z = 24.2..27.5`) with Great East Window!
    yield "travertine", block(-chw, chw, Y_FLOOR, Y_EAVE, cz + chw, cz + chw + 2.2)
    yield from gothic_lancet_window(0.0, 5.0, cz + chw + 2.1, 8.8, 17.5, n_lancets=6, depth=0.45, axis="z", n_transoms=4, role_tracery="carving", glass_roles=("glass_gold", "glass_blue", "glass_red"))
    # Solid Crossing Spandrels + **83 m CENTRAL BROAD TOWER** (`y = 26..76 m` + pierced parapet & 4 corner turrets to `83.5 m`!)
    yield "travertine", block(-chw, chw, 19.5, Y_EAVE + 0.6, cz - chw, cz + chw)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            yield from clustered_pier(sx * HALF_N, cz + sz * HALF_N, Y_FLOOR + 0.14, Y_EAVE, r_core=1.1, n_shafts=8, r_shaft=0.20, role_stone="travertine", role_shaft="slate", role_cap="carving")
            tx_c, tz_c = sx * (chw + 0.45), cz + sz * (chw + 0.45)
            yield "buttress", frustum(1.52, 1.36, Y_EAVE, Y_BROAD_T, tx_c, tz_c, sections=8, phase=pi / 8.0)
            yield from pinnacle(tx_c, tz_c, Y_BROAD_T, shaft_h=2.4, spire_h=5.4, width=1.55, role_stone="travertine", role_trim="carving")
    for face in range(4):
        def _bt_face():
            for y0, y1 in ((26.5, 50.0), (50.0, Y_BROAD_T)):
                yield "travertine", block(-chw, chw, y0, y0 + 2.4, chw - 0.7, chw + 0.35)
                yield "travertine", block(-chw, chw, y1 - 2.2, y1, chw - 0.7, chw + 0.35)
                yield "travertine", block(-chw, -4.4, y0, y1, chw - 0.7, chw + 0.35)
                yield "travertine", block(4.4, chw, y0, y1, chw - 0.7, chw + 0.35)
                yield "carving", block(-0.55, 0.55, y0 + 2.2, y1 - 2.0, chw - 0.7, chw + 0.45)
                for sx_w in (-2.5, 2.5):
                    yield from gothic_lancet_window(
                        sx_w, y0 + 2.4, chw - 0.1, 3.7, y1 - y0 - 4.6, n_lancets=2, depth=0.45, axis="z", n_transoms=4,
                        role_tracery="carving", glass_roles=("glass_gold", "glass_blue") if y0 < 48 else ("slate", "oak"),
                    )
                yield "carving", block(-chw - 0.35, chw + 0.35, y1 - 0.55, y1 + 0.35, chw - 0.65, chw + 0.65)
            # Pierced Gothic Crown Parapet at y = 76 m!
            for km in range(7):
                mx = -4.5 + km * 1.5
                yield "carving", block(mx - 0.35, mx + 0.35, Y_BROAD_T + 0.3, Y_BROAD_T + 2.2, chw - 0.1, chw + 0.32)
        for role, m in rot_y(_bt_face(), face * 0.5 * pi):
            m.vertices[:, 2] += cz
            yield role, m
    yield "lead", block(-chw + 0.4, chw - 0.4, Y_BROAD_T - 0.4, Y_BROAD_T + 0.1, cz - chw + 0.4, cz + chw - 0.4)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Lincoln Cathedral."""
    yield from _choir_nave_and_syncopated_aisles()
    yield from _screen_west_front_and_triple_towers()
