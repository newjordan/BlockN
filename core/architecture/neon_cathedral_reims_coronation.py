"""Reims Cathedral / Notre-Dame de Reims (1211-1275) — Glazed Portal Roses, High Gallery of Kings & Angel Tabernacle Flyers.

The royal coronation cathedral of France and birthplace of High-Gothic bar tracery:
  - **Triple Deeply Splayed Portals with Glazed Mini-Rose Tympana**: Reims's
    signature architectural breakthrough — replacing solid stone tympana with
    three glowing stained-glass rose windows set inside deeply recessed Gothic
    portal arches and steep crocketed wimperg gables!
  - **Great West Rose Window (`11.2 m` diameter)** enclosed within a soaring
    pointed wall arch above the Coronation portal.
  - **Elevated Gallery of Kings (`Galerie des Rois`, `y = 43..51 m`)**: positioned
    uniquely *above* the Great Rose Window, featuring gilded royal statues housed
    inside tall pinnacled Gothic canopy tabernacles spanning the entire West Front.
  - **Twin 81 m Openwork Belfry Towers** with tall pierced lancet chambers and
    freestanding corner octagonal pinnacle turrets.
  - **Bar-Tracery Coronation Nave & Angel-Tabernacle Flying Buttresses**: three
    vaulted bays with *piliers cantonnes* and outer flying-buttress piers crowned
    by open tabernacles sheltering gilded Reims Angels!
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
    strut,
)

# Primary dimensions (metres, Y-up; West Front z = -21.0, Twin Towers z = -16.0, 3-bay Coronation Nave z = -11.0..+10.0)
Y_FLOOR = 0.8
Z_FAC = -21.0
Z_TOWER = -16.0
TX = 10.6          # Twin tower center |x|
TW = 4.9           # Tower half-width (outer West Front x = -15.5..+15.5)
HALF_N = 5.7       # 11.4 m clear nave span
AISLE_X = 14.2     # Outer aisle wall
Y_PORTAL_TOP = 19.0
Y_ROSE_C = 32.5
R_ROSE = 5.4
Y_KINGS0 = 43.2    # High Gallery of Kings ABOVE the Great West Rose!
Y_KINGS1 = 50.8
Y_TOWER_TOP = 74.5 # Main twin openwork belfry parapet (pinnacles reach ~81.5 m!)
BAY_ZS = (-11.0, -4.0, 3.0, 10.0)
Y_ARCADE = 14.8
Y_VAULT_SPR = 25.0
Y_VAULT_CR = 36.2
Y_EAVE = 37.2
Y_RIDGE = 48.5


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="x"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.4, y_cr - y_spr), n_half=n_half)
    if axis == "x":
        return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]
    return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]


def _reims_wimperg_gable(cx, y_base, y_peak, half_w, z0, z1):
    """Deep projecting Gothic portal gable with sculpted crockets, relief finial & pinnacled flankers."""
    zm = 0.5 * (z0 + z1)
    # Solid stepped stone gable backing + raking carved edges with crockets
    n_s = 6
    for k in range(n_s):
        t0, t1 = k / n_s, (k + 1) / n_s
        hw = half_w * (1.0 - t0)
        if hw > 0.25:
            yield "limestone", block(cx - hw, cx + hw, y_base + t0 * (y_peak - y_base), y_base + t1 * (y_peak - y_base) + 0.15, z0 + 0.12, z1)
    for sx in (-1.0, 1.0):
        pts = [(cx + sx * half_w * (1.0 - t), y_base + t * (y_peak - y_base), z0 + 0.12) for t in np.linspace(0.0, 1.0, 7)]
        yield from rib_chain(pts, 0.36, 0.42, "carving")
        for k in range(1, 6):
            t = k / 6.0
            yield "carving", block(
                cx + sx * half_w * (1.0 - t) - 0.18, cx + sx * half_w * (1.0 - t) + 0.18,
                y_base + t * (y_peak - y_base) + 0.15, y_base + t * (y_peak - y_base) + 0.62,
                z0 - 0.12, z0 + 0.24,
            )
    # Gilded Coronation statue relief niche in center of the portal gable!
    yield "gold", cylinder(0.26, y_base + 0.8, y_base + 3.6, cx, z0 - 0.08, sections=8)
    yield "carving", frustum(0.32, 0.06, y_peak - 0.1, y_peak + 1.85, cx, z0 + 0.1, sections=6)


def _west_facade_portal_roses_and_kings():
    """Reims West Front: Triple Glazed Portal-Rose Tympana, Great West Rose, High Gallery of Kings & Twin 81 m Openwork Towers!"""
    # Champagne limestone plaza plinth & checkered cathedral floor
    yield "plinth", block(-19.0, 19.0, 0.0, Y_FLOOR, -26.5, 13.5)
    for ix in range(13):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-13.0 + ix * 2.0, -11.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -19.5 + iz * 2.4, -17.1 + iz * 2.4)

    # 1. TRIPLE DEEPLY PROJECTING PORTALS WITH REIMS'S SIGNATURE **GLAZED MINI-ROSE TYMPANA**!
    # Main facade lower masonry backing (`z = -21.0..-19.2`, `y = 0.8..24.5`)
    yield "limestone", block(-15.5, -13.2, Y_FLOOR, 24.5, Z_FAC, Z_FAC + 1.8)
    yield "limestone", block(-8.0, -3.4, Y_FLOOR, 24.5, Z_FAC, Z_FAC + 1.8)
    yield "limestone", block(3.4, 8.0, Y_FLOOR, 24.5, Z_FAC, Z_FAC + 1.8)
    yield "limestone", block(13.2, 15.5, Y_FLOOR, 24.5, Z_FAC, Z_FAC + 1.8)
    yield "limestone", block(-15.5, 15.5, 17.5, 24.5, Z_FAC, Z_FAC + 1.8)

    # 3 Portals: Center (x=0), North (x=-10.6), South (x=+10.6) — EVERY ONE has a glowing glazed mini-rose window in its tympanum!
    portal_specs = ((0.0, 6.4, 15.8, 2.15, 26.8), (-TX, 4.9, 13.8, 1.65, 24.4), (TX, 4.9, 13.8, 1.65, 24.4))
    for px, pw, ph, r_mini, y_gpeak in portal_specs:
        # Deeply splayed recessed oak doors (`y = 0.8..8.8 m`) + carved trumeau pier
        yield "oak", block(px - 0.45 * pw, px + 0.45 * pw, Y_FLOOR, 8.8, Z_FAC + 1.1, Z_FAC + 1.6)
        yield "carving", block(px - 0.24, px + 0.24, Y_FLOOR, 8.8, Z_FAC + 0.75, Z_FAC + 1.35)
        yield "carving", block(px - 0.48 * pw, px + 0.48 * pw, 8.6, 9.25, Z_FAC + 0.6, Z_FAC + 1.55)
        # **REIMS SIGNATURE GLAZED PORTAL TYMPANUM MINI-ROSE WINDOW** (`y = 9.3..13.8 m`)!
        y_mrose = 9.3 + r_mini + 0.25
        yield from rose_window(
            px, y_mrose, Z_FAC + 0.95, r_mini, n_spokes=8, depth=0.45, axis="z",
            role_tracery="carving", glass_roles=("glass_red", "glass_blue", "glass_gold", "glass_violet"),
        )
        # 5 Deeply Projecting Stepped Gothic Portal Archivolts (`z` stepping forward to `Z_FAC - 2.2`!)
        for step in range(5):
            w_s = pw + step * 0.62
            h_s = ph + step * 0.46
            zs = Z_FAC + 0.6 - step * 0.48
            pts_a = _arch_3d(px - 0.5 * w_s, px + 0.5 * w_s, 8.6, Y_FLOOR + h_s, zs, n_half=5, axis="x")
            yield from rib_chain(pts_a, 0.34, 0.42, "carving" if step % 2 == 0 else "limestone", ref_normal=(0, 0, -1))
            # Jamb statue shafts flanking the deeply splayed portal porches (including the Smiling Angel of Reims!)
            for sj in (-1.0, 1.0):
                yield "limestone", cylinder(0.20, Y_FLOOR + 1.0, 8.6, px + sj * (0.5 * w_s - 0.12), zs, sections=6)
                if step == 3:
                    yield "gold", cylinder(0.18, Y_FLOOR + 2.4, Y_FLOOR + 5.6, px + sj * (0.5 * w_s - 0.08), zs - 0.18, sections=6)
        # Projecting Crocketed Wimperg Gable soaring cleanly up above each portal!
        yield from _reims_wimperg_gable(px, Y_FLOOR + ph - 1.2, y_gpeak, 0.5 * pw + 1.45, Z_FAC - 2.35, Z_FAC - 1.45)

    # 4 Deeply Projecting Facade Buttress Piers with Pinnacled Angel Tabernacles flanking the 3 portals!
    for bx in (-15.8, -5.6, 5.6, 15.8):
        yield "buttress", block(bx - 0.95, bx + 0.95, Y_FLOOR, 24.8, Z_FAC - 2.4, Z_FAC + 0.4)
        yield from pinnacle(bx, Z_FAC - 1.4, 24.8, shaft_h=2.4, spire_h=5.2, width=1.42, role_stone="limestone", role_trim="carving")

    # 2. GREAT WEST ROSE WINDOW STAGE (`y = 24.5..43.2 m`) + POINTED WALL ARCH + FLANKING TOWER LANCETS!
    # Solid masonry framing the 10.8 m Great West Rose Window (`x = -5.7..+5.7`)
    yield "limestone", block(-5.7, 5.7, 24.5, Y_ROSE_C - R_ROSE + 0.25, Z_FAC, Z_FAC + 1.6)
    yield "limestone", block(-5.7, 5.7, Y_ROSE_C + R_ROSE - 0.25, Y_KINGS0, Z_FAC, Z_FAC + 1.6)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for k in range(5):
                a0 = 0.04 + k * (0.5 * pi - 0.08) / 5.0
                a1 = 0.04 + (k + 1) * (0.5 * pi - 0.08) / 5.0
                x_c, y_c = sx * 5.7, Y_ROSE_C + sy * (R_ROSE + 0.4)
                x0, y0 = sx * (R_ROSE - 0.15) * cos(a0), Y_ROSE_C + sy * (R_ROSE - 0.15) * sin(a0)
                x1, y1 = sx * (R_ROSE - 0.15) * cos(a1), Y_ROSE_C + sy * (R_ROSE - 0.15) * sin(a1)
                yield "limestone", hexa(
                    (x0, y0, Z_FAC), (x1, y1, Z_FAC), (x_c, y_c, Z_FAC), (x_c, y0, Z_FAC),
                    (x0, y0, Z_FAC + 1.55), (x1, y1, Z_FAC + 1.55), (x_c, y_c, Z_FAC + 1.55), (x_c, y0, Z_FAC + 1.55),
                )
    yield from rose_window(
        0.0, Y_ROSE_C, Z_FAC + 0.75, R_ROSE, n_spokes=16, depth=0.68, axis="z",
        role_tracery="carving", glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
    )
    # Deeply Moulded Pointed Frame Arch crowning the Great West Rose Window!
    pts_rf = _arch_3d(-5.5, 5.5, 32.0, 42.4, Z_FAC - 0.35, n_half=6, axis="x")
    yield from rib_chain(pts_rf, 0.55, 0.72, "carving", ref_normal=(0, 0, -1))

    # 3. REIMS'S ELEVATED **GALLERY OF KINGS (`GALERIE DES ROIS`)** ABOVE THE GREAT ROSE (`y = 43.2..51.2 m`)!
    yield "carving", block(-16.0, 16.0, Y_KINGS0 - 0.4, Y_KINGS0 + 0.45, Z_FAC - 1.25, Z_FAC + 1.6)
    yield "limestone", block(-15.5, 15.5, Y_KINGS0, Y_KINGS1, Z_FAC + 0.25, Z_FAC + 1.5)
    # 17 Tall Pinnacled Gothic Royal Tabernacle Canopies housing Gilded Coronation Kings marching across the entire West Front!
    n_kings = 17
    for k in range(n_kings):
        kx = -14.4 + k * (28.8 / (n_kings - 1))
        # Slender canopy pier & pointed spirelet tabernacle
        yield "carving", cylinder(0.16, Y_KINGS0 + 0.4, Y_KINGS1 - 1.8, kx - 0.82, Z_FAC - 0.75, sections=6)
        yield from pinnacle(kx - 0.82, Z_FAC - 0.75, Y_KINGS1 - 1.8, shaft_h=1.2, spire_h=2.8, width=0.55, role_stone="limestone", role_trim="carving")
        # Gilded Royal King Statue standing proudly inside each canopy niche!
        yield "gold", cylinder(0.24, Y_KINGS0 + 0.65, Y_KINGS0 + 4.8, kx, Z_FAC - 0.28, sections=8)
        yield "carving", frustum(0.32, 0.08, Y_KINGS0 + 5.2, Y_KINGS1 + 0.6, kx, Z_FAC - 0.45, sections=6)
    yield "carving", block(-16.0, 16.0, Y_KINGS1 - 0.35, Y_KINGS1 + 0.35, Z_FAC - 1.0, Z_FAC + 1.6)
    # Central Nave West Gable rising cleanly behind the Gallery of Kings to meet the 48.5 m slate roof ridge!
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        hw = (HALF_N + 0.3) * (1.0 - t0)
        if hw > 0.3:
            yield "limestone", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.2, Z_TOWER + TW - 1.2, Z_TOWER + TW)

    # 4. TWIN 81 m OPENWORK CORONATION BELL TOWERS (`x = ±10.6, z = -16.0, y = 24.5..74.5 m + corner turrets to 81.5 m`)!
    for sx in (-1.0, 1.0):
        tx = sx * TX
        # Lower Tower Rose-level Stage (`y = 24.5..43.2 m`) with tall paired bar-tracery lancets!
        for face in range(4):
            def _t_lo():
                yield "limestone", block(-TW, -2.5, 24.5, Y_KINGS0, TW - 1.3, TW)
                yield "limestone", block(2.5, TW, 24.5, Y_KINGS0, TW - 1.3, TW)
                yield "limestone", block(-2.5, 2.5, 24.5, 27.0, TW - 1.3, TW)
                yield "limestone", block(-2.5, 2.5, 40.6, Y_KINGS0, TW - 1.3, TW)
                yield from gothic_lancet_window(
                    0.0, 27.0, TW - 0.6, 4.9, 13.6, n_lancets=2, depth=0.45, axis="z", n_transoms=3,
                    role_tracery="carving", glass_roles=("glass_blue", "glass_gold"),
                )
            for role, m in rot_y(_t_lo(), face * 0.5 * pi):
                m.vertices[:, 0] += tx
                m.vertices[:, 2] += Z_TOWER
                yield role, m
        # Upper Openwork Belfry Stage (`y = 51.0..74.5 m`): ultra-tall twin pierced belfry lancets on all 4 faces!
        for face in range(4):
            def _t_hi():
                yield "limestone", block(-TW, -2.8, Y_KINGS1, Y_TOWER_TOP, TW - 1.3, TW)
                yield "limestone", block(2.8, TW, Y_KINGS1, Y_TOWER_TOP, TW - 1.3, TW)
                yield "limestone", block(-2.8, 2.8, Y_KINGS1, Y_KINGS1 + 2.2, TW - 1.3, TW)
                yield "limestone", block(-2.8, 2.8, Y_TOWER_TOP - 2.4, Y_TOWER_TOP, TW - 1.3, TW)
                yield from gothic_lancet_window(
                    0.0, Y_KINGS1 + 2.2, TW - 0.6, 5.5, Y_TOWER_TOP - Y_KINGS1 - 4.6, n_lancets=2, depth=0.48, axis="z", n_transoms=4,
                    role_tracery="carving", glass_roles=("slate", "oak"),
                )
                # Pierced Gothic crown parapet & finial gablets at y = 74.5 m!
                yield "carving", block(-TW - 0.35, TW + 0.35, Y_TOWER_TOP - 0.45, Y_TOWER_TOP + 0.35, TW - 0.5, TW + 0.45)
                for km in range(5):
                    mx = -3.6 + km * 1.8
                    yield "carving", block(mx - 0.25, mx + 0.25, Y_TOWER_TOP + 0.3, Y_TOWER_TOP + 2.1, TW - 0.1, TW + 0.3)
            for role, m in rot_y(_t_hi(), face * 0.5 * pi):
                m.vertices[:, 0] += tx
                m.vertices[:, 2] += Z_TOWER
                yield role, m
        # Tower flat lead belfry roof + 4 Freestanding Openwork Corner Octagonal Pinnacle Turrets soaring to 81.8 m!
        yield "lead", block(tx - TW + 0.5, tx + TW - 0.5, Y_TOWER_TOP - 0.4, Y_TOWER_TOP + 0.1, Z_TOWER - TW + 0.5, Z_TOWER + TW - 0.5)
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                px_t, pz_t = tx + cx_s * (TW + 0.42), Z_TOWER + cz_s * (TW + 0.42)
                yield "buttress", frustum(1.05, 0.92, Y_KINGS1, Y_TOWER_TOP + 1.0, px_t, pz_t, sections=8, phase=pi / 8.0)
                yield from pinnacle(px_t, pz_t, Y_TOWER_TOP + 1.0, shaft_h=2.0, spire_h=4.6, width=1.35, role_stone="limestone", role_trim="carving")


def _coronation_nave_and_angel_flyers():
    """3-bay High-Gothic Bar-Tracery Coronation Nave + Westwerk Narthex Vault + Angel-Tabernacle Flying Buttresses!"""
    # Westwerk Narthex Vault bridging West Facade (-19.2) cleanly into the Coronation Nave (-11.0)!
    yield from quadripartite_vault(
        -HALF_N, HALF_N, -19.2, BAY_ZS[0], Y_VAULT_SPR, Y_VAULT_CR,
        role_rib="carving", role_web="vault", role_boss="gold",
        n_seg=6, n_courses=4, rib_w=0.30, rib_h=0.36, web_t=0.20,
        include_transverse=(True, False), include_ridge=True,
    )
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Reims's signature `pilier cantonne` (cylindrical drum core engaged by 4 crisp cardinal colonnettes!)
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.82, n_shafts=4, r_shaft=0.22,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            yield from clustered_pier(
                sx * (HALF_N - 0.12), z, Y_ARCADE, Y_VAULT_SPR,
                r_core=0.32, n_shafts=3, r_shaft=0.11,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
            )
            # **REIMS ANGEL-TABERNACLE FLYING BUTTRESS PIER**: open 4-pillar canopy crowning every buttress pier housing a Gilded Angel!
            bx = sx * (AISLE_X + 1.2)
            yield "buttress", block(bx - 1.05, bx + 1.05, Y_FLOOR, 24.5, z - 0.85, z + 0.85)
            # Open 4-column Angel Tabernacle (`y = 24.5..30.5 m`) sheltering a Gilded Smiling Angel of Reims!
            for dx_t in (-0.75, 0.75):
                for dz_t in (-0.65, 0.65):
                    yield "carving", cylinder(0.16, 24.5, 30.2, bx + dx_t, z + dz_t, sections=6)
            yield "gold", cylinder(0.28, 24.8, 29.0, bx, z, sections=8)  # Gilded Angel Statue inside the open tabernacle!
            yield from pinnacle(bx, z, 30.2, shaft_h=1.8, spire_h=5.6, width=1.62, role_stone="limestone", role_trim="carving")
            # Double-tier Flying Buttress Arches bridging outer Angel-Tabernacle Pier -> High Clerestory Wall!
            for y_lo, y_hi in ((19.5, 26.8), (27.0, 34.5)):
                pts_f = [
                    (bx + t * (sx * (HALF_N + 0.35) - bx), y_lo + t * (y_hi - y_lo) + 1.25 * sin(pi * t), z)
                    for t in np.linspace(0.0, 1.0, 8)
                ]
                yield from rib_chain(pts_f, 0.46, 0.60, "buttress", ref_normal=(0, 0, 1))

    # 3 Vaulted Bar-Tracery Nave & Side Aisle Bays!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.30, rib_h=0.36, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        for sx in (-1.0, 1.0):
            pts_a = _arch_3d(za, zb, Y_ARCADE, Y_ARCADE + 4.8, sx * HALF_N, n_half=5, axis="z")
            yield from rib_chain(pts_a, 0.68, 0.78, "carving", ref_normal=(1, 0, 0))
            yield "limestone", block(sx * HALF_N - 0.38, sx * HALF_N + 0.38, Y_ARCADE + 3.4, 20.6, za + 0.4, zb - 0.4)
            # Dark-backed Arcaded Triforium (`y = 20.6..25.0 m`)
            yield "limestone", block(sx * (HALF_N + 0.35) - 0.25, sx * (HALF_N + 0.35) + 0.25, 20.6, 25.0, za, zb)
            for kt in range(5):
                zt = za + 0.7 + kt * ((zb - za - 1.4) / 4.0)
                yield "carving", cylinder(0.13, 20.8, 24.6, sx * (HALF_N - 0.08), zt, sections=6)
            # First-Ever Gothic Bar-Tracery Clerestory Windows (`y = 25.0..35.8 m`: twin lancets crowned by a circular oculus rose!)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.16), 25.0, zm, zb - za - 1.0, 10.8,
                n_lancets=2, depth=0.42, axis="x", n_transoms=2,
                role_tracery="carving", glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )
            yield "limestone", block(sx * HALF_N - 0.38, sx * HALF_N + 0.38, 35.6, Y_EAVE + 0.4, za, zb)
            # Side Aisle Vaults & Bar-Tracery Aisle Windows
            xa_a, xb_a = sorted((sx * HALF_N, sx * AISLE_X))
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_ARCADE, 18.8,
                role_rib="carving", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            ox = sx * AISLE_X
            yield "limestone", block(ox - 0.45, ox + 0.45, Y_FLOOR, 4.4, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(
                ox, 4.4, zm, zb - za - 1.2, 13.0, n_lancets=2, depth=0.44, axis="x", n_transoms=2,
                role_tracery="carving", glass_roles=("glass_red", "glass_blue", "glass_gold"),
            )
            yield "limestone", block(ox - 0.45, ox + 0.45, 17.4, 19.6, za, zb)
            # Sloped slate aisle roof & steep slate high nave roof with golden fleur-de-lis ridge cresting!
            yield "slate", hexa(
                (sx * (HALF_N + 0.4), 22.8, za), (sx * (AISLE_X + 0.5), 19.3, za),
                (sx * (HALF_N + 0.4), 23.1, za), (sx * (AISLE_X + 0.5), 19.6, za),
                (sx * (HALF_N + 0.4), 22.8, zb), (sx * (AISLE_X + 0.5), 19.3, zb),
                (sx * (HALF_N + 0.4), 23.1, zb), (sx * (AISLE_X + 0.5), 19.6, zb),
            )
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.7) * (1.0 - t0), sx * (HALF_N + 0.7) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "slate", hexa(
                    (xa, ya, za), (xb, yb, za), (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                    (xa, ya, zb), (xb, yb, zb), (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                )
        # Golden Royal Fleur-de-lis Roof Ridge Cresting + oak tie-beam!
        yield "gold", block(-0.14, 0.14, Y_RIDGE, Y_RIDGE + 1.35, za + 0.4, zb - 0.4)
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.3, Y_EAVE + 0.65, zm - 0.16, zm + 0.16)

    # Solid East Transverse Closing Wall at z = +10.0
    ze = BAY_ZS[-1]
    yield "limestone", block(-AISLE_X, AISLE_X, Y_FLOOR, 19.6, ze - 0.4, ze + 0.6)
    yield "limestone", block(-HALF_N - 0.4, HALF_N + 0.4, 19.6, Y_EAVE, ze - 0.4, ze + 0.6)
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        hw = (HALF_N + 0.4) * (1.0 - t0)
        if hw > 0.35:
            yield "limestone", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.2, ze - 0.4, ze + 0.6)


def rot_y(parts, angle):
    """Thin proxy importing rot_y from craft helper."""
    from .neon_cathedral_craft import rot_y as _ry
    return _ry(parts, angle)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Reims Cathedral."""
    yield from _west_facade_portal_roses_and_kings()
    yield from _coronation_nave_and_angel_flyers()
