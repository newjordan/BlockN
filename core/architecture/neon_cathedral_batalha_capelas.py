"""Batalha Monastery & Capelas Imperfeitas (1386-1533) — Open-Sky Manueline Octagonal Rotunda, Lace Portal & Abbey Choir.

Portugal's supreme Late-Gothic & Manueline royal abbey (UNESCO World Heritage):
  - **The Legendary Roofless `Capelas Imperfeitas` (Unfinished Chapels)**:
    a monumental open-to-the-sky octagonal royal mausoleum (`24.4 m` diameter)
    surrounded by **7 vaulted hexagonal radiating chapels** and ringed by
    **8 colossal bundled Manueline spiral-ribbed piers** rising `27 m` into the
    open air where construction halted permanently in 1533!
  - **Mateus Fernandes's 15 m Lace-Carved Manueline Portal**: deeply splayed
    polylobed stone archivolts framing the entrance into the open-sky rotunda.
  - **Pinnacled Portuguese Golden-Limestone Abbey Choir & Nave**: flat terraced
    roofs rimmed with Batalha's celebrated pierced filigree stone balustrades,
    double-tier flying buttresses, and soaring star-ribbed vaults.
  - **Founder's Octagonal Royal Lantern Chapel (`Capela do Fundador`)**: crowned
    by an octagonal star-vaulted stone lantern and housing the central sculpted
    limestone royal tomb of King Joao I & Queen Philippa of Lancaster!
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
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up):
# - Abbey Church runs West (z = -24) -> East Apse (z = +4)
# - Roofless Capelas Imperfeitas Octagonal Rotunda centered directly East at (0, y, Z_ROT = +19.5)
# - Founder's Chapel Octagonal Lantern projects South-West at (x = -15.5, z = -15.0)
Y_FLOOR = 0.8
Z_ROT = 19.5         # Center of the roofless Capelas Imperfeitas Octagonal Rotunda!
R_ROT_IN = 10.2      # Inner colossal Manueline pier ring radius
R_ROT_OUT = 14.8     # Outer radiating chapel ring radius
Y_ROT_TOP = 26.8     # Abrupt unfinished open-sky summit of the 8 giant Manueline piers!

# Abbey Church Nave & Choir (z = -22..+2, 4 vaulted bays)
BAY_ZS = (-22.0, -16.0, -10.0, -4.0, 2.0)
HALF_N = 5.4
AISLE_X = 11.4
Y_ARCADE = 14.0
Y_VAULT_SPR = 20.5
Y_VAULT_CR = 28.8
Y_ROOF = 29.8


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="x"):
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.4, y_cr - y_spr), n_half=n_half)
    if axis == "x":
        return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]
    return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]


def _manueline_bundled_pier(x, z, y0, y1):
    """Colossal Batalha Manueline bundled octagonal pier with 12 carved vertical cable ribs & botanical rings — open to the sky!"""
    yield "travertine", frustum(1.65, 1.50, y0, y0 + 1.4, x, z, sections=8, phase=pi / 8.0)
    yield "travertine", cylinder(1.22, y0 + 1.3, y1, x, z, sections=12)
    # 12 deeply projecting vertical Manueline carved cable colonnettes bundled around the giant pier!
    for j in range(12):
        aj = j * tau / 12.0
        yield "carving", cylinder(0.18, y0 + 1.4, y1 + 0.35, x + 1.24 * cos(aj), z + 1.24 * sin(aj), sections=6)
    # 3 Horizontal Carved Manueline Rope-Twist Botanical Belt Rings wrapping the pier!
    for yr in (9.5, 17.5, y1 - 1.2):
        yield "carving", frustum(1.52, 1.52, yr - 0.32, yr + 0.32, x, z, sections=12)
    # Unfinished flat-cut stone top crown (open to the sky — awaiting the vault that was never built!)
    yield "carving", frustum(1.48, 1.58, y1 - 0.35, y1 + 0.25, x, z, sections=8, phase=pi / 8.0)


def _capelas_imperfeitas_roofless_rotunda():
    """The iconic roofless Octagonal `Capelas Imperfeitas`: 8 giant Manueline piers, 7 radiating chapels & 15 m Lace Portal!"""
    # Monumental terraced golden-limestone rotunda plinth & star-inlaid open-air stone courtyard floor!
    yield "plinth", frustum(R_ROT_OUT + 3.2, R_ROT_OUT + 2.8, 0.0, Y_FLOOR, 0.0, Z_ROT, sections=8, phase=pi / 8.0)
    yield "floor_light", frustum(R_ROT_OUT - 0.2, R_ROT_OUT - 0.2, Y_FLOOR, Y_FLOOR + 0.14, 0.0, Z_ROT, sections=8, phase=pi / 8.0)
    # Central geometric 8-pointed Portuguese limestone floor compass star open to the sky!
    for k in range(8):
        a0 = k * tau / 8.0 + pi / 8.0
        a1 = (k + 1) * tau / 8.0 + pi / 8.0
        r_a, r_b = 1.8, R_ROT_IN - 1.2
        yield "floor_dark" if k % 2 == 0 else "travertine", hexa(
            (r_a * cos(a0), Y_FLOOR + 0.14, Z_ROT + r_a * sin(a0)),
            (r_b * cos(a0), Y_FLOOR + 0.14, Z_ROT + r_b * sin(a0)),
            (r_a * cos(a1), Y_FLOOR + 0.14, Z_ROT + r_a * sin(a1)),
            (r_b * cos(a1), Y_FLOOR + 0.14, Z_ROT + r_b * sin(a1)),
            (r_a * cos(a0), Y_FLOOR + 0.19, Z_ROT + r_a * sin(a0)),
            (r_b * cos(a0), Y_FLOOR + 0.19, Z_ROT + r_b * sin(a0)),
            (r_a * cos(a1), Y_FLOOR + 0.19, Z_ROT + r_a * sin(a1)),
            (r_b * cos(a1), Y_FLOOR + 0.19, Z_ROT + r_b * sin(a1)),
        )

    # 8 Colossal Manueline Bundled Piers rising abruptly to `Y_ROT_TOP = 26.8 m` (open-air roofless crown!)
    for k in range(8):
        a0 = k * tau / 8.0 + pi / 8.0
        a1 = (k + 1) * tau / 8.0 + pi / 8.0
        am = 0.5 * (a0 + a1)
        px, pz = R_ROT_IN * cos(a0), Z_ROT + R_ROT_IN * sin(a0)
        yield from _manueline_bundled_pier(px, pz, Y_FLOOR + 0.14, Y_ROT_TOP)
        # Exterior stepped buttress spine projecting radially outward from each of the 8 giant piers!
        bx, bz = (R_ROT_OUT + 0.35) * cos(a0), Z_ROT + (R_ROT_OUT + 0.35) * sin(a0)
        yield "buttress", frustum(1.25, 1.05, Y_FLOOR, 21.5, bx, bz, sections=6)
        yield from pinnacle(bx, bz, 21.5, shaft_h=2.2, spire_h=5.2, width=1.45, role_stone="travertine", role_trim="carving")
        # Radial wall connecting each inner Manueline pier to its outer chapel buttress!
        yield from strut((px, 10.5, pz), (bx, 10.5, bz), 0.95, 19.2, "travertine")

        # Each of the 8 Octagon Faces: 7 Radiating Vaulted Royal Chapels + 1 West Face (`am ~ -pi/2`, sin(am) < -0.9) with the **15 m LACE PORTAL**!
        w_in = 2.0 * R_ROT_IN * sin(pi / 8.0)
        rf_in = R_ROT_IN * cos(pi / 8.0)
        rf_out = R_ROT_OUT * cos(pi / 8.0)
        is_west_portal = (sin(am) < -0.85)

        def _rot_bay():
            if is_west_portal:
                # **MATEUS FERNANDES'S 15 m LACE-CARVED MANUELINE PORTAL** facing into the open-sky rotunda!
                yield "travertine", block(-0.5 * w_in, -2.5, Y_FLOOR, 20.5, rf_in - 0.85, rf_in + 0.85)
                yield "travertine", block(2.5, 0.5 * w_in, Y_FLOOR, 20.5, rf_in - 0.85, rf_in + 0.85)
                yield "travertine", block(-2.6, 2.6, 15.8, 20.5, rf_in - 0.85, rf_in + 0.85)
                # 6 deeply recessed Manueline lace-carved polylobed portal archivolts rising to y = 16.5 m!
                for step in range(6):
                    ws = 4.2 + step * 0.55
                    hs = 12.2 + step * 0.65
                    zs = rf_in - 0.95 + step * 0.25
                    pts_p = _arch_3d(-0.5 * ws, 0.5 * ws, 7.6, hs, zs, n_half=5, axis="x")
                    yield from rib_chain(pts_p, 0.24, 0.28, "carving" if step % 2 == 0 else "gold", ref_normal=(0, 0, -1))
                    for sj in (-1.0, 1.0):
                        yield "carving", cylinder(0.14, Y_FLOOR + 0.4, 7.6, sj * (0.5 * ws - 0.1), zs, sections=6)
                # Openwork filigree stone tracery cresting crowning the 15 m Portal!
                for kp in range(7):
                    xp = -2.4 + kp * 0.8
                    yield "carving", frustum(0.24, 0.05, 19.6, 22.8, xp, rf_in - 0.4, sections=6)
            else:
                # **RADIATING VAULTED HEXAGONAL ROYAL CHAPEL** (`r = rf_in..rf_out`, `y = 0.8..19.5 m`)!
                # High pointed inner entrance arch framing each royal chapel (`y = 12.0..17.8 m`)
                pts_ch = _arch_3d(-0.42 * w_in, 0.42 * w_in, 12.2, 17.8, rf_in, n_half=5, axis="x")
                yield from rib_chain(pts_ch, 0.65, 0.78, "carving", ref_normal=(0, 0, 1))
                yield "travertine", block(-0.46 * w_in, 0.46 * w_in, 17.4, 19.8, rf_in - 0.45, rf_in + 0.45)
                # Flat terraced stone roof covering the radiating chapel (`y = 19.2..19.8`) + Batalha pierced lace parapet!
                yield "travertine", block(-0.48 * w_in, 0.48 * w_in, 19.0, 19.6, rf_in, rf_out + 0.3)
                # Pierced Batalha filigree roof balustrade along outer chapel edge
                for kb in range(7):
                    xb = -0.42 * w_in + kb * (0.84 * w_in / 6.0)
                    yield "carving", cylinder(0.10, 19.6, 21.2, xb, rf_out + 0.15, sections=6)
                yield "carving", block(-0.46 * w_in, 0.46 * w_in, 21.0, 21.35, rf_out, rf_out + 0.30)
                # Outer Chapel Wall with tall Flamboyant 3-Lancet Stained Glass Window!
                yield "travertine", block(-0.48 * w_in, 0.48 * w_in, Y_FLOOR, 4.4, rf_out - 0.45, rf_out + 0.45)
                yield from gothic_lancet_window(
                    0.0, 4.4, rf_out, 0.82 * w_in, 13.0, n_lancets=3, depth=0.40, axis="z", n_transoms=3,
                    role_tracery="carving", glass_roles=("glass_gold", "glass_blue", "glass_red"),
                )
                yield "travertine", block(-0.48 * w_in, 0.48 * w_in, 17.4, 19.6, rf_out - 0.45, rf_out + 0.45)
                # Royal sculpted limestone tomb effigy resting inside each radiating chapel!
                yield "marble_white", block(-1.15, 1.15, Y_FLOOR + 0.14, Y_FLOOR + 1.25, rf_in + 1.4, rf_in + 3.0)
                yield "gold", block(-0.95, 0.95, Y_FLOOR + 1.22, Y_FLOOR + 1.38, rf_in + 1.55, rf_in + 2.85)
            # **UNFINISHED UPPER CLERESTORY OPEN-SKY ARCHES** (`y = 20.0..26.5 m`) — hollow carved frames rising into empty sky!
            yield "travertine", block(-0.44 * w_in, -0.32 * w_in, 19.8, Y_ROT_TOP - 0.4, rf_in - 0.42, rf_in + 0.42)
            yield "travertine", block(0.32 * w_in, 0.44 * w_in, 19.8, Y_ROT_TOP - 0.4, rf_in - 0.42, rf_in + 0.42)
            pts_sky = _arch_3d(-0.34 * w_in, 0.34 * w_in, 22.8, Y_ROT_TOP - 0.2, rf_in, n_half=4, axis="x")
            yield from rib_chain(pts_sky, 0.38, 0.46, "carving", ref_normal=(0, 0, 1))

        for role, m in rot_y(_rot_bay(), am - 0.5 * pi):
            m.vertices[:, 2] += Z_ROT
            yield role, m


def _abbey_church_and_founders_chapel():
    """Golden-Limestone High-Gothic Abbey Church Choir & Nave + Octagonal Star-Vaulted Founder's Chapel (`Capela do Fundador`)!"""
    # Terraced golden limestone plinth for Abbey Church & Founder's Chapel
    yield "plinth", block(-24.0, 14.5, 0.0, Y_FLOOR, -26.0, 10.0)
    # Checkered Batalha honey-limestone nave floor
    for ix in range(11):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-11.0 + ix * 2.0, -9.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -22.0 + iz * 2.0, -20.0 + iz * 2.0)

    # Connecting Gothic Retrochoir Passage + solid East Aisle Closing Walls linking Abbey Church (`z = +2`) cleanly into `Capelas Imperfeitas`!
    yield "travertine", block(-4.2, 4.2, Y_FLOOR, 18.0, 2.0, 9.8)
    yield "carving", block(-4.4, 4.4, 17.8, 19.4, 2.0, 9.8)
    yield "travertine", block(-AISLE_X, -4.0, Y_FLOOR, 18.4, 1.6, 2.4)
    yield "travertine", block(4.0, AISLE_X, Y_FLOOR, 18.4, 1.6, 2.4)
    yield "travertine", block(-HALF_N - 0.4, HALF_N + 0.4, 17.8, Y_ROOF + 0.4, 1.6, 2.4)

    # 1. FOUR VAULTED ABBEY CHURCH BAYS WITH PIERCED LACE PARAPETS & DOUBLE-TIER FLYING BUTTRESSES!
    for z in BAY_ZS:
        for sx in (-1.0, 1.0):
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.72, n_shafts=8, r_shaft=0.15,
                role_stone="travertine", role_shaft="carving", role_cap="carving",
            )
            yield from clustered_pier(
                sx * (HALF_N - 0.12), z, Y_ARCADE, Y_VAULT_SPR,
                r_core=0.30, n_shafts=3, r_shaft=0.10,
                role_stone="travertine", role_shaft="carving", role_cap="carving",
            )
            # Outer buttress pier & Batalha filigree pinnacle!
            bx = sx * (AISLE_X + 0.9)
            yield "buttress", block(bx - 0.72, bx + 0.72, Y_FLOOR, 21.5, z - 0.65, z + 0.65)
            yield from pinnacle(bx, z, 21.5, shaft_h=2.0, spire_h=4.8, width=1.18, role_stone="travertine", role_trim="carving")
            # Double-tier flying buttresses
            for y_lo, y_hi in ((16.0, 22.0), (21.5, 27.6)):
                pts_f = [(bx + t * (sx * (HALF_N + 0.3) - bx), y_lo + t * (y_hi - y_lo) + 1.0 * sin(pi * t), z) for t in np.linspace(0.0, 1.0, 7)]
                yield from rib_chain(pts_f, 0.40, 0.50, "buttress", ref_normal=(0, 0, 1))

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.26, rib_h=0.32, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        # Flat terraced Portuguese golden-limestone Nave Roof (`y = 29.0..29.8`) + Batalha's famous PIERCED LACE PARAPET!
        yield "travertine", block(-HALF_N - 0.4, HALF_N + 0.4, Y_ROOF - 0.55, Y_ROOF, za, zb)
        for sx in (-1.0, 1.0):
            # Pierced filigree parapet & pinnacles along BOTH nave roof eaves!
            for kp in range(4):
                zp = za + 0.75 + kp * 1.5
                yield "carving", cylinder(0.09, Y_ROOF, Y_ROOF + 1.65, sx * (HALF_N + 0.25), zp, sections=6)
            yield "carving", block(sx * (HALF_N + 0.25) - 0.14, sx * (HALF_N + 0.25) + 0.14, Y_ROOF + 1.5, Y_ROOF + 1.85, za, zb)
            # Pointed Arcade Arch & Soaring Clerestory Window
            pts_a = _arch_3d(za, zb, Y_ARCADE, Y_ARCADE + 4.0, sx * HALF_N, n_half=5, axis="z")
            yield from rib_chain(pts_a, 0.58, 0.68, "carving", ref_normal=(1, 0, 0))
            yield "travertine", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, Y_ARCADE + 2.8, 19.6, za + 0.4, zb - 0.4)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.15), 19.6, zm, zb - za - 0.9, 9.2, n_lancets=3, depth=0.38, axis="x", n_transoms=2,
                role_tracery="carving", glass_roles=("glass_gold", "glass_blue", "glass_red"),
            )
            # Side Aisle Vault, Flat Terraced Stone Roof & Glazed Side Wall
            xa_a, xb_a = sorted((sx * HALF_N, sx * AISLE_X))
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, 13.5, 17.5,
                role_rib="carving", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.20, rib_h=0.24, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            yield "travertine", block(xa_a, xb_a, 17.7, 18.3, za, zb)
            ox = sx * AISLE_X
            yield "travertine", block(ox - 0.42, ox + 0.42, Y_FLOOR, 4.2, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(ox, 4.2, zm, zb - za - 1.2, 12.2, n_lancets=3, depth=0.40, axis="x", n_transoms=2, role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"))
            yield "travertine", block(ox - 0.42, ox + 0.42, 16.4, 18.8, za, zb)

    # Sculpted High-Gothic West Facade (`z = -22.0`) with deeply recessed Portuguese Flamboyant Portal & Great Lancet Window!
    zw = BAY_ZS[0]
    yield "travertine", block(-AISLE_X, AISLE_X, Y_FLOOR, 18.8, zw - 0.6, zw + 0.4)
    yield "travertine", block(-HALF_N - 0.4, HALF_N + 0.4, 18.8, Y_ROOF + 1.2, zw - 0.6, zw + 0.4)
    yield "oak", block(-2.2, 2.2, Y_FLOOR, 8.2, zw - 0.72, zw + 0.1)
    yield from gothic_lancet_window(0.0, 12.5, zw - 0.1, 6.2, 14.2, n_lancets=4, depth=0.45, axis="z", n_transoms=3, role_tracery="carving", glass_roles=("glass_gold", "glass_red", "glass_blue"))
    for sx in (-1.0, 1.0):
        yield from pinnacle(sx * HALF_N, zw - 0.2, Y_ROOF + 1.0, shaft_h=2.4, spire_h=6.0, width=1.32, role_stone="travertine", role_trim="carving")

    # 2. **ROYAL FOUNDER'S CHAPEL (`CAPELA DO FUNDADOR`)** projecting South-West at `(-16.5, y, -15.0)` with Octagonal Star Lantern!
    fcx, fcz = -16.8, -15.0
    fhw = 5.4
    yield "travertine", block(fcx - fhw, fcx + fhw, Y_FLOOR, 16.5, fcz - fhw, fcz + fhw)
    # 4 corner buttresses & filigree pinnacles on the square Founder's Chapel base
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            yield from pinnacle(fcx + sx * fhw, fcz + sz * fhw, 16.5, shaft_h=1.8, spire_h=4.4, width=1.1, role_stone="travertine", role_trim="carving")
    # Rising Octagonal Star-Vaulted Lantern Drum (`y = 16.5..25.5 m`) with 8 miniature flying buttresses & pinnacle crown!
    yield "travertine", frustum(4.4, 4.2, 16.5, 24.8, fcx, fcz, sections=8, phase=pi / 8.0)
    yield "travertine", frustum(4.5, 0.45, 24.6, 27.6, fcx, fcz, sections=8, phase=pi / 8.0)
    yield "gold", frustum(0.45, 0.08, 27.4, 29.8, fcx, fcz, sections=6)
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        yield "glass_gold" if k % 2 == 0 else "glass_blue", frustum(0.55, 0.55, 18.2, 23.0, fcx + 4.15 * cos(a), fcz + 4.15 * sin(a), sections=6)
        yield from pinnacle(fcx + 4.4 * cos(a), fcz + 4.4 * sin(a), 24.4, shaft_h=1.2, spire_h=3.2, width=0.72, role_stone="travertine", role_trim="carving")


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Batalha Monastery & Capelas Imperfeitas."""
    yield from _capelas_imperfeitas_roofless_rotunda()
    yield from _abbey_church_and_founders_chapel()
