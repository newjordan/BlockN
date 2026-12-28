"""Gloucester Cathedral Choir & Great Fan-Vaulted Cloister (1337-1412) — World's Earliest Fan Vaults & Great East Crecy Window.

Birthplace of English Perpendicular Gothic and the world's first architectural fan vaults:
  - **The Great Fan-Vaulted Cloister Quadrangle**: four continuous vaulted
    cloister walks (`24` bays total) enclosing a sunlit green Benedictine
    garth, every bay roofed by carved **3D radiating stone fan-conoids** with
    concentric tracery rings and gilded central ceiling bosses.
  - **Monks' Study Carrels & Projecting Lavatorium**: recessed oak-desk
    scriptorium study alcoves lining the South Walk glazed bays and the vaulted
    stone washing trough (*Lavatorium*) projecting into the garth from the North Walk.
  - **Perpendicular Choir & Colossal `Great East Crecy Window`**: England's
    largest medieval stained-glass wall (`18.5 m × 11.0 m`, canted 3-panel
    bowed east facade) beneath a dense Perpendicular lierne net vault.
  - **68 m Openwork Perpendicular Central Tower**: topped by Gloucester's
    celebrated pierced battlements and four delicate openwork crown pinnacles.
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
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up):
# - Perpendicular Choir runs East-West along x = -14..+14, z = -15..-3 (Great East Window at x = +14, Tower at x = -14, z = -9)
# - Great Fan-Vaulted Cloister Quadrangle sits immediately north of the Choir: x = -12..+12, z = -2..+22 (Garth x = -7.6..+7.6, z = +2.4..+17.6)
Y_FLOOR = 0.8
CLO_X0, CLO_X1 = -12.0, 12.0
CLO_Z0, CLO_Z1 = -2.0, 22.0
WALK_W = 4.4        # Clear width of each fan-vaulted cloister walk
Y_CLO_SPR = 4.2     # Fan-conoid springer height
Y_CLO_CR = 6.9      # Fan-vault ceiling height
Y_CLO_ROOF = 7.6    # Flat lead cloister roof deck + crenellated parapet

# Choir & Tower coordinates
CH_Z0, CH_Z1 = -15.4, -2.6   # 12.8 m clear choir width (centered at z = -9.0)
CH_ZC = -9.0
CH_XS = (-14.0, -7.0, 0.0, 7.0, 14.0)  # 4 vaulted Perpendicular choir bays
Y_CH_SPR = 17.5
Y_CH_CR = 26.2
Y_CH_EAVE = 27.2
Y_TOWER_TOP = 60.0  # Tower parapet (openwork corner spirelets soar to ~68.5 m!)


def _fan_vault_bay(x0, x1, z0, z1, y_spr, y_cr):
    """Authentic 3D Gloucester Cloister Fan-Vault bay: 4 radiating trumpet conoids + concentric tracery rings + spandrel boss!"""
    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    dx, dz = 0.5 * (x1 - x0), 0.5 * (z1 - z0)
    r_fan = min(dx, dz) * 0.96
    h_fan = y_cr - y_spr

    # Flat carved central ceiling spandrel deck & gilded central boss
    yield "vault", block(x0 + 0.05, x1 - 0.05, y_cr - 0.14, y_cr + 0.08, z0 + 0.05, z1 - 0.05)
    yield "gold", frustum(0.32, 0.22, y_cr - 0.28, y_cr + 0.02, cx, cz, sections=8)

    # 4 Quarter-Conoid Trumpet Fans springing from the 4 corners of the cloister bay!
    corners = (
        (x0, z0, 0.0, 0.5 * pi),
        (x1, z0, 0.5 * pi, pi),
        (x1, z1, pi, 1.5 * pi),
        (x0, z1, 1.5 * pi, tau),
    )
    for kx, kz, a_start, a_end in corners:
        # 5 radial fan ribs sweeping upward along a concave quarter-circle trumpet profile from corner to crown!
        n_ribs = 5
        angs = np.linspace(a_start + 0.04, a_end - 0.04, n_ribs)
        for ang in angs:
            pts = []
            for s in np.linspace(0.0, 1.0, 5):
                # Trumpet flare: radius grows smoothly as 1 - cos(s*pi/2), height rises as sin(s*pi/2)
                r_s = 0.12 + (r_fan - 0.12) * (1.0 - cos(0.5 * pi * s))
                y_s = y_spr + h_fan * sin(0.5 * pi * s)
                pts.append((kx + r_s * cos(ang), y_s, kz + r_s * sin(ang)))
            yield from rib_chain(pts, 0.11, 0.13, "carving")
        # 2 Concentric Horizontal Stone Fan-Tracery Rings uniting all 5 radial fan ribs at s=0.58 and s=0.96!
        for s_ring in (0.58, 0.96):
            r_r = 0.12 + (r_fan - 0.12) * (1.0 - cos(0.5 * pi * s_ring))
            y_r = y_spr + h_fan * sin(0.5 * pi * s_ring)
            pts_arc = [(kx + r_r * cos(a), y_r, kz + r_r * sin(a)) for a in angs]
            yield from rib_chain(pts_arc, 0.10, 0.12, "travertine")


def _great_fan_vaulted_cloister():
    """The World's Earliest Fan-Vaulted Cloister Quadrangle (24 bays, Monk Study Carrels, Lavatorium & Green Garth)!"""
    # Cotswold oolitic honey-limestone plinth embracing both Cloister & Choir
    yield "plinth", block(-22.5, 18.5, 0.0, Y_FLOOR, -18.5, 25.0)
    # Lush sunlit green Garth lawn in the center of the Cloister + cruciform limestone garden paths & courtyard cross!
    gx0, gx1 = CLO_X0 + WALK_W, CLO_X1 - WALK_W  # -7.6..+7.6
    gz0, gz1 = CLO_Z0 + WALK_W, CLO_Z1 - WALK_W  # +2.4..+17.6
    yield "foliage", block(gx0 + 0.15, gx1 - 0.15, Y_FLOOR, Y_FLOOR + 0.12, gz0 + 0.15, gz1 - 0.15)
    yield "travertine", block(-0.85, 0.85, Y_FLOOR + 0.08, Y_FLOOR + 0.18, gz0, gz1)
    yield "travertine", block(gx0, gx1, Y_FLOOR + 0.08, Y_FLOOR + 0.18, 9.15, 10.85)
    # Carved Benedictine octagonal preaching cross at center of Garth (0, y, 10.0)
    yield "carving", frustum(1.35, 0.95, Y_FLOOR + 0.16, Y_FLOOR + 0.85, 0.0, 10.0, sections=8)
    yield "carving", cylinder(0.18, Y_FLOOR + 0.80, Y_FLOOR + 4.4, 0.0, 10.0, sections=8)
    yield "carving", block(-0.85, 0.85, Y_FLOOR + 3.4, Y_FLOOR + 3.68, 9.86, 10.14)
    # 4 Clipped yew trees & manicured Benedictine boxwood hedges in the 4 quadrant lawns
    for sx in (-3.8, 3.8):
        for sz in (6.2, 13.8):
            yield "oak", cylinder(0.18, Y_FLOOR + 0.1, Y_FLOOR + 1.1, sx, sz, sections=6)
            yield "foliage", frustum(1.15, 0.35, Y_FLOOR + 1.0, Y_FLOOR + 2.8, sx, sz, sections=8)
            yield "foliage", block(sx - 2.2, sx + 2.2, Y_FLOOR + 0.12, Y_FLOOR + 0.65, sz - 2.3, sz - 1.9)
            yield "foliage", block(sx - 2.2, sx + 2.2, Y_FLOOR + 0.12, Y_FLOOR + 0.65, sz + 1.9, sz + 2.3)

    # 4 Continuous Fan-Vaulted Cloister Walks: 6 bays along each side (`step = 4.0 m`, 20 unique bays around perimeter)!
    # Perimeter grid coordinates: 6x6 squares of size 4.0 m around [-12..+12] x [-2..+22] (outer ring only -> 20 fan-vaulted bays!)
    bay_edges_x = np.linspace(CLO_X0, CLO_X1, 7)  # -12, -8, -4, 0, +4, +8, +12
    bay_edges_z = np.linspace(CLO_Z0, CLO_Z1, 7)  # -2, +2, +6, +10, +14, +18, +22
    for ix in range(6):
        for iz in range(6):
            is_perim = (ix == 0 or ix == 5 or iz == 0 or iz == 5)
            if not is_perim:
                continue
            x0, x1 = float(bay_edges_x[ix]), float(bay_edges_x[ix + 1])
            z0, z1 = float(bay_edges_z[iz]), float(bay_edges_z[iz + 1])
            xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            # Checkered Cotswold limestone & slate cloister paving
            yield "floor_light" if (ix + iz) % 2 == 0 else "floor_dark", block(x0, x1, Y_FLOOR, Y_FLOOR + 0.14, z0, z1)
            # **WORLD'S EARLIEST 3D STONE FAN VAULT** roofing every single bay around all 4 cloister walks!
            yield from _fan_vault_bay(x0, x1, z0, z1, Y_CLO_SPR, Y_CLO_CR)
            # Flat lead cloister roof deck above the fan vaults
            yield "lead", block(x0, x1, Y_CLO_CR + 0.08, Y_CLO_ROOF, z0, z1)

            # Outer solid masonry back-walls on West (ix==0), North (iz==5), East (ix==5) — South (iz==0) abuts the Choir!
            if ix == 0:
                yield "travertine", block(x0 - 0.55, x0 + 0.15, Y_FLOOR, Y_CLO_ROOF + 1.0, z0, z1)
            if ix == 5:
                yield "travertine", block(x1 - 0.15, x1 + 0.55, Y_FLOOR, Y_CLO_ROOF + 1.0, z0, z1)
            if iz == 5:
                yield "travertine", block(x0, x1, Y_FLOOR, Y_CLO_ROOF + 1.0, z1 - 0.15, z1 + 0.55)
            # Inner Garth-facing Perpendicular Glazed Cloister Tracery Windows + Buttresses + Crenellated Parapet!
            if iz == 0 and 1 <= ix <= 4:
                # South Walk facing North into Garth (`z = +2.0`) — contains the famous **MONKS' STUDY CARRELS**!
                yield "travertine", block(x0, x1, Y_FLOOR, 2.2, z1 - 0.35, z1 + 0.25)
                yield from gothic_lancet_window(xm, 2.2, z1, 3.3, 4.4, n_lancets=4, depth=0.30, axis="z", n_transoms=1, role_tracery="carving", glass_roles=("glass_gold", "glass_blue"))
                yield "carving", block(x0, x1, Y_CLO_ROOF, Y_CLO_ROOF + 1.15, z1 - 0.15, z1 + 0.25)
                yield "buttress", block(x0 - 0.35, x0 + 0.35, Y_FLOOR, Y_CLO_ROOF + 1.4, z1, z1 + 0.85)
                # Recessed Oak Scriptorium Carrel Desks & Benches tucked right into every South Walk bay!
                for sx_c in (-0.95, 0.95):
                    yield "oak", block(xm + sx_c - 0.65, xm + sx_c + 0.65, Y_FLOOR + 0.14, Y_FLOOR + 1.15, z1 - 1.15, z1 - 0.32)
                    yield "travertine", block(xm + sx_c - 0.72, xm + sx_c - 0.58, Y_FLOOR + 0.14, Y_CLO_SPR, z1 - 1.25, z1 - 0.25)
            if iz == 5 and 1 <= ix <= 4:
                # North Walk facing South into Garth (`z = +18.0`) — features the projecting **MONKS' LAVATORIUM**!
                yield "travertine", block(x0, x1, Y_FLOOR, 2.2, z0 - 0.25, z0 + 0.35)
                yield from gothic_lancet_window(xm, 2.2, z0, 3.3, 4.4, n_lancets=4, depth=0.30, axis="z", n_transoms=1, role_tracery="carving", glass_roles=("glass_blue", "glass_gold"))
                yield "carving", block(x0, x1, Y_CLO_ROOF, Y_CLO_ROOF + 1.15, z0 - 0.25, z0 + 0.15)
                yield "buttress", block(x0 - 0.35, x0 + 0.35, Y_FLOOR, Y_CLO_ROOF + 1.4, z0 - 0.85, z0)
            if ix == 0 and 1 <= iz <= 4:
                # West Walk facing East into Garth (`x = -8.0`)
                yield "travertine", block(x1 - 0.35, x1 + 0.25, Y_FLOOR, 2.2, z0, z1)
                yield from gothic_lancet_window(x1, 2.2, zm, 3.3, 4.4, n_lancets=4, depth=0.30, axis="x", n_transoms=1, role_tracery="carving", glass_roles=("glass_gold", "glass_red"))
                yield "carving", block(x1 - 0.15, x1 + 0.25, Y_CLO_ROOF, Y_CLO_ROOF + 1.15, z0, z1)
                yield "buttress", block(x1, x1 + 0.85, Y_FLOOR, Y_CLO_ROOF + 1.4, z0 - 0.35, z0 + 0.35)
            if ix == 5 and 1 <= iz <= 4:
                # East Walk facing West into Garth (`x = +8.0`)
                yield "travertine", block(x0 - 0.25, x0 + 0.35, Y_FLOOR, 2.2, z0, z1)
                yield from gothic_lancet_window(x0, 2.2, zm, 3.3, 4.4, n_lancets=4, depth=0.30, axis="x", n_transoms=1, role_tracery="carving", glass_roles=("glass_blue", "glass_gold"))
                yield "carving", block(x0 - 0.25, x0 + 0.15, Y_CLO_ROOF, Y_CLO_ROOF + 1.15, z0, z1)
                yield "buttress", block(x0 - 0.85, x0, Y_FLOOR, Y_CLO_ROOF + 1.4, z0 - 0.35, z0 + 0.35)

    # Projecting North Walk **MONKS' LAVATORIUM** (carved stone washing trough filled with clear water, x = -3.8..+3.8, z = 16.2..18.0)!
    yield "travertine", block(-3.8, 3.8, Y_FLOOR, Y_FLOOR + 1.25, 16.3, 18.0)
    yield "water", block(-3.4, 3.4, Y_FLOOR + 1.12, Y_FLOOR + 1.28, 16.55, 17.75)
    yield "lead", block(-4.0, 4.0, 6.2, 6.8, 16.0, 18.1)


def _perpendicular_choir_crecy_window_and_tower():
    """Gloucester Perpendicular Choir, Dense Lierne Net Vault, Colossal Great East Crecy Window & 68 m Openwork Crown Tower!"""
    # Checkered Choir Floor (`x = -14..+14, z = -15.4..-2.6`)
    for ix in range(14):
        for iz in range(6):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-14.0 + ix * 2.0, -12.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -15.0 + iz * 2.0, -13.0 + iz * 2.0)

    # 1. FOUR PERPENDICULAR CHOIR BAYS WITH DENSE LIERNE NET VAULT (`x = -14..+14`)!
    for x in CH_XS:
        for sz in (-1.0, 1.0):
            zc = CH_ZC + sz * 6.4
            yield from clustered_pier(
                x, zc, Y_FLOOR + 0.14, Y_CH_SPR,
                r_core=0.72, n_shafts=6, r_shaft=0.16,
                role_stone="travertine", role_shaft="carving", role_cap="carving",
            )
            # Tall stepped Perpendicular Choir Buttress & Openwork Pinnacle crowning the parapet!
            zb = zc + sz * 1.15
            yield "buttress", block(x - 0.65, x + 0.65, Y_FLOOR, Y_CH_EAVE + 0.8, zb - 0.65, zb + 0.65)
            yield from pinnacle(x, zb, Y_CH_EAVE + 0.8, shaft_h=2.0, spire_h=4.6, width=1.12, role_stone="travertine", role_trim="carving")

    for ib in range(len(CH_XS) - 1):
        xa, xb = CH_XS[ib], CH_XS[ib + 1]
        xm = 0.5 * (xa + xb)
        # Main Perpendicular Choir Vault + EXTRA DENSE LIERNE NET RIBS & GILDED BOSSES!
        yield from quadripartite_vault(
            xa, xb, CH_Z0, CH_Z1, Y_CH_SPR, Y_CH_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.24, rib_h=0.28, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        # Gloucester's signature Perpendicular Lierne Net Grid (diagonal star liernes + 4 extra golden bosses per bay!)
        for sx_l in (-1.0, 1.0):
            for sz_l in (-1.0, 1.0):
                p_mid_x = (xm + sx_l * 1.75, Y_CH_CR - 0.55, CH_ZC)
                p_mid_z = (xm, Y_CH_CR - 0.55, CH_ZC + sz_l * 3.1)
                yield from strut(p_mid_x, p_mid_z, 0.16, 0.20, "carving")
                yield "gold", frustum(0.24, 0.18, Y_CH_CR - 0.72, Y_CH_CR - 0.42, 0.5 * (p_mid_x[0] + p_mid_z[0]), 0.5 * (p_mid_x[2] + p_mid_z[2]), sections=6)
        # Perpendicular Panelled Choir Side Walls + Soaring 4-Lancet Clerestory Windows (`y = 12..25.8 m`)!
        for sz in (-1.0, 1.0):
            zw = CH_ZC + sz * 6.4
            yield "travertine", block(xa + 0.4, xb - 0.4, Y_FLOOR, 12.2, zw - 0.45, zw + 0.45)
            # Signature Gloucester Perpendicular vertical stone wall-panelling screen (`y = 1.0..12.2 m`)!
            for kp in range(4):
                xp = xa + 1.1 + kp * 1.6
                zp0, zp1 = sorted((zw - sz * 0.58, zw - sz * 0.36))
                yield "carving", block(xp - 0.10, xp + 0.10, Y_FLOOR + 0.4, 12.2, zp0, zp1)
            yield from gothic_lancet_window(
                xm, 12.2, zw, xb - xa - 1.0, 13.8, n_lancets=4, depth=0.40, axis="z", n_transoms=3,
                role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "travertine", block(xa, xb, 25.8, Y_CH_EAVE + 0.5, zw - 0.45, zw + 0.45)
            # Pierced Perpendicular Battlement Parapet along Choir Eaves
            for km in range(3):
                yield "carving", block(xa + 1.0 + km * 2.2 - 0.45, xa + 1.0 + km * 2.2 + 0.45, Y_CH_EAVE + 0.45, Y_CH_EAVE + 1.65, zw - 0.2, zw + 0.2)
            # Low-pitched lead Perpendicular Choir roof (`y = 27.2..30.6 m`)
            yield "lead", hexa(
                (xa, Y_CH_EAVE, zw), (xb, Y_CH_EAVE, zw), (xa, Y_CH_EAVE + 0.25, zw), (xb, Y_CH_EAVE + 0.25, zw),
                (xa, Y_CH_EAVE + 3.2, CH_ZC), (xb, Y_CH_EAVE + 3.2, CH_ZC), (xa, Y_CH_EAVE + 3.45, CH_ZC), (xb, Y_CH_EAVE + 3.45, CH_ZC),
            )

    # 2. COLOSSAL **GREAT EAST CRECY WINDOW** (`x = +14.0`, `11.8 m` wide × `20.5 m` tall wall of stained glass!)
    xe = CH_XS[-1]
    yield "travertine", block(xe - 0.5, xe + 0.5, Y_FLOOR, 5.2, CH_Z0, CH_Z1)
    # 9-Lancet Towering Perpendicular Stained-Glass Curtain celebrating the Battle of Crecy (`y = 5.2..25.6 m`)!
    yield from gothic_lancet_window(
        xe, 5.2, CH_ZC, 11.4, 20.4, n_lancets=7, depth=0.52, axis="x", n_transoms=5,
        role_tracery="carving", glass_roles=("glass_gold", "glass_blue", "glass_red", "glass_violet"),
    )
    yield "travertine", block(xe - 0.5, xe + 0.5, 25.5, Y_CH_EAVE + 0.8, CH_Z0, CH_Z1)
    # East gable parapet & flanking monumental octagonal East Corner Pinnacle Turrets!
    for sz in (-1.0, 1.0):
        yield "buttress", frustum(1.15, 0.98, Y_FLOOR, Y_CH_EAVE + 2.0, xe + 0.35, CH_ZC + sz * 6.8, sections=8)
        yield from pinnacle(xe + 0.35, CH_ZC + sz * 6.8, Y_CH_EAVE + 2.0, shaft_h=2.4, spire_h=6.2, width=1.45, role_stone="travertine", role_trim="carving")
    # Gilded High Altar & Carved Oak Choir Stalls inside the Perpendicular Choir!
    yield "gold", block(xe - 3.6, xe - 1.6, Y_FLOOR + 0.14, Y_FLOOR + 2.6, CH_ZC - 2.6, CH_ZC + 2.6)
    for sz in (-1.0, 1.0):
        yield "oak", block(-8.0, 4.0, Y_FLOOR + 0.14, Y_FLOOR + 3.2, CH_ZC + sz * 4.5 - 0.7, CH_ZC + sz * 4.5 + 0.7)

    # 3. 68 m OPENWORK PERPENDICULAR CENTRAL CROSSING TOWER (`x = -19.0..-11.0`, `z = -15.4..-2.6`)!
    tcx, tcz = -15.0, CH_ZC
    thw = 5.8
    # Grounded Lower Crossing Piers & Solid Transept Wall Base (`y = 0.8..27.5 m`)
    yield "travertine", block(tcx - thw, tcx - 2.8, Y_FLOOR, Y_CH_EAVE, tcz - thw, tcz + thw)
    yield "travertine", block(tcx - thw, tcx + thw, Y_FLOOR, Y_CH_EAVE, tcz - thw, tcz - thw + 1.2)
    yield "travertine", block(tcx - thw, tcx + thw, Y_FLOOR, Y_CH_EAVE, tcz + thw - 1.2, tcz + thw)
    yield "travertine", block(tcx - thw, tcx + thw, 19.0, Y_CH_EAVE + 0.5, tcz - thw, tcz + thw - 1.0)
    # Two-Tier Soaring Perpendicular Lantern & Belfry Tower (`y = 27.5..60.0 m`) with Gloucester's signature OPENWORK CROWN PARAPET!
    for face in range(4):
        def _gt_face():
            for y0, y1 in ((27.5, 44.0), (44.0, Y_TOWER_TOP)):
                yield "travertine", block(-thw, thw, y0, y0 + 2.0, thw - 0.7, thw + 0.25)
                yield "travertine", block(-thw, thw, y1 - 2.0, y1, thw - 0.7, thw + 0.25)
                yield "travertine", block(-thw, -4.2, y0, y1, thw - 0.7, thw + 0.25)
                yield "travertine", block(4.2, thw, y0, y1, thw - 0.7, thw + 0.25)
                yield "carving", block(-0.45, 0.45, y0 + 1.8, y1 - 1.8, thw - 0.7, thw + 0.35)
                for sx_w in (-2.3, 2.3):
                    yield from gothic_lancet_window(
                        sx_w, y0 + 2.0, thw - 0.15, 3.4, y1 - y0 - 4.0, n_lancets=2, depth=0.40, axis="z", n_transoms=3,
                        role_tracery="carving", glass_roles=("glass_gold", "glass_blue") if y0 < 40 else ("slate", "oak"),
                    )
                yield "carving", block(-thw - 0.3, thw + 0.3, y1 - 0.5, y1 + 0.35, thw - 0.6, thw + 0.55)
            # Gloucester's unmistakable **PIERCED OPENWORK FILIGREE CROWN PARAPET** (`y = 60.0..63.2 m`)!
            for km in range(7):
                mx = -4.5 + km * 1.5
                yield "carving", cylinder(0.14, Y_TOWER_TOP + 0.3, Y_TOWER_TOP + 2.8, mx, thw + 0.12, sections=6)
                yield "carving", frustum(0.24, 0.05, Y_TOWER_TOP + 2.7, Y_TOWER_TOP + 3.8, mx, thw + 0.12, sections=6)
            yield "carving", block(-thw, thw, Y_TOWER_TOP + 2.55, Y_TOWER_TOP + 2.95, thw - 0.08, thw + 0.28)
        for role, m in rot_y(_gt_face(), face * 0.5 * pi):
            m.vertices[:, 0] += tcx
            m.vertices[:, 2] += tcz
            yield role, m
    yield "lead", block(tcx - thw + 0.4, tcx + thw - 0.4, Y_TOWER_TOP - 0.4, Y_TOWER_TOP + 0.1, tcz - thw + 0.4, tcz + thw - 0.4)
    # 4 Famous Pierced Openwork Corner Spirelet Pinnacles soaring to 68.8 m!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            px, pz = tcx + sx * (thw + 0.35), tcz + sz * (thw + 0.35)
            yield "buttress", frustum(1.22, 1.08, Y_CH_EAVE, Y_TOWER_TOP, px, pz, sections=8, phase=pi / 8.0)
            yield from pinnacle(px, pz, Y_TOWER_TOP, shaft_h=2.8, spire_h=6.0, width=1.48, role_stone="travertine", role_trim="carving")


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Gloucester Cathedral Choir & Cloister."""
    yield from _great_fan_vaulted_cloister()
    yield from _perpendicular_choir_crecy_window_and_tower()
