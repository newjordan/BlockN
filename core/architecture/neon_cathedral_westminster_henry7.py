"""Henry VII Lady Chapel (Westminster Abbey, 1503-1519) — Hanging Pendant Fan Vaults & Faceted Oriel Bays.

The ultimate climax of English Tudor Perpendicular stone masonry (Robert & William Vertue):
  - **Gravity-Defying Pendant Fan-Vault Ceiling**: bold hidden transverse
    diaphragm stone arches leap across the chapel, suspending **massive carved
    stalactite stone pendant cones** 2.6 m inboard from the walls; from each
    hovering pendant, a full 360-degree inverted carved stone fan-vault conoid
    blossoms outward with concentric tracery rings and gilded Tudor Rose bosses.
  - **Faceted Zigzag *Oriel* Stained-Glass Bay Windows**: undulating 3-faceted
    projecting exterior glass walls wrapping both flanks and the 5-bay East
    chevet, framed by 14 octagonal corner buttress turrets crowned by Tudor
    ogee cupolas and pierced openwork heraldic flying buttresses.
  - **Choir of the Order of the Bath**: carved dark-oak canopied knights'
    stalls topped by soaring spire canopies, colorful heraldic knights'
    banners hanging into the nave, and Pietro Torrigiano's gilded bronze
    screened Tomb of King Henry VII in the eastern sanctuary.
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
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; 5 nave bays z=-15..+15 + 5-bay faceted polygonal apse around z=+15)
BAY_ZS = (-15.0, -9.0, -3.0, 3.0, 9.0, 15.0)
APSE_CZ = 15.0
HALF_N = 5.4         # Central nave clear half-span (10.8 m)
AISLE_X = 9.4        # Faceted exterior side-aisle bay window line
PEND_X = 2.85        # Horizontal X-coordinate of the HOVERING STALACTITE PENDANT CONES!

Y_FLOOR = 0.8
Y_STALL_TOP = 6.8
Y_CLER_BOT = 10.6
Y_VAULT_SPR = 14.8
Y_PEND_TIP = 14.2    # Hanging stalactite cone tip hovers proudly in mid-air at y = 14.2 m!
Y_VAULT_CR = 19.6
Y_PARAPET = 22.8
Y_TURRET_TOP = 32.5


def _tudor_cupola_turret(x, z, y0, y_parapet, r=1.18):
    """Octagonal buttress turret crowned by Westminster's signature scalloped Tudor ogee dome & weathervane!"""
    yield "buttress", frustum(r * 1.10, r * 1.02, y0, y_parapet, x, z, sections=8, phase=pi / 8.0)
    for sy in (8.2, 14.8, y_parapet - 0.3):
        yield "carving", frustum(r * 1.18, r * 1.16, sy, sy + 0.38, x, z, sections=8, phase=pi / 8.0)
    # Panelled octagonal lantern drum above parapet (y_parapet..y_parapet+4.2)
    y_l0, y_l1 = y_parapet, y_parapet + 4.0
    yield "limestone", frustum(r * 0.96, r * 0.92, y_l0, y_l1, x, z, sections=8, phase=pi / 8.0)
    yield "carving", frustum(r * 1.06, r * 1.08, y_l1 - 0.25, y_l1 + 0.35, x, z, sections=8, phase=pi / 8.0)
    # Iconic bulbous S-curve Tudor ogee stone cupola (5 stacked octagonal frustums) + gilt Tudor finial!
    og = [(0.0, r * 0.98), (0.25, r * 1.08), (0.52, r * 0.85), (0.78, r * 0.42), (1.0, 0.14)]
    for j in range(len(og) - 1):
        t0, r0 = og[j]
        t1, r1 = og[j + 1]
        yield "carving" if j % 2 == 0 else "limestone", frustum(r0, r1, y_l1 + 0.3 + t0 * 4.4, y_l1 + 0.3 + t1 * 4.4, x, z, sections=8, phase=pi / 8.0)
    yield "gold", frustum(0.24, 0.06, y_l1 + 4.65, y_l1 + 6.1, x, z, sections=8)
    yield "gold", block(x - 0.42, x + 0.42, y_l1 + 5.4, y_l1 + 5.65, z - 0.05, z + 0.05)


def _pendant_fan_vault_ceiling():
    """Vertue brothers' gravity-defying Pendant Fan-Vault Ceiling with hidden transverse arches & hovering stone cones!"""
    # 1. BOLD TRANSVERSE DIAPHRAGM TUDOR ARCHES spanning all 10.8 m across the chapel at each pier line
    #    (Passing right THROUGH the hovering stalactite pendant cones — the real structural secret of Westminster!)
    for k, z in enumerate(BAY_ZS):
        # Four-centered Tudor transverse arch rising from wall responds (x=±HALF_N, y=Y_VAULT_SPR) to crown (0, Y_VAULT_CR)
        pts = []
        for j in range(17):
            u = -1.0 + 2.0 * j / 16.0
            x = u * HALF_N
            f = sqrt(max(0.0, 1.0 - (u * 0.96) ** 2))
            y = Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * (0.35 * f + 0.65 * (1.0 - u * u))
            pts.append((x, y, z))
        yield from rib_chain(pts, 0.38, 0.56, "rib", ref_normal=(0, 0, 1))
        # Pierced stone-lace spandrel tracery filling the arch haunches between wall and pendant cone!
        for sx in (-1.0, 1.0):
            for kx in range(3):
                tx = sx * (PEND_X + 0.6 + kx * 0.65)
                u_t = abs(tx) / HALF_N
                y_arch = Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * (0.35 * sqrt(max(0.0, 1 - (u_t * 0.96) ** 2)) + 0.65 * (1 - u_t * u_t))
                if Y_VAULT_CR - y_arch > 0.45:
                    yield "tracery", cylinder(0.085, y_arch, Y_VAULT_CR - 0.15, tx, z, sections=6)

        # 2. HOVERING STALACTITE CARVED PENDANT CONES suspended in mid-air at (x = ±PEND_X, z)!!
        if 0 < k < len(BAY_ZS) - 1:
            for sx in (-1.0, 1.0):
                px = sx * PEND_X
                # Carved stalactite pendant finial dropping proudly down to Y_PEND_TIP = 14.2 m!
                yield "gold", frustum(0.10, 0.34, Y_PEND_TIP, Y_PEND_TIP + 0.85, px, z, sections=8)
                yield "carving", frustum(0.32, 0.58, Y_PEND_TIP + 0.82, Y_PEND_TIP + 1.85, px, z, sections=8, phase=pi / 8.0)

                # FULL 360-DEGREE INVERTED CARVED STONE FAN-VAULT UMBRELLA flaring outward from the hovering pendant!
                r_fan = 2.85  # Meets centerline x=0 (PEND_X = 2.85) AND meets adjacent bay midline (HALF_L = 3.0)!
                n_spokes = 12
                r_steps = np.linspace(0.45, r_fan, 6)

                def _p_y(r_val):
                    u = min(max((r_val - 0.45) / (r_fan - 0.45), 0.0), 1.0)
                    return (Y_PEND_TIP + 1.65) + (Y_VAULT_CR - (Y_PEND_TIP + 1.65)) * sqrt(max(0.0, 2.0 * u - u * u))

                # 12 radial fan ribs spraying 360 degrees from the hovering pendant cone!
                for ispoke in range(n_spokes):
                    a = ispoke * tau / n_spokes
                    pts_r = [(px + rv * cos(a), _p_y(rv) - 0.06, z + rv * sin(a)) for rv in r_steps]
                    yield from rib_chain(pts_r, 0.12, 0.16, "rib")

                # 3 Concentric carved tracery ring circles wrapping 360 degrees around each hovering fan umbrella!
                for r_ring in (1.25, 2.05, 2.75):
                    yr = _p_y(r_ring) - 0.05
                    ring_pts = [(px + r_ring * cos(j * tau / 16.0), yr, z + r_ring * sin(j * tau / 16.0)) for j in range(16)]
                    yield from rib_chain(ring_pts, 0.12, 0.15, "carving", closed=True)

                # Coursed concave stone conoid shell panels forming the 360-degree floating umbrella!
                for ispoke in range(n_spokes):
                    a0, a1 = ispoke * tau / n_spokes, (ispoke + 1) * tau / n_spokes
                    c0, s0, c1, s1 = cos(a0), sin(a0), cos(a1), sin(a1)
                    for ir in range(len(r_steps) - 1):
                        r0, r1 = r_steps[ir], r_steps[ir + 1]
                        y0, y1 = _p_y(r0) + 0.06, _p_y(r1) + 0.06
                        yield "vault", hexa(
                            (px + r0 * c0, y0, z + r0 * s0), (px + r1 * c0, y1, z + r1 * s0),
                            (px + r0 * c0, y0 + 0.18, z + r0 * s0), (px + r1 * c0, y1 + 0.18, z + r1 * s0),
                            (px + r0 * c1, y0, z + r0 * s1), (px + r1 * c1, y1, z + r1 * s1),
                            (px + r0 * c1, y0 + 0.18, z + r0 * s1), (px + r1 * c1, y1 + 0.18, z + r1 * s1),
                        )

    # 3. Central Ridge Spandrel Ceiling Slabs & Hanging Central Tudor Rose Bosses between the hovering umbrellas!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        yield "vault", block(-HALF_N, HALF_N, Y_VAULT_CR + 0.06, Y_VAULT_CR + 0.28, za, zb)
        # Carved central octagonal spandrel ring & hanging gilded Tudor Rose boss!
        ring_c = [(1.35 * cos(j * tau / 8.0), Y_VAULT_CR - 0.04, zm + 1.35 * sin(j * tau / 8.0)) for j in range(8)]
        yield from rib_chain(ring_c, 0.16, 0.20, "carving", closed=True)
        yield "gold", frustum(0.24, 0.68, Y_VAULT_CR - 0.85, Y_VAULT_CR + 0.05, 0.0, zm, sections=8, phase=pi / 8.0)

    # 4. Faceted East Apse Pendant Fan Vault (around z = APSE_CZ = 15.0)
    yield "vault", frustum(HALF_N + 0.2, HALF_N + 0.2, Y_VAULT_CR + 0.06, Y_VAULT_CR + 0.28, 0.0, APSE_CZ, sections=10)
    yield "gold", frustum(0.28, 0.78, Y_VAULT_CR - 1.15, Y_VAULT_CR + 0.08, 0.0, APSE_CZ, sections=8)
    for k in range(6):
        a = -0.5 * pi + k * pi / 5.0
        pts = [(t * HALF_N * sin(a), Y_VAULT_SPR + (Y_VAULT_CR - Y_VAULT_SPR) * sqrt(max(0.0, 1 - (1 - t) ** 2)), APSE_CZ + t * HALF_N * cos(a)) for t in np.linspace(0.0, 1.0, 7)]
        yield from rib_chain(pts, 0.20, 0.24, "rib")


def _faceted_oriel_walls_and_flying_buttresses():
    """Undulating 3-faceted projecting *oriel* stained-glass bay windows, Tudor cupola turrets & openwork flyers!"""
    # Podium plinth & black-and-white Westminster marble pavement
    yield "plinth", block(-AISLE_X - 3.6, AISLE_X + 3.6, 0.0, Y_FLOOR, BAY_ZS[0] - 2.6, APSE_CZ + AISLE_X + 3.2)
    for ix in range(10):
        for iz in range(12):
            xa, xb = -9.0 + ix * 1.8, -7.2 + ix * 1.8
            za, zb = -15.0 + iz * 2.8, -12.2 + iz * 2.8
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(xa, xb, Y_FLOOR, Y_FLOOR + 0.12, za, zb)

    # Nave interior arcade piers, exterior Tudor ogee-cupola buttress turrets & pierced openwork flying buttresses!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Slender Perpendicular clustered pier between nave & side-aisle chapels
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.12, Y_VAULT_SPR,
                r_core=0.38, n_shafts=5, r_shaft=0.11,
                role_stone="limestone", role_shaft="shaft", role_cap="carving",
                annulet_ys=(Y_CLER_BOT,),
            )
            # Iconic Octagonal Tudor Ogee-Cupola Buttress Turret at x = ±(AISLE_X + 1.1)!
            tx = sx * (AISLE_X + 1.05)
            yield from _tudor_cupola_turret(tx, z, Y_FLOOR, Y_PARAPET - 4.2, r=1.18)
            # Pierced Openwork Tudor Flying Buttress leaping from the cupola turret into the high clerestory wall!
            pts_lo = [
                (tx - sx * 0.8 + t * (sx * (HALF_N + 0.3) - (tx - sx * 0.8)), 15.6 + t * 4.4 + 1.2 * sin(pi * t), z)
                for t in np.linspace(0.0, 1.0, 8)
            ]
            pts_hi = [(x, y + 1.55, z) for x, y, z in pts_lo]
            yield from rib_chain(pts_lo, 0.36, 0.42, "carving", ref_normal=(0, 0, 1))
            yield from rib_chain(pts_hi, 0.36, 0.42, "carving", ref_normal=(0, 0, 1))
            # Openwork Tudor rosette & mullion traceries linking the twin flyer arches!
            for pf0, pf1 in zip(pts_lo[1:-1], pts_hi[1:-1]):
                yield from strut(pf0, pf1, 0.14, 0.16, "tracery", ref_normal=(0, 0, 1))
            # High clerestory pinnacle atop nave wall pier
            yield from pinnacle(sx * (HALF_N + 0.45), z, Y_PARAPET - 0.2, shaft_h=1.8, spire_h=3.4, width=0.78)

    # 5 Bays of Undulating 3-Faceted *Oriel* Stained-Glass Bay Windows & High Perpendicular Clerestory!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        for sx in (-1.0, 1.0):
            # High Nave Clerestory 5-light stained-glass bay (y = Y_CLER_BOT..19.2)
            wx = sx * (HALF_N + 0.22)
            yield "ashlar", block(wx - 0.30, wx + 0.30, Y_CLER_BOT - 1.8, Y_CLER_BOT, za + 0.4, zb - 0.4)
            yield from gothic_lancet_window(
                wx, Y_CLER_BOT, zm, 4.9, 8.6, n_lancets=5, depth=0.36, axis="x",
                n_transoms=3, glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )
            yield "ashlar", block(wx - 0.34, wx + 0.34, 19.2, Y_PARAPET - 0.6, za + 0.4, zb - 0.4)
            # Pierced openwork Tudor battlemented parapet crowning the clerestory
            for m in range(7):
                mz = za + 0.6 + m * 0.80
                yield "tracery", block(wx + sx * 0.12 - 0.08, wx + sx * 0.12 + 0.08, Y_PARAPET - 0.6, Y_PARAPET + 0.85, mz - 0.06, mz + 0.06)
            yield "carving", block(wx - 0.25, wx + 0.35, Y_PARAPET + 0.80, Y_PARAPET + 1.12, za + 0.4, zb - 0.4)

            # SIGNATURE ZIGZAG / FACETED PROJECTING *ORIEL* SIDE-AISLE BAY WINDOWS (3 angled glass facets per bay!)
            # Front flat face projects outward to x = sx * (AISLE_X + 1.15); two angled cheek faces cant back to AISLE_X - 0.2!
            p0 = (sx * (AISLE_X - 0.2), za + 0.6)
            p1 = (sx * (AISLE_X + 1.15), zm - 1.15)
            p2 = (sx * (AISLE_X + 1.15), zm + 1.15)
            p3 = (sx * (AISLE_X - 0.2), zb - 0.6)
            for qa, qb in ((p0, p1), (p1, p2), (p2, p3)):
                fw = sqrt((qb[0] - qa[0]) ** 2 + (qb[1] - qa[1]) ** 2)
                mx, mz = 0.5 * (qa[0] + qb[0]), 0.5 * (qa[1] + qb[1])
                ang_f = np.arctan2(qb[1] - qa[1], qb[0] - qa[0])

                def _oriel_facet():
                    # Built in local X-Y plane spanning [-fw/2, +fw/2] at Z=0
                    yield "ashlar", block(-fw * 0.52, fw * 0.52, Y_FLOOR, 3.2, -0.25, 0.25)
                    yield from gothic_lancet_window(
                        0.0, 3.2, 0.0, fw * 0.86, 10.6, n_lancets=2, depth=0.28, axis="z",
                        n_transoms=4, glass_roles=("glass_blue", "glass_gold", "glass_red", "glass_emerald"),
                    )
                    yield "ashlar", block(-fw * 0.52, fw * 0.52, 13.8, 15.4, -0.25, 0.25)
                    yield "carving", block(-fw * 0.56, fw * 0.56, 15.1, 15.75, -0.36, 0.36)

                for role, m in rot_y(_oriel_facet(), ang_f):
                    m.vertices += np.array([mx, 0.0, mz])
                    yield role, m
            # Side aisle lead roof terrace behind the faceted oriel parapet
            yield "lead", block(min(sx * HALF_N, sx * (AISLE_X + 0.8)), max(sx * HALF_N, sx * (AISLE_X + 0.8)), 14.6, 15.1, za + 0.4, zb - 0.4)
            # Low-pitched lead main roof tucked behind pierced parapet
            yield "lead", block(min(0.0, sx * (HALF_N + 0.2)), max(0.0, sx * (HALF_N + 0.2)), Y_VAULT_CR + 0.8, Y_VAULT_CR + 1.35, za, zb)

    # 5-Bay Faceted Polygonal East Chevet Apse with 5 Ogee-Cupola Turrets & Faceted Glass Bays!
    angs = np.linspace(-0.5 * pi, 0.5 * pi, 6)
    for k in range(6):
        a = angs[k]
        if 0 < k < 5:
            tx, tz = (AISLE_X + 0.8) * sin(a), APSE_CZ + (AISLE_X + 0.8) * cos(a)
            yield from _tudor_cupola_turret(tx, tz, Y_FLOOR, Y_PARAPET - 4.2, r=1.10)
            yield from pinnacle((HALF_N + 0.4) * sin(a), APSE_CZ + (HALF_N + 0.4) * cos(a), Y_PARAPET - 0.2, shaft_h=1.6, spire_h=3.2, width=0.72)
    for k in range(5):
        a0, a1 = angs[k], angs[k + 1]
        am = 0.5 * (a0 + a1)
        x0, z0 = (AISLE_X + 0.2) * sin(a0), APSE_CZ + (AISLE_X + 0.2) * cos(a0)
        x1, z1 = (AISLE_X + 0.2) * sin(a1), APSE_CZ + (AISLE_X + 0.2) * cos(a1)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        def _apse_bay():
            yield "ashlar", block(-fw * 0.52, fw * 0.52, Y_FLOOR, 3.2, -0.3, 0.3)
            yield from gothic_lancet_window(0.0, 3.2, 0.0, fw * 0.82, 15.2, n_lancets=4, depth=0.36, axis="z", n_transoms=5, glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"))
            yield "ashlar", block(-fw * 0.52, fw * 0.52, 18.4, Y_PARAPET - 0.4, -0.32, 0.32)

        for role, m in rot_y(_apse_bay(), -am):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m
    # West entry portal screen wall at z = -15.0
    yield "ashlar", block(-HALF_N - 0.4, HALF_N + 0.4, Y_FLOOR, 7.6, -15.4, -14.6)
    yield "bronze", block(-2.4, 2.4, Y_FLOOR, 5.2, -15.5, -14.5)
    yield from gothic_lancet_window(0.0, 7.8, -15.0, 9.2, 11.4, n_lancets=7, depth=0.40, axis="z", n_transoms=4, glass_roles=("glass_blue", "glass_gold", "glass_red"))


def _knights_stalls_banners_and_henry7_tomb():
    """Carved oak Knights of the Bath Choir Stalls, hanging colorful Heraldic Banners & Henry VII's Gilded Tomb!"""
    # 1. Carved Dark-Oak Knights' Choir Stalls with Spire Canopies & Hanging Silk Heraldic Banners (z = -12..+9)!
    banner_roles = ("paint_red", "paint_blue", "gold", "glass_emerald")
    for sx in (-1.0, 1.0):
        x_w = sx * (HALF_N - 0.35)
        x_f = sx * (HALF_N - 1.95)
        xa, xb = min(x_w, x_f), max(x_w, x_f)
        yield "oak", block(xa, xb, Y_FLOOR + 0.12, Y_FLOOR + 1.25, -12.5, 9.5)
        yield "oak", block(x_w - 0.25, x_w + 0.25, Y_FLOOR + 1.25, Y_STALL_TOP, -12.5, 9.5)
        yield "oak", block(xa, xb, Y_STALL_TOP - 0.45, Y_STALL_TOP + 0.15, -12.5, 9.5)
        for k in range(11):
            bz = -11.5 + k * 2.0
            # Miniature dark-oak spirelet canopy above every knight's stall!
            yield "oak", frustum(0.32, 0.05, Y_STALL_TOP + 0.15, Y_STALL_TOP + 2.4, x_f + sx * 0.4, bz, sections=6)
            # Colorful Silk Heraldic Knight of the Bath Banner jutting horizontally out into the nave!
            if k % 2 == 0:
                b_role = banner_roles[(k // 2 + (0 if sx > 0 else 2)) % len(banner_roles)]
                x_b0 = x_f - sx * 0.15
                x_b1 = x_f - sx * 1.45
                yield "gold", block(min(x_b0, x_b1), max(x_b0, x_b1), Y_STALL_TOP + 2.55, Y_STALL_TOP + 2.66, bz - 0.04, bz + 0.04)
                yield b_role, block(min(x_b0, x_b1), max(x_b0, x_b1), Y_STALL_TOP + 0.95, Y_STALL_TOP + 2.55, bz - 0.03, bz + 0.03)

    # 2. Pietro Torrigiano's Gilded Bronze Grille & Royal Tomb of King Henry VII in the East Apse (z = +14.5)!
    zt = APSE_CZ - 0.5
    yield "marble_white", block(-3.2, 3.2, Y_FLOOR + 0.12, Y_FLOOR + 0.55, zt - 2.6, zt + 2.6)
    # Pierced bronze chantry screen grille enclosing the royal tomb
    for sx in (-2.9, 2.9):
        for sz in (-2.3, 2.3):
            yield "bronze", frustum(0.24, 0.20, Y_FLOOR + 0.55, Y_FLOOR + 4.4, sx, zt + sz, sections=8)
            yield "gold", frustum(0.26, 0.06, Y_FLOOR + 4.4, Y_FLOOR + 5.6, sx, zt + sz, sections=6)
    for px in np.linspace(-2.5, 2.5, 9):
        for sz in (-2.3, 2.3):
            yield "bronze", cylinder(0.055, Y_FLOOR + 0.55, Y_FLOOR + 4.2, px, zt + sz, sections=6)
    yield "gold", block(-3.0, 3.0, Y_FLOOR + 4.15, Y_FLOOR + 4.45, zt - 2.4, zt + 2.4)
    # Black-and-white marble tomb chest & gilded bronze royal effigies of Henry VII & Elizabeth of York!
    yield "floor_dark", block(-1.6, 1.6, Y_FLOOR + 0.55, Y_FLOOR + 2.05, zt - 1.1, zt + 1.1)
    yield "gold", block(-1.45, 1.45, Y_FLOOR + 2.05, Y_FLOOR + 2.48, zt - 0.85, zt + 0.85)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Henry VII Lady Chapel, Westminster."""
    yield from _faceted_oriel_walls_and_flying_buttresses()
    yield from _pendant_fan_vault_ceiling()
    yield from _knights_stalls_banners_and_henry7_tomb()
