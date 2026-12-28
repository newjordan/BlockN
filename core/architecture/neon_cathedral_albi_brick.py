"""Albi Cathedral (Cathédrale Sainte-Cécile, 1282-1480) — Brick Fortress Cathedral, Flamboyant Jubé & Azure Vault.

The world's largest brick Gothic fortress cathedral (Southern French Gothic):
  - Sheer, windowless-below Languedoc rose-red brick fortress exterior braced
    by 26 monumental semi-cylindrical brick bastion buttresses (zero flying
    buttresses!), ultra-tall narrow slit lancet windows, and continuous
    machicolated parapet battlements.
  - Colossal 68 m fortified Western Brick Keep Bell Tower (*Clocher d'Albi*)
    rising from a sheer cylindrical-cornered dungeon base into an octagonal
    three-tier pierced belfry crown.
  - Contrasting ivory-white carved Flamboyant South Porch (*Baldaquin de
    Dominique de Florence*) jutting from the austere red-brick flank.
  - Inside: France's widest single-vessel Gothic nave (18.4 m clear span) with
    internal buttress side chapels, glowing Bolognese painted azure-and-gold
    vaulted ceiling, and the lacy white-limestone Flamboyant **Jubé** rood
    screen & enclosed choir stalls.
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
    pointed_arch_y,
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary dimensions (metres, Y-up; West Keep at z=-20, 6 wide single-vessel bays to z=+16 + 5-bay apse)
BAY_ZS = (-16.0, -10.0, -4.0, 2.0, 8.0, 14.0)
APSE_CZ = 14.0
HALF_W = 9.2        # 18.4 m clear single-vessel vault span!
CHAPEL_X = 12.2     # Outer brick fortress wall enclosing internal buttress side-chapels!
Y_FLOOR = 0.8
Y_CHAPEL_TOP = 12.8
Y_VAULT_SPR = 20.4
Y_VAULT_CR = 29.2
Y_WALL_TOP = 31.6
Y_ROOF_RIDGE = 36.4
Y_KEEP_BASE_TOP = 44.0
Y_KEEP_TOP = 68.5


def _apse_angles():
    return [-0.5 * pi + k * pi / 5.0 for k in range(6)]


def _apse_pt(ang, r):
    return r * sin(ang), APSE_CZ + r * cos(ang)


def _brick_fortress_shell_and_vaults():
    """Sheer Languedoc brick fortress walls, semi-cylindrical bastion buttresses, internal chapels & painted azure vaults."""
    # Podium plinth & warm geometric tiled nave floor
    yield "plinth", block(-CHAPEL_X - 3.0, CHAPEL_X + 7.2, 0.0, Y_FLOOR, -28.0, APSE_CZ + CHAPEL_X + 3.0)
    for ix in range(10):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "terracotta" if (ix + iz) % 3 == 0 else "floor_dark"
            yield role, block(-10.0 + ix * 2.0, -8.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.12, -16.0 + iz * 2.8, -13.2 + iz * 2.8)

    # Internal transverse brick buttress fins & Exterior Semi-Cylindrical Fortress Bastion Buttresses!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Deep INTERNAL structural brick buttress fin wall dividing the side chapels (|x| in [HALF_W, CHAPEL_X])
            xa, xb = (HALF_W, CHAPEL_X) if sx > 0 else (-CHAPEL_X, -HALF_W)
            yield "brick", block(xa, xb, Y_FLOOR, Y_WALL_TOP - 1.2, z - 0.55, z + 0.55)
            # Painted azure & gilded respond shaft on the inner face of the internal buttress!
            yield from clustered_pier(
                sx * (HALF_W - 0.12), z, Y_FLOOR + 0.12, Y_VAULT_SPR,
                r_core=0.34, n_shafts=4, r_shaft=0.11,
                role_stone="paint_blue", role_shaft="gold", role_cap="gold",
                annulet_ys=(Y_CHAPEL_TOP,),
            )
            # Iconic Albi Exterior Semi-Cylindrical Rose-Red Brick Bastion Turret Buttress (rising sheer 31 m!)
            bx = sx * (CHAPEL_X + 0.45)
            yield "brick", frustum(1.42, 1.32, Y_FLOOR, 8.0, bx, z, sections=12)
            yield "brick_header", cylinder(1.28, 7.8, Y_WALL_TOP, bx, z, sections=12)
            # Brick corbel machicolation ring & fortress parapet cap atop each cylindrical bastion
            yield "brick", frustum(1.32, 1.52, Y_WALL_TOP - 0.9, Y_WALL_TOP + 0.25, bx, z, sections=12)
            yield "terracotta", frustum(1.48, 0.85, Y_WALL_TOP + 0.25, Y_WALL_TOP + 1.15, bx, z, sections=12)

    # 5 Wide Single-Vessel Bays: Painted Azure-and-Gold Vaults, Internal Side Chapels & Narrow Slit Fortress Windows!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Colossal 18.4 m-span Painted Bolognese Azure & Gold Ribbed Vault!
        yield from quadripartite_vault(
            -HALF_W, HALF_W, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="gold", role_web="paint_blue", role_boss="gold",
            n_seg=9, n_courses=6, rib_w=0.32, rib_h=0.40, web_t=0.22,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        # Decorative crimson fresco medallion bands along the nave vault soffit
        yield "paint_red", frustum(1.25, 1.15, Y_VAULT_CR - 0.18, Y_VAULT_CR + 0.10, 0.0, zm, sections=8)

        for sx in (-1.0, 1.0):
            # Internal Side Chapel two-tier arch & vaulted gallery between internal buttress fins!
            xa_c, xb_c = (HALF_W, CHAPEL_X) if sx > 0 else (-CHAPEL_X, -HALF_W)
            yield "paint_red" if ib % 2 == 0 else "paint_blue", block(xa_c, xb_c, Y_CHAPEL_TOP - 0.35, Y_CHAPEL_TOP + 0.12, za + 0.5, zb - 0.5)
            arc_c = pointed_arch_points(zb - za - 0.9, 2.8, n_half=5)
            yield from rib_chain([(sx * HALF_W, Y_CHAPEL_TOP - 2.9 + y, zm + u) for u, y in arc_c], 0.38, 0.48, "gold", ref_normal=(1, 0, 0))

            # Sheer Exterior Brick Fortress Curtain Wall pierced ONLY by tall ultra-narrow slit lancets!
            ox = sx * CHAPEL_X
            yield "brick", block(ox - 0.65, ox + 0.65, Y_FLOOR, 7.6, za + 0.6, zb - 0.6)
            # Flanking thick brick wall piers around the ultra-tall narrow slit lancet (width = 1.65 m, height = 18.5 m!)
            yield "brick", block(ox - 0.65, ox + 0.65, 7.6, Y_WALL_TOP, za + 0.6, zm - 0.85)
            yield "brick", block(ox - 0.65, ox + 0.65, 7.6, Y_WALL_TOP, zm + 0.85, zb - 0.6)
            yield "brick", block(ox - 0.65, ox + 0.65, 26.2, Y_WALL_TOP, zm - 0.85, zm + 0.85)
            # Ultra-slender fortified Albi slit lancet stained-glass window
            yield from gothic_lancet_window(
                ox, 7.6, zm, 1.65, 18.4, n_lancets=1, depth=0.62, axis="x",
                n_transoms=7, glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            # Continuous brick machicolation frieze & crenellated parapet walkway (y = 30.2..32.6)
            yield "brick_header", block(ox - 0.85, ox + 0.85, Y_WALL_TOP - 0.8, Y_WALL_TOP + 0.25, za + 0.5, zb - 0.5)
            for km in range(4):
                mz = za + 1.0 + km * 1.35
                yield "brick", block(ox - 0.35, ox + 0.72, Y_WALL_TOP + 0.25, Y_WALL_TOP + 1.15, mz - 0.42, mz + 0.42)

            # Low-pitched Languedoc terracotta barrel-tile nave roof hidden cleanly behind fortress parapet!
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa = sx * (CHAPEL_X - 0.3) * (1.0 - t0)
                xb = sx * (CHAPEL_X - 0.3) * (1.0 - t1)
                ya = Y_WALL_TOP - 0.2 + t0 * (Y_ROOF_RIDGE - Y_WALL_TOP + 0.2)
                yb = Y_WALL_TOP - 0.2 + t1 * (Y_ROOF_RIDGE - Y_WALL_TOP + 0.2)
                yield "terracotta", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                )

    # 5-Bay Semicircular Brick Fortress Apse with Radial Semi-Cylindrical Bastions & Azure Umbrella Vault!
    angs = _apse_angles()
    rise = Y_VAULT_CR - Y_VAULT_SPR
    yield "gold", frustum(0.65, 0.50, Y_VAULT_CR - 0.45, Y_VAULT_CR + 0.25, 0.0, APSE_CZ, sections=8)
    for k in range(6):
        a = angs[k]
        # Radial azure vault ribs
        pts = [(t * HALF_W * sin(a), Y_VAULT_SPR + pointed_arch_y(t * HALF_W, HALF_W, rise), APSE_CZ + t * HALF_W * cos(a)) for t in np.linspace(0.0, 1.0, 8)]
        yield from rib_chain(pts, 0.30, 0.36, "gold")
        if 0 < k < 5:
            # Radial exterior cylindrical brick bastion turret + internal chapel fin
            bx, bz = _apse_pt(a, CHAPEL_X + 0.45)
            yield "brick", frustum(1.42, 1.32, Y_FLOOR, 8.0, bx, bz, sections=12)
            yield "brick_header", cylinder(1.28, 7.8, Y_WALL_TOP, bx, bz, sections=12)
            yield "brick", frustum(1.32, 1.52, Y_WALL_TOP - 0.9, Y_WALL_TOP + 0.25, bx, bz, sections=12)
            px, pz = _apse_pt(a, HALF_W - 0.10)
            yield from clustered_pier(px, pz, Y_FLOOR + 0.12, Y_VAULT_SPR, r_core=0.32, n_shafts=4, r_shaft=0.10, role_stone="paint_blue", role_shaft="gold", role_cap="gold")

    for k in range(5):
        a0, a1 = angs[k], angs[k + 1]
        am = 0.5 * (a0 + a1)
        x0, z0 = _apse_pt(a0, CHAPEL_X)
        x1, z1 = _apse_pt(a1, CHAPEL_X)
        fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        def _apse_brick_facet():
            yield "brick", block(-fw * 0.52, fw * 0.52, Y_FLOOR, 7.6, -0.62, 0.62)
            yield "brick", block(-fw * 0.52, -0.85, 7.6, Y_WALL_TOP, -0.62, 0.62)
            yield "brick", block(0.85, fw * 0.52, 7.6, Y_WALL_TOP, -0.62, 0.62)
            yield "brick", block(-0.85, 0.85, 26.2, Y_WALL_TOP, -0.62, 0.62)
            yield from gothic_lancet_window(0.0, 7.6, 0.0, 1.65, 18.4, n_lancets=1, depth=0.58, axis="z", n_transoms=7, glass_roles=("glass_blue", "glass_gold", "glass_red"))
            yield "brick_header", block(-fw * 0.55, fw * 0.55, Y_WALL_TOP - 0.8, Y_WALL_TOP + 0.35, -0.82, 0.82)

        for role, m in rot_y(_apse_brick_facet(), -am):
            m.vertices += np.array([mx, 0.0, mz])
            yield role, m

        # Apse azure vault web & conical terracotta roof
        for ir in range(5):
            r0 = (0.10 + ir * 0.18) * HALF_W
            r1 = (0.10 + (ir + 1) * 0.18) * HALF_W
            y0 = Y_VAULT_SPR + pointed_arch_y(r0, HALF_W, rise) + 0.18
            y1 = Y_VAULT_SPR + pointed_arch_y(r1, HALF_W, rise) + 0.18
            yield "paint_blue", hexa(
                (r0 * sin(a0), y0, APSE_CZ + r0 * cos(a0)), (r1 * sin(a0), y1, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a0), y0 + 0.22, APSE_CZ + r0 * cos(a0)), (r1 * sin(a0), y1 + 0.22, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a1), y0, APSE_CZ + r0 * cos(a1)), (r1 * sin(a1), y1, APSE_CZ + r1 * cos(a1)),
                (r0 * sin(a1), y0 + 0.22, APSE_CZ + r0 * cos(a1)), (r1 * sin(a1), y1 + 0.22, APSE_CZ + r1 * cos(a1)),
            )
        yield "terracotta", hexa(
            (0.2 * sin(a0), Y_ROOF_RIDGE, APSE_CZ + 0.2 * cos(a0)),
            ((CHAPEL_X - 0.2) * sin(a0), Y_WALL_TOP - 0.1, APSE_CZ + (CHAPEL_X - 0.2) * cos(a0)),
            (0.2 * sin(a0), Y_ROOF_RIDGE + 0.3, APSE_CZ + 0.2 * cos(a0)),
            ((CHAPEL_X - 0.2) * sin(a0), Y_WALL_TOP + 0.2, APSE_CZ + (CHAPEL_X - 0.2) * cos(a0)),
            (0.2 * sin(a1), Y_ROOF_RIDGE, APSE_CZ + 0.2 * cos(a1)),
            ((CHAPEL_X - 0.2) * sin(a1), Y_WALL_TOP - 0.1, APSE_CZ + (CHAPEL_X - 0.2) * cos(a1)),
            (0.2 * sin(a1), Y_ROOF_RIDGE + 0.3, APSE_CZ + 0.2 * cos(a1)),
            ((CHAPEL_X - 0.2) * sin(a1), Y_WALL_TOP + 0.2, APSE_CZ + (CHAPEL_X - 0.2) * cos(a1)),
        )


def _fortified_brick_keep_tower():
    """Albi's colossal 68.5 m Fortified Western Brick Keep Bell Tower (Clocher d'Albi) with cylindrical corner bastions!"""
    kz = -20.6
    khw = 6.2
    # 1. Massive Sheer Fortified Brick Keep Base (y = 0.8 to 44.0 m!) flanked by 4 giant cylindrical brick corner bastions!
    yield "brick", block(-khw, khw, Y_FLOOR, Y_KEEP_BASE_TOP, kz - khw, kz + khw)
    # Horizontal decorative brick stringcourses dividing the fortress keep into 4 sheer military stages
    for sy in (14.5, 25.0, 35.5, Y_KEEP_BASE_TOP - 0.6):
        yield "brick_header", block(-khw - 0.35, khw + 0.35, sy, sy + 0.75, kz - khw - 0.35, kz + khw + 0.35)
    # 4 Colossal Cylindrical Brick Corner Bastions framing the keep (signature Albi silhouette!)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bx, bz = sx * khw, kz + sz * khw
            yield "brick", frustum(2.45, 2.25, Y_FLOOR, 12.0, bx, bz, sections=14)
            yield "brick_header", cylinder(2.15, 11.8, Y_KEEP_BASE_TOP + 0.6, bx, bz, sections=14)
            yield "brick", frustum(2.20, 2.50, Y_KEEP_BASE_TOP - 0.6, Y_KEEP_BASE_TOP + 0.8, bx, bz, sections=14)
            # Small brick turret sentry caps at the 4 corners of the keep terrace
            yield "brick", frustum(1.85, 1.45, Y_KEEP_BASE_TOP + 0.8, Y_KEEP_BASE_TOP + 4.4, bx, bz, sections=10)
            yield "terracotta", frustum(1.55, 0.22, Y_KEEP_BASE_TOP + 4.4, Y_KEEP_BASE_TOP + 6.8, bx, bz, sections=10)
    # Narrow defensive archer-slit embrasures on the sheer keep faces
    for sy in (18.5, 29.0, 39.0):
        for sx_w in (-2.2, 2.2):
            yield "slate", block(sx_w - 0.38, sx_w + 0.38, sy, sy + 3.8, kz - khw - 0.15, kz - khw + 0.3)

    # 2. Soaring Three-Tier Octagonal Pierced Brick Belfry Crown (y = 44.0 to 68.5 m!)
    r_oct = 5.4
    tiers = [
        (44.0, 52.0, 5.4),
        (52.0, 59.5, 4.7),
        (59.5, 66.8, 4.0),
    ]
    for it, (ya, yb, r_t) in enumerate(tiers):
        # Octagonal cornice band between belfry stages
        yield "brick_header", frustum(r_t + 0.55, r_t + 0.65, ya - 0.3, ya + 0.45, 0.0, kz, sections=8, phase=pi / 8.0)
        for k in range(8):
            a0 = k * pi / 4.0 - pi / 8.0
            a1 = a0 + pi / 4.0
            am = 0.5 * (a0 + a1)
            # Corner octagonal brick pier
            px, pz = r_t * cos(a0), kz + r_t * sin(a0)
            yield "brick", frustum(0.72, 0.65, ya, yb, px, pz, sections=8, phase=pi / 8.0)
            # Pierced pointed belfry bell-arch opening on every facet!
            x0, z0 = r_t * cos(a0), kz + r_t * sin(a0)
            x1, z1 = r_t * cos(a1), kz + r_t * sin(a1)
            fw = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
            mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

            def _belfry_facet():
                yield "brick", block(-fw * 0.50, fw * 0.50, ya, ya + 1.4, -0.45, 0.45)
                yield "brick", block(-fw * 0.50, fw * 0.50, yb - 1.3, yb, -0.45, 0.45)
                yield from gothic_lancet_window(
                    0.0, ya + 1.4, 0.0, fw * 0.72, yb - ya - 2.6, n_lancets=2, depth=0.40, axis="z",
                    n_transoms=2, glass_roles=("slate", "oak"),
                )

            for role, m in rot_y(_belfry_facet(), am - 0.5 * pi):
                m.vertices += np.array([mx, 0.0, mz])
                yield role, m
    # Flat-topped crenellated brick belfry crown & central gilded cross (y = 66.8..70.5 m)
    yield "brick_header", frustum(4.35, 4.45, 66.4, 67.3, 0.0, kz, sections=8, phase=pi / 8.0)
    yield "terracotta", frustum(3.8, 1.4, 67.3, 68.8, 0.0, kz, sections=8, phase=pi / 8.0)
    yield "gold", cylinder(0.10, 68.6, 71.2, 0.0, kz, sections=6)
    yield "gold", block(-0.68, 0.68, 70.0, 70.20, kz - 0.08, kz + 0.08)


def _white_flamboyant_south_porch_and_jube():
    """Carved Ivory-White Flamboyant South Porch (Baldaquin) & Interior Lacy White-Limestone Jubé Rood Screen!"""
    # =========================================================================
    # 1. IVORY-WHITE FLAMBOYANT SOUTH PORCH (*Baldaquin de Dominique de Florence*)
    #    Jutting dramatically out of the austere red-brick flank at x = +12.5..+18.2, z = -4.0!
    # =========================================================================
    px0, px1 = CHAPEL_X + 0.4, CHAPEL_X + 6.2
    pz0, pz1 = -7.8, -0.2
    py_top = 13.8
    # Raised ceremonial staircase plinth & 4 slender carved white-limestone Flamboyant corner piers!
    for s in range(4):
        yield "marble_white", block(px0, px1 + 1.4 - s * 0.35, Y_FLOOR + s * 0.25, Y_FLOOR + (s + 1) * 0.25, pz0 - 0.8 + s * 0.2, pz1 + 0.8 - s * 0.2)
    y_p0 = Y_FLOOR + 1.0
    for px in (px0 + 0.6, px1 - 0.4):
        for pz in (pz0 + 0.4, pz1 - 0.4):
            yield from clustered_pier(px, pz, y_p0, py_top - 2.6, r_core=0.38, n_shafts=4, r_shaft=0.12, role_stone="marble_white", role_shaft="carving", role_cap="marble_white")
            # Soaring ivory-white Flamboyant pinnacle crown on all 4 porch corners!
            yield from pinnacle(px, pz, py_top, shaft_h=2.2, spire_h=4.4, width=0.90, role_stone="marble_white", role_trim="carving")
    # Openwork Flamboyant ogee canopy arches & lacy cresting parapet on all 3 exposed sides!
    for face_pts in (
        [(px1 - 0.4, py_top - 2.6 + y, -4.0 + u) for u, y in pointed_arch_points(6.8, 3.2, n_half=7)],
        [(0.5 * (px0 + px1) + u, py_top - 2.6 + y, pz0 + 0.4) for u, y in pointed_arch_points(4.8, 2.8, n_half=6)],
        [(0.5 * (px0 + px1) + u, py_top - 2.6 + y, pz1 - 0.4) for u, y in pointed_arch_points(4.8, 2.8, n_half=6)],
    ):
        yield from rib_chain(face_pts, 0.32, 0.42, "marble_white")
    # Carved ivory vaulted canopy roof & pierced openwork frieze above porch
    yield from quadripartite_vault(
        px0 + 0.5, px1 - 0.4, pz0 + 0.4, pz1 - 0.4, py_top - 2.6, py_top - 0.1,
        role_rib="marble_white", role_web="carving", role_boss="gold",
        n_seg=6, n_courses=4, rib_w=0.18, rib_h=0.22, web_t=0.14,
    )
    yield "marble_white", block(px0, px1, py_top - 0.3, py_top + 0.4, pz0, pz1)
    # Pierced white stone lace parapet around porch top
    for k in range(9):
        mz = pz0 + 0.6 + k * 0.80
        yield "marble_white", block(px1 - 0.35, px1 - 0.10, py_top + 0.4, py_top + 2.0, mz - 0.08, mz + 0.08)
    yield "marble_white", block(px1 - 0.4, px1 - 0.05, py_top + 1.95, py_top + 2.25, pz0 + 0.3, pz1 - 0.3)

    # =========================================================================
    # 2. THE WORLD-FAMOUS LACY WHITE-LIMESTONE FLAMBOYANT *JUBÉ* ROOD SCREEN & CHOIR ENCLOSURE!
    #    Positioned right inside the glowing blue-and-gold nave (z = -2.5..+14.0, x in [-7.6, +7.6])!
    # =========================================================================
    z_jube = -2.2
    y_j_top = 8.4
    # Front 5-bay Pierced Triple-Portal Jubé Screen spanning across the wide nave (x = -7.6..+7.6)!
    j_xs = np.linspace(-7.5, 7.5, 6)
    for k, jx in enumerate(j_xs):
        yield from clustered_pier(jx, z_jube, Y_FLOOR + 0.12, y_j_top - 1.8, r_core=0.24, n_shafts=4, r_shaft=0.075, role_stone="marble_white", role_shaft="carving", role_cap="gold")
        # Soaring miniature lacy white tabernacle spirelet above every Jubé pier!
        yield from pinnacle(jx, z_jube, y_j_top, shaft_h=1.4, spire_h=3.2, width=0.52, role_stone="marble_white", role_trim="gold")
    for ib in range(5):
        xa, xb = j_xs[ib], j_xs[ib + 1]
        xm = 0.5 * (xa + xb)
        # Central bay (ib==2) is the open Choir Doorway; outer bays hold sculpted polychrome niches & oak doors!
        arc = pointed_arch_points(xb - xa - 0.3, 2.2, n_half=6)
        yield from rib_chain([(xm + u, y_j_top - 2.6 + y, z_jube) for u, y in arc], 0.22, 0.32, "marble_white", ref_normal=(0, 0, 1))
        # Openwork Flamboyant lace frieze above arches (y = 7.4..8.6)
        for m in range(5):
            mx = xa + 0.35 + m * ((xb - xa - 0.7) / 4.0)
            yield "marble_white", block(mx - 0.06, mx + 0.06, y_j_top - 1.1, y_j_top + 0.1, z_jube - 0.18, z_jube + 0.18)
        if ib != 2:
            yield "marble_white", block(xa + 0.25, xb - 0.25, Y_FLOOR + 0.12, Y_FLOOR + 3.2, z_jube - 0.24, z_jube + 0.24)
            yield "gold", cylinder(0.20, Y_FLOOR + 3.25, Y_FLOOR + 5.6, xm, z_jube - 0.28, sections=8)
            yield "marble_white", frustum(0.32, 0.06, Y_FLOOR + 5.6, Y_FLOOR + 6.9, xm, z_jube - 0.28, sections=6)
    # Continuous openwork lace gallery balcony & central Golden Rood Cross atop the Jubé!
    yield "marble_white", block(-7.8, 7.8, y_j_top - 0.25, y_j_top + 0.22, z_jube - 0.55, z_jube + 1.45)
    yield "gold", cylinder(0.11, y_j_top + 0.2, y_j_top + 5.6, 0.0, z_jube, sections=8)
    yield "gold", block(-1.45, 1.45, y_j_top + 3.6, y_j_top + 3.88, z_jube - 0.10, z_jube + 0.10)

    # Flanking Lacy White-Stone Choir Enclosure Walls (*Clôture de Choeur*) & Carved Oak Canons' Stalls (z = -2..+12)!
    for sx in (-1.0, 1.0):
        cx_w = sx * 7.4
        yield "marble_white", block(cx_w - 0.25, cx_w + 0.25, Y_FLOOR + 0.12, 6.2, z_jube, APSE_CZ - 1.0)
        yield "oak", block(cx_w - sx * 1.35 if sx > 0 else cx_w + 0.25, cx_w - 0.25 if sx > 0 else cx_w + 1.35, Y_FLOOR + 0.12, 3.6, z_jube + 0.8, APSE_CZ - 1.5)
        for kz in range(7):
            pz = z_jube + 1.8 + kz * 2.1
            yield from pinnacle(cx_w, pz, 6.2, shaft_h=1.0, spire_h=2.4, width=0.45, role_stone="marble_white", role_trim="gold")
            yield "gold", cylinder(0.18, 2.2, 4.8, cx_w + sx * 0.34, pz, sections=6)
    # High Altar inside the enclosed Choir Sanctuary
    yield "marble_white", block(-2.2, 2.2, Y_FLOOR + 0.12, Y_FLOOR + 1.35, APSE_CZ - 2.2, APSE_CZ - 0.8)
    yield "gold", block(-2.3, 2.3, Y_FLOOR + 1.32, Y_FLOOR + 1.52, APSE_CZ - 2.3, APSE_CZ - 0.7)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Albi Cathedral."""
    yield from _brick_fortress_shell_and_vaults()
    yield from _fortified_brick_keep_tower()
    yield from _white_flamboyant_south_porch_and_jube()
