"""Sainte-Chapelle Rayonnant Reliquary (Paris, 1248).

Two-storey royal palace chapel: vaulted three-aisled lower crypt carrying a
soaring upper stained-glass cage, 7-sided polygonal apse, gilt reliquary
baldachin, West rose facade with twin octagonal stair turrets, crocketed
buttress pinnacles, steep slate roof, and needle flèche spire.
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
    rose_window,
    rot_y,
    strut,
)

# Primary dimensional constants (metres, Y-up, Z longitudinal from west -12 to apse +12)
BAY_ZS = (-12.0, -6.0, 0.0, 6.0, 12.0)
HALF_W = 5.4
AISLE_X = 3.1
LOWER_FLOOR = 0.6
LOWER_SPRING = 4.2
LOWER_CROWN = 6.6
UPPER_FLOOR = 7.4
DADO_TOP = 10.8
UPPER_SPRING = 21.8
UPPER_CROWN = 27.6
EAVE_Y = 27.2
RIDGE_Y = 36.8
APSE_CZ = 12.0
APSE_R = HALF_W
APSE_SIDES = 7


def _apse_angles():
    """8 vertex angles (from -pi/2 to +pi/2) defining the 7-sided eastern apse."""
    # angle=0 points +Z (east); -pi/2 is -X (north), +pi/2 is +X (south)
    return [(-0.5 * pi + k * pi / APSE_SIDES) for k in range(APSE_SIDES + 1)]


def _apse_pt(angle, radius=APSE_R):
    return (radius * sin(angle), APSE_CZ + radius * cos(angle))


def _podium_and_floors():
    # Stepped exterior stone podium plinth
    for step, (pad, y0, y1) in enumerate(((2.6, 0.0, 0.30), (2.2, 0.30, 0.60))):
        yield "plinth", block(-HALF_W - pad, HALF_W + pad, y0, y1, -15.6 - pad * 0.4, APSE_CZ + 0.2)
        # Polygonal apse plinth
        angs = _apse_angles()
        for k in range(APSE_SIDES):
            a0, a1 = angs[k], angs[k + 1]
            r_out = APSE_R + pad
            p0 = (0.0, y0, APSE_CZ)
            p1 = (0.0, y1, APSE_CZ)
            q0 = (r_out * sin(a0), y0, APSE_CZ + r_out * cos(a0))
            q1 = (r_out * sin(a0), y1, APSE_CZ + r_out * cos(a0))
            r0 = (r_out * sin(a1), y0, APSE_CZ + r_out * cos(a1))
            r1 = (r_out * sin(a1), y1, APSE_CZ + r_out * cos(a1))
            # Split into slight non-degenerate radial wedge from small inner hub
            h0 = (0.3 * sin(a0), y0, APSE_CZ + 0.3 * cos(a0))
            h1 = (0.3 * sin(a0), y1, APSE_CZ + 0.3 * cos(a0))
            i0 = (0.3 * sin(a1), y0, APSE_CZ + 0.3 * cos(a1))
            i1 = (0.3 * sin(a1), y1, APSE_CZ + 0.3 * cos(a1))
            yield "plinth", hexa(h0, q0, h1, q1, i0, r0, i1, r1)
        yield "plinth", frustum(0.45, 0.45, y0, y1, 0.0, APSE_CZ, sections=8)

    # Checkered marble floor tiles in both Lower Chapel and Upper Chapel
    for y_fl, tile_t in ((LOWER_FLOOR, 0.14), (UPPER_FLOOR - 0.18, 0.18)):
        nx, nz = 8, 16
        dx = (2 * HALF_W) / nx
        dz = 24.0 / nz
        for ix in range(nx):
            for iz in range(nz):
                role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
                yield role, block(
                    -HALF_W + ix * dx,
                    -HALF_W + (ix + 1) * dx,
                    y_fl,
                    y_fl + tile_t,
                    -12.0 + iz * dz,
                    -12.0 + (iz + 1) * dz,
                )
        # Apse floor slab
        angs = _apse_angles()
        for k in range(APSE_SIDES):
            a0, a1 = angs[k], angs[k + 1]
            for ir in range(2):
                ra = 0.4 + ir * (APSE_R - 0.4) * 0.5
                rb = 0.4 + (ir + 1) * (APSE_R - 0.4) * 0.5
                role = "floor_light" if (k + ir) % 2 == 0 else "floor_dark"
                yield role, hexa(
                    (ra * sin(a0), y_fl, APSE_CZ + ra * cos(a0)),
                    (rb * sin(a0), y_fl, APSE_CZ + rb * cos(a0)),
                    (ra * sin(a0), y_fl + tile_t, APSE_CZ + ra * cos(a0)),
                    (rb * sin(a0), y_fl + tile_t, APSE_CZ + rb * cos(a0)),
                    (ra * sin(a1), y_fl, APSE_CZ + ra * cos(a1)),
                    (rb * sin(a1), y_fl, APSE_CZ + rb * cos(a1)),
                    (ra * sin(a1), y_fl + tile_t, APSE_CZ + ra * cos(a1)),
                    (rb * sin(a1), y_fl + tile_t, APSE_CZ + rb * cos(a1)),
                )
        yield "floor_light", frustum(0.46, 0.46, y_fl, y_fl + tile_t, 0.0, APSE_CZ, sections=8)

    # Structural stone slab separating lower crypt vault extrados from upper chapel floor (nave + apse)
    yield "ashlar", block(-HALF_W - 0.3, HALF_W + 0.3, LOWER_CROWN + 0.16, UPPER_FLOOR - 0.18, -12.2, APSE_CZ + 0.1)
    angs = _apse_angles()
    for k in range(APSE_SIDES):
        a0, a1 = angs[k], angs[k + 1]
        r_in, r_out = 0.35, APSE_R + 0.25
        yield "ashlar", hexa(
            (r_in * sin(a0), LOWER_CROWN + 0.16, APSE_CZ + r_in * cos(a0)),
            (r_out * sin(a0), LOWER_CROWN + 0.16, APSE_CZ + r_out * cos(a0)),
            (r_in * sin(a0), UPPER_FLOOR - 0.18, APSE_CZ + r_in * cos(a0)),
            (r_out * sin(a0), UPPER_FLOOR - 0.18, APSE_CZ + r_out * cos(a0)),
            (r_in * sin(a1), LOWER_CROWN + 0.16, APSE_CZ + r_in * cos(a1)),
            (r_out * sin(a1), LOWER_CROWN + 0.16, APSE_CZ + r_out * cos(a1)),
            (r_in * sin(a1), UPPER_FLOOR - 0.18, APSE_CZ + r_in * cos(a1)),
            (r_out * sin(a1), UPPER_FLOOR - 0.18, APSE_CZ + r_out * cos(a1)),
        )


def _lower_chapel():
    """Three-aisled vaulted crypt (Chapelle Basse) with slender colonnade and bracing struts."""
    # Slender interior columns at x = ±AISLE_X and wall responds at x = ±HALF_W
    for z in BAY_ZS:
        for sx in (-1.0, 1.0):
            # Interior freestanding slender aisle column
            yield from clustered_pier(
                sx * AISLE_X,
                z,
                LOWER_FLOOR + 0.14,
                LOWER_SPRING,
                r_core=0.22,
                n_shafts=4,
                r_shaft=0.075,
                role_stone="paint_blue",
                role_shaft="gold",
                role_cap="carving",
                annulet_ys=(2.4,),
            )
            # Exterior wall respond
            yield from clustered_pier(
                sx * (HALF_W - 0.12),
                z,
                LOWER_FLOOR + 0.14,
                LOWER_SPRING,
                r_core=0.26,
                n_shafts=3,
                r_shaft=0.08,
                shaft_phase=pi if sx > 0 else 0.0,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
            )
            # Signature Sainte-Chapelle open stone bracing strut across narrow side aisle
            yield from strut(
                (sx * (AISLE_X + 0.2), LOWER_SPRING - 0.4, z),
                (sx * (HALF_W - 0.25), LOWER_SPRING + 0.2, z),
                0.18,
                0.22,
                "rib",
                ref_normal=(0, 0, 1),
            )

    # Lower chapel quadripartite vaults across 4 nave bays + 8 aisle bays
    for i in range(len(BAY_ZS) - 1):
        z0, z1 = BAY_ZS[i], BAY_ZS[i + 1]
        # Central crypt nave vault (blue painted severies, gilded ribs)
        yield from quadripartite_vault(
            -AISLE_X,
            AISLE_X,
            z0,
            z1,
            LOWER_SPRING,
            LOWER_CROWN,
            role_rib="gold",
            role_web="paint_blue",
            role_boss="gold",
            n_seg=6,
            n_courses=4,
            rib_w=0.16,
            rib_h=0.20,
            web_t=0.14,
            include_transverse=(i == 0, True),
            include_ridge=False,
        )
        # Side aisle vaults
        for sx in (-1.0, 1.0):
            xa, xb = (AISLE_X, HALF_W) if sx > 0 else (-HALF_W, -AISLE_X)
            yield from quadripartite_vault(
                xa,
                xb,
                z0,
                z1,
                LOWER_SPRING,
                LOWER_CROWN - 0.25,
                role_rib="rib",
                role_web="vault",
                role_boss="gold",
                n_seg=5,
                n_courses=3,
                rib_w=0.13,
                rib_h=0.16,
                web_t=0.12,
                include_transverse=(i == 0, True),
                include_ridge=False,
            )

        # Lower perimeter masonry walls with splayed trefoil lancet crypt windows
        zm = 0.5 * (z0 + z1)
        for sx in (-1.0, 1.0):
            wx = sx * (HALF_W + 0.35)
            # Solid dado below crypt window sill
            yield "ashlar", block(wx - 0.38, wx + 0.38, LOWER_FLOOR, 3.0, z0 + 0.45, z1 - 0.45)
            # Wall piers flanking crypt window
            for za, zb in ((z0 + 0.45, zm - 1.35), (zm + 1.35, z1 - 0.45)):
                yield "ashlar", block(wx - 0.38, wx + 0.38, 3.0, UPPER_FLOOR, za, zb)
            # Spandrel above crypt window
            yield "ashlar", block(wx - 0.38, wx + 0.38, 6.2, UPPER_FLOOR, zm - 1.35, zm + 1.35)
            # 2-lancet splayed crypt window
            yield from gothic_lancet_window(
                wx,
                3.0,
                zm,
                2.6,
                3.1,
                n_lancets=2,
                depth=0.34,
                axis="x",
                n_transoms=2,
                glass_roles=("glass_blue", "glass_gold"),
            )

    # Polygonal apse lower crypt walls, inner ambulatory columns, and radial vault ribs
    angs = _apse_angles()
    r_inner = AISLE_X
    for k in range(APSE_SIDES):
        a0, a1 = angs[k], angs[k + 1]
        am = 0.5 * (a0 + a1)
        # Inner apse crypt column at vertices 1..6
        if k > 0:
            ix, iz = _apse_pt(a0, r_inner)
            yield from clustered_pier(
                ix,
                iz,
                LOWER_FLOOR + 0.14,
                LOWER_SPRING,
                r_core=0.20,
                n_shafts=4,
                r_shaft=0.065,
                role_stone="paint_blue",
                role_shaft="gold",
                role_cap="carving",
            )
            # Radial rib from apse center boss to inner column to outer wall
            ox, oz = _apse_pt(a0, APSE_R)
            pts_in = [
                (ix * (1 - t), LOWER_SPRING + (LOWER_CROWN - LOWER_SPRING) * sqrt(max(0.0, 1 - (1 - t) ** 2)), APSE_CZ + (iz - APSE_CZ) * (1 - t))
                for t in np.linspace(0.0, 1.0, 6)
            ]
            yield from rib_chain(pts_in, 0.15, 0.18, "gold")
            yield from strut((ix, LOWER_SPRING, iz), (ox, LOWER_SPRING + 0.2, oz), 0.16, 0.20, "rib")

        # Lower apse masonry facet wall + arched crypt window
        x0, z0 = _apse_pt(a0, APSE_R + 0.35)
        x1, z1 = _apse_pt(a1, APSE_R + 0.35)
        facet_w = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        cx_f, cz_f = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        rot_a = am  # facet normal points along (sin(am), cos(am))

        def _apse_lower_facet():
            # Dado & spandrel in local X-Y plane at Z=0
            yield "ashlar", block(-facet_w * 0.52, facet_w * 0.52, LOWER_FLOOR, 3.0, -0.36, 0.36)
            yield "ashlar", block(-facet_w * 0.52, facet_w * 0.52, 6.0, UPPER_FLOOR, -0.36, 0.36)
            yield from gothic_lancet_window(
                0.0,
                3.0,
                0.0,
                facet_w * 0.72,
                2.9,
                n_lancets=2,
                depth=0.30,
                axis="z",
                n_transoms=2,
                glass_roles=("glass_blue", "glass_red"),
            )

        # Rotate local +Z normal to (sin(am), cos(am)): angle = -am in rot_y convention
        # Note: in rot_y, [0, 0, 1] @ [[c,0,s],[0,1,0],[-s,0,c]] = [-s, 0, c]. So angle = -am gives [+sin(am), 0, cos(am)].
        for role, m in rot_y(_apse_lower_facet(), -rot_a):
            m.vertices += np.array([cx_f, 0.0, cz_f])
            yield role, m

        # Crypt apse radial vault web slice
        for ir in range(3):
            ra = 0.35 + ir * (APSE_R - 0.35) / 3.0
            rb = 0.35 + (ir + 1) * (APSE_R - 0.35) / 3.0
            ya = LOWER_SPRING + (LOWER_CROWN - LOWER_SPRING) * sqrt(max(0.0, 1.0 - (ra / APSE_R) ** 2))
            yb = LOWER_SPRING + (LOWER_CROWN - LOWER_SPRING) * sqrt(max(0.0, 1.0 - (rb / APSE_R) ** 2))
            yield "paint_blue", hexa(
                (ra * sin(a0), ya, APSE_CZ + ra * cos(a0)),
                (rb * sin(a0), yb, APSE_CZ + rb * cos(a0)),
                (ra * sin(a0), ya + 0.18, APSE_CZ + ra * cos(a0)),
                (rb * sin(a0), yb + 0.18, APSE_CZ + rb * cos(a0)),
                (ra * sin(a1), ya, APSE_CZ + ra * cos(a1)),
                (rb * sin(a1), yb, APSE_CZ + rb * cos(a1)),
                (ra * sin(a1), ya + 0.18, APSE_CZ + ra * cos(a1)),
                (rb * sin(a1), yb + 0.18, APSE_CZ + rb * cos(a1)),
            )


def _upper_chapel_walls_and_buttresses():
    """Soaring upper glass cage, polychrome blind dado, clustered wall piers, stepped buttresses & pinnacles."""
    # Stepped exterior buttresses & interior clustered piers at each bay line (side walls)
    for idx, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Interior slender clustered pier rising from upper floor to vault springing
            yield from clustered_pier(
                sx * (HALF_W - 0.10),
                z,
                UPPER_FLOOR,
                UPPER_SPRING,
                r_core=0.30,
                n_shafts=5,
                r_shaft=0.10,
                shaft_phase=pi if sx > 0 else 0.0,
                role_stone="limestone",
                role_shaft="gold",
                role_cap="carving",
                annulet_ys=(DADO_TOP, 14.8, 18.4),
            )
            # Exterior stepped Gothic buttress (3 weathered set-offs)
            bx0 = sx * (HALF_W + 0.05)
            for y0, y1, proj in (
                (0.55, 10.6, 2.15),
                (10.6, 18.8, 1.78),
                (18.8, EAVE_Y + 0.8, 1.42),
            ):
                bx1 = bx0 + sx * proj
                xa, xb = min(bx0, bx1), max(bx0, bx1)
                yield "buttress", block(xa, xb, y0, y1, z - 0.56, z + 0.56)
                # Sloped weathered drip cap at set-off
                yield "carving", block(xa - 0.08, xb + 0.08, y1 - 0.22, y1 + 0.06, z - 0.64, z + 0.64)
            # Crocketed buttress pinnacle soaring above the eave cornice!
            px = sx * (HALF_W + 0.78)
            yield from pinnacle(px, z, EAVE_Y + 0.8, shaft_h=2.8, spire_h=4.2, width=0.92)

    # 4 side bays: polychrome blind-arcade dado, 15m Rayonnant 4-lancet stained-glass bay, crowning gablet & balustrade
    for i in range(len(BAY_ZS) - 1):
        z0, z1 = BAY_ZS[i], BAY_ZS[i + 1]
        zm = 0.5 * (z0 + z1)
        for sx in (-1.0, 1.0):
            wx = sx * (HALF_W + 0.25)
            # Dado masonry wall (7.4 to 10.8) + interior polychrome arcade
            yield "ashlar", block(wx - 0.30, wx + 0.30, UPPER_FLOOR, DADO_TOP, z0 + 0.45, z1 - 0.45)
            yield "carving", block(wx - 0.42, wx + 0.42, DADO_TOP - 0.20, DADO_TOP + 0.10, z0 + 0.40, z1 - 0.40)
            # 4 miniature blind trefoil arches along interior dado wall
            inner_x = sx * (HALF_W - 0.08)
            for k in range(4):
                az = z0 + 0.7 + (k + 0.5) * 1.15
                yield "paint_red" if (k + i) % 2 == 0 else "paint_blue", block(
                    min(inner_x, inner_x - sx * 0.08),
                    max(inner_x, inner_x - sx * 0.08),
                    UPPER_FLOOR + 0.3,
                    DADO_TOP - 0.35,
                    az - 0.45,
                    az + 0.45,
                )
                yield "gold", cylinder(0.055, UPPER_FLOOR + 0.25, DADO_TOP - 0.45, inner_x - sx * 0.10, az - 0.52, sections=6)
                arc = pointed_arch_points(1.04, 0.52, n_half=4)
                pts = [(inner_x - sx * 0.10, DADO_TOP - 0.65 + y, az + u) for u, y in arc]
                yield from rib_chain(pts, 0.07, 0.09, "carving", ref_normal=(1, 0, 0))

            # Monumental 4-lancet stained-glass bay (10.8 to 26.2 m!)
            yield from gothic_lancet_window(
                wx,
                DADO_TOP + 0.10,
                zm,
                5.05,
                15.0,
                n_lancets=4,
                depth=0.40,
                axis="x",
                n_transoms=6,
                glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
            )
            # Spandrel masonry & cornice above window arch
            yield "ashlar", block(wx - 0.34, wx + 0.34, 25.8, EAVE_Y + 0.3, z0 + 0.45, z1 - 0.45)
            yield "carving", block(wx - 0.52, wx + 0.52, EAVE_Y, EAVE_Y + 0.38, z0 + 0.35, z1 - 0.35)
            # Pierced openwork Rayonnant parapet & steep ornamental bay gablet (with finial!)
            gx = sx * (HALF_W + 0.45)
            for m in range(7):
                mz = z0 + 0.8 + m * 0.72
                yield "tracery", block(gx - 0.10, gx + 0.10, EAVE_Y + 0.38, EAVE_Y + 1.45, mz - 0.06, mz + 0.06)
            yield "carving", block(gx - 0.14, gx + 0.14, EAVE_Y + 1.42, EAVE_Y + 1.62, z0 + 0.55, z1 - 0.55)
            # Ornamental gable over each stained glass bay
            g_pts = [
                (gx, EAVE_Y + 0.3, z0 + 0.6),
                (gx, EAVE_Y + 4.3, zm),
                (gx, EAVE_Y + 0.3, z1 - 0.6),
            ]
            yield from rib_chain(g_pts, 0.24, 0.34, "carving", ref_normal=(1, 0, 0))
            yield "carving", frustum(0.18, 0.05, EAVE_Y + 4.2, EAVE_Y + 5.1, gx, zm, sections=6)

    # Polygonal 7-sided apse: piers, exterior buttresses + pinnacles, dado, and 7 soaring 2-lancet stained-glass bays!
    angs = _apse_angles()
    for k in range(APSE_SIDES + 1):
        a = angs[k]
        # Skip endpoints (k=0 and k=APSE_SIDES) already covered by BAY_ZS[-1] piers
        if 0 < k < APSE_SIDES:
            px, pz = _apse_pt(a, APSE_R - 0.10)
            yield from clustered_pier(
                px,
                pz,
                UPPER_FLOOR,
                UPPER_SPRING,
                r_core=0.28,
                n_shafts=5,
                r_shaft=0.09,
                role_stone="limestone",
                role_shaft="gold",
                role_cap="carving",
                annulet_ys=(DADO_TOP, 14.8, 18.4),
            )
            # Radial stepped buttress + pinnacle
            for y0, y1, proj in ((0.55, 10.6, 1.95), (10.6, 18.8, 1.60), (18.8, EAVE_Y + 0.8, 1.28)):
                r0 = APSE_R + 0.05
                r1 = r0 + proj
                c0, s0 = sin(a), cos(a)
                tx, tz = cos(a) * 0.44, -sin(a) * 0.44
                p00 = (r0 * c0 - tx, y0, APSE_CZ + r0 * s0 - tz)
                p10 = (r1 * c0 - tx, y0, APSE_CZ + r1 * s0 - tz)
                p01 = (r0 * c0 + tx, y0, APSE_CZ + r0 * s0 + tz)
                p11 = (r1 * c0 + tx, y0, APSE_CZ + r1 * s0 + tz)
                yield "buttress", hexa(
                    p00, p10, (p00[0], y1, p00[2]), (p10[0], y1, p10[2]),
                    p01, p11, (p01[0], y1, p01[2]), (p11[0], y1, p11[2]),
                )
            pin_x, pin_z = _apse_pt(a, APSE_R + 0.68)
            yield from pinnacle(pin_x, pin_z, EAVE_Y + 0.8, shaft_h=2.5, spire_h=3.8, width=0.80)

    for k in range(APSE_SIDES):
        a0, a1 = angs[k], angs[k + 1]
        am = 0.5 * (a0 + a1)
        x0, z0 = _apse_pt(a0, APSE_R + 0.20)
        x1, z1 = _apse_pt(a1, APSE_R + 0.20)
        facet_w = sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
        cx_f, cz_f = 0.5 * (x0 + x1), 0.5 * (z0 + z1)

        def _apse_upper_facet():
            yield "ashlar", block(-facet_w * 0.50, facet_w * 0.50, UPPER_FLOOR, DADO_TOP, -0.26, 0.26)
            yield "paint_blue" if k % 2 == 0 else "paint_red", block(
                -facet_w * 0.42, facet_w * 0.42, UPPER_FLOOR + 0.3, DADO_TOP - 0.3, -0.31, -0.24
            )
            yield from gothic_lancet_window(
                0.0,
                DADO_TOP + 0.10,
                0.0,
                facet_w * 0.84,
                14.8,
                n_lancets=2,
                depth=0.34,
                axis="z",
                n_transoms=6,
                glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_emerald"),
            )
            yield "ashlar", block(-facet_w * 0.50, facet_w * 0.50, 25.8, EAVE_Y + 0.3, -0.28, 0.28)
            yield "carving", block(-facet_w * 0.54, facet_w * 0.54, EAVE_Y, EAVE_Y + 0.36, -0.40, 0.40)
            g_pts = [(-facet_w * 0.44, EAVE_Y + 0.3, 0.25), (0.0, EAVE_Y + 3.2, 0.25), (facet_w * 0.44, EAVE_Y + 0.3, 0.25)]
            yield from rib_chain(g_pts, 0.20, 0.28, "carving", ref_normal=(0, 0, 1))

        for role, m in rot_y(_apse_upper_facet(), -am):
            m.vertices += np.array([cx_f, 0.0, cz_f])
            yield role, m


def _upper_vaults_and_reliquary():
    """Starry azure quadripartite upper vaults, 7-ribbed apse umbrella vault, and gilt reliquary baldachin."""
    # 4 nave/choir quadripartite vaults
    for i in range(len(BAY_ZS) - 1):
        z0, z1 = BAY_ZS[i], BAY_ZS[i + 1]
        yield from quadripartite_vault(
            -HALF_W,
            HALF_W,
            z0,
            z1,
            UPPER_SPRING,
            UPPER_CROWN,
            role_rib="gold",
            role_web="paint_blue",
            role_boss="gold",
            n_seg=9,
            n_courses=6,
            rib_w=0.24,
            rib_h=0.32,
            web_t=0.18,
            include_transverse=(i == 0, True),
            include_formeret=(True, True),
            include_ridge=True,
        )

    # 7-ribbed polygonal apse umbrella vault radiating from (0, UPPER_CROWN, APSE_CZ)
    angs = _apse_angles()
    rise = UPPER_CROWN - UPPER_SPRING
    yield "gold", frustum(0.45, 0.36, UPPER_CROWN - 0.35, UPPER_CROWN + 0.25, 0.0, APSE_CZ, sections=8)
    for k in range(APSE_SIDES + 1):
        a = angs[k]
        pts = []
        for s in range(9):
            t = s / 8.0
            r = t * APSE_R
            y = UPPER_SPRING + pointed_arch_y(r, APSE_R, rise)
            pts.append((r * sin(a), y, APSE_CZ + r * cos(a)))
        yield from rib_chain(pts, 0.22, 0.28, "gold")

    # Apse vaulting webs (7 curved triangular severies)
    for k in range(APSE_SIDES):
        a0, a1 = angs[k], angs[k + 1]
        u_grid = np.linspace(0.09, 1.0, 7)
        for iu in range(6):
            u0, u1 = u_grid[iu], u_grid[iu + 1]
            r0, r1 = u0 * APSE_R, u1 * APSE_R
            y0 = UPPER_SPRING + pointed_arch_y(r0, APSE_R, rise) + 0.14
            y1 = UPPER_SPRING + pointed_arch_y(r1, APSE_R, rise) + 0.14
            # Slight domical crown at cell midpoint
            ym0 = y0 + 0.16 * (1.0 - abs(2 * u0 - 1))
            ym1 = y1 + 0.16 * (1.0 - abs(2 * u1 - 1))
            am = 0.5 * (a0 + a1)
            for aa, ab, ya0, ya1, yb0, yb1 in (
                (a0, am, y0, y1, ym0, ym1),
                (am, a1, ym0, ym1, y0, y1),
            ):
                yield "paint_blue", hexa(
                    (r0 * sin(aa), ya0, APSE_CZ + r0 * cos(aa)),
                    (r1 * sin(aa), ya1, APSE_CZ + r1 * cos(aa)),
                    (r0 * sin(aa), ya0 + 0.18, APSE_CZ + r0 * cos(aa)),
                    (r1 * sin(aa), ya1 + 0.18, APSE_CZ + r1 * cos(aa)),
                    (r0 * sin(ab), yb0, APSE_CZ + r0 * cos(ab)),
                    (r1 * sin(ab), yb1, APSE_CZ + r1 * cos(ab)),
                    (r0 * sin(ab), yb0 + 0.18, APSE_CZ + r0 * cos(ab)),
                    (r1 * sin(ab), yb1 + 0.18, APSE_CZ + r1 * cos(ab)),
                )

    # Gilt Reliquary Baldachin (Grande Châsse Tribune) in the eastern apse!
    cz_b = APSE_CZ + 0.8
    # Raised marble sanctuary steps & tribune platform
    for s in range(4):
        y0 = UPPER_FLOOR + s * 0.22
        w = 3.2 - s * 0.25
        yield "marble_white", block(-w, w, y0, y0 + 0.22, cz_b - 2.2 + s * 0.24, cz_b + 2.2 - s * 0.20)
    plat_y = UPPER_FLOOR + 0.88
    # High altar table in front of baldachin
    yield "marble_white", block(-1.45, 1.45, plat_y, plat_y + 1.08, cz_b - 1.55, cz_b - 0.72)
    yield "gold", block(-1.55, 1.55, plat_y + 1.05, plat_y + 1.18, cz_b - 1.62, cz_b - 0.65)
    # Raised reliquary platform on 4 gothic arches + twin access spiral-step flights
    trib_y = plat_y + 2.85
    for sx in (-1.35, 1.35):
        for sz in (-0.95, 0.95):
            yield from clustered_pier(
                sx,
                cz_b + sz,
                plat_y,
                trib_y,
                r_core=0.14,
                n_shafts=4,
                r_shaft=0.05,
                role_stone="marble_white",
                role_shaft="gold",
                role_cap="gold",
            )
    yield "marble_white", block(-1.65, 1.65, trib_y, trib_y + 0.28, cz_b - 1.25, cz_b + 1.25)
    yield "gold", block(-1.72, 1.72, trib_y + 0.28, trib_y + 0.42, cz_b - 1.32, cz_b + 1.32)
    # Miniature gothic gilt canopy & Crown of Thorns reliquary chasse
    can_top = trib_y + 3.6
    for sx in (-1.25, 1.25):
        for sz in (-0.85, 0.85):
            yield "gold", cylinder(0.085, trib_y + 0.35, can_top, sx, cz_b + sz, sections=8)
            yield from pinnacle(sx, cz_b + sz, can_top, shaft_h=0.55, spire_h=1.15, width=0.28, role_stone="gold", role_trim="gold")
    # Pointed canopy arches & gilded micro-spire
    for sz in (-0.85, 0.85):
        arc = pointed_arch_points(2.5, 1.15, n_half=6)
        yield from rib_chain([(u, can_top - 0.55 + y, cz_b + sz) for u, y in arc], 0.11, 0.14, "gold", ref_normal=(0, 0, 1))
    for sx in (-1.25, 1.25):
        arc = pointed_arch_points(1.7, 0.95, n_half=5)
        yield from rib_chain([(sx, can_top - 0.55 + y, cz_b + u) for u, y in arc], 0.11, 0.14, "gold", ref_normal=(1, 0, 0))
    yield "gold", frustum(1.42, 0.08, can_top + 0.35, can_top + 3.2, 0.0, cz_b, sections=8, phase=pi / 8)
    # The Golden Châsse (Reliquary Chest)
    yield "paint_red", block(-0.88, 0.88, trib_y + 0.42, trib_y + 1.35, cz_b - 0.45, cz_b + 0.45)
    yield "gold", block(-0.94, 0.94, trib_y + 1.28, trib_y + 1.52, cz_b - 0.50, cz_b + 0.50)
    yield "gold", frustum(0.70, 0.10, trib_y + 1.50, trib_y + 2.15, 0.0, cz_b, sections=4, phase=pi / 4)


def _west_facade_and_turrets():
    """Two-storey vaulted West Porch, Rayonnant West Rose Window, twin octagonal stair turrets & gable."""
    z_fac = -12.0
    z_porch = -15.2

    # Twin flanking octagonal spiral-staircase turrets (x = ±6.1, z = -12.8)
    for sx in (-1.0, 1.0):
        tx, tz = sx * 6.15, -12.7
        # Lower & upper octagonal drum shafts with string courses
        yield "limestone", frustum(1.48, 1.44, 0.55, 10.8, tx, tz, sections=8, phase=pi / 8)
        yield "carving", frustum(1.58, 1.56, 10.6, 11.0, tx, tz, sections=8, phase=pi / 8)
        yield "limestone", frustum(1.40, 1.35, 11.0, 27.6, tx, tz, sections=8, phase=pi / 8)
        yield "carving", frustum(1.56, 1.52, 27.4, 28.0, tx, tz, sections=8, phase=pi / 8)
        # Slit staircase windows spiraling around turret
        for lvl in range(6):
            ang = lvl * 0.9 + (0.4 if sx > 0 else -0.4)
            wy = 4.2 + lvl * 3.8
            wx = tx + 1.38 * cos(ang)
            wz = tz + 1.38 * sin(ang)
            yield "glass_blue", block(wx - 0.12, wx + 0.12, wy, wy + 1.15, wz - 0.12, wz + 0.12)
        # Crown of 8 openwork belfry colonnettes + steep crocketed turret spire
        for k in range(8):
            a = k * tau / 8.0 + pi / 8
            yield "shaft", cylinder(0.11, 28.0, 31.2, tx + 1.12 * cos(a), tz + 1.12 * sin(a), sections=8)
        yield "carving", frustum(1.42, 1.38, 31.0, 31.45, tx, tz, sections=8, phase=pi / 8)
        yield "limestone", frustum(1.26, 0.08, 31.45, 39.2, tx, tz, sections=8, phase=pi / 8)
        # Turret spire crockets
        for c_i in range(6):
            t = (c_i + 0.5) / 6.5
            cy = 31.8 + t * 7.0
            cr = 1.26 * (1 - t) + 0.10 * t
            for k in range(8):
                a = k * tau / 8.0 + pi / 8
                cx_c, cz_c = tx + (cr + 0.08) * cos(a), tz + (cr + 0.08) * sin(a)
                yield "carving", block(cx_c - 0.10, cx_c + 0.10, cy - 0.08, cy + 0.12, cz_c - 0.10, cz_c + 0.10)
        yield "gold", frustum(0.20, 0.04, 39.1, 40.4, tx, tz, sections=8)

    # Two-storey projecting West Porch (Lower & Upper open triple-arched loggias)
    for lvl_y0, lvl_y1, arch_r in ((LOWER_FLOOR, UPPER_FLOOR, 2.2), (UPPER_FLOOR, 14.8, 2.5)):
        # Front porch piers at x = -4.6, -2.0, +2.0, +4.6
        for px in (-4.6, -2.0, 2.0, 4.6):
            yield from clustered_pier(
                px,
                z_porch,
                lvl_y0,
                lvl_y1 - 2.4,
                r_core=0.30,
                n_shafts=4,
                r_shaft=0.10,
                role_stone="limestone",
                role_shaft="shaft",
                role_cap="carving",
            )
        # Front pointed porch arches
        for xa, xb in ((-4.6, -2.0), (-2.0, 2.0), (2.0, 4.6)):
            xm = 0.5 * (xa + xb)
            arc = pointed_arch_points(xb - xa, arch_r, n_half=7)
            yield from rib_chain([(xm + u, lvl_y1 - 2.4 + y, z_porch) for u, y in arc], 0.28, 0.42, "carving", ref_normal=(0, 0, 1))
        # Porch ceiling slab & cornice balustrade
        yield "ashlar", block(-5.2, 5.2, lvl_y1 - 0.42, lvl_y1, z_porch - 0.35, z_fac + 0.25)
        yield "carving", block(-5.4, 5.4, lvl_y1 - 0.15, lvl_y1 + 0.15, z_porch - 0.50, z_porch + 0.20)
        # Side porch walls
        for sx in (-1.0, 1.0):
            yield "ashlar", block(sx * 4.9 - 0.35, sx * 4.9 + 0.35, lvl_y0, lvl_y1, z_porch, z_fac)
        # Porch balustrade above upper porch
        if lvl_y1 > 12.0:
            for k in range(15):
                bx = -4.8 + k * (9.6 / 14.0)
                yield "tracery", block(bx - 0.06, bx + 0.06, lvl_y1 + 0.15, lvl_y1 + 1.25, z_porch - 0.38, z_porch - 0.20)
            yield "carving", block(-5.2, 5.2, lvl_y1 + 1.22, lvl_y1 + 1.42, z_porch - 0.44, z_porch - 0.14)

    # Recessed Gothic portals inside the west wall (lower & upper)
    for py0, py1, pw in ((LOWER_FLOOR, 5.4, 3.4), (UPPER_FLOOR, 13.6, 3.6)):
        # Flanking jamb walls
        for sx in (-1.0, 1.0):
            xa, xb = (pw * 0.5, HALF_W + 0.3) if sx > 0 else (-HALF_W - 0.3, -pw * 0.5)
            yield "ashlar", block(xa, xb, py0, py1 + 1.2, z_fac - 0.45, z_fac + 0.35)
        # Stepped portal archivolts
        for ring in range(3):
            span = pw + ring * 0.52
            rise = 2.0 + ring * 0.36
            arc = pointed_arch_points(span, rise, n_half=7)
            yield from rib_chain(
                [(u, py1 - 1.5 + y, z_fac - 0.20 - ring * 0.18) for u, y in arc],
                0.20,
                0.26,
                "carving" if ring % 2 == 0 else "limestone",
                ref_normal=(0, 0, 1),
            )
        # Carved central trumeau column & oak doors
        yield "shaft", cylinder(0.14, py0, py1 - 1.5, 0.0, z_fac - 0.15, sections=8)
        yield "oak", block(-pw * 0.46, -0.15, py0, py1 - 1.5, z_fac - 0.08, z_fac + 0.12)
        yield "oak", block(0.15, pw * 0.46, py0, py1 - 1.5, z_fac - 0.08, z_fac + 0.12)

    # Monumental Rayonnant West Rose Window (y = 15.2 to 24.4)
    rose_cy = 19.8
    rose_r = 4.05
    # Flanking masonry wall around the circular rose opening
    for k in range(28):
        a0 = k * tau / 28.0
        a1 = (k + 1) * tau / 28.0
        # Clamp outer square box around rose
        for r_in, r_out in ((rose_r + 0.10, rose_r + 1.55),):
            x0, y0 = r_in * cos(a0), rose_cy + r_in * sin(a0)
            x1, y1 = r_in * cos(a1), rose_cy + r_in * sin(a1)
            ox0 = max(-HALF_W - 0.35, min(HALF_W + 0.35, r_out * cos(a0)))
            oy0 = max(14.8, min(26.6, rose_cy + r_out * sin(a0)))
            ox1 = max(-HALF_W - 0.35, min(HALF_W + 0.35, r_out * cos(a1)))
            oy1 = max(14.8, min(26.6, rose_cy + r_out * sin(a1)))
            if abs(ox0 - x0) + abs(oy0 - y0) > 0.05 and abs(ox1 - x1) + abs(oy1 - y1) > 0.05:
                yield "ashlar", hexa(
                    (x0, y0, z_fac - 0.38), (ox0, oy0, z_fac - 0.38),
                    (x1, y1, z_fac - 0.38), (ox1, oy1, z_fac - 0.38),
                    (x0, y0, z_fac + 0.30), (ox0, oy0, z_fac + 0.30),
                    (x1, y1, z_fac + 0.30), (ox1, oy1, z_fac + 0.30),
                )
    yield from rose_window(
        0.0,
        rose_cy,
        z_fac - 0.06,
        radius=rose_r,
        depth=0.46,
        axis="z",
        n_spokes=12,
        glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
    )

    # Upper West Gallery (Gallery of Kings) & steep triangular crocketed West Gable
    yield "carving", block(-HALF_W - 0.4, HALF_W + 0.4, 26.2, 26.7, z_fac - 0.55, z_fac + 0.35)
    for k in range(11):
        gx = -4.5 + k * 0.90
        yield "shaft", cylinder(0.08, 26.7, 28.4, gx, z_fac - 0.36, sections=8)
    yield "carving", block(-HALF_W - 0.4, HALF_W + 0.4, 28.35, 28.75, z_fac - 0.55, z_fac + 0.35)
    # Stepped triangular gable wall rising to RIDGE_Y + 1.8
    n_g = 12
    g_base = 28.75
    g_top = RIDGE_Y + 1.8
    for j in range(n_g):
        t0, t1 = j / n_g, (j + 1) / n_g
        w0 = (HALF_W + 0.15) * (1.0 - t0)
        w1 = max(0.18, (HALF_W + 0.15) * (1.0 - t1))
        ya, yb = g_base + t0 * (g_top - g_base), g_base + t1 * (g_top - g_base)
        yield "ashlar", hexa(
            (-w0, ya, z_fac - 0.35), (w0, ya, z_fac - 0.35),
            (-w1, yb, z_fac - 0.35), (w1, yb, z_fac - 0.35),
            (-w0, ya, z_fac + 0.35), (w0, ya, z_fac + 0.35),
            (-w1, yb, z_fac + 0.35), (w1, yb, z_fac + 0.35),
        )
    # Gable raking coping & pinnacle cross
    yield from rib_chain(
        [(-HALF_W - 0.2, g_base, z_fac - 0.1), (0.0, g_top + 0.3, z_fac - 0.1), (HALF_W + 0.2, g_base, z_fac - 0.1)],
        0.34,
        0.58,
        "carving",
        ref_normal=(0, 0, 1),
    )
    yield from pinnacle(0.0, z_fac - 0.05, g_top + 0.1, shaft_h=0.6, spire_h=1.8, width=0.45, role_stone="carving", role_trim="gold")


def _roof_and_fleche():
    """Steep 60-degree coursed slate roof, conical 7-sided apse hip, gilt ridge cresting, and needle flèche."""
    eave_x = HALF_W + 0.55
    n_courses = 10
    n_bays = 12
    dz = 24.0 / n_bays
    # Pitched nave/choir roof slopes (coursed slate panels + timber truss rafters underneath)
    for sx in (-1.0, 1.0):
        for jc in range(n_courses):
            t0, t1 = jc / n_courses, (jc + 1) / n_courses
            xa = sx * (eave_x * (1.0 - t0))
            xb = sx * (eave_x * (1.0 - t1))
            ya = EAVE_Y + t0 * (RIDGE_Y - EAVE_Y)
            yb = EAVE_Y + t1 * (RIDGE_Y - EAVE_Y)
            # Outward roof thickness normal
            nx = sx * (RIDGE_Y - EAVE_Y)
            ny = eave_x
            nl = sqrt(nx * nx + ny * ny)
            ox, oy = 0.20 * nx / nl, 0.20 * ny / nl
            for ib in range(n_bays):
                za = -12.0 + ib * dz
                zb = za + dz
                yield "slate", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa + ox, ya + oy, za), (xb + ox, yb + oy, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa + ox, ya + oy, zb), (xb + ox, yb + oy, zb),
                )
    # Interior oak scissor-truss roof framing (visible in section & cutaway!)
    for z in np.linspace(-11.2, 11.2, 13):
        yield "timber", block(-HALF_W, HALF_W, EAVE_Y + 0.45, EAVE_Y + 0.72, z - 0.12, z + 0.12)
        for sx in (-1.0, 1.0):
            yield from strut((sx * HALF_W, EAVE_Y + 0.55, z), (0.0, RIDGE_Y - 0.25, z), 0.18, 0.22, "timber")
            yield from strut((sx * HALF_W * 0.5, EAVE_Y + 0.55, z), (sx * HALF_W * 0.5, EAVE_Y + 4.8, z), 0.14, 0.16, "timber")
        yield "timber", block(-0.12, 0.12, EAVE_Y + 0.6, RIDGE_Y - 0.2, z - 0.12, z + 0.12)

    # 7-sided steep conical slate roof over the polygonal apse
    angs = _apse_angles()
    r_eave = APSE_R + 0.52
    for k in range(APSE_SIDES):
        a0, a1 = angs[k], angs[k + 1]
        for jc in range(n_courses):
            t0, t1 = jc / n_courses, (jc + 1) / n_courses
            r0 = max(0.08, r_eave * (1.0 - t0))
            r1 = max(0.05, r_eave * (1.0 - t1))
            y0 = EAVE_Y + t0 * (RIDGE_Y - EAVE_Y)
            y1 = EAVE_Y + t1 * (RIDGE_Y - EAVE_Y)
            yield "slate", hexa(
                (r0 * sin(a0), y0, APSE_CZ + r0 * cos(a0)),
                (r1 * sin(a0), y1, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a0), y0 + 0.22, APSE_CZ + r0 * cos(a0)),
                (r1 * sin(a0), y1 + 0.22, APSE_CZ + r1 * cos(a0)),
                (r0 * sin(a1), y0, APSE_CZ + r0 * cos(a1)),
                (r1 * sin(a1), y1, APSE_CZ + r1 * cos(a1)),
                (r0 * sin(a1), y0 + 0.22, APSE_CZ + r0 * cos(a1)),
                (r1 * sin(a1), y1 + 0.22, APSE_CZ + r1 * cos(a1)),
            )

    # Gilded lead ridge cresting along the roof crest
    yield "lead", block(-0.24, 0.24, RIDGE_Y - 0.10, RIDGE_Y + 0.42, -12.0, APSE_CZ + 0.15)
    for z in np.linspace(-11.4, 11.4, 28):
        yield "gold", block(-0.07, 0.07, RIDGE_Y + 0.40, RIDGE_Y + 1.05, z - 0.14, z + 0.14)
        yield "gold", block(-0.06, 0.06, RIDGE_Y + 0.72, RIDGE_Y + 0.90, z - 0.30, z + 0.30)

    # Iconic Needle Flèche Spire soaring above the choir/apse junction (z = +9.0, y = 35.5 to 54.5 m)
    fz = 9.0
    # Base octagonal pedestal straddling the ridge
    yield "lead", frustum(1.42, 1.32, RIDGE_Y - 2.2, RIDGE_Y + 1.8, 0.0, fz, sections=8, phase=pi / 8)
    yield "gold", frustum(1.48, 1.44, RIDGE_Y + 1.7, RIDGE_Y + 2.05, 0.0, fz, sections=8, phase=pi / 8)
    # Two-tier open Gothic belfry lantern with 8 colonnettes, flying buttresses & miniature gablets
    for tier_y0, tier_y1, r_lan in ((RIDGE_Y + 2.05, RIDGE_Y + 5.6, 1.15), (RIDGE_Y + 5.6, RIDGE_Y + 8.6, 0.88)):
        for k in range(8):
            a = k * tau / 8.0 + pi / 8
            yield "lead", cylinder(0.095, tier_y0, tier_y1, r_lan * cos(a), fz + r_lan * sin(a), sections=8)
            yield from strut(
                ((r_lan + 0.35) * cos(a), tier_y0 + 0.3, fz + (r_lan + 0.35) * sin(a)),
                (r_lan * cos(a), tier_y1 - 0.5, fz + r_lan * sin(a)),
                0.08,
                0.11,
                "lead",
            )
            yield "gold", block(
                (r_lan + 0.12) * cos(a) - 0.08,
                (r_lan + 0.12) * cos(a) + 0.08,
                tier_y1 - 0.35,
                tier_y1 + 0.55,
                fz + (r_lan + 0.12) * sin(a) - 0.08,
                fz + (r_lan + 0.12) * sin(a) + 0.08,
            )
        yield "gold", frustum(r_lan + 0.16, r_lan + 0.08, tier_y1 - 0.12, tier_y1 + 0.18, 0.0, fz, sections=8, phase=pi / 8)
    # Slender crocketed lead needle spire rising to 54.5 m
    sp_y0, sp_y1 = RIDGE_Y + 8.6, 53.6
    yield "lead", frustum(0.84, 0.06, sp_y0, sp_y1, 0.0, fz, sections=8, phase=pi / 8)
    for ci in range(10):
        t = (ci + 0.5) / 10.5
        cy = sp_y0 + 0.4 + t * (sp_y1 - sp_y0 - 0.8)
        cr = 0.84 * (1 - t) + 0.06 * t
        for k in range(8):
            a = k * tau / 8.0 + pi / 8
            cx_c, cz_c = (cr + 0.07) * cos(a), fz + (cr + 0.07) * sin(a)
            yield "gold", block(cx_c - 0.07, cx_c + 0.07, cy - 0.07, cy + 0.11, cz_c - 0.07, cz_c + 0.07)
    # Crowning gilded cross & fleur-de-lis finial
    yield "gold", cylinder(0.065, sp_y1 - 0.1, sp_y1 + 2.2, 0.0, fz, sections=8)
    yield "gold", block(-0.68, 0.68, sp_y1 + 1.25, sp_y1 + 1.42, fz - 0.06, fz + 0.06)
    yield "gold", block(-0.06, 0.06, sp_y1 + 1.25, sp_y1 + 1.42, fz - 0.68, fz + 0.68)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Sainte-Chapelle."""
    yield from _podium_and_floors()
    yield from _lower_chapel()
    yield from _upper_chapel_walls_and_buttresses()
    yield from _upper_vaults_and_reliquary()
    yield from _west_facade_and_turrets()
    yield from _roof_and_fleche()
