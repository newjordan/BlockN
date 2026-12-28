"""Strasbourg Cathedral (1277-1439) — Rose-Sandstone Harp-String Tracery Screen & 143 m Asymmetrical North Spire.

Masterwork of Alsatian Rayonnant & Late-Gothic stonework in warm Vosges pink sandstone:
  - **Erwin von Steinbach's Freestanding Harp-String Tracery Screen**: a dramatic
    double-layered curtain of ultra-slender vertical sandstone shafts and pointed
    filigree arches standing proud in front of the main West Facade & 16-petal
    Great West Rose Window.
  - **Triple Deeply Splayed Gabled West Portals** crowned by acute openwork
    wimperg gables and a carved Gallery of Apostles.
  - **Iconic Asymmetrical Silhouette**: the South Tower terminates at the monumental
    64 m flat stone *Plateforme* linked by a central belfry bridge, while the single
    **North Tower** soars to **143 m** (world's tallest structure 1647-1874) via:
      1. An 8-sided pierced Gothic Octagon (`y = 64..96 m`),
      2. **Four Freestanding Openwork Spiral-Staircase Turrets** with 3D helical
         stone spiral stairs climbing visibly inside open colonnette cages,
      3. **Johannes Hultz's Stepped Openwork Pyramid Spire (`y = 96..136 m`)** built
         of 8 tapering tiers of miniature stone aedicules crowned by a finial lantern
         and gilt cross (`143 m`).
  - **3-Bay Rose-Sandstone Rayonnant Nave** behind the Westwerk with glazed
    triforium, lancet clerestory, quadripartite ribbed vaults, and double-tier
    flying buttresses.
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

# Primary coordinates (metres, Y-up; West Facade at z = -20.8, Nave behind z = -11.2..+9.8)
Y_FLOOR = 0.8
Z_FAC = -20.8
Z_TOWER = -16.0
TX = 10.2           # Tower center |x| (North Spire at x = -10.2, South Platform at x = +10.2)
TW = 4.8            # Tower half-width (outer facade spans x = -15.0..+15.0)
HALF_N = 5.4        # Nave half-span
AISLE_X = 13.8      # Outer aisle wall
Y_PORTAL = 18.0
Y_ROSE_C = 31.5
R_ROSE = 5.15
Y_PLAT = 64.0       # Flat Platform & South Tower top
Y_OCT_TOP = 96.0    # North Octagon & 4 spiral turrets top
Y_SPIRE_TOP = 136.0 # Stepped openwork pyramid spire apex
Y_CROSS_TOP = 143.0 # Gilt cross summit
BAY_ZS = (-11.2, -4.2, 2.8, 9.8)
Y_ARCADE = 13.2
Y_VAULT_SPR = 21.8
Y_VAULT_CR = 31.0
Y_EAVE = 32.0
Y_RIDGE = 42.5


def _arch_3d(a0, a1, y_spr, y_cr, fixed_coord, n_half=5, axis="x"):
    """Lift 2D pointed_arch_points into 3D along axis='x' (fixed z) or axis='z' (fixed x)."""
    mid = 0.5 * (a0 + a1)
    pts2 = pointed_arch_points(abs(a1 - a0), max(0.3, y_cr - y_spr), n_half=n_half)
    if axis == "x":
        return [(mid + u, y_spr + dy, fixed_coord) for u, dy in pts2]
    return [(fixed_coord, y_spr + dy, mid + u) for u, dy in pts2]


def _pointed_gable(cx, y_base, y_peak, half_w, z0, z1, role="brick_header", trim="travertine"):
    """Stepped solid masonry & openwork-framed Gothic wimperg gable on a Z-facing facade."""
    # Sloped outer gable raking mouldings with crockets
    for sx in (-1.0, 1.0):
        pts = [
            (cx + sx * half_w * (1.0 - t), y_base + t * (y_peak - y_base), 0.5 * (z0 + z1))
            for t in np.linspace(0.0, 1.0, 7)
        ]
        yield from rib_chain(pts, 0.32, abs(z1 - z0) + 0.16, role)
        # Carved sandstone crockets marching up the gable edges
        for k in range(1, 6):
            t = k / 6.0
            yield trim, block(
                cx + sx * half_w * (1.0 - t) - 0.16,
                cx + sx * half_w * (1.0 - t) + 0.16,
                y_base + t * (y_peak - y_base) + 0.12,
                y_base + t * (y_peak - y_base) + 0.52,
                z0 - 0.08,
                z1 + 0.08,
            )
    # Filigree vertical stone mullion bars inside the gable triangle
    for frac in (-0.55, -0.28, 0.0, 0.28, 0.55):
        xg = cx + frac * half_w
        y_top = y_base + (1.0 - abs(frac)) * (y_peak - y_base) - 0.25
        if y_top > y_base + 0.8:
            yield trim, block(xg - 0.09, xg + 0.09, y_base, y_top, z0 + 0.05, z1 - 0.05)
    # Finial at gable apex
    yield trim, frustum(0.28, 0.06, y_peak - 0.1, y_peak + 1.45, cx, 0.5 * (z0 + z1), sections=6)


def _west_facade_and_harp_screen():
    """Rose-sandstone Westwerk, triple gabled portals, Great Rose Window, and Erwin's freestanding Harp-String Screen!"""
    # Monumental terraced sandstone plinth
    yield "plinth", block(-17.8, 17.8, 0.0, Y_FLOOR, -24.5, 13.0)
    # Checkered Vosges sandstone & slate cathedral floor
    for ix in range(12):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-13.2 + ix * 2.2, -11.0 + ix * 2.2, Y_FLOOR, Y_FLOOR + 0.14, -19.0 + iz * 2.4, -16.6 + iz * 2.4)

    # 1. TWIN WEST TOWER BODIES (rising solidly to the 64 m Plateforme!)
    for sx in (-1.0, 1.0):
        tx = sx * TX
        # Hollow-walled tower masonry shell from y = 0.8 to y = 64.0 (so section cuts reveal interior belfry chambers!)
        for y0, y1 in ((Y_FLOOR, 21.0), (21.0, 44.0), (44.0, Y_PLAT)):
            # Front (West) and Rear (East) walls
            yield "marble_pink", block(tx - TW, tx - 2.4, y0, y1, Z_FAC, Z_FAC + 1.4)
            yield "marble_pink", block(tx + 2.4, tx + TW, y0, y1, Z_FAC, Z_FAC + 1.4)
            yield "marble_pink", block(tx - 2.4, tx + 2.4, y0, y0 + 2.6, Z_FAC, Z_FAC + 1.4)
            yield "marble_pink", block(tx - 2.4, tx + 2.4, y1 - 2.4, y1, Z_FAC, Z_FAC + 1.4)
            yield "marble_pink", block(tx - TW, tx + TW, y0, y1, Z_TOWER + TW - 1.3, Z_TOWER + TW)
            # Outer & inner flank walls
            yield "marble_pink", block(tx - TW, tx - TW + 1.3, y0, y1, Z_FAC + 1.3, Z_TOWER + TW - 1.2)
            yield "marble_pink", block(tx + TW - 1.3, tx + TW, y0, y1, Z_FAC + 1.3, Z_TOWER + TW - 1.2)
            # Floor slab inside tower stage
            yield "travertine", block(tx - TW + 1.2, tx + TW - 1.2, y1 - 0.5, y1, Z_FAC + 1.2, Z_TOWER + TW - 1.2)
            # Tall glazed or louvered Rayonnant windows in each tower face
            if y0 >= 20.0:
                g_roles = ("glass_blue", "glass_gold") if y0 < 40.0 else ("slate", "oak")
                yield from gothic_lancet_window(
                    tx, y0 + 2.5, Z_FAC + 0.65, 4.7, (y1 - y0) - 5.0,
                    n_lancets=3, depth=0.45, axis="z", n_transoms=3,
                    role_tracery="brick_header", glass_roles=g_roles,
                )
        # Heavy stepped corner & face sandstone buttresses climbing all 64 m on each tower!
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                bx = tx + cx_s * (TW + 0.35)
                bz = Z_TOWER + cz_s * (TW + 0.35)
                yield "brick_header", block(bx - 0.72, bx + 0.72, Y_FLOOR, 24.0, bz - 0.72, bz + 0.72)
                yield "marble_pink", block(bx - 0.58, bx + 0.58, 24.0, 48.0, bz - 0.58, bz + 0.58)
                yield "brick_header", block(bx - 0.46, bx + 0.46, 48.0, Y_PLAT, bz - 0.46, bz + 0.46)
                # Buttress setback pinnacle tabernacles at y=24, y=48, and platform parapet!
                yield from pinnacle(bx, bz, 24.0, shaft_h=1.4, spire_h=3.2, width=0.82, role_stone="brick_header", role_trim="travertine")
                yield from pinnacle(bx, bz, 48.0, shaft_h=1.2, spire_h=2.8, width=0.68, role_stone="brick_header", role_trim="travertine")
        # Bold horizontal carved cornice stringcourses
        for sy in (20.8, 43.8, Y_PLAT - 0.5):
            yield "brick_header", block(tx - TW - 0.55, tx + TW + 0.55, sy, sy + 0.72, Z_FAC - 0.55, Z_TOWER + TW + 0.55)

    # 2. SOUTH TOWER FLAT PLATFORM PARAPET (x = +10.2, y = 64..67 m — Strasbourg's iconic unfinished South Tower deck!)
    stx = TX
    yield "travertine", block(stx - TW, stx + TW, Y_PLAT, Y_PLAT + 0.55, Z_FAC, Z_TOWER + TW)
    for k in range(7):
        off = -4.2 + k * 1.4
        yield "brick_header", block(stx + off - 0.24, stx + off + 0.24, Y_PLAT + 0.5, Y_PLAT + 2.35, Z_FAC - 0.2, Z_FAC + 0.25)
        yield "brick_header", block(stx + off - 0.24, stx + off + 0.24, Y_PLAT + 0.5, Y_PLAT + 2.35, Z_TOWER + TW - 0.25, Z_TOWER + TW + 0.2)
        yield "brick_header", block(stx + TW - 0.25, stx + TW + 0.2, Y_PLAT + 0.5, Y_PLAT + 2.35, Z_TOWER + off - 0.24, Z_TOWER + off + 0.24)
    yield "travertine", block(stx - TW - 0.25, stx + TW + 0.25, Y_PLAT + 2.25, Y_PLAT + 2.65, Z_FAC - 0.25, Z_FAC + 0.3)
    yield "travertine", block(stx + TW - 0.3, stx + TW + 0.25, Y_PLAT + 2.25, Y_PLAT + 2.65, Z_FAC - 0.25, Z_TOWER + TW + 0.25)
    # Corner pinnacles framing the South Platform
    for cx_s in (-1.0, 1.0):
        for cz_s in (-1.0, 1.0):
            yield from pinnacle(stx + cx_s * (TW + 0.1), Z_TOWER + cz_s * (TW + 0.1), Y_PLAT + 0.4, shaft_h=1.8, spire_h=3.8, width=0.95, role_stone="brick_header", role_trim="travertine")

    # 3. CENTRAL BAY: GREAT PORTAL, 16-PETAL ROSE WINDOW, GALLERY OF APOSTLES & BELFRY BRIDGE (x = -5.4..+5.4)
    # Portal surround & deeply splayed recessed oak doors
    yield "marble_pink", block(-5.4, -2.8, Y_FLOOR, 21.0, Z_FAC, Z_FAC + 1.8)
    yield "marble_pink", block(2.8, 5.4, Y_FLOOR, 21.0, Z_FAC, Z_FAC + 1.8)
    yield "marble_pink", block(-2.8, 2.8, 12.6, 21.0, Z_FAC, Z_FAC + 1.8)
    yield "oak", block(-2.7, 2.7, Y_FLOOR, 10.6, Z_FAC + 1.2, Z_FAC + 1.65)
    yield "travertine", block(-0.22, 0.22, Y_FLOOR, 10.6, Z_FAC + 0.85, Z_FAC + 1.35)  # Trumeau pier
    # Triple recessed pointed portal archivolts across Center + North + South Portals!
    for px, pw, ph, py_g in ((0.0, 5.8, 13.8, 25.4), (-TX, 4.4, 11.4, 22.8), (TX, 4.4, 11.4, 22.8)):
        for step in range(4):
            w_s = pw + step * 0.65
            h_s = ph + step * 0.48
            zs = Z_FAC + 0.9 - step * 0.38
            pts_arch = _arch_3d(px - 0.5 * w_s, px + 0.5 * w_s, Y_FLOOR + 7.2, Y_FLOOR + h_s, zs, n_half=5, axis="x")
            yield from rib_chain(pts_arch, 0.34, 0.40, "brick_header" if step % 2 == 0 else "travertine", ref_normal=(0, 0, -1))
            # Jamb statue shafts flanking each portal
            for sj in (-1.0, 1.0):
                yield "travertine", cylinder(0.18, Y_FLOOR + 1.2, Y_FLOOR + 7.2, px + sj * (0.5 * w_s - 0.1), zs, sections=6)
        # Recessed dark oak portal doors for side portals too
        if px != 0.0:
            yield "oak", block(px - 2.1, px + 2.1, Y_FLOOR, 9.2, Z_FAC + 0.8, Z_FAC + 1.2)
        # Soaring openwork Gothic Wimperg Gable above each portal!
        yield from _pointed_gable(px, Y_FLOOR + ph - 2.6, py_g, 0.5 * pw + 1.15, Z_FAC - 0.95, Z_FAC - 0.45, role="brick_header", trim="travertine")

    # Great West Rose Window Stage (y = 21.0..44.0): solid rose-sandstone spandrels framing the 16-petal stained-glass Rose!
    yield "marble_pink", block(-5.4, 5.4, 21.0, Y_ROSE_C - R_ROSE + 0.3, Z_FAC, Z_FAC + 1.5)
    yield "marble_pink", block(-5.4, 5.4, Y_ROSE_C + R_ROSE - 0.3, 44.0, Z_FAC, Z_FAC + 1.5)
    # 4 corner spandrel triangles closing the corners around the circular Rose Window cleanly!
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for k in range(5):
                a0 = 0.05 + k * (0.5 * pi - 0.1) / 5.0
                a1 = 0.05 + (k + 1) * (0.5 * pi - 0.1) / 5.0
                x_c = sx * 5.4
                y_c = Y_ROSE_C + sy * (R_ROSE + 0.35)
                x0, y0 = sx * (R_ROSE - 0.15) * cos(a0), Y_ROSE_C + sy * (R_ROSE - 0.15) * sin(a0)
                x1, y1 = sx * (R_ROSE - 0.15) * cos(a1), Y_ROSE_C + sy * (R_ROSE - 0.15) * sin(a1)
                yield "marble_pink", hexa(
                    (x0, y0, Z_FAC), (x1, y1, Z_FAC), (x_c, y_c, Z_FAC), (x_c, y0, Z_FAC),
                    (x0, y0, Z_FAC + 1.45), (x1, y1, Z_FAC + 1.45), (x_c, y_c, Z_FAC + 1.45), (x_c, y0, Z_FAC + 1.45),
                )
    yield from rose_window(
        0.0, Y_ROSE_C, Z_FAC + 0.72, R_ROSE, n_spokes=16, depth=0.65, axis="z",
        role_tracery="brick_header", glass_roles=("glass_red", "glass_blue", "glass_gold", "glass_violet"),
    )

    # Gallery of the Apostles (y = 44.0..48.5) & Central Belfry Bridge uniting the Twin Towers up to the 64 m Platform!
    yield "brick_header", block(-5.6, 5.6, 43.8, 44.5, Z_FAC - 0.65, Z_FAC + 1.8)
    for k in range(9):
        ax = -4.8 + k * 1.2
        yield "travertine", cylinder(0.16, 44.5, 48.2, ax, Z_FAC - 0.15, sections=6)
        if k < 8:
            yield "brick_header", block(ax, ax + 1.2, 47.6, 48.6, Z_FAC - 0.25, Z_FAC + 0.35)
    # Central Belfry Bridge (y = 48.5..64.0) with tall paired belfry lancets & continuous flat top parapet!
    yield "marble_pink", block(-5.4, 5.4, 48.4, 51.0, Z_FAC, Z_FAC + 1.6)
    yield "marble_pink", block(-5.4, 5.4, 61.5, Y_PLAT + 0.4, Z_FAC, Z_FAC + 1.6)
    yield "marble_pink", block(-5.4, -3.8, 51.0, 61.5, Z_FAC, Z_FAC + 1.6)
    yield "marble_pink", block(3.8, 5.4, 51.0, 61.5, Z_FAC, Z_FAC + 1.6)
    yield "marble_pink", block(-0.85, 0.85, 51.0, 61.5, Z_FAC, Z_FAC + 1.6)
    for s_b in (-2.35, 2.35):
        yield from gothic_lancet_window(
            s_b, 51.0, Z_FAC + 0.7, 2.9, 10.5, n_lancets=2, depth=0.45, axis="z", n_transoms=3,
            role_tracery="brick_header", glass_roles=("slate", "glass_gold"),
        )
    # Rear belfry wall + flat bridge terrace roof at y = 64 m
    yield "marble_pink", block(-5.4, 5.4, 48.4, Y_PLAT, Z_TOWER + TW - 1.3, Z_TOWER + TW)
    yield "travertine", block(-5.4, 5.4, Y_PLAT - 0.3, Y_PLAT + 0.55, Z_FAC, Z_TOWER + TW)
    for k in range(8):
        px = -4.9 + k * 1.4
        yield "brick_header", block(px - 0.22, px + 0.22, Y_PLAT + 0.5, Y_PLAT + 2.35, Z_FAC - 0.2, Z_FAC + 0.25)
    yield "travertine", block(-5.6, 5.6, Y_PLAT + 2.25, Y_PLAT + 2.65, Z_FAC - 0.25, Z_FAC + 0.3)

    # 4. ERWIN VON STEINBACH'S FREESTANDING HARP-STRING TRACERY SCREEN (floating 1.15 m in front of West Facade!)
    z_scr = Z_FAC - 1.15
    # Slender harp-string colonnettes stretching vertically across BOTH towers & central Rose Bay (y = 21.0..44.0 and 44.5..62.0)!
    harp_xs = [-14.2, -13.0, -11.8, -10.6, -9.4, -8.2, -7.0, -5.8, -4.6, -3.4, 3.4, 4.6, 5.8, 7.0, 8.2, 9.4, 10.6, 11.8, 13.0, 14.2]
    for hx in harp_xs:
        # Lower Rose-stage harp strings (y = 21.2..43.8)
        yield "travertine", cylinder(0.13, 21.2, 43.8, hx, z_scr, sections=6)
        # Upper Belfry-stage harp strings (y = 44.6..63.2)
        yield "travertine", cylinder(0.12, 44.6, 63.2, hx, z_scr, sections=6)
        # Horizontal stone tie-bars bracing each freestanding harp shaft back to the main West Facade wall!
        for yt in (26.0, 34.5, 43.2, 53.5, 62.6):
            yield "brick_header", block(hx - 0.11, hx + 0.11, yt - 0.14, yt + 0.14, z_scr, Z_FAC + 0.2)
    # Ultra-delicate central harp shafts seated onto a proud circular stone tracery ring framing the Rose Window!
    pts_scr_ring = [
        (0.0 + (R_ROSE + 0.35) * cos(i * tau / 24.0), Y_ROSE_C + (R_ROSE + 0.35) * sin(i * tau / 24.0), z_scr)
        for i in range(24)
    ]
    yield from rib_chain(pts_scr_ring, 0.22, 0.28, "brick_header", closed=True, ref_normal=(0, 0, -1))
    # Horizontal stone ties anchoring the freestanding rose ring back to the main facade
    for k in range(8):
        a = k * tau / 8.0
        rx, ry = (R_ROSE + 0.35) * cos(a), Y_ROSE_C + (R_ROSE + 0.35) * sin(a)
        yield "brick_header", block(rx - 0.11, rx + 0.11, ry - 0.11, ry + 0.11, z_scr, Z_FAC + 0.2)
    for hx in (-2.2, -1.1, 0.0, 1.1, 2.2):
        # Compute exact y where vertical shaft meets the circular freestanding rose ring (zero dangling ends!)
        y_ring_top = Y_ROSE_C + np.sqrt(max(0.1, (R_ROSE + 0.35) ** 2 - hx * hx))
        yield "travertine", cylinder(0.11, y_ring_top - 0.1, 43.8, hx, z_scr, sections=6)
        yield "travertine", cylinder(0.11, 48.6, 63.2, hx, z_scr, sections=6)
        for yt in (43.2, 56.0, 62.6):
            yield "brick_header", block(hx - 0.10, hx + 0.10, yt - 0.12, yt + 0.12, z_scr, Z_FAC + 0.2)
    # Pointed screen gablets capping pairs of harp-string bays along y = 42.0..44.6 and y = 61.5..64.0!
    for gx in (-12.4, -10.0, -7.6, 7.6, 10.0, 12.4):
        for y_hb in (41.2, 60.4):
            pts_h = _arch_3d(gx - 1.15, gx + 1.15, y_hb, y_hb + 2.3, z_scr, n_half=4, axis="x")
            yield from rib_chain(pts_h, 0.16, 0.20, "brick_header", ref_normal=(0, 0, -1))
    # Continuous openwork filigree horizontal transom rails along the harp screen
    for yh in (21.2, 43.8, 48.5, 63.2):
        yield "brick_header", block(-14.6, 14.6, yh - 0.18, yh + 0.18, z_scr - 0.15, z_scr + 0.15)


def _north_octagon_spiral_turrets_and_stepped_spire():
    """The iconic 143 m Single North Tower: Octagon + 4 Openwork Spiral-Staircase Turrets + Stepped Pyramid Spire!"""
    cx, cz = -TX, Z_TOWER
    r_oct = 4.35

    # 1. PIERCED 8-SIDED GOTHIC OCTAGON (y = 64.0..96.0 m)
    # Octagonal masonry base ring seated firmly on the 64 m North Tower Platform
    yield "marble_pink", frustum(TW * 1.18, r_oct + 0.65, Y_PLAT - 0.3, Y_PLAT + 2.2, cx, cz, sections=8, phase=pi / 8.0)
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        a_next = (k + 1) * tau / 8.0 + pi / 8.0
        am = 0.5 * (a + a_next)
        # Corner octagon piers rising full height to y = 96.0 m
        px, pz = cx + r_oct * cos(a), cz + r_oct * sin(a)
        yield "brick_header", frustum(0.68, 0.56, Y_PLAT + 1.8, Y_OCT_TOP, px, pz, sections=6)
        # Tall pierced two-tier Gothic lancet faces on every side of the Octagon
        w_face = 2.0 * r_oct * sin(pi / 8.0)
        def _oct_face():
            rf = r_oct * cos(pi / 8.0)
            for y0, y1 in ((Y_PLAT + 2.0, 80.0), (80.0, Y_OCT_TOP)):
                yield "marble_pink", block(-0.46 * w_face, 0.46 * w_face, y0, y0 + 1.5, rf - 0.45, rf + 0.35)
                yield "marble_pink", block(-0.46 * w_face, 0.46 * w_face, y1 - 1.5, y1, rf - 0.45, rf + 0.35)
                # Central slender tracery mullion & pointed arch tracery
                yield "travertine", block(-0.14, 0.14, y0 + 1.4, y1 - 1.4, rf - 0.25, rf + 0.25)
                pts_o = _arch_3d(-0.40 * w_face, 0.40 * w_face, y1 - 4.2, y1 - 1.4, rf, n_half=4, axis="x")
                yield from rib_chain(pts_o, 0.22, 0.35, "brick_header", ref_normal=(0, 0, 1))
                # Exterior pointed filigree gablet crowning each octagon face
                if y1 > 90.0:
                    yield from _pointed_gable(0.0, y1 - 1.2, y1 + 4.2, 0.45 * w_face, rf + 0.1, rf + 0.55, role="brick_header", trim="travertine")
        for role, m in rot_y(_oct_face(), am - 0.5 * pi):
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            yield role, m
    # Octagon upper cornice ring & internal belfry floor deck
    yield "brick_header", frustum(r_oct + 0.45, r_oct + 0.55, Y_OCT_TOP - 0.8, Y_OCT_TOP + 0.4, cx, cz, sections=8, phase=pi / 8.0)

    # 2. FOUR FREESTANDING OPENWORK SPIRAL-STAIRCASE TURRETS at the 4 diagonal corners (y = 64..97 m)!
    r_tur = 1.15
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            tx, tz = cx + sx * 4.25, cz + sz * 4.25
            # Solid base pedestal seated on the North Tower corner
            yield "brick_header", frustum(1.42, 1.25, Y_PLAT - 0.2, Y_PLAT + 2.4, tx, tz, sections=6)
            # 6 ultra-slender perimeter cage colonnettes + central stone newel column!
            yield "marble_pink", cylinder(0.24, Y_PLAT + 2.0, Y_OCT_TOP + 1.2, tx, tz, sections=8)
            for j in range(6):
                aj = j * tau / 6.0
                yield "travertine", cylinder(0.14, Y_PLAT + 2.0, Y_OCT_TOP + 1.2, tx + r_tur * cos(aj), tz + r_tur * sin(aj), sections=6)
            # 3D HELICAL SPIRAL STAIRCASE RIBBON climbing visibly inside the openwork turret cage (4 full turns)!
            pts_helix = [
                (tx + 0.78 * r_tur * cos(t * 4.0 * tau), Y_PLAT + 2.6 + t * (Y_OCT_TOP - Y_PLAT - 2.6), tz + 0.78 * r_tur * sin(t * 4.0 * tau))
                for t in np.linspace(0.0, 1.0, 37)
            ]
            yield from rib_chain(pts_helix, 0.34, 0.24, "brick_header")
            # Horizontal stone ring ties & stone bridges linking the spiral turret solidly to the central Octagon!
            for yr in (72.0, 80.0, 88.0, Y_OCT_TOP + 0.6):
                yield "brick_header", frustum(r_tur + 0.18, r_tur + 0.18, yr - 0.25, yr + 0.25, tx, tz, sections=6)
                yield from strut((tx, yr, tz), (cx + sx * 3.0, yr, cz + sz * 3.0), 0.55, 0.62, "marble_pink")
            # Openwork filigree spirelet capping each freestanding spiral turret!
            yield from pinnacle(tx, tz, Y_OCT_TOP + 0.8, shaft_h=2.0, spire_h=6.8, width=1.45, role_stone="brick_header", role_trim="travertine")

    # 3. JOHANNES HULTZ'S STEPPED OPENWORK FILIGREE PYRAMID SPIRE (y = 96.0..136.0 m)!
    # 8 stacked concentric stepped tiers of projecting miniature stone aedicules climbing the 8 diagonal spire edges!
    n_tiers = 8
    h_spire = Y_SPIRE_TOP - Y_OCT_TOP  # 40.0 m
    tier_h = h_spire / n_tiers         # 5.0 m per stepped tier
    for it in range(n_tiers):
        t0 = it / n_tiers
        t1 = (it + 1) / n_tiers
        y0 = Y_OCT_TOP + t0 * h_spire
        y1 = Y_OCT_TOP + t1 * h_spire
        r0 = 4.10 * (1.0 - t0 * 0.84)
        r1 = 4.10 * (1.0 - t1 * 0.84)
        # Inner pierced octagonal stone ring core at each tier
        for k in range(8):
            a0 = k * tau / 8.0 + pi / 8.0
            a1 = (k + 1) * tau / 8.0 + pi / 8.0
            # Diagonal inclined main spire rib rising along each edge
            p0 = (cx + r0 * cos(a0), y0, cz + r0 * sin(a0))
            p1 = (cx + r1 * cos(a0), y1, cz + r1 * sin(a0))
            yield from strut(p0, p1, 0.36 * (1.0 - 0.45 * t0), 0.38 * (1.0 - 0.45 * t0), "marble_pink")
            # Horizontal octagonal filigree cornice bar connecting ribs around the tier
            p_next = (cx + r0 * cos(a1), y0 + 0.35, cz + r0 * sin(a1))
            yield from strut((p0[0], y0 + 0.35, p0[2]), p_next, 0.24, 0.32, "brick_header")
            # Stepped projecting spiral-stair aedicule turretlet perched on every corner of every tier!
            ax, az = cx + (r0 + 0.38 * (1.0 - 0.4 * t0)) * cos(a0), cz + (r0 + 0.38 * (1.0 - 0.4 * t0)) * sin(a0)
            w_aed = max(0.32, 0.72 * (1.0 - 0.55 * t0))
            yield "travertine", frustum(w_aed * 0.52, w_aed * 0.44, y0, y0 + tier_h * 0.78, ax, az, sections=6)
            yield "brick_header", frustum(w_aed * 0.48, 0.06, y0 + tier_h * 0.75, y0 + tier_h * 1.18, ax, az, sections=6)
            # X-bracing openwork stone tracery inside each tier bay
            p_diag1 = (cx + r1 * cos(a1), y1, cz + r1 * sin(a1))
            yield from strut(p0, p_diag1, 0.14, 0.14, "travertine")

    # 4. CROWN FINIAL LANTERN (y = 136..140.5 m) & GILT CROSS SUMMIT (143.0 m)!
    yield "brick_header", frustum(0.88, 0.72, Y_SPIRE_TOP - 0.4, Y_SPIRE_TOP + 2.6, cx, cz, sections=8)
    yield "travertine", frustum(0.75, 0.18, Y_SPIRE_TOP + 2.5, Y_SPIRE_TOP + 4.8, cx, cz, sections=8)
    # Gilt sunburst cross crowning 143 m!
    yield "gold", cylinder(0.14, Y_SPIRE_TOP + 4.5, Y_CROSS_TOP, cx, cz, sections=8)
    yield "gold", block(cx - 1.35, cx + 1.35, Y_CROSS_TOP - 1.45, Y_CROSS_TOP - 1.05, cz - 0.16, cz + 0.16)
    yield "gold", block(cx - 0.16, cx + 0.16, Y_CROSS_TOP - 1.45, Y_CROSS_TOP - 1.05, cz - 1.35, cz + 1.35)


def _rayonnant_nave_and_flyers():
    """3-bay rose-sandstone Rayonnant nave + Westwerk Narthex vault with glazed triforium, ribbed vaults & flying buttresses!"""
    # Westwerk Narthex Vault bridging the West Portal wall (-19.2) cleanly to the first nave bay (-11.2)!
    yield from quadripartite_vault(
        -HALF_N, HALF_N, -19.2, BAY_ZS[0], Y_VAULT_SPR, Y_VAULT_CR,
        role_rib="brick_header", role_web="vault", role_boss="gold",
        n_seg=6, n_courses=4, rib_w=0.28, rib_h=0.34, web_t=0.20,
        include_transverse=(True, False), include_ridge=True,
    )
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            # Slender rose-sandstone Rayonnant clustered piers rising straight to the vault springers
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.14, Y_ARCADE,
                r_core=0.72, n_shafts=8, r_shaft=0.16,
                role_stone="marble_pink", role_shaft="travertine", role_cap="brick_header",
            )
            yield from clustered_pier(
                sx * (HALF_N - 0.12), z, Y_ARCADE, Y_VAULT_SPR,
                r_core=0.30, n_shafts=3, r_shaft=0.11,
                role_stone="marble_pink", role_shaft="travertine", role_cap="brick_header",
            )
            # Outer buttress pier & pinnacle tabernacle carrying double-tier flying buttresses!
            bx = sx * (AISLE_X + 0.9)
            yield "marble_pink", block(bx - 0.85, bx + 0.85, Y_FLOOR, 24.5, z - 0.72, z + 0.72)
            yield from pinnacle(bx, z, 24.5, shaft_h=2.2, spire_h=5.2, width=1.25, role_stone="brick_header", role_trim="travertine")
            # Double-tier flying buttress arches bridging outer pier to high nave clerestory wall!
            for y_lo, y_hi in ((16.5, 22.8), (23.2, 29.8)):
                pts_f = [
                    (bx + t * (sx * (HALF_N + 0.35) - bx), y_lo + t * (y_hi - y_lo) + 1.15 * sin(pi * t), z)
                    for t in np.linspace(0.0, 1.0, 8)
                ]
                yield from rib_chain(pts_f, 0.42, 0.56, "brick_header", ref_normal=(0, 0, 1))

    # 3 Vaulted Nave & Side Aisle Bays
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Main Rayonnant Quadripartite Vaults in warm rose-cream stone with gilt keystones!
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="brick_header", role_web="vault", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.28, rib_h=0.34, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        for sx in (-1.0, 1.0):
            # Pointed Ground Arcade Arch
            pts_a = _arch_3d(za, zb, Y_ARCADE, Y_ARCADE + 4.4, sx * HALF_N, n_half=5, axis="z")
            yield from rib_chain(pts_a, 0.65, 0.75, "brick_header", ref_normal=(1, 0, 0))
            yield "marble_pink", block(sx * HALF_N - 0.36, sx * HALF_N + 0.36, Y_ARCADE + 3.2, 18.0, za + 0.4, zb - 0.4)
            # Glazed Rayonnant Triforium Gallery (y = 18.0..21.8)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.15), 18.0, zm, zb - za - 1.0, 3.8,
                n_lancets=4, depth=0.35, axis="x", n_transoms=1,
                role_tracery="travertine", glass_roles=("glass_gold", "glass_blue"),
            )
            # Soaring 4-Lancet Rose-Topped Clerestory Window (y = 21.8..31.0)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.18), 21.8, zm, zb - za - 1.0, 9.2,
                n_lancets=4, depth=0.42, axis="x", n_transoms=2,
                role_tracery="brick_header", glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )
            yield "marble_pink", block(sx * HALF_N - 0.36, sx * HALF_N + 0.36, 30.8, Y_EAVE + 0.4, za, zb)
            # Side Aisle Vaults & Outer Stained-Glass Windows
            xa_a, xb_a = (HALF_N, AISLE_X) if sx > 0 else (-AISLE_X, -HALF_N)
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_ARCADE, 16.5,
                role_rib="brick_header", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.16,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            ox = sx * AISLE_X
            yield "marble_pink", block(ox - 0.45, ox + 0.45, Y_FLOOR, 4.2, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(
                ox, 4.2, zm, zb - za - 1.2, 11.4, n_lancets=3, depth=0.45, axis="x", n_transoms=2,
                role_tracery="brick_header", glass_roles=("glass_red", "glass_gold", "glass_blue"),
            )
            yield "marble_pink", block(ox - 0.45, ox + 0.45, 15.5, 17.5, za, zb)
            # Copper-green sloped aisle roof & steep copper-green pitched nave roof!
            yield "copper", hexa(
                (sx * (HALF_N + 0.4), 19.6, za), (sx * (AISLE_X + 0.5), 17.2, za),
                (sx * (HALF_N + 0.4), 19.9, za), (sx * (AISLE_X + 0.5), 17.5, za),
                (sx * (HALF_N + 0.4), 19.6, zb), (sx * (AISLE_X + 0.5), 17.2, zb),
                (sx * (HALF_N + 0.4), 19.9, zb), (sx * (AISLE_X + 0.5), 17.5, zb),
            )
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.65) * (1.0 - t0), sx * (HALF_N + 0.65) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "copper", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                )
        # Oak timber tie-beam inside the roof attic
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.3, Y_EAVE + 0.62, zm - 0.16, zm + 0.16)

    # Solid East Transverse Gable Wall closing the 3-bay nave cleanly at z = +9.8
    ze = BAY_ZS[-1]
    yield "marble_pink", block(-AISLE_X, AISLE_X, Y_FLOOR, 17.5, ze - 0.4, ze + 0.6)
    yield "marble_pink", block(-HALF_N - 0.4, HALF_N + 0.4, 17.5, Y_EAVE, ze - 0.4, ze + 0.6)
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        hw = (HALF_N + 0.4) * (1.0 - t0)
        y0, y1 = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
        if hw > 0.35:
            yield "marble_pink", block(-hw, hw, y0, y1 + 0.2, ze - 0.4, ze + 0.6)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Strasbourg Cathedral."""
    yield from _west_facade_and_harp_screen()
    yield from _north_octagon_spiral_turrets_and_stepped_spire()
    yield from _rayonnant_nave_and_flyers()
