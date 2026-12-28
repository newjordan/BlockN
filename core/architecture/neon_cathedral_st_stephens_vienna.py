"""St. Stephen's Cathedral, Vienna / Stephansdom (1137-1511) — Glazed Chevron Tile Roof, 136 m 'Steffl' Spire & Hall-Church Net Vaults.

The Gothic icon of Vienna and Central European Hall-Church architecture:
  - **230,000-Tile Glazed Polychrome Chevron Mosaic Roof**: a colossal 68-degree
    steep pitched roof soaring `36 m` above the eaves, tiled in vivid alternating
    chevron zigzags of emerald green (`copper`), gold (`glass_gold`), terracotta-
    red (`terracotta`), and slate-blue (`glass_blue`), centered by the gilded
    Habsburg Imperial emblem!
  - **The 136.4 m South Tower ("Steffl")**: smoothly tapering uninterrupted from
    ground to apex through four cascading tiers of Flamboyant gables, corner
    pinnacles, and octagonal filigree spirelets crowned by the gilded Habsburg
    Imperial Double Cross.
  - **Unfinished 68 m North Tower ("Adlerturm")** capped by its iconic 1578
    green-copper Renaissance dome lantern — creating Vienna's signature
    asymmetrical skyline.
  - **Austrian Three-Aisled Hall Church (`Hallenkirche`)**: nave and side aisles
    rising to nearly equal height beneath Viennese star-net ribbed vaults and
    Anton Pilgram's sculpted pulpit, fronted on the west by the Romanesque
    *Riesentor* (Giant's Doorway) and twin octagonal *Heidenturme* (Heathen Towers).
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

# Primary coordinates (metres, Y-up; West Riesentor & Heidenturme at z = -22, 5-bay Hall Church z = -18..+12,
# 136 m South Tower "Steffl" at x = +16.0, z = +2.0; Unfinished 68 m North Tower at x = -16.0, z = +2.0)
Y_FLOOR = 0.8
BAY_ZS = (-18.0, -12.0, -6.0, 0.0, 6.0, 12.0)
HALF_N = 5.4         # Central hall nave half-width
AISLE_X = 12.2       # Outer hall-church wall (total width 24.4 m under one colossal 68-degree chevron roof!)
Y_AISLE_SPR = 16.5
Y_AISLE_CR = 23.2
Y_NAVE_SPR = 18.8
Y_NAVE_CR = 27.6
Y_EAVE = 28.4
Y_RIDGE = 59.5       # Vienna's staggering 31 m-tall 68-degree steep tiled roof!
SX_STEFFL = 16.4     # South Tower ("Steffl") center X
SX_NORTH = -16.4     # Unfinished North Tower ("Adlerturm") center X
TZ_TOWERS = 2.0


def _gable_decor(cx, y0, y1, hw, z_pos):
    """Flamboyant Austrian Gothic gablet on a Z-facing surface."""
    for sx in (-1.0, 1.0):
        pts = [(cx + sx * hw * (1.0 - t), y0 + t * (y1 - y0), z_pos) for t in np.linspace(0.0, 1.0, 5)]
        yield from rib_chain(pts, 0.28, 0.34, "carving")
    yield "carving", frustum(0.24, 0.05, y1 - 0.1, y1 + 1.4, cx, z_pos, sections=6)


def _steffl_south_tower_136m():
    """Vienna's iconic 136.4 m South Tower ('Steffl'): smoothly tapering Gothic pyramid of gables, pinnacles & openwork spire!"""
    cx, cz = SX_STEFFL, TZ_TOWERS
    # Stage 1: Massive Square Ground Base (`y = 0.8..34.0 m`, hw = 5.4 m) with stepped diagonal corner buttresses & giant lancets
    hw1 = 5.4
    yield "limestone", block(cx - hw1, cx + hw1, Y_FLOOR, 34.0, cz - hw1, cz + hw1)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bx, bz = cx + sx * (hw1 + 0.45), cz + sz * (hw1 + 0.45)
            yield "buttress", block(bx - 0.85, bx + 0.85, Y_FLOOR, 35.0, bz - 0.85, bz + 0.85)
            yield from pinnacle(bx, bz, 35.0, shaft_h=2.8, spire_h=6.8, width=1.45, role_stone="limestone", role_trim="carving")
    for face in range(4):
        def _s1_face():
            yield from gothic_lancet_window(0.0, 9.0, hw1 + 0.08, 4.6, 17.5, n_lancets=3, depth=0.38, axis="z", n_transoms=3, role_tracery="carving", glass_roles=("glass_blue", "glass_gold"))
            yield from _gable_decor(0.0, 26.2, 34.5, 4.4, hw1 + 0.25)
        for role, m in rot_y(_s1_face(), face * 0.5 * pi):
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            yield role, m

    # Stage 2: Soaring Belfry & Giant Wimperg Gable Stage (`y = 34.0..66.0 m`, tapering hw = 4.6 m) with 4 monumental gables!
    hw2 = 4.55
    yield "limestone", block(cx - hw2, cx + hw2, 34.0, 66.0, cz - hw2, cz + hw2)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bx, bz = cx + sx * (hw2 + 0.35), cz + sz * (hw2 + 0.35)
            yield "buttress", frustum(1.02, 0.88, 34.0, 67.5, bx, bz, sections=8)
            yield from pinnacle(bx, bz, 67.5, shaft_h=3.2, spire_h=8.4, width=1.42, role_stone="limestone", role_trim="carving")
    for face in range(4):
        def _s2_face():
            yield from gothic_lancet_window(0.0, 38.0, hw2 + 0.08, 4.2, 22.0, n_lancets=3, depth=0.40, axis="z", n_transoms=4, role_tracery="carving", glass_roles=("slate", "oak"))
            # Giant Flamboyant Wimperg Gables shooting from y = 59 up to y = 73 m!
            yield from _gable_decor(0.0, 58.5, 73.0, 4.35, hw2 + 0.25)
        for role, m in rot_y(_s2_face(), face * 0.5 * pi):
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            yield role, m

    # Stage 3: Tapered Pierced Octagonal Watch-Room & Cascading Pinnacle Crown (`y = 66.0..96.0 m`, r = 4.0 -> 2.9 m)!
    yield "limestone", frustum(4.1, 3.05, 66.0, 96.0, cx, cz, sections=8, phase=pi / 8.0)
    for k in range(8):
        a = k * tau / 8.0 + pi / 8.0
        # 8 Engaged Tapered Buttress Ribs + Double-Tier Cascading Pinnacles soaring around the Octagon!
        px1, pz1 = cx + 4.15 * cos(a), cz + 4.15 * sin(a)
        yield from pinnacle(px1, pz1, 76.0, shaft_h=2.6, spire_h=7.4, width=1.05, role_stone="limestone", role_trim="carving")
        px2, pz2 = cx + 3.25 * cos(a), cz + 3.25 * sin(a)
        yield from pinnacle(px2, pz2, 93.0, shaft_h=2.4, spire_h=6.8, width=0.88, role_stone="limestone", role_trim="carving")
        # Openwork lancet slit on each face
        am = a + pi / 8.0
        yield "slate", frustum(0.45, 0.35, 71.0, 91.0, cx + 3.45 * cos(am), cz + 3.45 * sin(am), sections=4)

    # Stage 4: Iconic Tapered Octagonal Openwork Stone Spire (`y = 96.0..131.0 m`) studded with 8 rows of carved crockets!
    n_sp = 8
    y_sp0, y_sp1 = 96.0, 131.5
    for it in range(n_sp):
        t0, t1 = it / n_sp, (it + 1) / n_sp
        y0, y1 = y_sp0 + t0 * (y_sp1 - y_sp0), y_sp0 + t1 * (y_sp1 - y_sp0)
        r0 = 2.95 * (1.0 - t0 * 0.90)
        r1 = 2.95 * (1.0 - t1 * 0.90)
        yield "limestone", frustum(r0, r1, y0, y1 + 0.1, cx, cz, sections=8, phase=pi / 8.0)
        # Carved Gothic crocket buds marching up all 8 diagonal spire edges!
        for k in range(8):
            a = k * tau / 8.0 + pi / 8.0
            lug = max(0.14, 0.32 * (1.0 - 0.6 * t0))
            lx, lz = cx + (r0 + lug * 0.6) * cos(a), cz + (r0 + lug * 0.6) * sin(a)
            yield "carving", block(lx - lug, lx + lug, y0 + 0.6, y0 + 1.5, lz - lug, lz + lug)

    # Stage 5: Gilded Habsburg Imperial Orb, Double-Headed Eagle Emblem & Double Cross crowning `136.4 m`!
    yield "gold", frustum(0.55, 0.42, y_sp1 - 0.3, y_sp1 + 1.1, cx, cz, sections=8)
    yield "gold", cylinder(0.14, y_sp1 + 0.9, 136.4, cx, cz, sections=8)
    yield "gold", block(cx - 1.35, cx + 1.35, 134.8, 135.15, cz - 0.14, cz + 0.14)
    yield "gold", block(cx - 0.95, cx + 0.95, 133.4, 133.72, cz - 0.14, cz + 0.14)


def _unfinished_north_tower_adlerturm():
    """Vienna's iconic Unfinished 68 m North Tower ('Adlerturm') topped by Hans Saphoy's 1578 green-copper Renaissance dome!"""
    cx, cz = SX_NORTH, TZ_TOWERS
    hw = 5.2
    # Solid Gothic lower tower shaft rising abruptly to y = 55.5 m (stopped in 1511!)
    yield "limestone", block(cx - hw, cx + hw, Y_FLOOR, 55.5, cz - hw, cz + hw)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bx, bz = cx + sx * (hw + 0.42), cz + sz * (hw + 0.42)
            yield "buttress", block(bx - 0.82, bx + 0.82, Y_FLOOR, 56.0, bz - 0.82, bz + 0.82)
            yield from pinnacle(bx, bz, 56.0, shaft_h=1.8, spire_h=4.2, width=1.35, role_stone="limestone", role_trim="carving")
    for face in range(4):
        def _nt_face():
            yield from gothic_lancet_window(0.0, 14.0, hw + 0.08, 4.4, 18.0, n_lancets=3, depth=0.38, axis="z", n_transoms=3, role_tracery="carving", glass_roles=("glass_blue", "glass_gold"))
            yield from gothic_lancet_window(0.0, 36.0, hw + 0.08, 4.4, 15.0, n_lancets=3, depth=0.38, axis="z", n_transoms=3, role_tracery="carving", glass_roles=("slate", "oak"))
        for role, m in rot_y(_nt_face(), face * 0.5 * pi):
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            yield role, m
    # 1578 Green-Copper Renaissance Onion Cupola Cap (`y = 55.5..68.5 m`) — unmistakable Viennese contrast!
    yield "carving", block(cx - hw - 0.4, cx + hw + 0.4, 55.2, 56.2, cz - hw - 0.4, cz + hw + 0.4)
    yield "travertine", frustum(4.4, 4.2, 56.0, 59.5, cx, cz, sections=8, phase=pi / 8.0)
    yield "copper", frustum(4.35, 3.6, 59.4, 62.0, cx, cz, sections=12)
    yield "copper", frustum(3.65, 1.5, 61.9, 64.8, cx, cz, sections=12)
    yield "copper", frustum(1.55, 0.25, 64.7, 67.2, cx, cz, sections=12)
    yield "gold", cylinder(0.10, 67.0, 69.4, cx, cz, sections=6)
    yield "gold", block(cx - 0.75, cx + 0.75, 68.3, 68.58, cz - 0.12, cz + 0.12)


def _hall_church_chevron_roof_and_west_front():
    """3-Aisled Austrian Hall Church, Viennese Net Vaults, 230,000-Tile Polychrome Chevron Roof & Romanesque Heathen Towers!"""
    # Danube limestone plaza plinth & checkered Austrian marble floor
    yield "plinth", block(-24.5, 24.5, 0.0, Y_FLOOR, -26.5, 16.5)
    for ix in range(12):
        for iz in range(15):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-12.0 + ix * 2.0, -10.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -18.0 + iz * 2.0, -16.0 + iz * 2.0)

    # Hall-Church Clustered Piers (rising 18.8 m to equal-height star-net vaults!) & Tall Buttressed Outer Walls!
    for k, z in enumerate(BAY_ZS):
        for sx in (-1.0, 1.0):
            yield from clustered_pier(
                sx * HALF_N, z, Y_FLOOR + 0.14, Y_NAVE_SPR,
                r_core=0.82, n_shafts=8, r_shaft=0.18,
                role_stone="limestone", role_shaft="carving", role_cap="carving",
            )
            # Heavy exterior hall-church buttress (no flying buttresses needed because aisles buttress the hall directly!)
            bx = sx * (AISLE_X + 0.8)
            yield "buttress", block(bx - 0.75, bx + 0.75, Y_FLOOR, Y_EAVE + 0.5, z - 0.72, z + 0.72)
            yield from pinnacle(bx, z, Y_EAVE + 0.5, shaft_h=2.0, spire_h=4.8, width=1.22, role_stone="limestone", role_trim="carving")

    # Anton Pilgram's Famous Carved Stone Pulpit (`Kanzel`) wrapped around central North Nave Pier (`x = -HALF_N, z = -6.0`)!
    yield "carving", frustum(0.95, 1.35, Y_FLOOR + 2.6, Y_FLOOR + 4.4, -HALF_N + 0.9, -6.0, sections=8)
    yield "gold", frustum(1.42, 1.42, Y_FLOOR + 4.3, Y_FLOOR + 4.55, -HALF_N + 0.9, -6.0, sections=8)

    # 5 Vaulted Hall-Church Bays + **VIENNA'S ICONIC 68-DEGREE POLYCHROME GLAZED-TILE CHEVRON ROOF**!
    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Central Hall Vault + Viennese Diamond Star-Net Liernes (`Netzrippengewolbe`)!
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_NAVE_SPR, Y_NAVE_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.26, rib_h=0.32, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        # Viennese diamond lierne star ribs connecting the mid-points of each bay!
        for sx_l in (-1.0, 1.0):
            for sz_l in (-1.0, 1.0):
                yield from strut(
                    (sx_l * 2.7, Y_NAVE_CR - 0.7, zm),
                    (0.0, Y_NAVE_CR - 0.7, zm + sz_l * 2.9),
                    0.18, 0.22, "carving",
                )
        for sx in (-1.0, 1.0):
            # Tall Side-Aisle Hall Vaults rising almost as high as the Nave (`y = 16.5..23.2 m`)!
            xa_a, xb_a = sorted((sx * HALF_N, sx * AISLE_X))
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, Y_AISLE_SPR, Y_AISLE_CR,
                role_rib="carving", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.18,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            # Soaring 20 m-tall Hall-Church Exterior Stained-Glass Windows + Steep Ornamental Side Gables!
            ox = sx * AISLE_X
            yield "limestone", block(ox - 0.45, ox + 0.45, Y_FLOOR, 4.2, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(
                ox, 4.2, zm, zb - za - 1.2, 21.5, n_lancets=4, depth=0.45, axis="x", n_transoms=4,
                role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "limestone", block(ox - 0.45, ox + 0.45, 25.6, Y_EAVE + 0.4, za, zb)
            # Signature Viennese ornamental Triangular Side Gablet rising above every outer bay along the eave!
            for kg in range(4):
                t0, t1 = kg / 4.0, (kg + 1) / 4.0
                hw_g = 2.6 * (1.0 - t0)
                if hw_g > 0.25:
                    yield "limestone", block(ox - 0.32, ox + 0.32, Y_EAVE + t0 * 5.2, Y_EAVE + t1 * 5.2 + 0.15, zm - hw_g, zm + hw_g)

            # **COLOSSAL 68-DEGREE POLYCHROME GLAZED-TILE CHEVRON MOSAIC ROOF (`y = 28.4..59.5 m`)**!
            # 10 courses up the slope × 4 tiles per bay = blazing geometric diamond-chevron mosaic in emerald green, gold, red & blue!
            n_up = 10
            n_along = 4
            for ju in range(n_up):
                t0, t1 = ju / n_up, (ju + 1) / n_up
                xa = sx * (AISLE_X + 0.7) * (1.0 - t0)
                xb = sx * (AISLE_X + 0.7) * (1.0 - t1)
                ya = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE)
                yb = Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                for ja in range(n_along):
                    z0_t = za + ja * (zb - za) / n_along
                    z1_t = za + (ja + 1) * (zb - za) / n_along
                    # Bold Viennese chevron zigzag pattern across the giant roof slope!
                    g_idx = ib * n_along + ja
                    diag = (ju + (g_idx % 4 if (g_idx // 4) % 2 == 0 else 3 - (g_idx % 4))) % 4
                    if ib == 2 and 3 <= ju <= 6 and 1 <= ja <= 2:
                        # Gilded Habsburg Double-Headed Eagle Imperial Crest gleaming at the center of the roof!
                        tile_role = "gold"
                    elif diag == 0:
                        tile_role = "copper"       # Vivid Viennese Emerald Glazed Tile
                    elif diag == 1:
                        tile_role = "glass_gold"   # Warm Golden-Yellow Glazed Tile
                    elif diag == 2:
                        tile_role = "terracotta"   # Deep Crimson-Terracotta Glazed Tile
                    else:
                        tile_role = "slate"        # Dark Slate-Blue Diamond Outline Tile
                    yield tile_role, hexa(
                        (xa, ya, z0_t), (xb, yb, z0_t), (xa, ya + 0.34, z0_t), (xb, yb + 0.34, z0_t),
                        (xa, ya, z1_t), (xb, yb, z1_t), (xa, ya + 0.34, z1_t), (xb, yb + 0.34, z1_t),
                    )
        # Massive multi-storey oak attic roof trusses spanning 24.4 m inside the giant 31 m-tall Viennese roof void!
        for y_tb in (Y_EAVE + 0.6, Y_EAVE + 9.5, Y_EAVE + 18.5):
            frac = (y_tb - Y_EAVE) / (Y_RIDGE - Y_EAVE)
            hw_tb = max(1.2, (AISLE_X - 0.5) * (1.0 - frac))
            yield "timber", block(-hw_tb, hw_tb, y_tb, y_tb + 0.42, zm - 0.18, zm + 0.18)
        yield "timber", block(-0.22, 0.22, Y_EAVE + 0.8, Y_RIDGE - 0.6, zm - 0.22, zm + 0.22)

    # Golden Habsburg Roof Ridge Cresting + East Polygonal Choir Closing Wall (`z = +12.0`)
    yield "gold", block(-0.18, 0.18, Y_RIDGE, Y_RIDGE + 1.4, -18.0, 12.0)
    ze = BAY_ZS[-1]
    yield "limestone", block(-AISLE_X, AISLE_X, Y_FLOOR, Y_EAVE, ze - 0.5, ze + 0.6)
    yield from gothic_lancet_window(0.0, 5.5, ze + 0.1, 7.6, 18.0, n_lancets=5, depth=0.45, axis="z", n_transoms=4, role_tracery="carving", glass_roles=("glass_gold", "glass_red", "glass_blue"))
    # East Giant Roof Gable closing the 68-degree tiled roof cleanly at z = +12.0!
    for k in range(10):
        t0, t1 = k / 10.0, (k + 1) / 10.0
        hw = (AISLE_X + 0.4) * (1.0 - t0)
        if hw > 0.35:
            yield "limestone", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.25, ze - 0.5, ze + 0.6)
    # Gilded High Altar inside the East Choir
    yield "gold", block(-2.8, 2.8, Y_FLOOR + 0.14, Y_FLOOR + 6.8, ze - 2.6, ze - 1.2)

    # ROMANESQUE WEST FRONT: GIANT'S DOORWAY (`Riesentor`, z = -18.0) & TWIN OCTAGONAL HEATHEN TOWERS (`Heidenturme`, 64 m)!
    zw = BAY_ZS[0]
    yield "limestone", block(-AISLE_X, AISLE_X, Y_FLOOR, Y_EAVE, zw - 1.2, zw + 0.2)
    # West Giant Roof Gable closing the 68-degree roof cleanly at z = -18.0!
    for k in range(10):
        t0, t1 = k / 10.0, (k + 1) / 10.0
        hw = (AISLE_X + 0.4) * (1.0 - t0)
        if hw > 0.35:
            yield "limestone", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.25, zw - 1.2, zw + 0.2)
    # Deeply Splayed Romanesque Giant's Doorway (`Riesentor`)!
    yield "oak", block(-2.4, 2.4, Y_FLOOR, 8.6, zw - 1.3, zw - 0.6)
    for step in range(4):
        w_r = 5.4 + step * 0.72
        zs = zw - 1.25 - step * 0.38
        pts_rt = [(-0.5 * w_r * cos(pi * j / 8.0), 8.2 + 0.5 * w_r * sin(pi * j / 8.0), zs) for j in range(9)]
        yield from rib_chain(pts_rt, 0.38, 0.44, "carving" if step % 2 == 0 else "limestone", ref_normal=(0, 0, -1))
    # Twin Romanesque Octagonal-Spired Heathen Towers (`Heidenturme`, x = ±8.8, z = -20.6, rising to 64 m)!
    for sx in (-1.0, 1.0):
        hx, hz = sx * 8.8, -20.6
        yield "limestone", block(hx - 2.8, hx + 2.8, Y_FLOOR, 36.0, hz - 2.8, hz + 2.8)
        yield "travertine", frustum(3.0, 2.7, 36.0, 49.0, hx, hz, sections=8, phase=pi / 8.0)
        yield "carving", frustum(2.8, 0.14, 49.0, 63.5, hx, hz, sections=8, phase=pi / 8.0)
        yield "gold", cylinder(0.09, 63.2, 65.5, hx, hz, sections=6)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of St. Stephen's Cathedral, Vienna."""
    yield from _steffl_south_tower_136m()
    yield from _unfinished_north_tower_adlerturm()
    yield from _hall_church_chevron_roof_and_west_front()
