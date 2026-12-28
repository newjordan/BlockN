"""Notre-Dame de Paris — Harmonic Twin-Tower West Facade, Gallery of Kings, Rose & Vaulted Nave (1163-1250).

Iconic French Early-to-High Gothic western mass and vaulted nave:
  - Three deeply splayed concentric-archivolt sculptural portals (Virgin,
    Last Judgment, St. Anne) with central trumeaux and crimson-ironwork doors.
  - Continuous 28-statue Gallery of Kings (Galerie des Rois) with trefoil
    tabernacles across the entire 41 m west front.
  - Monumental West Rose Window (r = 4.9 m) flanked by deep twin-lancet
    tower windows, crowned by the delicate openwork Grande Galerie colonnette
    screen and Chimeras balustrade.
  - Twin flat-topped 68.5 m square bell towers with paired louvered lancet
    belfries and the great bronze Bourdon bell inside the South Tower.
  - Double-aisled vaulted nave with cylindrical piers, vaulted Tribune gallery,
    high clerestory, sweeping flying buttresses, La Forêt oak roof trusses,
    and Viollet-le-Duc's crossing flèche spire.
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
    quadripartite_vault,
    rib_chain,
    rose_window,
    strut,
)

# Primary dimensions (metres, Y-up; West facade at z = -18.0 facing -Z; nave extends to z = +18.0)
Z_FAC = -18.0
Z_TOWER_BACK = -6.0
NAVE_ZS = (-6.0, 0.0, 6.0, 12.0, 18.0)
HALF_N = 6.6        # Central nave half-width (13.2 m)
AISLE1_X = 12.8     # Inner aisle pier line
AISLE2_X = 19.2     # Outer aisle wall & west facade outer limit (38.4 m wide)
TOWER_CX = 13.0     # Twin tower centers at x = ±13.0 (12.4 m square towers!)
TOWER_HW = 6.2

Y_FLOOR = 0.8
Y_PORTAL_TOP = 18.2
Y_KINGS_TOP = 23.2
Y_ROSE_TOP = 38.4
Y_GAL_TOP = 45.4
Y_TOWER_TOP = 68.5

Y_ARCADE = 10.6
Y_TRIB_TOP = 18.6
Y_VAULT_SPR = 25.0
Y_VAULT_CR = 33.4
Y_NAVE_EAVE = 33.8
Y_NAVE_RIDGE = 44.2


def _west_facade_and_twin_towers():
    """Three splayed portals, 28-statue Gallery of Kings, West Rose, Grande Galerie & twin 68.5m bell towers."""
    # Broad parvis limestone plinth & nave pavement
    yield "plinth", block(-AISLE2_X - 3.0, AISLE2_X + 3.0, 0.0, 0.40, Z_FAC - 6.5, NAVE_ZS[-1] + 2.5)
    yield "plinth", block(-AISLE2_X - 2.2, AISLE2_X + 2.2, 0.40, Y_FLOOR, Z_FAC - 5.2, NAVE_ZS[-1] + 1.8)
    for ix in range(12):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-18.0 + ix * 3.0, -15.0 + ix * 3.0, Y_FLOOR, Y_FLOOR + 0.12, -16.0 + iz * 2.8, -13.2 + iz * 2.8)

    # =========================================================================
    # 1. FOUR MASSIVE VERTICAL STEPPED FACADE BUTTRESSES (x = -19.2, -6.8, +6.8, +19.2)
    # =========================================================================
    for bx in (-19.2, -6.8, 6.8, 19.2):
        # Stepped buttress shaft rising from ground to Grande Galerie (45.4 m)
        for y0, y1, proj in ((Y_FLOOR, Y_PORTAL_TOP, 3.0), (Y_PORTAL_TOP, Y_ROSE_TOP, 2.3), (Y_ROSE_TOP, Y_GAL_TOP, 1.7)):
            yield "buttress", block(bx - 1.35, bx + 1.35, y0, y1, Z_FAC - proj, Z_FAC + 1.2)
            yield "carving", block(bx - 1.48, bx + 1.48, y1 - 0.35, y1 + 0.15, Z_FAC - proj - 0.18, Z_FAC + 1.2)
        # Sculpted Gothic niche canopy & statue on each facade buttress (y = 8..15 m)
        yield "carving", frustum(0.75, 0.20, 14.5, 16.8, bx, Z_FAC - 3.25, sections=6)
        yield "marble_white", cylinder(0.38, 9.2, 13.8, bx, Z_FAC - 3.20, sections=8)

    # =========================================================================
    # 2. THREE DEEPLY SPLAYED SCULPTURAL PORTALS (y = 0.8 to 18.2 m)
    # =========================================================================
    portal_specs = [
        (-13.0, 9.2, 14.2, True),   # Left: Portal of the Virgin (with signature triangular gable!)
        (0.0, 10.6, 15.8, False),   # Center: Portal of the Last Judgment (tallest)
        (13.0, 9.2, 14.2, False),   # Right: Portal of St. Anne
    ]
    for px, p_span, p_top, has_gable in portal_specs:
        # Solid masonry backing spandrel wall above portal up to Gallery of Kings
        yield "ashlar", block(px - 5.8, px + 5.8, p_top - 2.5, Y_PORTAL_TOP, Z_FAC - 0.2, Z_FAC + 1.8)
        # Deeply splayed stepped jamb piers & 5 concentric receding pointed archivolts!
        for ring in range(5):
            r_span = p_span - ring * 0.95
            r_rise = 5.6 - ring * 0.45
            z_ring = Z_FAC - 2.4 + ring * 0.62
            y_spr = p_top - r_rise - 1.6
            # Jamb walls flanking doorway
            j_x0 = px - r_span * 0.5
            j_x1 = px + r_span * 0.5
            yield "limestone", block(j_x0 - 0.55, j_x0 + 0.15, Y_FLOOR, y_spr + 0.2, z_ring - 0.32, z_ring + 0.32)
            yield "limestone", block(j_x1 - 0.15, j_x1 + 0.55, Y_FLOOR, y_spr + 0.2, z_ring - 0.32, z_ring + 0.32)
            # Jamb statue column on each splay step
            if ring < 4:
                yield "marble_white", cylinder(0.22, Y_FLOOR + 2.2, y_spr - 0.3, j_x0 - 0.10, z_ring, sections=8)
                yield "marble_white", cylinder(0.22, Y_FLOOR + 2.2, y_spr - 0.3, j_x1 + 0.10, z_ring, sections=8)
            # Stepped pointed archivolt ring
            arc = pointed_arch_points(r_span, r_rise, n_half=8)
            yield from rib_chain(
                [(px + u, y_spr + y, z_ring) for u, y in arc],
                0.52,
                0.66,
                "carving" if ring % 2 == 0 else "limestone",
                ref_normal=(0, 0, 1),
            )
        # Carved Tympanum relief slab, central Trumeau pier & Crimson-painted double oak doors with gilt hinges!
        inner_hw = (p_span - 4 * 0.95) * 0.48
        y_lintel = p_top - 5.6 - 0.2
        yield "carving", block(px - inner_hw - 0.3, px + inner_hw + 0.3, y_lintel, y_lintel + 3.4, Z_FAC + 0.4, Z_FAC + 1.2)
        yield "shaft", cylinder(0.26, Y_FLOOR, y_lintel + 0.1, px, Z_FAC + 0.5, sections=8)
        for sd in (-1.0, 1.0):
            da = px + (0.28 if sd > 0 else -inner_hw)
            db = px + (inner_hw if sd > 0 else -0.28)
            yield "paint_red", block(da, db, Y_FLOOR, y_lintel, Z_FAC + 0.55, Z_FAC + 0.95)
            for hy in (2.2, 4.2, 6.2):
                if hy < y_lintel - 0.5:
                    yield "gold", block(da + 0.1, db - 0.1, hy, hy + 0.20, Z_FAC + 0.48, Z_FAC + 0.58)
        # Signature acute triangular gable crowning the Portal of the Virgin!
        if has_gable:
            yield from rib_chain(
                [(px - 5.2, p_top - 4.2, Z_FAC - 2.65), (px, Y_PORTAL_TOP + 0.6, Z_FAC - 2.65), (px + 5.2, p_top - 4.2, Z_FAC - 2.65)],
                0.45,
                0.55,
                "carving",
                ref_normal=(0, 0, 1),
            )

    # =========================================================================
    # 3. GALLERY OF KINGS (Galerie des Rois — 28 tabernacle niches & statues, y = 18.2..23.2)
    # =========================================================================
    yield "carving", block(-AISLE2_X - 1.5, AISLE2_X + 1.5, Y_PORTAL_TOP - 0.35, Y_PORTAL_TOP + 0.30, Z_FAC - 3.3, Z_FAC + 1.2)
    yield "ashlar", block(-AISLE2_X - 1.2, AISLE2_X + 1.2, Y_PORTAL_TOP + 0.3, Y_KINGS_TOP, Z_FAC - 1.8, Z_FAC + 1.2)
    n_kings = 28
    dx_k = (2.0 * AISLE2_X + 1.2) / n_kings
    for k in range(n_kings):
        kx = -AISLE2_X - 0.6 + (k + 0.5) * dx_k
        # Dividing Gothic tabernacle colonnette
        yield "shaft", cylinder(0.11, Y_PORTAL_TOP + 0.3, Y_KINGS_TOP - 1.1, kx - 0.5 * dx_k, Z_FAC - 2.45, sections=6)
        # Sculpted King of Judah statue + gilt crown
        yield "marble_white", cylinder(0.28, Y_PORTAL_TOP + 0.55, Y_KINGS_TOP - 1.35, kx, Z_FAC - 2.25, sections=8)
        yield "gold", frustum(0.30, 0.24, Y_KINGS_TOP - 1.40, Y_KINGS_TOP - 1.05, kx, Z_FAC - 2.25, sections=6)
        # Miniature pointed tabernacle gablet over each king
        arc = pointed_arch_points(dx_k * 0.92, 0.72, n_half=3)
        yield from rib_chain([(kx + u, Y_KINGS_TOP - 1.15 + y, Z_FAC - 2.48) for u, y in arc], 0.14, 0.26, "carving", ref_normal=(0, 0, 1))
    yield "carving", block(-AISLE2_X - 1.5, AISLE2_X + 1.5, Y_KINGS_TOP - 0.25, Y_KINGS_TOP + 0.45, Z_FAC - 3.1, Z_FAC + 1.2)

    # =========================================================================
    # 4. ROSE WINDOW STOREY (y = 23.2 to 38.4 m)
    # =========================================================================
    # Central Bay: Monumental Notre-Dame West Rose Window (r = 4.9 m centered at y = 30.8)!
    rose_r = 4.9
    rose_cy = 30.8
    # Masonry surround frame around the circular rose
    for k in range(28):
        a0, a1 = k * tau / 28.0, (k + 1) * tau / 28.0
        x0, y0 = rose_r * cos(a0), rose_cy + rose_r * sin(a0)
        x1, y1 = rose_r * cos(a1), rose_cy + rose_r * sin(a1)
        ox0 = max(-6.0, min(6.0, (rose_r + 2.8) * cos(a0)))
        oy0 = max(Y_KINGS_TOP + 0.4, min(Y_ROSE_TOP, rose_cy + (rose_r + 2.8) * sin(a0)))
        ox1 = max(-6.0, min(6.0, (rose_r + 2.8) * cos(a1)))
        oy1 = max(Y_KINGS_TOP + 0.4, min(Y_ROSE_TOP, rose_cy + (rose_r + 2.8) * sin(a1)))
        if abs(ox0 - x0) + abs(oy0 - y0) > 0.08 and abs(ox1 - x1) + abs(oy1 - y1) > 0.08:
            yield "ashlar", hexa(
                (x0, y0, Z_FAC - 1.2), (ox0, oy0, Z_FAC - 1.2),
                (x1, y1, Z_FAC - 1.2), (ox1, oy1, Z_FAC - 1.2),
                (x0, y0, Z_FAC + 1.0), (ox0, oy0, Z_FAC + 1.0),
                (x1, y1, Z_FAC + 1.0), (ox1, oy1, Z_FAC + 1.0),
            )
    yield from rose_window(
        0.0, rose_cy, Z_FAC - 0.15, radius=rose_r, depth=0.68, axis="z", n_spokes=12,
        glass_roles=("glass_blue", "glass_red", "glass_gold", "glass_violet"),
    )
    # Virgin & Angels pedestal halo directly in front of the West Rose base
    yield "marble_white", cylinder(0.55, Y_KINGS_TOP + 0.45, Y_KINGS_TOP + 3.8, 0.0, Z_FAC - 2.35, sections=8)
    for sx in (-1.6, 1.6):
        yield "marble_white", cylinder(0.38, Y_KINGS_TOP + 0.45, Y_KINGS_TOP + 2.9, sx, Z_FAC - 2.30, sections=8)

    # Flanking Tower Bays (x = ±13.0): Deep pointed twin-lancet & oculus windows!
    for sx in (-1.0, 1.0):
        tx = sx * TOWER_CX
        yield "ashlar", block(tx - 5.4, tx - 3.6, Y_KINGS_TOP + 0.4, Y_ROSE_TOP, Z_FAC - 1.6, Z_FAC + 1.0)
        yield "ashlar", block(tx + 3.6, tx + 5.4, Y_KINGS_TOP + 0.4, Y_ROSE_TOP, Z_FAC - 1.6, Z_FAC + 1.0)
        yield "ashlar", block(tx - 3.6, tx + 3.6, Y_ROSE_TOP - 2.4, Y_ROSE_TOP, Z_FAC - 1.6, Z_FAC + 1.0)
        yield from gothic_lancet_window(
            tx, Y_KINGS_TOP + 0.6, Z_FAC - 0.3, 7.1, 12.2, n_lancets=2, depth=0.55, axis="z", n_transoms=4,
            glass_roles=("glass_blue", "glass_gold", "glass_red"),
        )
        # Deep outer tower arch frame
        arc = pointed_arch_points(8.2, 4.4, n_half=7)
        yield from rib_chain([(tx + u, Y_ROSE_TOP - 5.6 + y, Z_FAC - 1.8) for u, y in arc], 0.55, 0.72, "carving", ref_normal=(0, 0, 1))

    # =========================================================================
    # 5. GRANDE GALERIE (Openwork 36-Colonnette Screen & Chimeras Balustrade, y = 38.4..45.4)
    # =========================================================================
    yield "carving", block(-AISLE2_X - 1.5, AISLE2_X + 1.5, Y_ROSE_TOP - 0.2, Y_ROSE_TOP + 0.55, Z_FAC - 2.6, Z_FAC + 1.2)
    n_gal = 32
    dx_g = (2.0 * AISLE2_X + 1.0) / n_gal
    for k in range(n_gal + 1):
        gx = -AISLE2_X - 0.5 + k * dx_g
        # Ultra-slender openwork Gothic screen colonnettes!
        yield "shaft", cylinder(0.14, Y_ROSE_TOP + 0.5, Y_GAL_TOP - 1.8, gx, Z_FAC - 1.95, sections=8)
        yield "carving", frustum(0.16, 0.24, Y_GAL_TOP - 2.0, Y_GAL_TOP - 1.6, gx, Z_FAC - 1.95, sections=6)
        if k < n_gal:
            arc = pointed_arch_points(dx_g, 1.05, n_half=4)
            yield from rib_chain([(gx + 0.5 * dx_g + u, Y_GAL_TOP - 1.65 + y, Z_FAC - 1.95) for u, y in arc], 0.18, 0.32, "carving", ref_normal=(0, 0, 1))
    # Cornice & Chimeras Balustrade crowning the Grande Galerie
    yield "carving", block(-AISLE2_X - 1.6, AISLE2_X + 1.6, Y_GAL_TOP - 0.6, Y_GAL_TOP + 0.25, Z_FAC - 2.5, Z_FAC + 1.2)
    for k in range(17):
        bx = -AISLE2_X + k * (2.0 * AISLE2_X / 16.0)
        yield "tracery", block(bx - 0.14, bx + 0.14, Y_GAL_TOP + 0.25, Y_GAL_TOP + 1.45, Z_FAC - 2.25, Z_FAC - 1.95)
        if k % 2 == 0:
            # Projecting carved stone Chimera/Gargoyle silhouette!
            yield "carving", block(bx - 0.22, bx + 0.22, Y_GAL_TOP + 0.4, Y_GAL_TOP + 1.35, Z_FAC - 3.15, Z_FAC - 2.15)
    yield "carving", block(-AISLE2_X - 1.4, AISLE2_X + 1.4, Y_GAL_TOP + 1.42, Y_GAL_TOP + 1.68, Z_FAC - 2.35, Z_FAC - 1.85)

    # =========================================================================
    # 6. TWIN FLAT-TOPPED 68.5 m BELL TOWERS + BOURDON BELL (South Tower)!
    # =========================================================================
    tz_mid = 0.5 * (Z_FAC + Z_TOWER_BACK)  # -12.0
    for sx in (-1.0, 1.0):
        tx = sx * TOWER_CX
        # Solid lower tower side & back walls up to Y_GAL_TOP (forming the western narthex mass!)
        yield "ashlar", block(tx - TOWER_HW, tx + TOWER_HW, Y_FLOOR, Y_GAL_TOP, Z_TOWER_BACK - 0.6, Z_TOWER_BACK + 0.6)
        x_out = tx + sx * TOWER_HW
        yield "ashlar", block(x_out - 0.7, x_out + 0.7, Y_FLOOR, Y_GAL_TOP, Z_FAC, Z_TOWER_BACK)

        # Upper Belfry Tower Shafts rising from Y_GAL_TOP (45.4) to Y_TOWER_TOP (68.5 m)!
        # 4 stepped corner angle buttresses on each tower
        for cx_s in (-1.0, 1.0):
            for cz_s in (-1.0, 1.0):
                cbx = tx + cx_s * (TOWER_HW - 0.2)
                cbz = tz_mid + cz_s * (TOWER_HW - 0.2)
                yield "buttress", block(cbx - 1.25, cbx + 1.25, Y_GAL_TOP, Y_TOWER_TOP + 0.6, cbz - 1.25, cbz + 1.25)
                yield "carving", block(cbx - 1.42, cbx + 1.42, Y_TOWER_TOP - 0.5, Y_TOWER_TOP + 0.35, cbz - 1.42, cbz + 1.42)
                yield "carving", frustum(0.95, 0.22, Y_TOWER_TOP + 0.35, Y_TOWER_TOP + 2.4, cbx, cbz, sections=6)

        # All 4 faces of each bell tower: paired soaring 16.5 m louvered Gothic belfry lancets!
        for face_axis, face_pos in (("z", Z_FAC), ("z", Z_TOWER_BACK), ("x", tx - TOWER_HW), ("x", tx + TOWER_HW)):
            for side_off in (-2.25, 2.25):
                if face_axis == "z":
                    yield from gothic_lancet_window(
                        tx + side_off, Y_GAL_TOP + 1.2, face_pos, 3.3, 17.6, n_lancets=2, depth=0.65, axis="z",
                        n_transoms=8, glass_roles=("slate", "oak"),
                    )
                else:
                    yield from gothic_lancet_window(
                        face_pos, Y_GAL_TOP + 1.2, tz_mid + side_off, 3.3, 17.6, n_lancets=2, depth=0.65, axis="x",
                        n_transoms=8, glass_roles=("slate", "oak"),
                    )
            # Central mullion pier between the paired belfry lancets & top spandrel cornice
            if face_axis == "z":
                yield "buttress", block(tx - 0.65, tx + 0.65, Y_GAL_TOP, Y_TOWER_TOP, face_pos - 0.75, face_pos + 0.75)
                yield "ashlar", block(tx - TOWER_HW, tx + TOWER_HW, Y_TOWER_TOP - 4.2, Y_TOWER_TOP, face_pos - 0.65, face_pos + 0.65)
                yield "carving", block(tx - TOWER_HW - 0.4, tx + TOWER_HW + 0.4, Y_TOWER_TOP - 0.6, Y_TOWER_TOP + 0.4, face_pos - 0.95, face_pos + 0.95)
            else:
                yield "buttress", block(face_pos - 0.75, face_pos + 0.75, Y_GAL_TOP, Y_TOWER_TOP, tz_mid - 0.65, tz_mid + 0.65)
                yield "ashlar", block(face_pos - 0.65, face_pos + 0.65, Y_TOWER_TOP - 4.2, Y_TOWER_TOP, tz_mid - TOWER_HW, tz_mid + TOWER_HW)
                yield "carving", block(face_pos - 0.95, face_pos + 0.95, Y_TOWER_TOP - 0.6, Y_TOWER_TOP + 0.4, tz_mid - TOWER_HW - 0.4, tz_mid + TOWER_HW + 0.4)

        # Flat lead viewing terrace & pierced balustrade atop each iconic flat-topped Notre-Dame tower!
        yield "lead", block(tx - TOWER_HW + 0.5, tx + TOWER_HW - 0.5, Y_TOWER_TOP - 0.8, Y_TOWER_TOP - 0.3, tz_mid - TOWER_HW + 0.5, tz_mid + TOWER_HW - 0.5)

        # Great Bronze Bourdon Bell 'Emmanuel' hung in oak belfry truss inside South Tower (sx > 0)!
        if sx > 0:
            yield "oak", block(tx - 4.2, tx + 4.2, 57.5, 58.2, tz_mid - 0.45, tz_mid + 0.45)
            yield "bronze", frustum(1.95, 1.15, 53.2, 56.2, tx, tz_mid, sections=16)
            yield "bronze", frustum(1.15, 0.55, 56.2, 57.5, tx, tz_mid, sections=16)


def _double_aisle_nave_and_fleche():
    """Vaulted Early-Gothic double-aisled nave with cylindrical piers, Tribune gallery, flying buttresses & flèche."""
    # Cylindrical Early-Gothic Nave Columns, inner aisle piers, and stepped outer flying-buttress piers!
    for z in NAVE_ZS:
        for sx in (-1.0, 1.0):
            # Iconic Notre-Dame monolithic cylindrical ground-arcade pier with foliated crocket capital
            yield "limestone", frustum(0.95, 0.88, Y_FLOOR + 0.12, Y_FLOOR + 1.1, sx * HALF_N, z, sections=12)
            yield "limestone", cylinder(0.76, Y_FLOOR + 1.05, Y_ARCADE - 0.9, sx * HALF_N, z, sections=16)
            yield "carving", frustum(0.80, 1.15, Y_ARCADE - 0.95, Y_ARCADE + 0.15, sx * HALF_N, z, sections=8, phase=pi / 8.0)
            # Slender triple vaulting responds rising from the arcade abacus to high vault springing (Y_VAULT_SPR)!
            yield from clustered_pier(
                sx * (HALF_N - 0.12), z, Y_ARCADE + 0.15, Y_VAULT_SPR,
                r_core=0.26, n_shafts=3, r_shaft=0.10, shaft_phase=pi if sx > 0 else 0.0,
            )
            # Intermediate aisle pier
            yield "limestone", cylinder(0.55, Y_FLOOR + 0.12, Y_ARCADE - 0.6, sx * AISLE1_X, z, sections=12)
            yield "carving", frustum(0.60, 0.85, Y_ARCADE - 0.65, Y_ARCADE + 0.15, sx * AISLE1_X, z, sections=8)
            # Massive outer flying-buttress pier (leaping 12.6 m across BOTH aisles in one audacious Notre-Dame sweep!)
            bx = sx * (AISLE2_X + 1.2)
            yield "buttress", block(bx - 1.5, bx + 1.5, Y_FLOOR, 27.5, z - 0.78, z + 0.78)
            yield from pinnacle(bx, z, 27.5, shaft_h=2.4, spire_h=4.2, width=1.35)
            # Iconic Single-Sweep Double-Aisle Flying Buttress leaping straight across both aisles!
            for y_in, y_out, bow in ((24.8, 17.5, 2.8), (32.8, 25.5, 2.2)):
                pts = [
                    (
                        bx - sx * 1.1 + t * (sx * (HALF_N + 0.4) - (bx - sx * 1.1)),
                        y_out + t * (y_in - y_out) + bow * sin(pi * t),
                        z,
                    )
                    for t in np.linspace(0.0, 1.0, 11)
                ]
                yield from rib_chain(pts, 0.56, 0.72, "buttress", ref_normal=(0, 0, 1))

    # 4 vaulted nave bays: high vaults, Tribune gallery, tall clerestory, double aisles & lead roof!
    for ib in range(len(NAVE_ZS) - 1):
        za, zb = NAVE_ZS[ib], NAVE_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # High quadripartite ribbed stone vault spanning 13.2 m
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="rib", role_web="vault", role_boss="gold",
            n_seg=8, n_courses=5, rib_w=0.28, rib_h=0.35, web_t=0.20,
            include_transverse=(ib == 0, True), include_ridge=False,
        )
        for sx in (-1.0, 1.0):
            # Main ground arcade pointed arch
            arc = pointed_arch_points(zb - za, 3.2, n_half=7)
            yield from rib_chain([(sx * HALF_N, Y_ARCADE + y, zm + u) for u, y in arc], 0.52, 0.68, "carving", ref_normal=(1, 0, 0))
            yield "ashlar", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, Y_ARCADE + 2.8, Y_ARCADE + 3.8, za + 0.4, zb - 0.4)
            # Vaulted Tribune Gallery (y = 14.4 to 18.6) with triple arched openings!
            for kt in range(3):
                zt = za + 1.0 + kt * 2.0
                yield "shaft", cylinder(0.11, Y_ARCADE + 3.8, Y_TRIB_TOP - 1.2, sx * HALF_N, zt, sections=8)
                t_arc = pointed_arch_points(1.9, 0.95, n_half=4)
                yield from rib_chain([(sx * HALF_N, Y_TRIB_TOP - 1.2 + y, zt + 0.95 + u) for u, y in t_arc], 0.16, 0.24, "carving", ref_normal=(1, 0, 0))
            yield "carving", block(sx * HALF_N - 0.48, sx * HALF_N + 0.48, Y_TRIB_TOP - 0.15, Y_TRIB_TOP + 0.22, za + 0.35, zb - 0.35)
            # Tall Rayonnant Clerestory Window (y = 18.8 to 32.0 m!)
            yield from gothic_lancet_window(
                sx * (HALF_N + 0.20), Y_TRIB_TOP + 0.25, zm, 4.8, 12.8, n_lancets=2, depth=0.42, axis="x",
                n_transoms=5, glass_roles=("glass_blue", "glass_red", "glass_gold"),
            )
            yield "ashlar", block(sx * HALF_N - 0.35, sx * HALF_N + 0.35, 31.8, Y_NAVE_EAVE + 0.4, za + 0.4, zb - 0.4)
            # Double Side Aisle Vaults + Outer Aisle Lancet Window + Lean-to Lead Roof
            for xa_r, xb_r in ((HALF_N, AISLE1_X), (AISLE1_X, AISLE2_X)):
                xa, xb = (xa_r, xb_r) if sx > 0 else (-xb_r, -xa_r)
                yield from quadripartite_vault(
                    xa, xb, za, zb, Y_ARCADE, Y_ARCADE + 3.2,
                    role_rib="rib", role_web="vault", role_boss="carving",
                    n_seg=5, n_courses=3, rib_w=0.18, rib_h=0.22, web_t=0.14,
                    include_transverse=(ib == 0, True), include_ridge=False,
                )
            ox = sx * AISLE2_X
            yield "ashlar", block(ox - 0.35, ox + 0.35, Y_FLOOR, 3.2, za + 0.45, zb - 0.45)
            yield "ashlar", block(ox - 0.35, ox + 0.35, 13.0, Y_ARCADE + 4.4, za + 0.45, zb - 0.45)
            yield from gothic_lancet_window(
                ox, 3.2, zm, 4.4, 9.6, n_lancets=2, depth=0.36, axis="x", n_transoms=4,
                glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "lead", hexa(
                (sx * (HALF_N + 0.5), Y_TRIB_TOP + 0.2, za), (sx * (AISLE2_X + 0.4), Y_ARCADE + 4.2, za),
                (sx * (HALF_N + 0.5), Y_TRIB_TOP + 0.5, za), (sx * (AISLE2_X + 0.4), Y_ARCADE + 4.5, za),
                (sx * (HALF_N + 0.5), Y_TRIB_TOP + 0.2, zb), (sx * (AISLE2_X + 0.4), Y_ARCADE + 4.2, zb),
                (sx * (HALF_N + 0.5), Y_TRIB_TOP + 0.5, zb), (sx * (AISLE2_X + 0.4), Y_ARCADE + 4.5, zb),
            )

    # Steep Lead-Sheathed Nave Roof & 'La Forêt' Medieval Oak Timber Roof Trusses!
    for z in np.linspace(NAVE_ZS[0] + 1.0, NAVE_ZS[-1] - 1.0, 10):
        yield "timber", block(-HALF_N, HALF_N, Y_NAVE_EAVE + 0.2, Y_NAVE_EAVE + 0.52, z - 0.14, z + 0.14)
        yield "timber", block(-0.14, 0.14, Y_NAVE_EAVE + 0.5, Y_NAVE_RIDGE - 0.2, z - 0.14, z + 0.14)
        for sx in (-1.0, 1.0):
            yield from strut((sx * HALF_N, Y_NAVE_EAVE + 0.35, z), (0.0, Y_NAVE_RIDGE - 0.15, z), 0.20, 0.24, "timber")
    for sx in (-1.0, 1.0):
        for jc in range(6):
            t0, t1 = jc / 6.0, (jc + 1) / 6.0
            xa = sx * (HALF_N + 0.75) * (1.0 - t0)
            xb = sx * (HALF_N + 0.75) * (1.0 - t1)
            ya = Y_NAVE_EAVE + 0.2 + t0 * (Y_NAVE_RIDGE - Y_NAVE_EAVE - 0.2)
            yb = Y_NAVE_EAVE + 0.2 + t1 * (Y_NAVE_RIDGE - Y_NAVE_EAVE - 0.2)
            for ib in range(len(NAVE_ZS) - 1):
                za, zb = NAVE_ZS[ib], NAVE_ZS[ib + 1]
                yield "lead", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.24, za), (xb, yb + 0.24, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.24, zb), (xb, yb + 0.24, zb),
                )

    # Viollet-le-Duc's Iconic Crossing Flèche Spire rising to 85 m behind the twin towers (z = +15.0)!
    fz = 15.0
    yield "lead", frustum(2.35, 2.15, Y_NAVE_RIDGE - 2.5, Y_NAVE_RIDGE + 4.5, 0.0, fz, sections=8, phase=pi / 8.0)
    # Two-tier open Gothic belfry lantern with Apostle statue buttresses!
    for y0, y1, rl in ((Y_NAVE_RIDGE + 4.5, Y_NAVE_RIDGE + 11.2, 1.85), (Y_NAVE_RIDGE + 11.2, Y_NAVE_RIDGE + 16.5, 1.40)):
        for k in range(8):
            a = k * tau / 8.0 + pi / 8.0
            yield "lead", cylinder(0.14, y0, y1, rl * cos(a), fz + rl * sin(a), sections=8)
            yield "gold", frustum(0.24, 0.06, y1 - 0.2, y1 + 1.4, (rl + 0.25) * cos(a), fz + (rl + 0.25) * sin(a), sections=6)
        yield "gold", frustum(rl + 0.25, rl + 0.15, y1 - 0.2, y1 + 0.25, 0.0, fz, sections=8, phase=pi / 8.0)
    # Soaring crocketed lead needle spire & golden rooster cross finial (y = 60.7 to 85.5 m!)
    sp0, sp1 = Y_NAVE_RIDGE + 16.5, 82.8
    yield "lead", frustum(1.32, 0.08, sp0, sp1, 0.0, fz, sections=8, phase=pi / 8.0)
    for ci in range(10):
        t = (ci + 0.5) / 10.5
        cy = sp0 + 0.5 + t * (sp1 - sp0 - 1.0)
        cr = 1.32 * (1 - t) + 0.08 * t
        for k in range(8):
            a = k * tau / 8.0 + pi / 8.0
            yield "gold", block((cr + 0.10) * cos(a) - 0.10, (cr + 0.10) * cos(a) + 0.10, cy - 0.10, cy + 0.14, fz + (cr + 0.10) * sin(a) - 0.10, fz + (cr + 0.10) * sin(a) + 0.10)
    yield "gold", cylinder(0.10, sp1 - 0.1, sp1 + 3.0, 0.0, fz, sections=8)
    yield "gold", block(-0.95, 0.95, sp1 + 1.65, sp1 + 1.90, fz - 0.09, fz + 0.09)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Notre-Dame de Paris."""
    yield from _west_facade_and_twin_towers()
    yield from _double_aisle_nave_and_fleche()
