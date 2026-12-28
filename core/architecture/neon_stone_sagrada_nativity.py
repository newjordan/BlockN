"""Sagrada Familia Nativity Facade, Four Parabolic Bell Towers & Stone-Forest Nave (Gaudi, Barcelona).

Y-up, metres. Oriented with the iconic 4-tower Nativity Transept Facade facing +X (East).
Features four perforated parabolic-tapering Montjuic sandstone bell towers (54-59 m tall)
with rhythmic horizontal acoustic louver slots, interior helical stone staircases and
polychrome Venetian trencadis mosaic pinnacles, three deeply recessed steep-gabled Gothic
portals (Hope, Charity, Faith) crowned by the emerald Cypress Tree of Life, and behind
the facade, Gaudi's revolutionary branching stone-tree columns carrying starred hyperbolic
vaults with gilded oculus sunbursts.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    dome_course_block,
    hex_solid,
    pointed_voussoir_arch,
    ring_wedge,
)


def _parabolic_bell_tower(cx, cz, y_base, h_tot, r_base, mosaic_a, mosaic_b):
    """Yield watertight Gaudi perforated parabolic sandstone bell tower with internal spiral stair & mosaic pinnacle!"""
    # 1. Square-to-Octagonal Sculpted Sandstone Plinth Transition (y = y_base..y_base+10)
    y_trans = y_base + 10.0
    for c in range(5):
        ya = y_base + c * 2.0
        yb = ya + 2.0
        hw = r_base * (1.06 - 0.03 * c)
        for k in range(8):
            a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
            yield 'sandstone_warm' if (c + k) % 2 == 0 else 'sandstone', ring_wedge(
                hw - 0.72, hw, ya, yb, a0, a1, cx=cx, cz=cz
            )

    # 2. Iconic Perforated Parabolic-Tapering Sandstone Bell Shaft (y_trans .. y_base + h_tot - 9.0)!
    # Built from 14 vertical parabolic sandstone fins pierced by 34 horizontal acoustic louver rings!
    y_shaft1 = y_base + h_tot - 9.0
    h_sh = y_shaft1 - y_trans
    n_rings = 38
    n_fins = 14
    da = tau / n_fins
    for ir in range(n_rings):
        f0, f1 = ir / n_rings, (ir + 1) / n_rings
        ya = y_trans + f0 * h_sh
        yb = y_trans + f1 * h_sh
        # Authentic Gaudi parabolic catenary taper: gentle near base, steeper curve toward pinnacle!
        r0 = r_base * (1.0 - 0.44 * (f0 ** 1.45))
        r1 = r_base * (1.0 - 0.44 * (f1 ** 1.45))
        ri0 = max(0.65, r0 - 0.65)
        ri1 = max(0.65, r1 - 0.65)
        for k in range(n_fins):
            a0 = k * da
            # On alternating rings leave open acoustic louver slots between vertical fins!
            if ir % 2 == 0:
                a_end = a0 + 0.48 * da  # vertical structural sandstone fin pier
                role = 'sandstone_light' if (ir + k) % 3 == 0 else 'sandstone'
            else:
                a_end = a0 + da         # continuous horizontal acoustic louver collar!
                role = 'sandstone_dark' if k % 2 == 0 else 'sandstone_warm'
            yield role, dome_course_block(cx, 0.0, cz, ri0, ya, r0, ya, ri1, yb, r1, yb, a0, a_end)

        # Interior Helical Stone Spiral Staircase winding upward inside the hollow bell tower!
        ang_st = ir * 0.48
        yield 'sandstone_light', ring_wedge(0.35, max(0.55, ri0 - 0.06), ya, ya + 0.36, ang_st, ang_st + 0.55, cx=cx, cz=cz)
    # Central hollow spiral stair newel core
    yield 'sandstone_dark', cylinder_y(0.38, y_base, y_shaft1, cx, cz, sections=8)

    # 3. POLYCHROME VENETIAN-GLASS `TRENCADIS` MOSAIC PINNACLE CROWN (y_shaft1 .. y_base + h_tot)!
    r_pin = r_base * 0.56
    # Sloped triangular lantern collar + starburst finial sphere + 4-way Venetian glass cross!
    for s in range(6):
        f0, f1 = s / 6.0, (s + 1) / 6.0
        ya = y_shaft1 + 5.8 * f0
        yb = y_shaft1 + 5.8 * f1
        r0 = r_pin * (1.0 - 0.72 * f0)
        r1 = r_pin * (1.0 - 0.72 * f1)
        for k in range(6):
            a0, a1 = k * (tau / 6.0), (k + 1) * (tau / 6.0)
            role = mosaic_a if (s + k) % 2 == 0 else mosaic_b
            yield role, dome_course_block(cx, 0.0, cz, max(0.15, r0 - 0.35), ya, r0, ya,
                                          max(0.15, r1 - 0.35), yb, r1, yb, a0, a1)
    # Crowning Venetian-mosaic Bishop's Mitre / Starburst Orb & Gold Cross!
    y_orb = y_shaft1 + 5.8
    yield 'gold_mosaic', cylinder_y(0.92, y_orb, y_orb + 1.45, cx, cz, sections=10, r_top=0.72)
    yield mosaic_a, block(cx - 1.15, cx + 1.15, y_orb + 0.55, y_orb + 1.15, cz - 0.25, cz + 0.25)
    yield mosaic_b, block(cx - 0.25, cx + 0.25, y_orb + 0.55, y_orb + 1.15, cz - 1.15, cz + 1.15)
    yield 'gold_mosaic', cylinder_y(0.28, y_orb + 1.45, y_orb + 3.25, cx, cz, sections=8, r_top=0.06)


def nativity_facade_and_four_towers():
    """Four soaring perforated parabolic bell towers, 3 steep-gabled Nativity portals & Cypress Tree of Life!"""
    # Barcelona temple plaza plinth
    yield 'plaza', block(-38.0, 22.0, -1.2, 0.0, -28.0, 28.0)

    # 1. FOUR ICONIC NATIVITY BELL TOWERS aligned along the East Transept Facade (x = 4.2)!
    # Outer towers (St. Matthias & St. Barnabas, z = +-15.8, h = 54 m) + taller Inner towers (St. Jude & St. Simon, z = +-6.0, h = 59 m)!
    tower_specs = [
        (-15.8, 54.0, 3.05, 'mosaic_emerald', 'gold_mosaic'),
        (-6.0, 59.0, 3.25, 'mosaic_crimson', 'gold_mosaic'),
        (6.0, 59.0, 3.25, 'mosaic_cobalt', 'gold_mosaic'),
        (15.8, 54.0, 3.05, 'mosaic_emerald', 'mosaic_crimson'),
    ]
    for tz, th, tr, ma, mb in tower_specs:
        yield from _parabolic_bell_tower(4.2, tz, 0.0, th, tr, ma, mb)

    # 2. THREE DEEPLY RECESSED STEEP-GABLED NEO-GOTHIC NATIVITY PORTALS (Charity z=0, Hope z=-10.8, Faith z=+10.8)!
    portal_specs = [
        (0.0, 3.6, 12.0, 28.0),      # Central Portal of Charity (largest, crowned by Cypress Tree!)
        (-10.8, 2.5, 9.2, 22.5),     # Left Portal of Hope
        (10.8, 2.5, 9.2, 22.5),      # Right Portal of Faith
    ]
    # Connecting sculpted sandstone facade masonry wall behind the 3 portals (x = 1.5..4.5, y = 0..22)
    for pz, hw_door, h_arch, h_gable in portal_specs:
        # Deeply splayed sandstone portal jambs & flanking sculpted columns
        for sz in (-1, 1):
            jz = pz + sz * (hw_door + 0.55)
            yield 'sandstone_warm', block(2.0, 6.4, 0.0, h_arch, jz - 0.75, jz + 0.75)
            yield 'sandstone_light', cylinder_y(0.45, 0.0, h_arch - 0.5, 6.2, jz, sections=10)
        # Tall pointed Neo-Gothic portal arch framing the entrance!
        for v_i, (_, m) in enumerate(pointed_voussoir_arch(5.2, h_arch - 2.2, pz, hw_door, 3.8, 0.85, 2.8, 5, axis='x')):
            yield 'sandstone_light' if v_i % 2 == 0 else 'sandstone_warm', m
        # Towering Steep Triangular Gaudí Sculptural Gable Spire (`Pinaculo`) rising to h_gable!
        n_gb = 12
        y_gb0 = h_arch + 1.2
        for g in range(n_gb):
            f0, f1 = g / n_gb, (g + 1) / n_gb
            ya = y_gb0 + (h_gable - y_gb0) * f0
            yb = y_gb0 + (h_gable - y_gb0) * f1
            hw_g = (hw_door + 1.4) * (1.0 - 0.90 * f0)
            # Solid richly sculpted organic sandstone gable courses + vertical crocket ridges!
            yield 'sandstone_light' if g % 2 == 0 else 'sandstone_warm', block(
                4.2, 6.2, ya, yb, pz - hw_g, pz + hw_g
            )
            # Crocket spikes projecting along both steep gable slopes
            for sz in (-1, 1):
                yield 'sandstone_dark', block(5.4, 6.7, ya, yb, pz + sz * hw_g - 0.25, pz + sz * hw_g + 0.25)

    # Central Iconic GREEN CERAMIC CYPRESS TREE OF LIFE & CRIMSON TAU CROSS crowning the Charity Gable (z=0, y=28..36.5)!
    yield 'cypress_green', cylinder_y(1.85, 27.6, 30.8, 5.2, 0.0, sections=12, r_top=1.45)
    yield 'cypress_green', cylinder_y(1.45, 30.8, 33.6, 5.2, 0.0, sections=12, r_top=0.82)
    yield 'cypress_green', cylinder_y(0.82, 33.6, 35.6, 5.2, 0.0, sections=12, r_top=0.18)
    # Crimson & Gold Tau Cross crowning the Cypress Tree!
    yield 'mosaic_crimson', block(4.95, 5.45, 35.4, 37.6, -0.25, 0.25)
    yield 'gold_mosaic', block(4.95, 5.45, 36.8, 37.5, -1.25, 1.25)

    # High Stone Footbridge connecting the two Central Bell Towers at y = 32.5 m!
    yield 'sandstone_light', block(3.2, 5.2, 31.8, 33.4, -3.6, 3.6)


def stone_forest_nave_and_vaults():
    """Gaudi's revolutionary branching stone-tree nave columns, hyperbolic starred vaults & stained-glass walls!"""
    # Nave interior behind Nativity Facade: x in [-26.0, +1.5], z in [-16.0, +16.0], vault height y = 26.5 m!
    # Polished stone basilica floor
    yield 'nave_floor', block(-27.0, 4.5, 0.0, 0.35, -18.0, 18.0)

    # 1. FOUR ROWS OF GAUDÍ DOUBLE-TWISTED BRANCHING TREE COLUMNS (4 x 4 = 16 monumental columns)!
    # Each tree column rises to a carved ellipsoid knot at y = 13.5 m, then splits into 4 diagonal stone branches
    # reaching upward to support the starry hyperbolic-paraboloid ceiling vaults at y = 24.5 m!
    xs_col = np.linspace(-22.5, -3.5, 4)
    zs_col = (-11.5, -4.2, 4.2, 11.5)
    y_knot = 13.5
    y_vault = 24.8

    for ix, px in enumerate(xs_col):
        for iz, pz in enumerate(zs_col):
            is_central = iz in (1, 2)
            r_col = 0.78 if is_central else 0.56
            role_col = 'porphyry_col' if is_central else 'granite_col'
            # Stepped octagonal base + tall faceted twisted stone trunk up to branching knot!
            yield 'sandstone_light', cylinder_y(r_col * 1.35, 0.35, 1.45, float(px), pz, sections=8)
            for seg in range(5):
                ya = 1.45 + seg * ((y_knot - 1.45) / 5.0)
                yb = ya + ((y_knot - 1.45) / 5.0)
                ra = r_col * (1.0 - 0.14 * (seg / 5.0))
                rb = r_col * (1.0 - 0.14 * ((seg + 1) / 5.0))
                yield role_col, cylinder_y(ra, ya, yb, float(px), pz, sections=10, r_top=rb)
            # Carved Ellipsoidal Stone Branching Knot Capital (`Nudo`) at y = 13.5 m!
            yield 'sandstone_light', cylinder_y(r_col * 1.38, y_knot - 0.65, y_knot + 0.85, float(px), pz, sections=12, r_top=r_col * 1.20)
            # Six Diagonal Branching Stone Limbs splaying outward from (px, y_knot, pz) up to vault canopy y_vault!
            for b_i in range(6):
                b_ang = b_i * (tau / 6.0) + pi / 6.0
                dx_b = 2.55 * cos(b_ang)
                dz_b = 2.55 * sin(b_ang)
                # Build watertight slanted branching limb as a swept hexahedron!
                cx_t = float(px) + dx_b * _V
                cz_t = pz + dz_b * _V
                rb_t = 0.30 - 0.09 * _V
                xv = cx_t + (-rb_t + 2.0 * rb_t * _U)
                zv = cz_t + (-rb_t + 2.0 * rb_t * _W)
                yv = (y_knot + 0.65) + (y_vault - y_knot - 0.65) * _V
                yield 'sandstone_warm', hex_solid(np.column_stack((xv, yv, zv)))

    # 2. STARRED HYPERBOLIC-PARABOLOID VAULTED CEILING CANOPY WITH GOLDEN OCULUS SUNBURSTS (y = 24.5..27.5 m)!
    for ix in range(len(xs_col) - 1):
        xm = 0.5 * (float(xs_col[ix]) + float(xs_col[ix + 1]))
        for iz in range(len(zs_col) - 1):
            zm = 0.5 * (zs_col[iz] + zs_col[iz + 1])
            # 8 radiating hyperbolic petal coffers converging on a gleaming golden-mosaic starburst oculus!
            for k in range(8):
                a0, a1 = k * (tau / 8.0), (k + 1) * (tau / 8.0)
                role = 'vault_light' if k % 2 == 0 else 'sandstone_light'
                yield role, dome_course_block(xm, y_vault, zm, 0.95, 1.55, 3.65, 0.0,
                                              0.95, 1.95, 3.65, 0.45, a0, a1)
            # Gleaming Venetian-gold starburst oculus medallion at the apex of every hyperbolic vault bay!
            yield 'gold_mosaic', ring_wedge(0.45, 1.05, y_vault + 1.45, y_vault + 2.05, 0.0, 0.5 * tau - 0.1, cx=xm, cz=zm)
            yield 'gold_mosaic', ring_wedge(0.45, 1.05, y_vault + 1.45, y_vault + 2.05, 0.5 * tau - 0.1, tau, cx=xm, cz=zm)

    # Outer Basilica North & South Stained-Glass Clerestory Walls + West Choir Arch Wall (x = -26.5)!
    for side_z in (-1, 1):
        wz = side_z * 17.5
        for ix in range(6):
            xa = -26.5 + ix * 4.6
            xm = xa + 2.3
            # Sculpted exterior Gothic buttress pier + tall jewel-toned stained glass bay!
            yield 'sandstone_warm', block(xa - 0.55, xa + 0.55, 0.0, y_vault + 3.5, wz - 0.95, wz + 0.95)
            yield 'sandstone_light', cylinder_y(0.48, y_vault + 3.5, y_vault + 7.2, xa, wz, sections=6, r_top=0.10)
            yield 'sandstone', block(xa + 0.55, xa + 4.05, 0.0, 5.2, wz - 0.55, wz + 0.55)
            # Vibrant Gaudi Sunrise/Sunset Stained-Glass Clerestory Lancet Window with stone tracery mullions!
            glass_role = 'glass_warm' if side_z > 0 else 'glass_cool'
            yield glass_role, block(xa + 0.75, xa + 3.85, 5.2, 22.8, wz - 0.18, wz + 0.18)
            yield 'sandstone_light', block(xm - 0.14, xm + 0.14, 5.2, 22.8, wz - 0.32, wz + 0.32)
            for ty_m in (10.5, 16.5):
                yield 'sandstone_light', block(xa + 0.55, xa + 4.05, ty_m - 0.16, ty_m + 0.16, wz - 0.32, wz + 0.32)
            yield 'sandstone_light', block(xa + 0.45, xa + 4.15, 22.8, y_vault + 2.8, wz - 0.65, wz + 0.65)
    # Exterior Roof Slopes capping the Basilica Nave Vaults
    yield 'roof_stone', block(-27.0, 1.8, y_vault + 2.2, y_vault + 3.2, -17.8, 17.8)


def members():
    """Yield watertight (role, Trimesh) Montjuic sandstone, porphyry & mosaic members of Sagrada Familia."""
    yield from nativity_facade_and_four_towers()
    yield from stone_forest_nave_and_vaults()
