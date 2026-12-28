"""Chartres High Gothic Flying-Buttress Cathedral Choir & Wheel-Spoke Flyers (Ile-de-France, 1194-1220 CE).

Y-up, metres. Longitudinal choir axis along X (crossing at -X toward semicircular
radiating chevet apse at +X). Features Chartres pilier cantonne compound piers,
three-story Gothic elevation (arcade + triforium + lancet/rose clerestory),
true quadripartite pointed diagonal rib vaults, double-tier Chartres wheel-spoke
flying buttresses weighted by stone pinnacles, radiating apse chapels, and steep
verdigris-copper roof.
"""
from math import atan2, cos, pi, sin, sqrt, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
    mirror_parts,
    pointed_voussoir_arch,
    ring_wedge,
    rotate_y,
    voussoir_arch,
)

NAVE_HALF = 8.2       # 16.4 m central choir span
AISLE_OUTER = 17.6    # ambulatory / double side aisle outer wall
BUTTRESS_Z = 21.6     # colossal outer flying-buttress pier line
BAY_LEN = 7.4
N_BAYS = 5
CHOIR_X0 = -24.0
APSE_CX = CHOIR_X0 + N_BAYS * BAY_LEN  # +13.0 m
ARCADE_TOP_Y = 14.2
TRIFORIUM_TOP_Y = 19.2
VAULT_SPRING_Y = 24.4
VAULT_CROWN_Y = 35.6
ROOF_RIDGE_Y = 48.2


def _pilier_cantonne(x, z, y0, y1, r=0.82):
    """Chartres pilier cantonne: central stone cylinder flanked by 4 engaged Gothic colonnette shafts."""
    # Molded octagonal plinth base
    yield 'limestone_dark', cylinder_y(r * 1.48, y0, y0 + 0.75, x, z, sections=8)
    yield 'limestone_light', cylinder_y(r * 1.28, y0 + 0.75, y0 + 1.25, x, z, sections=12, r_top=r * 1.08)
    # Central drum pier
    yield 'limestone', cylinder_y(r, y0 + 1.25, y1 - 0.85, x, z, sections=16)
    # Four engaged Gothic colonnettes on cardinal axes (continuing upward as vault respond shafts!)
    for ang in (0.0, 0.5 * pi, pi, 1.5 * pi):
        cx, cz = x + r * 0.96 * cos(ang), z + r * 0.96 * sin(ang)
        yield 'limestone_light', cylinder_y(r * 0.30, y0 + 1.15, y1 - 0.75, cx, cz, sections=10)
    # Foliate Gothic crocket capital ring + molded abacus
    yield 'carving', cylinder_y(r * 1.08, y1 - 0.85, y1 - 0.25, x, z, sections=12, r_top=r * 1.45)
    yield 'limestone_light', block(x - r * 1.45, x + r * 1.45, y1 - 0.25, y1, z - r * 1.45, z + r * 1.45)


def _diagonal_rib_segment(p0, p1, y_spring, y_crown, w=0.42, h=0.58, n=12, role='vault_rib'):
    """Curved pointed Gothic stone vault rib arching smoothly from 2D pier point p0 to crown point p1."""
    # Parameterize arch curve from (x0, y_spring, z0) rising to apex (x1, y_crown, z1)
    x0, z0 = p0
    x1, z1 = p1
    dx, dz = x1 - x0, z1 - z0
    length = max(1e-6, sqrt(dx * dx + dz * dz))
    # Perpendicular horizontal normal for rib width
    nx, nz = -dz / length, dx / length
    for k in range(n):
        t0, t1 = k / n, (k + 1) / n
        # Pointed Gothic circular/parabolic arch curve rising steeply at springing
        y0 = y_spring + (y_crown - y_spring) * sin(0.5 * pi * t0) ** 0.84
        y1 = y_spring + (y_crown - y_spring) * sin(0.5 * pi * t1) ** 0.84
        xa, za = x0 + t0 * dx, z0 + t0 * dz
        xb, zb = x0 + t1 * dx, z0 + t1 * dz
        # Build watertight hexahedral stone voussoir rib segment along the curve
        xc = xa + (xb - xa) * _U
        zc = za + (zb - za) * _U
        yc = y0 + (y1 - y0) * _U
        vx = xc + nx * (-0.5 * w + w * _W)
        vy = yc + h * _V
        vz = zc + nz * (-0.5 * w + w * _W)
        yield role, hex_solid(np.column_stack((vx, vy, vz)))


def wheel_spoke_flying_buttress(x, *, side=1):
    """Authentic Chartres double-tier wheel-spoke flying buttress leaping across the side aisle!

    side = +1 places the buttress on +Z; side = -1 mirrors it cleanly onto -Z.
    """
    def canonical_pos_z():
        # 1. Colossal Stepped Exterior Buttress Pier at z = BUTTRESS_Z..BUTTRESS_Z + 4.4 (y = 0..33.8 m)
        z_in = BUTTRESS_Z
        z_out = BUTTRESS_Z + 4.4
        bw = 1.15  # 2.3 m thick pier along X
        # Stepped exterior weather-moldings (glacis) at aisle roof & upper flyer levels
        for c in range(16):
            ya = c * 2.10
            yb = ya + 2.10
            z_ext = z_out if c < 7 else (z_out - 0.85 if c < 12 else z_out - 1.65)
            yield 'limestone' if c % 2 == 0 else 'limestone_warm', block(-bw, bw, ya, yb, z_in, z_ext)
            if c in (6, 11):
                yield 'limestone_light', block(-bw - 0.18, bw + 0.18, yb - 0.28, yb + 0.12, z_in - 0.15, z_ext + 0.35)
        # Intermediate outer aisle buttress pier at z = AISLE_OUTER..AISLE_OUTER + 1.8 (y = 0..17.5 m)
        yield 'limestone', block(-0.85, 0.85, 0.0, 17.5, AISLE_OUTER - 0.2, AISLE_OUTER + 1.6)
        yield 'limestone_light', block(-0.98, 0.98, 17.2, 17.75, AISLE_OUTER - 0.35, AISLE_OUTER + 1.8)

        # Tall Crocketed Gothic Stone Pinnacle weighting down the outer buttress pier (y = 33.6..42.4 m)!
        yp = 33.6
        zc_p = z_in + 1.35
        yield 'limestone_light', block(-1.25, 1.25, yp, yp + 0.65, zc_p - 1.45, zc_p + 1.45)
        yield 'limestone', block(-0.95, 0.95, yp + 0.65, yp + 3.8, zc_p - 0.95, zc_p + 0.95)
        # Tapering crocketed stone spirelet & finial
        yield 'limestone_light', cylinder_y(1.08, yp + 3.8, yp + 8.6, 0.0, zc_p, sections=4, r_top=0.12)
        for dy_c in (4.8, 6.0, 7.2):
            rc = 1.0 - 0.22 * (dy_c - 4.0)
            yield 'carving', block(-rc, rc, yp + dy_c, yp + dy_c + 0.35, zc_p - rc, zc_p + rc)

        # 2. DOUBLE-TIER ARCHED STONE FLYERS leaping from outer buttress (z = BUTTRESS_Z) to clerestory pier (z = NAVE_HALF + 0.7)!
        z_wall = NAVE_HALF + 0.65
        span_z = z_in - z_wall  # ~12.75 m dramatic leap over the side aisle!
        n_seg = 12
        # Lower flyer (y = 18.8 at outer pier rising to 24.4 at clerestory pier)
        # Upper flyer (y = 25.0 at outer pier rising to 30.8 at clerestory pier)
        # Third topmost pinnacle flyer bracing upper cornice (y = 30.8 -> 34.4)
        for f_idx, (y_out, y_wall, thick) in enumerate([
            (18.6, 24.4, 1.25),
            (24.6, 30.6, 1.20),
            (30.6, 34.6, 0.85),
        ]):
            fw = 0.56 if f_idx < 2 else 0.42
            for k in range(n_seg):
                t0, t1 = k / n_seg, (k + 1) / n_seg
                z0 = z_wall + t0 * span_z
                z1 = z_wall + t1 * span_z
                # Gentle upward camber arch curve along each flying buttress!
                arch0 = 1.35 * sin(pi * t0)
                arch1 = 1.35 * sin(pi * t1)
                ya0 = y_wall + (y_out - y_wall) * t0 + arch0
                ya1 = y_wall + (y_out - y_wall) * t1 + arch1
                yc = ya0 + (ya1 - ya0) * _W
                yield 'flyer' if f_idx < 2 else 'limestone_light', hex_solid(np.column_stack((
                    (-fw) + (2.0 * fw) * _U,
                    (yc - thick) + thick * _V,
                    z0 + (z1 - z0) * _W,
                )))

        # 3. CHARTRES' SIGNATURE RADIAL WHEEL-SPOKE ARCADE connecting Lower Flyer and Upper Flyer!
        # 6 radial stone colonnette spokes + miniature round-arched heads linking the two giant flyers!
        n_spokes = 6
        for k in range(n_spokes):
            tm = (k + 0.5) / n_spokes
            zm = z_wall + tm * span_z
            arch_m = 1.35 * sin(pi * tm)
            y_lo = y_wall_lo = 24.4 + (18.6 - 24.4) * tm + arch_m - 0.15
            y_hi = 30.6 + (24.6 - 30.6) * tm + arch_m - 1.05
            # Radial stone spoke shaft + capital + base connecting the two arched flyers
            yield 'spoke', cylinder_y(0.24, y_lo, y_hi, 0.0, zm, sections=10)
            yield 'carving', block(-0.36, 0.36, y_hi - 0.35, y_hi + 0.12, zm - 0.36, zm + 0.36)
            # Miniature wheel-arcade head bridging to adjacent spoke
            if k < n_spokes - 1:
                tn = (k + 1.5) / n_spokes
                z_mid = z_wall + 0.5 * (tm + tn) * span_z
                y_arch_m = 0.5 * (y_hi + (30.6 + (24.6 - 30.6) * tn + 1.35 * sin(pi * tn) - 1.05))
                yield from voussoir_arch(0.0, y_arch_m - 0.9, z_mid, 0.65, 1.05, 0.62, 7, axis='x', role='spoke')

    parts = list(canonical_pos_z())
    if side < 0:
        parts = list(mirror_parts(parts, mz=True))
    for role, m in parts:
        mc = m.copy()
        mc.apply_translation([x, 0.0, 0.0])
        yield role, mc


def _choir_bays_and_quadripartite_vaults():
    """5-bay High Gothic choir with pilier cantonne piers, triforium, rose clerestory & quadripartite rib vaults."""
    # Stepped limestone cathedral foundation & nave/aisle stone floor
    yield 'plinth', block(CHOIR_X0 - 3.0, APSE_CX + 26.0, -1.5, 0.0, -BUTTRESS_Z - 5.5, BUTTRESS_Z + 5.5)
    yield 'floor', block(CHOIR_X0 - 1.5, APSE_CX + 18.0, -0.25, 0.0, -AISLE_OUTER - 1.0, AISLE_OUTER + 1.0)
    # Raised sanctuary choir steps & High Altar inside the East crossing/apse
    for s in range(3):
        yield 'limestone_light', block(APSE_CX - 6.0 + s * 0.5, APSE_CX + 8.0, s * 0.28, (s + 1) * 0.28, -6.5 + s * 0.3, 6.5 - s * 0.3)
    yield 'carving', block(APSE_CX + 1.0, APSE_CX + 3.4, 0.84, 2.25, -2.2, 2.2)
    yield 'gold', block(APSE_CX + 0.85, APSE_CX + 3.55, 2.25, 2.50, -2.35, 2.35)

    pier_xs = [CHOIR_X0 + k * BAY_LEN for k in range(N_BAYS + 1)]

    # 1. Compound Pilier Cantonne Piers, Side Aisle Piers, & Double-Tier Wheel-Spoke Flying Buttresses!
    for px in pier_xs:
        for sz in (-1, 1):
            # Main choir pilier cantonne (y = 0..14.2) + triple vault respond shafts rising to y = 24.4!
            yield from _pilier_cantonne(px, sz * NAVE_HALF, 0.0, ARCADE_TOP_Y, r=0.80)
            yield 'limestone_light', cylinder_y(0.32, ARCADE_TOP_Y, VAULT_SPRING_Y + 0.4, px, sz * (NAVE_HALF - 0.55), sections=10)
            yield 'limestone', block(px - 0.72, px + 0.72, ARCADE_TOP_Y, VAULT_CROWN_Y + 0.8,
                                     sz * (NAVE_HALF - 0.15) if sz > 0 else -(NAVE_HALF + 0.95),
                                     (NAVE_HALF + 0.95) if sz > 0 else -NAVE_HALF + 0.15)
            # Mid-aisle ambulatory column at z = ±13.2
            yield from _pilier_cantonne(px, sz * 13.2, 0.0, 12.2, r=0.52)
            # Outer double-tier Chartres wheel-spoke flying buttress!
            yield from wheel_spoke_flying_buttress(px, side=sz)

        # Transverse pointed stone vault rib spanning across the 16.4 m central choir at every pier!
        yield from _diagonal_rib_segment((px, -NAVE_HALF + 0.5), (px, 0.0), VAULT_SPRING_Y, VAULT_CROWN_Y,
                                         w=0.48, h=0.65, n=10, role='vault_rib')
        yield from _diagonal_rib_segment((px, NAVE_HALF - 0.5), (px, 0.0), VAULT_SPRING_Y, VAULT_CROWN_Y,
                                         w=0.48, h=0.65, n=10, role='vault_rib')

    # 2. Five Choir Bays: Pointed Ground Arcade, Blind Triforium, Twin-Lancet + Rose Clerestory & Quadripartite Vaults!
    for k in range(N_BAYS):
        x0, x1 = pier_xs[k], pier_xs[k + 1]
        xm = 0.5 * (x0 + x1)
        for sz in (-1, 1):
            zc = sz * (NAVE_HALF + 0.35)
            # (a) Ground Pointed Gothic Arcade Arch
            yield from pointed_voussoir_arch(xm, 8.6, zc, 0.5 * BAY_LEN - 0.72, 5.4, 0.82, 1.05, 7, axis='z', role='limestone_light')
            # Stringcourse below triforium
            yield 'limestone_light', block(x0, x1, ARCADE_TOP_Y - 0.35, ARCADE_TOP_Y + 0.25,
                                           zc - 0.65, zc + 0.65)
            # (b) Continuous Blind Triforium Arcade (4 slender pointed arches per bay, y = 14.2..19.2)
            tw = (x1 - x0 - 1.2) / 4.0
            for t in range(4):
                tx = x0 + 0.6 + (t + 0.5) * tw
                yield 'limestone_light', cylinder_y(0.14, ARCADE_TOP_Y + 0.25, TRIFORIUM_TOP_Y - 1.4,
                                                    tx - 0.5 * tw, zc - 0.25 * sz, sections=8)
                yield from pointed_voussoir_arch(tx, TRIFORIUM_TOP_Y - 1.4, zc - 0.2 * sz,
                                                 0.5 * tw - 0.12, 0.95, 0.26, 0.45, 5, axis='z', role='limestone_light')
            # Triforium back shadow wall + upper stringcourse
            bz0, bz1 = (zc + 0.25, zc + 0.85) if sz > 0 else (zc - 0.85, zc - 0.25)
            yield 'limestone_dark', block(x0 + 0.5, x1 - 0.5, ARCADE_TOP_Y + 0.2, TRIFORIUM_TOP_Y, bz0, bz1)
            yield 'limestone_light', block(x0, x1, TRIFORIUM_TOP_Y - 0.35, TRIFORIUM_TOP_Y + 0.25, zc - 0.68, zc + 0.68)

            # (c) Chartres High Gothic Clerestory: Twin Pointed Lancets + Circular Plate-Tracery ROSE Window!
            # Central vertical stone mullion dividing the twin lancets (y = 19.2..28.2)
            yield 'limestone_light', block(xm - 0.24, xm + 0.24, TRIFORIUM_TOP_Y + 0.25, 28.4, zc - 0.32, zc + 0.32)
            # Twin stained-glass lancets (Chartres cobalt blue & ruby glow recessed cleanly inside the stone mullions!)
            for lx in (xm - 1.55, xm + 1.55):
                yield 'stained_blue', block(lx - 1.15, lx + 1.15, TRIFORIUM_TOP_Y + 0.4, 27.6, zc - 0.12, zc + 0.12)
                yield from pointed_voussoir_arch(lx, 26.8, zc, 1.15, 1.85, 0.32, 0.62, 5, axis='z', role='limestone_light')
            # Circular Plate-Tracery Clerestory ROSE Window centered above the twin lancets (y = 31.2, r = 2.05 m)!
            y_rose = 31.2
            r_rose = 2.05
            for r_i in range(12):
                a0, a1 = r_i * tau / 12, (r_i + 1) * tau / 12
                r_rad = r_rose + 0.48 * _U
                ang = a0 + (a1 - a0) * _V
                z_w = (zc - 0.32) + 0.64 * _W
                yield 'limestone_light', hex_solid(np.column_stack((xm + r_rad * np.cos(ang), y_rose + r_rad * np.sin(ang), z_w)))
                # Colored Chartres rose stained glass petal + radial stone spoke tracery
                r_gl = 0.28 + (r_rose - 0.28) * _U
                yield 'stained_ruby' if r_i % 2 == 0 else 'stained_blue', hex_solid(
                    np.column_stack((xm + r_gl * np.cos(ang), y_rose + r_gl * np.sin(ang), (zc - 0.08) + 0.16 * _W))
                )
            # Outer enclosing pointed clerestory wall arch & top parapet cornice (y = 35.6..36.8)
            yield from pointed_voussoir_arch(xm, 28.4, zc, 0.5 * BAY_LEN - 0.72, 6.2, 0.72, 1.05, 7, axis='z', role='limestone_light')
            yield 'limestone_light', block(x0, x1, VAULT_CROWN_Y, VAULT_CROWN_Y + 1.1, zc - 0.72, zc + 0.72)

            # (d) Outer Side-Aisle Curtain Wall (z = ±AISLE_OUTER) pierced by pointed aisle windows + copper lean-to roof
            wz0, wz1 = (AISLE_OUTER - 0.45, AISLE_OUTER + 0.55) if sz > 0 else (-AISLE_OUTER - 0.55, -AISLE_OUTER + 0.45)
            yield 'limestone', block(x0, x1, 0.0, 4.2, wz0, wz1)
            yield 'limestone', block(x0, x0 + 1.2, 4.2, 14.2, wz0, wz1)
            yield 'limestone', block(x1 - 1.2, x1, 4.2, 14.2, wz0, wz1)
            yield 'stained_blue', block(x0 + 1.2, x1 - 1.2, 4.2, 12.6, 0.5 * (wz0 + wz1) - 0.1, 0.5 * (wz0 + wz1) + 0.1)
            yield from pointed_voussoir_arch(xm, 11.4, 0.5 * (wz0 + wz1), 0.5 * BAY_LEN - 1.2, 2.6, 0.45, 0.9, 5, axis='z', role='limestone_light')
            yield 'limestone_light', block(x0, x1, 13.8, 14.6, wz0 - 0.15, wz1 + 0.15)
            # Sloping verdigris-copper side-aisle roof tucked neatly below the triforium & lower flying buttress!
            za_r, zb_r = (NAVE_HALF + 0.8, AISLE_OUTER + 0.8) if sz > 0 else (-AISLE_OUTER - 0.8, -NAVE_HALF - 0.8)
            y_ar = (18.4 - 4.0 * _W) if sz > 0 else (14.4 + 4.0 * _W)
            yield 'copper_roof', hex_solid(np.column_stack((x0 + (x1 - x0) * _U, y_ar + 0.42 * _V, za_r + (zb_r - za_r) * _W)))

        # (e) TRUE QUADRIPARTITE POINTED DIAGONAL STONE RIB VAULT crowning this choir bay!
        # Four diagonal ribs sweeping from the 4 bay corners (x0/x1, ±NAVE_HALF) to the central gilded vault boss!
        for cx_c in (x0, x1):
            for sz_c in (-1, 1):
                yield from _diagonal_rib_segment((cx_c, sz_c * (NAVE_HALF - 0.45)), (xm, 0.0),
                                                 VAULT_SPRING_Y, VAULT_CROWN_Y, w=0.40, h=0.56, n=10, role='vault_rib')
        # Carved gilded central vault keystone boss (clef de voute)
        yield 'gold', cylinder_y(0.62, VAULT_CROWN_Y - 0.15, VAULT_CROWN_Y + 0.55, xm, 0.0, sections=12)

        # Curved stone vault webbing (severies) spanning gracefully above the pointed ribs (4 pitched vault shells)
        for sz in (-1, 1):
            for step in range(4):
                t0, t1 = step / 4.0, (step + 1) / 4.0
                z0_s = sz * (NAVE_HALF - 0.35) * (1.0 - t0)
                z1_s = sz * (NAVE_HALF - 0.35) * (1.0 - t1)
                ya = VAULT_SPRING_Y + (VAULT_CROWN_Y - VAULT_SPRING_Y) * (sin(0.5 * pi * t0) ** 0.82)
                yb = VAULT_SPRING_Y + (VAULT_CROWN_Y - VAULT_SPRING_Y) * (sin(0.5 * pi * t1) ** 0.82)
                za, zb = (z1_s, z0_s) if sz > 0 else (z0_s, z1_s)
                y_web = (yb + (ya - yb) * _W) if sz > 0 else (ya + (yb - ya) * _W)
                yield 'vault_web', hex_solid(np.column_stack((x0 + (x1 - x0) * _U, y_web + 0.36 * _V, za + (zb - za) * _W)))

        # Steep oxidized verdigris-copper High Gothic gable roof soaring above the choir vaults (y = 36.4..48.2)
        for sz in (-1, 1):
            z0_r, z1_r = (0.0, NAVE_HALF + 1.1) if sz > 0 else (-NAVE_HALF - 1.1, 0.0)
            y_r = (ROOF_RIDGE_Y - (ROOF_RIDGE_Y - VAULT_CROWN_Y - 0.6) * _W) if sz > 0 else (
                (VAULT_CROWN_Y + 0.6) + (ROOF_RIDGE_Y - VAULT_CROWN_Y - 0.6) * _W
            )
            yield 'copper_roof', hex_solid(np.column_stack((x0 + (x1 - x0) * _U, y_r + 0.52 * _V, z0_r + (z1_r - z0_r) * _W)))
        yield 'gold', block(x0, x1, ROOF_RIDGE_Y + 0.4, ROOF_RIDGE_Y + 1.15, -0.22, 0.22)


def _chevet_apse_and_radiating_chapels():
    """Semicircular 5-bay East Chevet Apse with radiating ribs, wheel-spoke flyers & 5 projecting apse chapels!"""
    cx = APSE_CX
    n_facets = 5
    # 5 radial facets spanning [-0.5*pi, +0.5*pi] around +X
    angles = np.linspace(-0.5 * pi, 0.5 * pi, n_facets + 1)

    for k in range(n_facets + 1):
        ang = float(angles[k])
        px = cx + NAVE_HALF * cos(ang)
        pz = NAVE_HALF * sin(ang)
        # Apse pilier cantonne & upper respond shaft
        if 0 < k < n_facets:
            yield from _pilier_cantonne(px, pz, 0.0, ARCADE_TOP_Y, r=0.74)
            yield 'limestone_light', cylinder_y(0.30, ARCADE_TOP_Y, VAULT_SPRING_Y + 0.4, px, pz, sections=10)
            # Radiating apse rib sweeping smoothly to the chevet crown boss at (cx, VAULT_CROWN_Y, 0)!
            yield from _diagonal_rib_segment((px, pz), (cx, 0.0), VAULT_SPRING_Y, VAULT_CROWN_Y,
                                             w=0.42, h=0.58, n=10, role='vault_rib')
            # Radiating exterior wheel-spoke flying buttress rotated along angle ang!
            # Canonical wheel_spoke_flying_buttress at x=0 extends along +Z (angle +pi/2);
            # rotating by (ang - 0.5*pi) aligns +Z onto radial direction (cos(ang), sin(ang))!
            # Wait: row-vector [0, 0, 1] @ [[c,0,s],[0,1,0],[-s,0,c]] = [-s, 0, c].
            # We want [-s, c] = [cos(ang), sin(ang)] => s = -cos(ang), c = sin(ang) => rot = ang - pi/2!
            yield from rotate_y(
                wheel_spoke_flying_buttress(0.0, side=1),
                ang - 0.5 * pi,
                origin=(0.0, 0.0, 0.0),
                shift=(cx, 0.0, 0.0),
            )

    # Semicircular apse clerestory stained-glass bays, radiating vault webs, copper apse cone & 5 radiating chapels!
    for k in range(n_facets):
        a0, a1 = float(angles[k]), float(angles[k + 1])
        am = 0.5 * (a0 + a1)
        # Upper clerestory lancet & rose glow between apse piers
        yield 'limestone_dark', ring_wedge(NAVE_HALF - 0.2, NAVE_HALF + 0.75, ARCADE_TOP_Y, TRIFORIUM_TOP_Y, a0 + 0.04, a1 - 0.04, cx=cx)
        yield 'stained_blue' if k % 2 == 0 else 'stained_ruby', ring_wedge(
            NAVE_HALF + 0.15, NAVE_HALF + 0.45, TRIFORIUM_TOP_Y + 0.3, VAULT_CROWN_Y - 1.2, a0 + 0.06, a1 - 0.06, cx=cx
        )
        yield 'limestone_light', ring_wedge(NAVE_HALF - 0.25, NAVE_HALF + 0.95, VAULT_CROWN_Y - 0.4, VAULT_CROWN_Y + 1.0, a0, a1, cx=cx)

        # Curved apse vault web & steep verdigris-copper conical apse roof
        for step in range(4):
            t0, t1 = step / 4.0, (step + 1) / 4.0
            r0 = NAVE_HALF * (1.0 - 0.88 * t0)
            r1 = NAVE_HALF * (1.0 - 0.88 * t1)
            ya = VAULT_SPRING_Y + (VAULT_CROWN_Y - VAULT_SPRING_Y) * (sin(0.5 * pi * t0) ** 0.82)
            yb = VAULT_SPRING_Y + (VAULT_CROWN_Y - VAULT_SPRING_Y) * (sin(0.5 * pi * t1) ** 0.82)
            yield 'vault_web', ring_wedge(max(0.5, r1), r0 + 0.25, ya, yb, a0, a1, cx=cx)
            # Steep copper conical roof above apse vault
            yr0 = VAULT_CROWN_Y + 0.8 + (ROOF_RIDGE_Y - VAULT_CROWN_Y - 0.8) * t0
            yr1 = VAULT_CROWN_Y + 0.8 + (ROOF_RIDGE_Y - VAULT_CROWN_Y - 0.8) * t1
            yield 'copper_roof', ring_wedge(max(0.3, (NAVE_HALF + 1.1) * (1.0 - t1)), (NAVE_HALF + 1.1) * (1.0 - t0),
                                            yr0, yr1, a0, a1, cx=cx)

        # Ambulatory semicircular roof + projecting semicircular Radiating Apse Chapel!
        yield 'copper_roof', ring_wedge(NAVE_HALF + 0.8, AISLE_OUTER + 0.5, 14.5, 18.2, a0, a1, cx=cx, drop=-3.4)
        ch_x = cx + (AISLE_OUTER + 2.2) * cos(am)
        ch_z = (AISLE_OUTER + 2.2) * sin(am)
        yield 'limestone', cylinder_y(3.8, 0.0, 12.8, ch_x, ch_z, sections=10)
        yield 'stained_ruby', cylinder_y(3.86, 4.2, 10.6, ch_x, ch_z, sections=10)
        yield 'limestone_light', cylinder_y(4.05, 12.6, 13.3, ch_x, ch_z, sections=10)
        yield 'copper_roof', cylinder_y(4.15, 13.3, 17.6, ch_x, ch_z, sections=10, r_top=0.25)

    # Apse roof finial spire
    yield 'gold', cylinder_y(0.22, ROOF_RIDGE_Y, ROOF_RIDGE_Y + 4.8, cx, 0.0, sections=10, r_top=0.05)


def members():
    """Yield watertight (role, Trimesh) High Gothic limestone & copper members of Chartres Choir."""
    yield from _choir_bays_and_quadripartite_vaults()
    yield from _chevet_apse_and_radiating_chapels()
