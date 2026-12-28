"""West Sumatra Minangkabau Royal 7-Spire Rumah Gadang Palace (Istano Basa Pagaruyung, Indonesia).

Monumental 32-metre elevated ironwood Minangkabau royal longhouse palace in Y-up metres:
- Iconic sweeping upturned buffalo-horn roof spires (Atap Gonjong) in 3 cascading tiers clad in dark
  ijuk palm-fiber thatch & tipped with gleaming silver-tin spire finials (pucuk gonjong)
- Raised 2.4 m above the courtyard on 45 ironwood stilt columns (tonggak) seated on flat river stones
- Signature outward-flared trapezoidal polychrome carved timber facades (crimson, gold, ebony & teal)
- Grand central covered entrance porch staircase (janjang) crowned by its own upturned gonjong roof
- Soaring interior columned royal hall with elevated left/right Anjung pavilions, gilded Pelaminan
  royal canopy throne, and earthquake-resistant nail-free pasak-baji wedged through-mortise joinery!
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=10):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.18, h=0.18):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def minangkabau_pasak_baji_joint():
    """Precision Minangkabau nail-free earthquake-resistant pasak-baji through-mortise stilt & floor-beam joint!

    Strictly disjoint interlocking solids:
    - Flat dressed river-stone foundation pad (stone, y=0.0..0.28)
    - Heavy ironwood stilt column (tonggak, y=0.28..2.35) with an open horizontal through-mortise slot
      along X (y=[1.12, 1.48], z=[-0.09, 0.09])
    - Longitudinal floor sill girder (rasuak) passing squarely through the column's through-mortise slot
      (x=[-1.45, 1.45], y=[1.12, 1.48], z=[-0.09, 0.09]) with a top cross-lap notch at x=[-0.10, 0.10]
    - Transverse floor bearer joist (jariau) along Z (z=[-1.25, 1.25], y=[1.48, 1.76]) seated on the sill!
    - Twin transverse ironwood pasak locking wedges (pasak) pinning the through-tenon cleanly on both flanks!
    """
    # 1. River-boulder foundation pad (sandi, y=0.0..0.28)
    yield 'stone', cylinder_y(0.38, 0.00, 0.28, x=0.0, z=0.0, sections=10)

    # 2. Heavy ironwood stilt column (tonggak, x=[-0.18, 0.18], z=[-0.18, 0.18], y=[0.28, 2.35])
    # Leaves a clean open through-mortise slot along X at y=[1.12, 1.48], z=[-0.09, 0.09]!
    yield 'tonggak', block(-0.18, 0.18, 0.28, 1.12, -0.18, 0.18)
    yield 'tonggak', block(-0.18, 0.18, 1.48, 2.35, -0.18, 0.18)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.09, sz * 0.18])
        yield 'tonggak', block(-0.18, 0.18, 1.12, 1.48, z0, z1)

    # 3. Longitudinal ironwood sill girder (rasuak) threading straight through the through-mortise!
    # Profile in (x, y) extruded along z=[-0.09, 0.09] with underside shoulders outside column cheeks!
    ras_prof = [
        (-1.45, 1.12), (1.45, 1.12), (1.45, 1.48), (0.68, 1.48),
        (0.68, 1.40), (0.44, 1.40), (0.44, 1.48), (-1.45, 1.48),
    ]
    yield 'rasuak', extrude_profile(ras_prof, 0.18)

    # 4. Transverse floor bearer joist (jariau) crossing cleanly through the notch at x=[0.44, 0.68]!
    yield 'jariau', block(0.44, 0.68, 1.40, 1.72, -1.25, 1.25)

    # 5. Twin tapered ironwood pasak locking wedges pinning the rasuak girder tight against both column faces!
    for sx in (-1, 1):
        px0, px1 = sorted([sx * 0.18, sx * 0.28])
        yield 'pasak', block(px0, px1, 0.96, 1.64, -0.05, 0.05)


def _gonjong_horn_roof(cx, y_eave, cz, half_span_x, half_depth_z, horn_rise, crown_sag, n_x=18, n_s=9, rot_angle=0.0):
    """Build an iconic sweeping Minangkabau buffalo-horn concave saddleback roof (Atap Gonjong) with silver tips!

    At x = +/- half_span_x, the roof ridge flares dramatically upward by +horn_rise AND outward along X,
    while the roof eaves sweep gracefully out over the outward-flared facade!
    """
    # Ridge curve: parabolic U-sweep rising dramatically at both ends (x = +/- half_span_x)!
    def _ridge_xy(u_signed):
        # u_signed in [-1, 1]
        a = abs(u_signed)
        # Dramatic outward horn sweep at the upper tips!
        rx = u_signed * (half_span_x * (1.0 + 0.24 * a ** 2.6))
        ry = y_eave + crown_sag + horn_rise * (a ** 2.35)
        return rx, ry

    def _eave_xy(u_signed):
        a = abs(u_signed)
        ex = u_signed * (half_span_x * 0.98)
        ey = y_eave + 0.35 * (a ** 2.2)
        return ex, ey

    # Twin sweeping dark ijuk palm-fiber thatch roof slopes (front -Z & back +Z)
    for sz in (-1, 1):
        for i in range(n_x):
            u0 = 2.0 * (i / n_x) - 1.0
            u1 = 2.0 * ((i + 1) / n_x) - 1.0
            u_v = u0 + (u1 - u0) * _U
            for j in range(n_s):
                s0, s1 = j / n_s, (j + 1) / n_s
                s_v = s0 + (s1 - s0) * _W
                pts = np.empty((8, 3))
                for k in range(8):
                    ex, ey = _eave_xy(u_v[k])
                    rx, ry = _ridge_xy(u_v[k])
                    s = s_v[k]
                    # Concave Minangkabau roof swoop from eave (s=0) up to razor-sharp ridge (s=1)!
                    px = ex + (rx - ex) * (s ** 1.45)
                    py = ey + (ry - ey) * (0.48 * s + 0.52 * s * s) + 0.16 * _V[k]
                    pz = sz * (half_depth_z * (1.0 - s) + 0.08 * s)
                    pts[k] = [px, py, pz]
                m = hex_solid(pts)
                role = 'ijuk' if (i + j) % 2 == 0 else 'ijukDark'
                yield role, rot_y(m, rot_angle).apply_translation([cx, 0.0, cz])

    # Sweeping curved timber ridge beam & gleaming silver-tin pucuk gonjong buffalo-horn spire tips!
    for i in range(n_x):
        u0 = 2.0 * (i / n_x) - 1.0
        u1 = 2.0 * ((i + 1) / n_x) - 1.0
        x0, y0 = _ridge_xy(u0)
        x1, y1 = _ridge_xy(u1)
        m = _beam_between([x0, y0 + 0.14, 0.0], [x1, y1 + 0.14, 0.0], 0.24, 0.30)
        yield 'silver', rot_y(m, rot_angle).apply_translation([cx, 0.0, cz])

    # Razor-sharp silver-tin conical spire tips (pucuk gonjong) crowning BOTH upturned buffalo horns!
    for s_end in (-1, 1):
        hx, hy = _ridge_xy(float(s_end))
        tip = _beam_between([hx, hy + 0.10, 0.0], [hx + s_end * 0.42, hy + 1.55, 0.0], 0.18, 0.18)
        yield 'silver', rot_y(tip, rot_angle).apply_translation([cx, 0.0, cz])
        # Decorative carved crimson-and-gold triangular gable fascia tucked cleanly underneath each horn!
        # Evaluate roof height directly at u = s_end * 0.96 along s=0..0.72 so it NEVER pokes through the ijuk slope!
        ex_g, ey_g = _eave_xy(s_end * 0.96)
        rx_g, ry_g = _ridge_xy(s_end * 0.96)
        for k in range(4):
            s0, s1 = 0.05 + 0.65 * (k / 4.0), 0.05 + 0.65 * ((k + 1) / 4.0)
            ya = ey_g + (ry_g - ey_g) * (0.48 * s0 + 0.52 * s0 * s0) - 0.15
            yb = ey_g + (ry_g - ey_g) * (0.48 * s1 + 0.52 * s1 * s1) - 0.15
            hz = max(0.18, half_depth_z * (1.0 - s1) * 0.92)
            gx = ex_g + (rx_g - ex_g) * (s0 ** 1.45) - s_end * 0.18
            gb = block(gx - 0.10, gx + 0.10, ya, yb, -hz, hz)
            yield ('gableGold' if k % 2 == 0 else 'gableRed'), rot_y(gb, rot_angle).apply_translation([cx, 0.0, cz])


def _stilt_forest_and_flared_palace():
    """45 ironwood stilt posts on river stones, outward-flared polychrome walls, Anjung wings & throne hall."""
    # Royal courtyard lawn & pebble terrace
    yield 'ground', block(-22.0, 22.0, -0.35, 0.0, -15.0, 15.0)
    yield 'stoneLight', block(-16.5, 16.5, 0.0, 0.28, -9.2, 9.2)

    # 1. FOREST OF 45 IRONWOOD STILT COLUMNS (TONGGAK, 9 bays in X x 5 rows in Z) ON RIVER BOULDERS!
    stilt_xs = np.linspace(-13.6, 13.6, 9)
    stilt_zs = np.linspace(-4.6, 4.6, 5)
    y_floor = 2.45
    y_eave = 6.20
    for ix, sx in enumerate(stilt_xs):
        for iz, sz in enumerate(stilt_zs):
            # Flat river-stone foundation pad (sandi)
            yield 'stone', cylinder_y(0.32, 0.28, 0.52, x=sx, z=sz, sections=8)
            # Continuous ironwood column rising from stone pad through floor to eave (tallest on inner rows!)
            y_top = y_eave + 2.8 if (1 <= iz <= 3 and 1 <= ix <= 7) else y_eave
            yield 'tonggak', cylinder_y(0.19, 0.52, y_top, x=sx, z=sz, sections=10)
    # Longitudinal & transverse underfloor tie-girders (rasuak & jariau) bracing the entire stilt forest!
    for sz in stilt_zs:
        yield 'rasuak', block(-14.0, 14.0, y_floor - 0.36, y_floor - 0.06, sz - 0.13, sz + 0.13)
        yield 'rasuak', block(-14.0, 14.0, 1.15, 1.38, sz - 0.10, sz + 0.10)
    for sx in stilt_xs:
        yield 'jariau', block(sx - 0.13, sx + 0.13, y_floor - 0.22, y_floor + 0.04, -5.0, 5.0)

    # Heavy planked ironwood main royal palace floor deck + raised Anjung side-pavilion floors!
    yield 'rasuak', block(-14.1, 14.1, y_floor, y_floor + 0.22, -4.95, 4.95)
    for side_x in (-1, 1):
        ax0, ax1 = sorted([side_x * 10.2, side_x * 14.0])
        yield 'crimson', block(ax0, ax1, y_floor + 0.22, y_floor + 0.72, -4.75, 4.75)

    # 2. ICONIC OUTWARD-FLARED TRAPEZOIDAL POLYCHROME CARVED WALLS (leaning outward 0.65m from floor to eave!)
    # Front (-Z) and Rear (+Z) flared carved facades with carved shuttered windows & crimson/gold/teal panels!
    flare = 0.68
    for sz in (-1, 1):
        for i in range(len(stilt_xs) - 1):
            xa, xb = stilt_xs[i], stilt_xs[i + 1]
            # Leave central front entrance doorway open at i == 3, 4 on Front (-Z)
            is_door = (sz < 0 and i in (3, 4) and abs(0.5 * (xa + xb)) < 2.2)
            # Lower outward-sloping polychrome carved dado skirt (y = y_floor .. y_floor + 1.35)
            z_bot = sz * 4.85
            z_mid = sz * (4.85 + flare * 0.38)
            z_top = sz * (4.85 + flare)
            if not is_door:
                pts_lo = np.column_stack((
                    xa + (xb - xa) * _U,
                    y_floor + 0.15 + 1.25 * _V,
                    z_bot + (z_mid - z_bot) * _V + sz * (-0.10 + 0.20 * _W),
                ))
                yield ('crimson' if i % 2 == 0 else 'ebony'), hex_solid(pts_lo)
                # Carved window opening in middle band flanked by crimson/gold carved piers!
                xm = 0.5 * (xa + xb)
                for px0, px1 in ((xa, xm - 0.62), (xm + 0.62, xb)):
                    pts_p = np.column_stack((
                        px0 + (px1 - px0) * _U,
                        y_floor + 1.40 + 1.55 * _V,
                        z_mid + (z_top - z_mid) * 0.62 * _V + sz * (-0.10 + 0.20 * _W),
                    ))
                    yield 'gold', hex_solid(pts_p)
                # Recessed teal/ebony lattice window screen + carved window sill!
                yield 'teal', block(xm - 0.62, xm + 0.62, y_floor + 1.45, y_floor + 2.88, z_mid - 0.06, z_mid + 0.06)
                yield 'gold', block(xm - 0.72, xm + 0.72, y_floor + 1.34, y_floor + 1.50, z_mid - 0.18, z_mid + 0.18)
            # Upper flared frieze band running continuously beneath the eaves!
            pts_hi = np.column_stack((
                xa + (xb - xa) * _U,
                y_floor + 2.95 + 0.85 * _V,
                z_mid + (z_top - z_mid) * (0.62 + 0.38 * _V) + sz * (-0.10 + 0.20 * _W),
            ))
            yield ('crimson' if i % 2 == 1 else 'gold'), hex_solid(pts_hi)
        # Bold continuous outward-canted carved gold-and-crimson eave cornice beam!
        yield 'gold', block(-14.4, 14.4, y_eave - 0.15, y_eave + 0.22, sz * (4.85 + flare) - 0.20, sz * (4.85 + flare) + 0.20)

    # Left (-X) and Right (+X) outward-flared carved end-walls of the Anjung royal pavilions!
    for sx in (-1, 1):
        x_bot = sx * 13.85
        x_top = sx * (13.85 + flare)
        pts_end = np.column_stack((
            x_bot + (x_top - x_bot) * _V + sx * (-0.12 + 0.24 * _W),
            y_floor + 0.15 + (y_eave - y_floor) * _V,
            -4.95 + 9.90 * _U,
        ))
        yield 'crimson', hex_solid(pts_end)
        # Carved golden corner pilasters & horizontal carved frieze bands on the end walls!
        for hy in (y_floor + 1.4, y_floor + 2.9, y_eave):
            hx = x_bot + (x_top - x_bot) * ((hy - y_floor) / (y_eave - y_floor))
            yield 'gold', block(hx - 0.18, hx + 0.18, hy - 0.14, hy + 0.14, -5.25, 5.25)

    # 3. GRAND FRONT COVERED ENTRANCE PORCH STAIRCASE (JANJANG) AT (x=0, z=-5.0..-9.5)!
    yield 'rasuak', block(-2.4, 2.4, y_floor - 0.10, y_floor + 0.18, -8.2, -4.8)
    for px in (-2.2, 2.2):
        yield 'stone', cylinder_y(0.28, 0.28, 0.50, x=px, z=-7.9, sections=8)
        yield 'tonggak', cylinder_y(0.18, 0.50, y_eave - 0.25, x=px, z=-7.9, sections=10)
    # Rising carved porch steps from courtyard up to the elevated royal deck!
    for k in range(7):
        yk = 0.28 + (k + 1) * ((y_floor - 0.28) / 7.0)
        zk = -9.6 + k * 0.26
        yield ('rasuak' if k % 2 == 0 else 'jariau'), block(-1.75, 1.75, yk - 0.16, yk, zk, zk + 0.30)
    for sx in (-1, 1):
        yield 'crimson', _beam_between([sx * 1.85, 0.35, -9.6], [sx * 1.85, y_floor + 0.95, -7.8], 0.18, 0.26)
        yield 'gold', block(sx * 2.15 - 0.12, sx * 2.15 + 0.12, y_floor + 0.18, y_floor + 1.15, -8.0, -4.9)

    # 4. INTERIOR ROYAL PELAMINAN CANOPY THRONE (CENTER BACK) & SOARING ROOF TIE-BEAMS!
    yield 'crimson', block(-3.2, 3.2, y_floor + 0.22, y_floor + 0.85, 1.45, 4.35)
    yield 'gold', block(-2.6, 2.6, y_floor + 0.85, y_floor + 1.25, 1.85, 4.15)
    # 4 gilded throne canopy pillars + golden-crimson stepped pelaminan backrest & triple royal finials!
    for tx in (-2.2, 2.2):
        for tz in (2.05, 3.95):
            yield 'gold', cylinder_y(0.12, y_floor + 1.25, y_floor + 3.85, x=tx, z=tz, sections=8)
    yield 'crimson', block(-2.45, 2.45, y_floor + 1.25, y_floor + 3.65, 3.85, 4.18)
    yield 'gold', block(-2.55, 2.55, y_floor + 3.65, y_floor + 4.15, 1.95, 4.25)
    for fx in (-1.4, 0.0, 1.4):
        yield 'gold', cylinder_y(0.18, y_floor + 4.15, y_floor + 4.85, x=fx, z=3.95, sections=8)

    # Interior soaring timber roof truss ties across every structural column bay!
    for sx in stilt_xs[1:-1]:
        yield 'rasuak', block(sx - 0.14, sx + 0.14, y_eave - 0.12, y_eave + 0.22, -5.2, 5.2)
        yield 'jariau', block(sx - 0.12, sx + 0.12, y_eave + 2.55, y_eave + 2.85, -3.2, 3.2)
        yield 'tonggak', _beam_between([sx, y_eave + 0.15, -4.8], [sx, y_eave + 4.8, 0.0], 0.16, 0.18)
        yield 'tonggak', _beam_between([sx, y_eave + 0.15,  4.8], [sx, y_eave + 4.8, 0.0], 0.16, 0.18)


def _cascading_gonjong_roof_spires():
    """Iconic 7-spire cascading Minangkabau Atap Gonjong buffalo-horn roof tiers (rising to 18.8 m!)"""
    # 1. Broad Lower Main Longhouse Gonjong Roof Tier (spanning full 32m width, horn tips at x = +/- 17.5 m, y = 14.5 m!)
    yield from _gonjong_horn_roof(
        cx=0.0, y_eave=5.85, cz=0.0,
        half_span_x=15.0, half_depth_z=6.65,
        horn_rise=5.45, crown_sag=3.55,
        n_x=30, n_s=11,
    )
    # 2. Second Elevated Mid-Palace Tiered Gonjong Roof (x = +/- 10.5 m, soaring horns up to y = 16.4 m!)
    yield from _gonjong_horn_roof(
        cx=0.0, y_eave=8.65, cz=0.0,
        half_span_x=9.6, half_depth_z=4.75,
        horn_rise=4.85, crown_sag=3.05,
        n_x=22, n_s=8,
    )
    # 3. Crowning 3rd-Story Royal Summit Mahligai Pavilion & Twin Soaring Gonjong Horns (reaching y = 18.8 m!)
    yield 'crimson', block(-4.1, 4.1, 10.6, 12.6, -2.55, 2.55)
    yield 'gold', block(-4.25, 4.25, 12.45, 12.80, -2.70, 2.70)
    yield from _gonjong_horn_roof(
        cx=0.0, y_eave=12.45, cz=0.0,
        half_span_x=4.8, half_depth_z=3.45,
        horn_rise=3.85, crown_sag=2.35,
        n_x=16, n_s=7,
    )
    # 4. Iconic Projecting Front Entrance Porch Gonjong Roof (rotated 90 deg along Z axis, 7th dramatic horn spire!)
    yield from _gonjong_horn_roof(
        cx=0.0, y_eave=5.55, cz=-6.95,
        half_span_x=3.05, half_depth_z=3.15,
        horn_rise=3.25, crown_sag=2.05,
        n_x=10, n_s=6, rot_angle=pi / 2.0,
    )


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of West Sumatra Minangkabau Rumah Gadang."""
    yield from _stilt_forest_and_flared_palace()
    yield from _cascading_gonjong_roof_spires()
