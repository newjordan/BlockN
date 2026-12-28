"""Kyoto Kiyomizu-dera Hondo Cliffside Kakezukuri Keyaki-Scaffold Stage Temple (UNESCO, 1633).

Legendary nail-free Japanese cliffside heavy carpentry in Y-up metres:
- Steep stepped Mount Otowa granite-and-moss hillside descending 12.5 metres into the ravine below
- Monumental Kakezukuri lattice scaffold of giant keyaki (zelkova) pillars standing on boulders, locked
  together by four intersecting horizontal tiers of through-mortised nuki tie-beams without a single nail
- Broad cantilevered cypress viewing stage (Kiyomizu no Butai, 24 m x 10 m) with giboshi railing
  projecting boldly out over the cliff abyss in front of the 7-bay Hondo sanctuary hall
- Colossal sweeping concave hiwadabuki cypress-bark irimoya (hip-and-gable) roof (26.5 m high)
  with white shikkui end gables, vermilion sanctuary interior, and golden Kannon altar!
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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=12):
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


def kakezukuri_nuki_kusabi_joint():
    """Precision nail-free Kiyomizu-dera Kakezukuri keyaki pillar + dual orthogonal through-nuki + kusabi wedges!

    Strictly disjoint interlocking solids:
    - Colossal squared keyaki cliff pillar (pillar, y=0.0..2.58) pierced by TWO perpendicular stacked
      through-mortise slots: X-slot at y=[0.98, 1.32], z=[-0.09, 0.09] & Z-slot at y=[1.54, 1.88], x=[-0.09, 0.09],
      plus top central tenon at y=[2.30, 2.58]!
    - Longitudinal keyaki through-beam along X (nuki_x, x=[-1.40, 1.40], y=[0.98, 1.32], z=[-0.09, 0.09])
    - Transverse keyaki through-beam along Z (nuki_z, z=[-1.40, 1.40], y=[1.54, 1.88], x=[-0.09, 0.09])
    - Four tapered oak kusabi locking wedges (wedge) driven squarely above nuki_x & nuki_z outside pillar cheeks!
    - Heavy cantilevered stage bearer joist (joist) along Z mortised cleanly over pillar top tenon (y=[2.30, 2.68])!
    """
    # 1. Giant keyaki cliff pillar (x=[-0.22, 0.22], z=[-0.22, 0.22], y=[0.0, 2.58])
    yield 'pillar', block(-0.22, 0.22, 0.00, 0.98, -0.22, 0.22)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.09, sz * 0.22])
        yield 'pillar', block(-0.22, 0.22, 0.98, 1.32, z0, z1)
    yield 'pillar', block(-0.22, 0.22, 1.32, 1.54, -0.22, 0.22)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.09, sx * 0.22])
        yield 'pillar', block(x0, x1, 1.54, 1.88, -0.22, 0.22)
    yield 'pillar', block(-0.22, 0.22, 1.88, 2.30, -0.22, 0.22)
    yield 'pillar', block(-0.09, 0.09, 2.30, 2.58, -0.09, 0.09)

    # 2. Lower orthogonal X through-beam (nuki_x) & upper orthogonal Z through-beam (nuki_z)!
    yield 'nuki_x', block(-1.40, 1.40, 0.98, 1.32, -0.09, 0.09)
    yield 'nuki_z', block(-0.09, 0.09, 1.54, 1.88, -1.40, 1.40)

    # 3. Four opposing oak kusabi wedges locking both through-beams tight against the pillar faces!
    for sx in (-1, 1):
        wx0, wx1 = sorted([sx * 0.22, sx * 0.34])
        yield 'wedge', block(wx0, wx1, 1.32, 1.44, -0.08, 0.08)
    for sz in (-1, 1):
        wz0, wz1 = sorted([sz * 0.22, sz * 0.34])
        yield 'wedge', block(-0.08, 0.08, 1.88, 2.00, wz0, wz1)

    # 4. Heavy stage bearer joist along Z notched cleanly over the pillar top tenon (y=[2.30, 2.68])!
    jt_prof = [
        (-1.35, 2.30), (-0.09, 2.30), (-0.09, 2.58), (0.09, 2.58),
        (0.09, 2.30), (1.35, 2.30), (1.35, 2.68), (-1.35, 2.68),
    ]
    jt = extrude_profile(jt_prof, 0.18)
    vx, vy, vz = jt.vertices.T
    jt.vertices = np.column_stack((-vz, vy, vx))
    yield 'joist', jt
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.09, sx * 0.22])
        yield 'joist', block(x0, x1, 2.30, 2.68, -1.35, 1.35)


def _cliff_terrain_y(z):
    """Smooth stepped Mount Otowa cliff slope descending from y=11.6m at rear (z=+12) down to y=0.0m at ravine (z=-10)."""
    t = np.clip((z + 9.5) / 19.5, 0.0, 1.0)
    return 11.6 * (t ** 1.25)


def _cliffside_kakezukuri_scaffold_and_stage():
    """Steep Mount Otowa hillside, giant nail-free keyaki pillar lattice (4 nuki tiers) & cantilevered Butai stage!"""
    # 1. STEEP STEPPED MOUNT OTOWA HILLSIDE & GRANITE CLIFF TERRACES (z = -15.5 .. +13.5 m)
    yield 'ravine', block(-19.5, 19.5, -0.45, 0.0, -15.5, 13.5)
    n_terr = 14
    z_steps = np.linspace(-10.5, 13.5, n_terr + 1)
    for k in range(n_terr):
        za, zb = z_steps[k], z_steps[k + 1]
        yh = _cliff_terrain_y(0.5 * (za + zb))
        if yh > 0.15:
            yield ('cliffRock' if k % 2 == 0 else 'cliffMoss'), block(-18.8, 18.8, 0.0, yh, za, zb)
    # Autumn Kyoto crimson-and-amber maple canopy accents nestled down in the steep ravine flanks!
    for mx, mz, mr in ((-14.5, -8.5, 2.3), (-15.2, -3.5, 2.6), (14.5, -8.2, 2.4), (15.4, -3.2, 2.5), (-11.5, -11.8, 2.1), (12.0, -11.4, 2.2)):
        my = _cliff_terrain_y(mz)
        yield 'pillar', cylinder_y(0.24, my, my + 3.2, x=mx, z=mz, sections=8)
        yield ('mapleRed' if mx < 0 else 'mapleGold'), cylinder_y(mr, my + 2.8, my + 5.2, x=mx, z=mz, sections=10)
        yield ('mapleGold' if mx < 0 else 'mapleRed'), cylinder_y(mr * 0.72, my + 4.8, my + 6.5, x=mx, z=mz, sections=10)

    # 2. COLOSSAL NAIL-FREE KAKEZUKURI KEYAKI PILLAR LATTICE & 4 TIERS OF INTERLOCKING THROUGH-NUKI!
    y_stage = 12.25
    # 7 bays wide across the cantilevered stage (x = -11.4 .. +11.4) x 5 rows deep down the cliff (z = -9.6 .. +2.4)!
    pil_xs = np.linspace(-11.4, 11.4, 7)
    pil_zs = np.linspace(-9.6, 2.4, 5)
    for iz, pz in enumerate(pil_zs):
        y_ground = max(0.0, _cliff_terrain_y(pz) - 0.35)
        for ix, px in enumerate(pil_xs):
            # Massive dressed granite boulder pad seated directly into the cliff rock!
            yield 'stone', cylinder_y(0.56, y_ground, y_ground + 0.65, x=px, z=pz, sections=10)
            # Colossal unpainted keyaki (zelkova) cliff pillar rising straight up to the stage deck (y=12.25 m)!
            yield 'pillar', cylinder_y(0.36, y_ground + 0.60, y_stage - 0.10, x=px, z=pz, sections=12)

    # Four monumental horizontal lattice tiers of interlocking through-mortised nuki beams (X & Z directions!)
    nuki_ys = (2.85, 5.45, 8.05, 10.65)
    for tier, ny in enumerate(nuki_ys):
        # Longitudinal X through-beams threading cleanly through every column row above the cliff surface!
        for pz in pil_zs:
            if _cliff_terrain_y(pz) < ny - 0.45:
                yield 'nuki_x', block(-12.2, 12.2, ny - 0.16, ny + 0.16, pz - 0.12, pz + 0.12)
        # Transverse Z through-beams threading cleanly from the front abyss columns right back into the cliff rock!
        for px in pil_xs:
            # Find the deepest cliff column whose ground is below ny!
            z_back = max(pz for pz in pil_zs if _cliff_terrain_y(pz) < ny + 0.8)
            yield 'nuki_z', block(px - 0.12, px + 0.12, ny + 0.22, ny + 0.54, -10.35, min(3.2, z_back + 1.2))
        # Subtle X-cross diagonal timber braces in the lowest valley tier for seismic stability!
        if tier in (1, 2):
            for i in range(len(pil_xs) - 1):
                if i % 2 == 0:
                    yield 'nuki_x', _beam_between([pil_xs[i], ny, -9.6], [pil_xs[i + 1], ny + 2.5, -9.6], 0.14, 0.14)
                    yield 'nuki_x', _beam_between([pil_xs[i + 1], ny, -9.6], [pil_xs[i], ny + 2.5, -9.6], 0.14, 0.14)

    # Heavy Stage Floor Joist Grid & Broad Cantilevered Cypress Viewing Stage (Kiyomizu no Butai, 25 m x 13.5 m)!
    for px in pil_xs:
        yield 'joist', block(px - 0.18, px + 0.18, y_stage - 0.36, y_stage, -10.85, 10.8)
    for pz in np.linspace(-10.6, 10.6, 15):
        yield 'joist', block(-12.6, 12.6, y_stage - 0.22, y_stage + 0.04, pz - 0.12, pz + 0.12)
    # Warm cypress stage floor deck planks (front viewing stage z = -10.85..-0.5, temple hall floor z = -0.5..+10.8)
    for k in range(16):
        za = -10.85 + 21.65 * (k / 16.0)
        zb = -10.85 + 21.65 * ((k + 1) / 16.0)
        yield ('cypressFloor' if k % 2 == 0 else 'cypressWarm'), block(-12.65, 12.65, y_stage, y_stage + 0.22, za + 0.02, zb - 0.02)

    # Iconic Cypress Stage Balustrade & Bronze Giboshi Finials ringing the cliff-edge viewing stage!
    y_rail = y_stage + 0.22
    for rx in np.linspace(-12.5, 12.5, 13):
        yield 'pillar', block(rx - 0.10, rx + 0.10, y_rail, y_rail + 1.25, -10.78, -10.58)
        yield 'gold', cylinder_y(0.11, y_rail + 1.25, y_rail + 1.54, x=rx, z=-10.68, sections=8)
    yield 'joist', block(-12.65, 12.65, y_rail + 0.55, y_rail + 0.72, -10.76, -10.60)
    yield 'pillar', block(-12.68, 12.68, y_rail + 1.12, y_rail + 1.30, -10.80, -10.56)
    for sx in (-1, 1):
        wx = sx * 12.55
        yield 'joist', block(wx - 0.09, wx + 0.09, y_rail + 0.55, y_rail + 0.72, -10.75, -0.50)
        yield 'pillar', block(wx - 0.11, wx + 0.11, y_rail + 1.12, y_rail + 1.30, -10.75, -0.50)
        for rz in np.linspace(-10.5, -0.8, 6):
            yield 'pillar', block(wx - 0.10, wx + 0.10, y_rail, y_rail + 1.25, rz - 0.10, rz + 0.10)
            yield 'gold', cylinder_y(0.11, y_rail + 1.25, y_rail + 1.54, x=wx, z=rz, sections=8)


def _hondo_sanctuary_and_sweeping_hiwadabuki_roof():
    """7-bay Kiyomizu Hondo cypress sanctuary hall, inner golden altar & colossal concave hiwadabuki irimoya roof!"""
    y0 = 12.47
    y_eave = 18.05
    y_ridge = 25.65
    hw = 12.20
    z_front = -0.85
    z_back = 10.65

    # 1. HONDO SANCTUARY CYPRESS COLONNADE, VERMILION SANCTUARY TRIM & GOLDEN KANNON ALTAR!
    bay_xs = np.linspace(-11.4, 11.4, 7)
    hall_zs = (z_front, 2.95, 6.80, z_back)
    for cx in bay_xs:
        for iz, cz in enumerate(hall_zs):
            is_inner = (iz in (1, 2))
            y_top = y_eave + (0.85 if is_inner else 0.0)
            yield 'pillar', cylinder_y(0.28, y0, y_top, x=cx, z=cz, sections=10)
            yield 'vermilion', block(cx - 0.58, cx + 0.58, y_top, y_top + 0.34, cz - 0.24, cz + 0.24)
            yield 'vermilion', block(cx - 0.24, cx + 0.24, y_top, y_top + 0.34, cz - 0.58, cz + 0.58)
        # Transverse heavy cypress hall tie-beams & interior roof rafters!
        yield 'joist', block(cx - 0.16, cx + 0.16, y_eave + 1.15, y_eave + 1.55, z_front - 0.2, z_back + 0.2)
        yield 'pillar', block(cx - 0.14, cx + 0.14, y_eave + 1.55, y_ridge - 0.35, 4.90 - 0.14, 4.90 + 0.14)
        yield 'joist', _beam_between([cx, y_eave + 0.45, z_front - 0.4], [cx, y_ridge - 0.30, 4.90], 0.18, 0.22)
        yield 'joist', _beam_between([cx, y_eave + 0.45, z_back + 0.4], [cx, y_ridge - 0.30, 4.90], 0.18, 0.22)

    # Longitudinal upper hall cornice beams & white shikkui plaster rear/side enclosure walls!
    for cz in hall_zs:
        yield 'pillar', block(-hw, hw, y_eave - 0.15, y_eave + 0.22, cz - 0.18, cz + 0.18)
    yield 'plaster', block(-hw, hw, y0, y_eave - 0.15, z_back - 0.14, z_back + 0.14)
    for sx in (-1, 1):
        yield 'plaster', block(sx * hw - 0.14, sx * hw + 0.14, y0, y_eave - 0.15, z_front + 0.25, z_back)
    # Open lattice wood transom panels across the front overlooking the Butai stage!
    for i in range(len(bay_xs) - 1):
        xa, xb = bay_xs[i] + 0.24, bay_xs[i + 1] - 0.24
        yield 'vermilion', block(xa, xb, y_eave - 1.15, y_eave - 0.12, z_front - 0.08, z_front + 0.08)

    # Inner Sacred Golden Eleven-Headed Kannon Sanctuary Shrine (Naijin) glowing inside the Hondo!
    yield 'vermilion', block(-5.2, 5.2, y0, y0 + 1.15, 4.45, 9.25)
    yield 'gold', block(-4.6, 4.6, y0 + 1.15, y0 + 1.48, 4.85, 8.85)
    for gx in (-2.4, 0.0, 2.4):
        h_s = 3.45 if abs(gx) < 0.1 else 2.55
        yield 'gold', cylinder_y(0.55 if abs(gx) < 0.1 else 0.38, y0 + 1.48, y0 + 1.48 + h_s, x=gx, z=6.85, sections=10)
    yield 'vermilion', block(-3.8, 3.8, y0 + 4.85, y0 + 5.35, 5.25, 8.45)

    # 2. COLOSSAL SWEEPING CONCAVE HIWADABUKI CYPRESS-BARK IRIMOYA ROOF (30 m x 17.5 m, rising to 25.8 m!)
    z_mid = 4.90
    hw_roof = 15.65
    hd_roof = 9.45    # Sweeps far forward over the rear edge of the Butai stage!
    hw_gable = 10.65
    n_s = 18
    n_x = 30
    # Front (-Z from z_mid) & Rear (+Z from z_mid) sweeping concave cypress-bark slopes!
    for sz in (-1, 1):
        for j in range(n_s):
            t0, t1 = j / n_s, (j + 1) / n_s
            t_v = t0 + (t1 - t0) * _W
            zv = z_mid + sz * (hd_roof * (1.0 - t_v) + 0.18 * t_v)
            yv = (y_eave - 0.35) + (y_ridge - y_eave + 0.35) * (0.44 * t_v + 0.56 * t_v * t_v) + 0.42 * _V
            hip_frac = np.minimum(1.0, t_v / 0.46)
            hw_t = hw_roof * (1.0 - hip_frac) + hw_gable * hip_frac
            for i in range(n_x):
                u = 2.0 * (i + _U) / n_x - 1.0
                xv = u * hw_t
                yield ('bark' if (i + j) % 2 == 0 else 'barkDark'), hex_solid(np.column_stack((xv, yv, zv)))

    # Left (-X) & Right (+X) sweeping hipped cypress-bark skirts + crisp white shikkui triangular irimoya gables!
    for sx in (-1, 1):
        for j in range(7):
            t0, t1 = 0.46 * (j / 7.0), 0.46 * ((j + 1) / 7.0)
            t_v = t0 + (t1 - t0) * _W
            frac = t_v / 0.46
            xv = sx * (hw_roof * (1.0 - frac) + hw_gable * frac)
            yv = (y_eave - 0.35) + (y_ridge - y_eave + 0.35) * (0.44 * t_v + 0.56 * t_v * t_v) + 0.42 * _V
            hd_t = hd_roof * (1.0 - t_v) + 0.18 * t_v
            for i in range(8):
                u = 2.0 * (i + _U) / 8.0 - 1.0
                zv = z_mid + u * hd_t
                yield ('bark' if (i + j) % 2 == 0 else 'barkDark'), hex_solid(np.column_stack((xv, yv, zv)))

        # Crisp white triangular irimoya gable wall (x = +/- hw_gable) framed by sweeping dark cypress hafu!
        gx = sx * (hw_gable - 0.18)
        for k in range(6):
            f0, f1 = 0.46 + 0.54 * (k / 6.0), 0.46 + 0.54 * ((k + 1) / 6.0)
            ya = (y_eave - 0.35) + (y_ridge - y_eave + 0.35) * (0.44 * f0 + 0.56 * f0 * f0)
            yb = (y_eave - 0.35) + (y_ridge - y_eave + 0.35) * (0.44 * f1 + 0.56 * f1 * f1)
            hz_g = max(0.24, hd_roof * (1.0 - f1))
            yield 'plaster', block(gx - 0.16, gx + 0.16, ya, yb, z_mid - hz_g, z_mid + hz_g)
        for sz in (-1, 1):
            yield 'barkDark', _beam_between([sx * hw_gable, 20.15, z_mid + sz * 5.25], [sx * hw_gable, y_ridge + 0.45, z_mid], 0.32, 0.48)

    # Heavy boxed dark-bronze ridge crown & twin gilded bronze ridge finials!
    yield 'barkDark', block(-hw_gable - 0.35, hw_gable + 0.35, y_ridge + 0.25, y_ridge + 1.15, z_mid - 0.48, z_mid + 0.48)
    for sx in (-1, 1):
        yield 'gold', block(sx * hw_gable - 0.45, sx * hw_gable + 0.45, y_ridge + 1.10, y_ridge + 2.25, z_mid - 0.30, z_mid + 0.30)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Kyoto Kiyomizu-dera Hondo."""
    yield from _cliffside_kakezukuri_scaffold_and_stage()
    yield from _hondo_sanctuary_and_sweeping_hiwadabuki_roof()
