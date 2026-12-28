"""Kyoto Sanjusangendo (Rengeo-in, 1266) — World's Longest Wooden Temple Hall of 1,001 Golden Kannon.

Monumental Kamakura-period Japanese Wayo cypress sanctuary (72 m architectural span x 14 m x 15.5 m):
- Record-breaking rhythmic vermilion cypress colonnade & white shikkui plaster facade on granite plinth
- Sweeping continuous silver-grey hongawara ceramic-tile irimoya (hip-and-gable) roof with upturned eaves,
  projecting central kohai entrance canopy, white-plaster end gables & twin gilded bronze shibi ridge finials
- Awe-inspiring interior sanctuary housing the colossal central seated Golden Senju Kannon under a carved
  gold halo flanked by 10 stepped altar tiers gleaming with hundreds of standing gilded Kannon figures
- Authentic Kamakura Wayo mitsuto bracket clusters (masugumi), rainbow koryo tie-beams & kaerumata struts!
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


def wayo_koryo_kaerumata_joint():
    """Precision Kamakura Wayo vermilion column, daito block, mitsuto bracket, rainbow koryo beam & kaerumata strut!

    Strictly disjoint interlocking solids:
    - Turned vermilion cypress column (hashira, y=0.0..2.02) with top centering tenon (y=1.78..2.02)
    - Large square daito bearing block (daito, y=1.78..2.12) notched cleanly over column tenon!
    - Stepped mitsuto bracket arm (hijiki, x=[-0.88, 0.88], y=[2.12, 2.34]) topped by 3 makito bearing blocks
      (makito, y=[2.34, 2.50])!
    - Sweeping gently cambered rainbow tie-beam (koryo, x=[-1.45, 1.45], y=[2.50, 2.86]) resting on the makito!
    - Sculpted Kamakura frog-leg strut (kaerumata, y=[2.86, 3.44]) centered atop the rainbow beam carrying
      the upper longitudinal cypress roof purlin (purlin, y=[3.44, 3.72])!
    """
    # 1. Turned vermilion cypress column with top tenon (y=1.78..2.02)
    yield 'hashira', cylinder_y(0.20, 0.00, 1.78, x=0.0, z=0.0, sections=14)
    yield 'hashira', block(-0.08, 0.08, 1.78, 2.02, -0.08, 0.08)

    # 2. Large daito bearing block housing column tenon cleanly (y=1.78..2.12)
    dt_prof = [
        (-0.22, 1.78), (-0.08, 1.78), (-0.08, 2.02), (0.08, 2.02),
        (0.08, 1.78), (0.22, 1.78), (0.28, 2.02), (0.28, 2.12),
        (-0.28, 2.12), (-0.28, 2.02),
    ]
    yield 'daito', extrude_profile(dt_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.26])
        yield 'daito', block(-0.26, 0.26, 1.78, 2.12, z0, z1)

    # 3. Winged mitsuto bracket arm (hijiki, x=[-0.88, 0.88], y=[2.12, 2.34]) + 3 small makito blocks!
    hj_prof = [
        (-0.62, 2.12), (0.62, 2.12), (0.88, 2.22), (0.88, 2.34),
        (-0.88, 2.34), (-0.88, 2.22),
    ]
    yield 'hijiki', extrude_profile(hj_prof, 0.22)
    for mx in (-0.72, 0.0, 0.72):
        yield 'makito', block(mx - 0.11, mx + 0.11, 2.34, 2.50, -0.12, 0.12)

    # 4. Gently cambered Kamakura rainbow tie-beam (koryo) along X seated atop the 3 makito blocks!
    kor_prof = [
        (-1.45, 2.50), (1.45, 2.50), (1.45, 2.78), (0.55, 2.86),
        (-0.55, 2.86), (-1.45, 2.78),
    ]
    yield 'koryo', extrude_profile(kor_prof, 0.24)

    # 5. Iconic sculpted Kamakura frog-leg strut (kaerumata) centered on rainbow beam (y=2.86..3.44)!
    kae_prof = [
        (-0.46, 2.86), (-0.18, 2.86), (-0.08, 3.04), (0.08, 3.04),
        (0.18, 2.86), (0.46, 2.86), (0.34, 3.24), (0.16, 3.44),
        (-0.16, 3.44), (-0.34, 3.24),
    ]
    yield 'kaerumata', extrude_profile(kae_prof, 0.16)

    # 6. Longitudinal cypress roof purlin seated squarely atop the kaerumata crown (y=3.44..3.72)!
    yield 'purlin', block(-0.14, 0.14, 3.44, 3.72, -1.25, 1.25)


def _plinth_vermilion_colonnade_and_1001_kannon():
    """Granite plinth, 19-bay vermilion colonnade, shikkui walls & 10-tier altar gallery of 1,001 Golden Kannon!"""
    # Raked white temple sand courtyard & granite base platform (74 m wide x 18 m deep!)
    yield 'gravel', block(-42.0, 42.0, -0.35, 0.0, -16.0, 15.0)
    hw, hd = 34.5, 6.85   # Monumental 69 m x 13.7 m temple footprint!
    y0 = 0.95
    y_eave = 6.15
    yield 'granite', block(-hw - 1.25, hw + 1.25, 0.0, y0, -hd - 1.45, hd + 1.45)
    # Grand central granite entrance staircase at front (x = -4.2..4.2, z = -10.2..-8.2)
    for k in range(5):
        yk0, yk1 = k * 0.19, (k + 1) * 0.19
        zk = -10.2 + k * 0.38
        yield 'graniteLight', block(-4.2, 4.2, yk0, yk1, zk, -hd - 1.40)
    # Dark polished cypress sanctuary floor
    yield 'floor', block(-hw, hw, y0, y0 + 0.18, -hd, hd)

    # 1. RHYTHMIC 19-BAY VERMILION CYPRESS COLONNADE, SHIKKUI PLASTER WALLS & MITSUTO BRACKETS!
    bay_xs = np.linspace(-hw + 0.5, hw - 0.5, 20)
    col_zs = (-hd, -3.45, 3.45, hd)
    for ix, cx in enumerate(bay_xs):
        is_end_row = (ix == 0 or ix == len(bay_xs) - 1)
        for iz, cz in enumerate(col_zs):
            # Inner moya columns rise slightly taller on interior bays; end walls stay cleanly at y_eave under hip skirt!
            is_inner = (iz in (1, 2)) and not is_end_row
            y_top = y_eave + (1.35 if is_inner else 0.0)
            yield 'graniteLight', cylinder_y(0.32, y0 + 0.18, y0 + 0.42, x=cx, z=cz, sections=10)
            yield 'hashira', cylinder_y(0.24, y0 + 0.42, y_top, x=cx, z=cz, sections=10)
            # Signature Wayo mitsuto 3-block vermilion bracket cluster crowning every outer & inner column!
            yield 'daito', block(cx - 0.28, cx + 0.28, y_top, y_top + 0.24, cz - 0.28, cz + 0.28)
            yield 'hijiki', block(cx - 0.68, cx + 0.68, y_top + 0.24, y_top + 0.46, cz - 0.20, cz + 0.20)
            if not is_inner:
                # Projecting transverse bracket arm supporting deep temple eaves!
                yield 'hijiki', block(cx - 0.20, cx + 0.20, y_top + 0.24, y_top + 0.48, cz - 0.78, cz + 0.78)

        # Transverse Kamakura rainbow tie-beam (koryo) & frog-leg strut (kaerumata) spanning across interior bays!
        if not is_end_row:
            yield 'koryo', block(cx - 0.16, cx + 0.16, y_eave + 1.80, y_eave + 2.28, -3.75, 3.75)
            yield 'kaerumata', block(cx - 0.22, cx + 0.22, y_eave + 2.28, y_eave + 3.05, -0.45, 0.45)
        # Side-aisle hisashi connecting beams tying outer colonnade to inner moya columns!
        yield 'koryo', block(cx - 0.14, cx + 0.14, y_eave + 0.42, y_eave + 0.78, -hd, -3.45)
        yield 'koryo', block(cx - 0.14, cx + 0.14, y_eave + 0.42, y_eave + 0.78,  3.45,  hd)

    # Continuous longitudinal vermilion tie-beams (nageshi & kashiranuki) & wall plates along all 4 column lines!
    for cz in col_zs:
        is_inner_line = abs(cz) < 4.0
        y_top = y_eave + (1.35 if is_inner_line else 0.0)
        x_lim = hw - 3.6 if is_inner_line else hw
        yield 'hashira', block(-x_lim, x_lim, y_top - 0.15, y_top + 0.18, cz - 0.16, cz + 0.16)
        yield 'purlin', block(-x_lim - 0.4, x_lim + 0.4, y_top + 0.46, y_top + 0.78, cz - 0.18, cz + 0.18)

    # White Shikkui Lime-Plaster Enclosure Walls & Vermilion Panelled Temple Doors (Shitomido)!
    # Front (-Z = -hd): rhythmic white plaster upper transoms + dark-vermilion panelled temple doors along all 19 bays!
    for i in range(len(bay_xs) - 1):
        xa, xb = bay_xs[i] + 0.22, bay_xs[i + 1] - 0.22
        is_center = (8 <= i <= 10)
        # Upper crisp white shikkui transom band on front & back
        yield 'plaster', block(xa, xb, y_eave - 1.15, y_eave - 0.12, -hd - 0.08, -hd + 0.08)
        yield 'plaster', block(xa, xb, y0 + 0.20, y_eave - 0.12, hd - 0.10, hd + 0.10)
        if not is_center:
            # Traditional vermilion-framed temple hinged shutter doors (shitomido) on front bays!
            yield 'doorDark', block(xa, xb, y0 + 0.20, y_eave - 1.15, -hd - 0.06, -hd + 0.06)
            yield 'hashira', block(xa, xb, y0 + 2.45, y0 + 2.65, -hd - 0.10, -hd + 0.10)
    # Left (-X) & Right (+X) white shikkui end walls framed by vermilion pilasters
    for sx in (-1, 1):
        wx = sx * (hw - 0.5)
        yield 'plaster', block(wx - 0.10, wx + 0.10, y0 + 0.20, y_eave - 0.12, -hd + 0.2, hd - 0.2)
        yield 'hashira', block(wx - 0.14, wx + 0.14, y0 + 2.55, y0 + 2.82, -hd, hd)

    # 2. AWE-INSPIRING INTERIOR 10-TIER STEPPED ALTAR GALLERY OF THE 1,001 GOLDEN KANNON!
    # Runs continuously along the rear interior hall (x = -31.0..+31.0, z = -1.6..+5.4) in glowing vermilion & gold!
    # Central raised vermilion lacquer altar dais (Shumidan) + Colossal 3.6m Seated Golden Senju Kannon (Honzon)!
    yield 'hashira', block(-4.2, 4.2, y0 + 0.18, y0 + 1.35, -1.8, 3.6)
    yield 'gold', block(-3.8, 3.8, y0 + 1.35, y0 + 1.65, -1.4, 3.2)
    # Giant golden lotus pedestal + colossal seated Golden Kannon statue + radiating golden lotus halo (kohai)!
    yield 'gold', cylinder_y(1.65, y0 + 1.65, y0 + 2.25, x=0.0, z=0.85, sections=14)
    yield 'gold', cylinder_y(1.15, y0 + 2.25, y0 + 3.95, x=0.0, z=0.85, sections=12)
    yield 'gold', cylinder_y(0.62, y0 + 3.95, y0 + 4.95, x=0.0, z=0.85, sections=12)
    # Towering golden halo mandala & carved overhead wooden lotus canopy!
    yield 'goldDark', block(-2.15, 2.15, y0 + 2.05, y0 + 6.05, 2.15, 2.42)
    yield 'gold', block(-1.75, 1.75, y0 + 2.45, y0 + 5.65, 2.02, 2.20)

    # Flanking Left (x = -30.5..-5.2) & Right (x = +5.2..+30.5) 7-tier Stepped Lacquer Galleries gleaming with Golden Kannon!
    for sx in (-1, 1):
        gx0, gx1 = sorted([sx * 5.2, sx * 30.8])
        for tier in range(6):
            ty0 = y0 + 0.18 + tier * 0.42
            ty1 = ty0 + 0.42
            tz0 = -1.15 + tier * 0.92
            tz1 = tz0 + 0.92
            # Lacquered dark-vermilion stepped altar tier + golden edge trim!
            yield 'doorDark', block(gx0, gx1, y0 + 0.18, ty1, tz0, tz1)
            yield 'goldDark', block(gx0, gx1, ty1 - 0.08, ty1 + 0.02, tz0 - 0.02, tz0 + 0.08)
            # Serried ranks of gleaming standing Golden Thousand-Armed Kannon statues along EVERY tier!
            for kx in np.linspace(gx0 + 0.85, gx1 - 0.85, 13):
                kz = 0.5 * (tz0 + tz1)
                yield 'gold', block(kx - 0.24, kx + 0.24, ty1, ty1 + 1.48, kz - 0.16, kz + 0.16)
                yield 'goldDark', block(kx - 0.16, kx + 0.16, ty1 + 1.48, ty1 + 1.88, kz - 0.14, kz + 0.14)


def _sweeping_irimoya_ceramic_roof_and_kohai():
    """Colossal 75-metre sweeping silver-grey hongawara hip-and-gable (irimoya) roof, gables, shibi & kohai canopy!"""
    y_eave = 6.55
    y_ridge = 14.85
    hw_roof = 37.8   # 75.6m total dramatic roof span!
    hd_roof = 10.65  # Deep overhanging eaves!
    hw_gable = 28.5  # Upper triangular irimoya gable ridge extent!

    # 1. INTERIOR HIDDEN CYPRESS ROOF TRUSSES (NOYANE) SUPPORTING THE MASSIVE CERAMIC TILE ROOF!
    for tx in np.linspace(-hw_gable, hw_gable, 15):
        yield 'purlin', block(tx - 0.14, tx + 0.14, 9.25, 14.55, -0.14, 0.14)
        for sz in (-1, 1):
            yield 'koryo', _beam_between([tx, 7.25, sz * 6.8], [tx, 14.55, 0.0], 0.16, 0.20)
            yield 'purlin', block(tx - 0.12, tx + 0.12, 8.65, 11.45, sz * 3.4 - 0.12, sz * 3.4 + 0.12)
    yield 'purlin', block(-hw_gable, hw_gable, 14.35, 14.75, -0.22, 0.22)

    # 2. SWEEPING CONCAVE SILVER-GREY HONGAWARA HIP-AND-GABLE (IRIMOYA) ROOF SLOPES!
    # Front (-Z) and Rear (+Z) monumental sweeping ceramic-tile slopes (14 courses x 34 bays x 2 sides!)
    n_s = 14
    n_x = 34
    for sz in (-1, 1):
        for j in range(n_s):
            t0, t1 = j / n_s, (j + 1) / n_s
            t_v = t0 + (t1 - t0) * _W
            # Graceful concave Japanese Wayo roof sweep from upturned eave (t=0) up to summit ridge (t=1)!
            zv = sz * (hd_roof * (1.0 - t_v) + 0.16 * t_v)
            yv = y_eave + (y_ridge - y_eave) * (0.45 * t_v + 0.55 * t_v * t_v) + 0.22 * _V
            # Taper half-width cleanly on lower hip skirt (t < 0.45) to upper irimoya gable ridge width!
            hip_frac = np.minimum(1.0, t_v / 0.48)
            hw_t = hw_roof * (1.0 - hip_frac) + hw_gable * hip_frac
            for i in range(n_x):
                u = 2.0 * (i + _U) / n_x - 1.0
                xv = u * hw_t
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

    # Left (-X) & Right (+X) lower sweeping hipped end-roof skirts (t = 0.0 .. 0.48) + white irimoya gables above!
    for sx in (-1, 1):
        for j in range(7):
            t0, t1 = 0.48 * (j / 7.0), 0.48 * ((j + 1) / 7.0)
            t_v = t0 + (t1 - t0) * _W
            frac = t_v / 0.48
            xv = sx * (hw_roof * (1.0 - frac) + hw_gable * frac)
            yv = y_eave + (y_ridge - y_eave) * (0.45 * t_v + 0.55 * t_v * t_v) + 0.22 * _V
            hd_t = hd_roof * (1.0 - t_v) + 0.16 * t_v
            for i in range(8):
                u = 2.0 * (i + _U) / 8.0 - 1.0
                zv = u * hd_t
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

        # Crisp White-Plaster Upper Irimoya End-Gable Wall (x = +/- hw_gable, y = 9.4 .. 14.8 m)!
        gx = sx * (hw_gable - 0.18)
        for k in range(6):
            f0, f1 = 0.48 + 0.52 * (k / 6.0), 0.48 + 0.52 * ((k + 1) / 6.0)
            ya = y_eave + (y_ridge - y_eave) * (0.45 * f0 + 0.55 * f0 * f0)
            yb = y_eave + (y_ridge - y_eave) * (0.45 * f1 + 0.55 * f1 * f1)
            hz_g = max(0.24, hd_roof * (1.0 - f1))
            yield 'plaster', block(gx - 0.16, gx + 0.16, ya, yb, -hz_g, hz_g)
        # Carved dark-timber gable verge bargeboards (hafu) framing both white irimoya gables!
        for sz in (-1, 1):
            yield 'hashira', _beam_between([sx * hw_gable, 9.45, sz * 5.65], [sx * hw_gable, y_ridge + 0.20, 0.0], 0.34, 0.42)

    # 3. MONUMENTAL 58-METRE CERAMIC RIDGE BEAM (OMUNE) & TWIN GILDED BRONZE SHIBI RIDGE FINIALS!
    yield 'ridge', block(-hw_gable - 0.35, hw_gable + 0.35, y_ridge + 0.15, y_ridge + 0.92, -0.45, 0.45)
    yield 'plaster', block(-hw_gable - 0.25, hw_gable + 0.25, y_ridge + 0.45, y_ridge + 0.65, -0.48, 0.48)
    for sx in (-1, 1):
        # Iconic curved owl-tail gilded bronze Shibi ornaments crowning both ends of the monumental ridge!
        yield 'gold', block(sx * (hw_gable - 0.15) - 0.48, sx * (hw_gable - 0.15) + 0.48, y_ridge + 0.85, y_ridge + 2.35, -0.32, 0.32)
        yield 'goldDark', block(sx * (hw_gable + 0.25) - 0.28, sx * (hw_gable + 0.25) + 0.28, y_ridge + 1.45, y_ridge + 2.65, -0.26, 0.26)

    # 4. CENTRAL PROJECTING KOHAI CEREMONIAL ENTRANCE CANOPY OVER THE FRONT STAIRCASE (x = -4.6..4.6, z = -11.4..-7.2)!
    for sx in (-3.8, 3.8):
        yield 'graniteLight', cylinder_y(0.32, 0.0, 0.55, x=sx, z=-10.35, sections=10)
        yield 'hashira', cylinder_y(0.24, 0.55, 5.65, x=sx, z=-10.35, sections=10)
        yield 'hijiki', block(sx - 0.65, sx + 0.65, 5.65, 5.95, -10.55, -10.15)
    yield 'hashira', block(-4.2, 4.2, 5.75, 6.18, -10.55, -10.15)
    # Curved silver-grey kohai entrance porch roof flowing seamlessly into the main front eave!
    for j in range(5):
        t = (j + _W) / 5.0
        zv = -11.45 + 3.85 * t
        yv = 5.95 + 2.15 * (0.45 * t + 0.55 * t * t) + 0.18 * _V
        for i in range(6):
            xa = -5.15 + 10.30 * (i / 6.0)
            xb = -5.15 + 10.30 * ((i + 1) / 6.0)
            xv = xa + (xb - xa) * _U
            yield ('tile' if (i + j) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((xv, yv, zv)))


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Kyoto Sanjusangendo Temple Hall."""
    yield from _plinth_vermilion_colonnade_and_1001_kannon()
    yield from _sweeping_irimoya_ceramic_roof_and_kohai()
