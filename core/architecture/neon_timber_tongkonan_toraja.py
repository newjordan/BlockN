"""Sulawesi Royal Tongkonan & Alang Boat-Roof Ancestral Compound (Tana Toraja, Indonesia).

Monumental nail-free Austronesian heavy timber architecture in Y-up metres:
- Royal Tongkonan ancestral house (23 m prow-to-prow cantilevered saddle-back roof) paired
  with its companion Alang Sura rice granary on palm-trunk stilts with rat-guard discs
- Sulluk Banua seismic substructure: grid of notched ironwood piles (lentong) seated on
  volcanic river boulders, pierced orthogonally by multi-tier interlocking through-ties (roroan)
- Towering front & rear free-standing prow masts (tulak somba) adorned with stacked curved
  water-buffalo horns (tanduk) & carved buffalo head (kabongo)
- Elevated boat-hull plank chamber (kale banua) richly banded in Torajan four-color polychromy
  (ebony black, crimson ochre, golden yellow, chalk white) with carved sunburst gables (lindo)
- Soaring hyperbolic catenary split-bamboo boat-prow roofs (rattiang banua) with exposed
  sweeping curved rafters, stacked ridge purlins, and deep 6 m cantilevers.
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def austronesian_pierced_pile_joint():
    """Precision Torajan nail-free pierced ironwood pile (lentong) + twin roroan ties + floor joist.

    Local frame centered on pile axis X=0, Z=0:
    1. pile_lo / cheeks / pile_mid / cheeks / pile_hi — slotted square ironwood pile (0.40x0.40 m)
       forming two stacked orthogonal through-mortises (X-slot at y=0.20..0.46, Z-slot at y=0.66..0.92)
    2. roroan_x — longitudinal ironwood tie-beam piercing X through lower mortise (y=0.20..0.46)
    3. roroan_z — transverse ironwood tie-beam piercing Z through upper mortise (y=0.66..0.92)
    4. pato     — heavy floor girder notched cleanly over the pile head tenon (y=1.18..1.54)
    5. wedge_x / wedge_z — hardwood cross-locking pins (pasak) wedging both roroan ties!
    """
    # 1. Slotted ironwood pile (x, z in [-0.20, 0.20], y in [-0.50, 1.32])
    yield 'pile', block(-0.20, 0.20, -0.50, 0.20, -0.20, 0.20)
    # Lower X-mortise cheeks (slot Z in [-0.08, 0.08], y in [0.20, 0.46])
    for sz in (-1, 1):
        lo_z, hi_z = sorted((sz * 0.08, sz * 0.20))
        yield 'pile', block(-0.20, 0.20, 0.20, 0.46, lo_z, hi_z)
    yield 'pile', block(-0.20, 0.20, 0.46, 0.66, -0.20, 0.20)
    # Upper Z-mortise cheeks (slot X in [-0.08, 0.08], y in [0.66, 0.92])
    for sx in (-1, 1):
        lo_x, hi_x = sorted((sx * 0.08, sx * 0.20))
        yield 'pile', block(lo_x, hi_x, 0.66, 0.92, -0.20, 0.20)
    # Pile capital shoulder + projecting upper square tenon (y in [1.18, 1.34])
    yield 'pile', block(-0.20, 0.20, 0.92, 1.18, -0.20, 0.20)
    yield 'pile', block(-0.10, 0.10, 1.18, 1.34, -0.10, 0.10)

    # 2. Longitudinal through-tie (roroan_x) piercing X at y=[0.20, 0.46], Z=[-0.08, 0.08]
    yield 'roroanX', block(-1.45, 1.45, 0.20, 0.46, -0.08, 0.08)

    # 3. Transverse through-tie (roroan_z) piercing Z at y=[0.66, 0.92], X=[-0.08, 0.08]
    yield 'roroanZ', block(-0.08, 0.08, 0.66, 0.92, -1.45, 1.45)

    # 4. Heavy notched floor girder (pato) seated onto pile shoulder at y=1.18 with bottom tenon socket!
    pato_prof = [
        (-1.40, 1.18), (-0.10, 1.18), (-0.10, 1.34), (0.10, 1.34),
        (0.10, 1.18), (1.40, 1.18), (1.40, 1.54), (-1.40, 1.54),
    ]
    yield 'pato', extrude_profile(pato_prof, 0.32)

    # 5. Twin hardwood locking pins (pasak) outside pile cheeks preventing tie withdrawal
    yield 'gold', block(0.24, 0.34, 0.10, 0.56, -0.05, 0.05)   # locks roroan_x
    yield 'gold', block(-0.05, 0.05, 0.56, 1.02, 0.24, 0.34)   # locks roroan_z


def _saddle_roof_surface(u, v, half_len, half_w_mid, half_w_prow, y_eave_mid, y_ridge_mid, prow_lift, eave_lift):
    """Parametric Torajan hyperbolic catenary boat-prow roof surface.

    u in [0, 1]: 0 at outer eave, 1 at spine ridge
    v in [-1, 1]: longitudinal coordinate along Z (-1 = North front prow, +1 = South rear prow)
    """
    v2 = v * v
    v4 = v2 * v2
    # Width narrows slightly then flares dramatically outward at the knife-sharp prows
    # Eave projects further at the prows, ridge projects even further (authentic overhanging keel!)
    z_eave = half_len * 0.72 * v
    z_ridge = half_len * v
    z = z_eave + (z_ridge - z_eave) * (u ** 0.85)
    # Local roof half-width tapers inward toward the narrow soaring prow tips
    hw = (half_w_mid + (half_w_prow - half_w_mid) * v2) * (1.0 - u)
    # Dramatic concave catenary dip in the middle, rocketing skyward at both prows!
    y_ridge = y_ridge_mid + prow_lift * (0.45 * v2 + 0.55 * v4)
    y_eave = y_eave_mid + eave_lift * (0.50 * v2 + 0.50 * v4)
    # Steep bowed arch cross-section from eave up to ridge
    y = y_eave + (y_ridge - y_eave) * (0.35 * u + 0.65 * (u ** 1.45))
    return hw, y, z


def _buffalo_horns(x_mast, z_mast, z_dir, y_start, count=8, scale=1.0):
    """Stacked ceremonial Torajan water-buffalo horns (tanduk) mounted up the tulak somba prow mast."""
    for k in range(count):
        yh = y_start + k * (0.48 * scale)
        span = (0.72 + 0.06 * k) * scale
        # Skull mount block on mast face
        yield 'white', block(x_mast - 0.14 * scale, x_mast + 0.14 * scale,
                             yh - 0.10 * scale, yh + 0.14 * scale,
                             z_mast + z_dir * 0.18 - 0.10, z_mast + z_dir * 0.18 + 0.10)
        # Twin sweeping curved horns arching outward along +/- X and upward!
        for sx in (-1, 1):
            for seg in range(4):
                t = (seg + _U) / 4.0
                hx = x_mast + sx * (0.12 * scale + span * t)
                hy = yh + (0.04 + 0.36 * (t ** 1.8)) * scale + (0.08 - 0.05 * t) * scale * _V
                hz = z_mast + z_dir * (0.24 + 0.22 * t) * scale + (-0.04 + 0.08 * _W) * scale
                yield 'ebony', hex_solid(np.column_stack((hx, hy, hz)))


def _tongkonan_unit(cx, cz, scale=1.0, is_alang=False):
    """Build either a monumental Royal Tongkonan house (scale=1.0) or companion Alang granary."""
    s = scale
    # Plan extents of raised chamber
    ch_x = (2.35 if not is_alang else 1.75) * s
    ch_z = (5.20 if not is_alang else 3.20) * s
    floor_y = (2.85 if not is_alang else 2.55) * s
    wall_top_y = (5.55 if not is_alang else 4.65) * s

    # 1. Substructure (Sulluk Banua): pierced ironwood pile grid (Tongkonan) OR smooth palm stilts (Alang)
    if not is_alang:
        pxs = (-ch_x, -ch_x * 0.34, ch_x * 0.34, ch_x)
        pzs = (-ch_z, -ch_z * 0.6, -ch_z * 0.2, ch_z * 0.2, ch_z * 0.6, ch_z)
        for px in pxs:
            for pz in pzs:
                # River boulder stone footing (batu)
                yield 'stone', cylinder_y(0.28 * s, 0.0, 0.32 * s, x=cx + px, z=cz + pz, sections=10)
                # Square ironwood pile (lentong)
                yield 'pile', block(cx + px - 0.14 * s, cx + px + 0.14 * s,
                                    0.32 * s, floor_y, cz + pz - 0.14 * s, cz + pz + 0.14 * s)
        # Interlocking orthogonal roroan through-ties piercing ALL piles at two vertical levels!
        for ty in (1.10 * s, 2.05 * s):
            for px in pxs:
                yield 'roroanZ', block(cx + px - 0.07 * s, cx + px + 0.07 * s,
                                       ty, ty + 0.22 * s, cz - ch_z - 0.55 * s, cz + ch_z + 0.55 * s)
            for pz in pzs:
                yield 'roroanX', block(cx - ch_x - 0.55 * s, cx + ch_x + 0.55 * s,
                                       ty + 0.22 * s, ty + 0.44 * s, cz + pz - 0.07 * s, cz + pz + 0.07 * s)
    else:
        # Alang Sura rice granary: 6 smooth cylindrical palm-trunk stilts with wooden rat-guard discs!
        for px in (-ch_x * 0.85, ch_x * 0.85):
            for pz in (-ch_z * 0.85, 0.0, ch_z * 0.85):
                yield 'stone', cylinder_y(0.30 * s, 0.0, 0.28 * s, x=cx + px, z=cz + pz, sections=10)
                yield 'palm', cylinder_y(0.18 * s, 0.28 * s, floor_y, x=cx + px, z=cz + pz, sections=14)
                # Broad circular wooden rat-guard disc (lelleng) near top of each stilt!
                yield 'pato', cylinder_y(0.46 * s, floor_y - 0.38 * s, floor_y - 0.26 * s, x=cx + px, z=cz + pz, sections=14)
        # Resting bench deck (bale-bale) suspended between stilts underneath the granary
        yield 'board', block(cx - ch_x * 0.9, cx + ch_x * 0.9, 0.85 * s, 1.02 * s, cz - ch_z * 0.9, cz + ch_z * 0.9)

    # 2. Heavy Cantilevered Floor Girder Platform (Pato) & Plank Floor
    yield 'pato', block(cx - ch_x - 0.35 * s, cx + ch_x + 0.35 * s,
                        floor_y - 0.24 * s, floor_y + 0.14 * s,
                        cz - ch_z - 0.45 * s, cz + ch_z + 0.45 * s)
    for k in range(18):
        z0 = cz - ch_z + k * (2.0 * ch_z / 18.0)
        yield 'board', block(cx - ch_x, cx + ch_x, floor_y + 0.14 * s, floor_y + 0.26 * s,
                             z0, z0 + (2.0 * ch_z / 18.0) - 0.02)

    # 3. Elevated Flared Boat-Hull Chamber (Kale Banua) with Torajan Four-Color Polychromy!
    # Side walls flare slightly outward as they rise (classic Austronesian boat-hull batter)
    n_bands = 6
    band_roles = ('ebony', 'red', 'gold', 'white', 'red', 'ebony')
    for b_i in range(n_bands):
        t0, t1 = b_i / n_bands, (b_i + 1) / n_bands
        y0 = floor_y + 0.26 * s + (wall_top_y - floor_y - 0.26 * s) * t0
        y1 = floor_y + 0.26 * s + (wall_top_y - floor_y - 0.26 * s) * t1
        flare0 = 0.28 * s * t0
        flare1 = 0.28 * s * t1
        role = band_roles[b_i]
        # Left & right side walls (+/- X)
        for sx in (-1, 1):
            w_m = hex_solid(np.column_stack((
                cx + sx * (ch_x + flare0 + (flare1 - flare0) * _V + 0.12 * s * _U),
                y0 + (y1 - y0) * _V,
                cz + (-ch_z + 2.0 * ch_z * _W),
            )))
            yield role, w_m
        # Front (-Z) and Rear (+Z) end walls (leave carved front door opening on middle bands of Tongkonan)
        for sz in (-1, 1):
            z_pos = cz + sz * (ch_z + flare0 * 0.6)
            if not is_alang and sz < 0 and 0 < b_i < 4:
                # Front facade flanking panels around carved wooden entrance doorway
                for sx in (-1, 1):
                    lo_x, hi_x = sorted((cx + sx * 0.55 * s, cx + sx * (ch_x + flare0)))
                    yield role, block(lo_x, hi_x, y0, y1, z_pos - 0.08 * s, z_pos + 0.08 * s)
            else:
                yield role, block(cx - ch_x - flare0, cx + ch_x + flare0, y0, y1, z_pos - 0.08 * s, z_pos + 0.08 * s)

    # Interior structural timber wall posts, tie-beams & hearth inside Kale Banua
    if not is_alang:
        for sx in (-ch_x + 0.2, ch_x - 0.2):
            for pz in (-ch_z * 0.85, -ch_z * 0.25, ch_z * 0.25, ch_z * 0.85):
                yield 'pile', block(cx + sx - 0.12, cx + sx + 0.12, floor_y + 0.25, wall_top_y + 2.6,
                                    cz + pz - 0.12, cz + pz + 0.12)
        for pz in (-ch_z * 0.85, -ch_z * 0.25, ch_z * 0.25, ch_z * 0.85):
            yield 'roroanX', block(cx - ch_x - 0.3, cx + ch_x + 0.3, wall_top_y - 0.15, wall_top_y + 0.18,
                                   cz + pz - 0.12, cz + pz + 0.12)
        # Interior ceremonial stone hearth (dapo)
        yield 'stone', block(cx - 0.75, cx + 0.75, floor_y + 0.26, floor_y + 0.62, cz - 0.75, cz + 0.75)

    # 4. Towering Free-Standing Front & Rear Boat-Prow Support Masts (Tulak Somba) + Buffalo Horns!
    half_len = (11.5 if not is_alang else 7.4) * s
    half_w_mid = (3.85 if not is_alang else 2.85) * s
    half_w_prow = (2.15 if not is_alang else 1.55) * s
    y_eave_mid = (4.95 if not is_alang else 4.25) * s
    y_ridge_mid = (10.35 if not is_alang else 8.10) * s
    prow_lift = (5.85 if not is_alang else 4.15) * s
    eave_lift = (4.45 if not is_alang else 3.15) * s

    if not is_alang:
        for sz in (-1, 1):
            zm = cz + sz * (half_len * 0.80)
            # Compute exact soffit height under the overhanging boat-prow at zm
            _, y_prow_top, _ = _saddle_roof_surface(
                1.0, sz * 0.80, half_len, half_w_mid, half_w_prow, y_eave_mid, y_ridge_mid, prow_lift, eave_lift
            )
            yield 'stone', cylinder_y(0.42 * s, 0.0, 0.36 * s, x=cx, z=zm, sections=12)
            yield 'mast', cylinder_y(0.24 * s, 0.36 * s, y_prow_top - 0.22, x=cx, z=zm, sections=14)
            # Carved wooden prow-support saddle bracket tucked cleanly underneath the ridge soffit
            yield 'red', block(cx - 0.24 * s, cx + 0.24 * s, y_prow_top - 0.72, y_prow_top - 0.28,
                               zm - 0.36 * s, zm + 0.36 * s)
            # Angled strut connecting front chamber wall out to the soaring prow mast
            strut = hex_solid(np.column_stack((
                cx - 0.12 * s + 0.24 * s * _U,
                wall_top_y + 1.8 * _W + 0.22 * _V,
                cz + sz * (ch_z + (half_len * 0.80 - ch_z) * _W),
            )))
            yield 'roroanZ', strut
        # Stack 8 pairs of ceremonial carved water-buffalo horns (tanduk) up the NORTH (-Z) front mast!
        yield from _buffalo_horns(cx, cz - half_len * 0.80, z_dir=-1, y_start=2.2 * s, count=8, scale=s)

    # 5. Soaring Hyperbolic Catenary Split-Bamboo Boat-Prow Roof (Rattiang Banua)!
    n_v = 48 if not is_alang else 32
    n_u = 16 if not is_alang else 12
    for sx in (-1, 1):
        for j in range(n_v):
            v0 = -1.0 + 2.0 * j / n_v
            v1 = -1.0 + 2.0 * (j + 1) / n_v
            v = v0 + (v1 - v0) * _W
            for i in range(n_u):
                u0 = i / n_u
                u1 = (i + 1) / n_u
                u = u0 + (u1 - u0) * _U
                hw, y, z = _saddle_roof_surface(
                    u, v, half_len, half_w_mid, half_w_prow, y_eave_mid, y_ridge_mid, prow_lift, eave_lift
                )
                role = ('bambu', 'bambuDark', 'thatch')[(i * 3 + j * 5) % 3]
                yield role, hex_solid(np.column_stack((cx + sx * hw, y + 0.16 * s * _V, cz + z)))
                # Exposed radial bamboo rafters underneath the soaring boat-prow roof!
                if j % 2 == 0 and i % 2 == 0:
                    yield 'rafter', hex_solid(np.column_stack((cx + sx * hw, y - 0.18 * s + 0.18 * s * _V, cz + z)))

    # Sweeping curved ridge spine beam (bubungan) & polychrome gable screens (lindo) under prows!
    for j in range(n_v):
        v0 = -1.0 + 2.0 * j / n_v
        v1 = -1.0 + 2.0 * (j + 1) / n_v
        v = v0 + (v1 - v0) * _W
        _, yr, zr = _saddle_roof_surface(
            1.0, v, half_len, half_w_mid, half_w_prow, y_eave_mid, y_ridge_mid, prow_lift, eave_lift
        )
        yield 'ridge', hex_solid(np.column_stack((
            cx - 0.18 * s + 0.36 * s * _U,
            yr + 0.14 * s + 0.32 * s * _V,
            cz + zr,
        )))
    # Carved triangular polychrome gable panels (lindo) closing both ends of the upper roof volume!
    for sz in (-1, 1):
        v_end = sz * 0.62
        for i in range(8):
            u0 = i / 8.0
            u1 = (i + 1) / 8.0
            u = u0 + (u1 - u0) * _U
            hw, y_r, z_r = _saddle_roof_surface(
                u, v_end, half_len, half_w_mid, half_w_prow, y_eave_mid, y_ridge_mid, prow_lift, eave_lift
            )
            y_base = wall_top_y - 0.10
            for sx in (-1, 1):
                role = ('red', 'gold', 'ebony', 'white')[i % 4]
                yield role, hex_solid(np.column_stack((
                    cx + sx * hw,
                    y_base + np.maximum(0.12, y_r - y_base) * _V,
                    cz + sz * ch_z + (-0.08 + 0.16 * _W) * s,
                )))


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of the Toraja Tongkonan Compound."""
    # Ceremonial highland village courtyard + volcanic stone paving & Torajan megalithic menhirs (simbuang)
    yield 'ground', block(-18.0, 18.0, -0.45, 0.0, -17.0, 17.0)
    yield 'stoneLight', block(-13.5, 13.5, -0.04, 0.06, -13.5, 13.5)
    # Three ritual standing megalithic stones (simbuang) at courtyard front
    for sx, sh in ((-10.5, 2.4), (-9.2, 1.85), (-11.6, 1.55)):
        yield 'stone', cylinder_y(0.26, 0.0, sh, x=sx, z=-11.2, sections=7)

    # 1. Monumental Royal Tongkonan Ancestral Hall (centered at x = -3.8, z = 0.0)
    yield from _tongkonan_unit(cx=-3.8, cz=0.0, scale=1.0, is_alang=False)

    # 2. Companion Royal Alang Sura Rice Granary (centered at x = +6.4, z = 0.0)
    yield from _tongkonan_unit(cx=6.4, cz=0.0, scale=0.88, is_alang=True)
