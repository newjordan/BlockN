"""Izumo Taisha Grand Sanctuary (Taisha-zukuri, Shimane): ancient sky-reaching Shinto
masterpiece — elevated hinoki cypress sanctuary on nine colossal round columns including
the sacred central Shin-no-mihashira heart pillar, asymmetric east-bay covered Kizahashi
stairway, soaring concave hiwadabuki gable roof crowned by giant crossed Chigi forked
rafters & golden-banded Katsuogi ridge logs, Tamagaki sacred fence, and braided Shimenawa gate.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    solid,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference South Chigi Crossed Ridge-Lap (Aikaki) & Ridge Beam Lock station for tests & Panel 04 closeup
CHIGI_STATION = (0.0, 20.6, -5.8)


def chigi_ridge_cross_joint(
    cx: float,
    y_ridge: float,
    cz: float,
    arm_down: float = 2.6,
    arm_up: float = 4.5,
    slope_x: float = 0.62,
    thick_z: float = 0.42,
    bar_w: float = 0.44,
):
    """Authentic Izumo Taisha crossed Chigi forked-rafter half-lap (aikaki) locking over the ridge beam.

    Two colossal inclined hinoki rafters (`kanawa_a` sloping up-right, `kanawa_b` sloping up-left)
    cross at `(cx, y_ridge, cz)` in complementary Z-half-lap cheeks (`[cz-t/2, cz]` and `[cz, cz+t/2]`),
    straddling the longitudinal ridge beam (`spine`) and pinned through the crossing center by a
    heavy gilded draw-pin (`shachi_sen`), with gilded tip-caps (`gold`) at both skyward forks!
    """
    ht = thick_z / 2.0
    hw = bar_w / 2.0
    # Inclined rafter vectors: direction (s * slope_x, 1.0)
    for idx, (s, z0, z1, role) in enumerate([
        (1, cz - ht, cz, "kanawa_a"),
        (-1, cz, cz + ht, "kanawa_b"),
    ]):
        # Bottom point (-arm_down), top point (+arm_up) along slope
        x0, y0 = cx - s * slope_x * arm_down, y_ridge - arm_down
        x1, y1 = cx + s * slope_x * arm_up, y_ridge + arm_up
        # Perpendicular offset in XY plane for bar width
        norm = (1.0 + slope_x * slope_x) ** 0.5
        nx, ny = -1.0 / norm * hw, s * slope_x / norm * hw
        prof = [
            (x0 - nx, y0 - ny),
            (x0 + nx, y0 + ny),
            (x1 + nx, y1 + ny),
            (x1 - nx, y1 - ny),
        ]
        yield role, extrude_xy(prof, z0, z1)
        # Gilded bronze finial sleeve at the skyward tip of each Chigi fork!
        xt0, yt0 = cx + s * slope_x * (arm_up - 0.65), y_ridge + (arm_up - 0.65)
        prof_cap = [
            (xt0 - nx * 1.12, yt0 - ny * 1.12),
            (xt0 + nx * 1.12, yt0 + ny * 1.12),
            (x1 + nx * 1.12, y1 + ny * 1.12),
            (x1 - nx * 1.12, y1 - ny * 1.12),
        ]
        yield "gold", extrude_xy(prof_cap, z0 - 0.03, z1 + 0.03)

    # Transverse locking draw-pin (shachi_sen) piercing BOTH half-lapped Chigi cheeks squarely at the crossing!
    yield "shachi_sen", block(cx - 0.14, cx + 0.14, y_ridge - 0.14, y_ridge + 0.14, cz - ht - 0.22, cz + ht + 0.22)
    # Bearing ridge beam cradle directly beneath the Chigi crossing
    yield "spine", block(cx - 0.34, cx + 0.34, y_ridge - 0.78, y_ridge - 0.14, cz - 0.95, cz + 0.95)


def _katsuogi_log(cx: float, y: float, cz: float, length: float = 5.4, r_mid: float = 0.56, r_end: float = 0.38):
    """Tapered horizontal cylindrical Shinto Katsuogi ridge billet with gilded end caps & center band."""
    # Two opposing tapered frustums rotated horizontally along X!
    for s in SIDES:
        m = taper_cylinder_y(0.0, 0.0, 0.0, length / 2.0, r_mid, r_end, sections=16)
        v = m.vertices.copy()
        # Rotate Y -> s * X
        m.vertices = np.column_stack((cx + s * v[:, 1], y + v[:, 0], cz + v[:, 2]))
        yield "dark_wood", ensure_outward(m)
        # Gilded bronze cap sleeve near each tapered tip
        cap = taper_cylinder_y(0.0, 0.0, length / 2.0 - 0.48, length / 2.0 + 0.04, r_end + 0.05, r_end + 0.02, sections=16)
        vc = cap.vertices.copy()
        cap.vertices = np.column_stack((cx + s * vc[:, 1], y + vc[:, 0], cz + vc[:, 2]))
        yield "gold", ensure_outward(cap)
    # Central gilded collar band
    band = cylinder_y(0.0, 0.0, -0.22, 0.22, r_mid + 0.04, sections=16)
    vb = band.vertices.copy()
    band.vertices = np.column_stack((cx + vb[:, 1], y + vb[:, 0], cz + vb[:, 2]))
    yield "gold", ensure_outward(band)


def _honden_sanctuary():
    """Elevated 2x2-bay Taisha-zukuri Grand Hall on 9 giant cypress pillars + sacred Shin-no-mihashira."""
    y_floor = 4.35
    y_eave = 10.65
    a, b = 5.4, 5.4

    # White sacred river-pebble inner terrace & dressed stone base stones (soseki)
    yield "approach", block(-16.5, 16.5, -0.45, 0.0, -17.5, 14.5)
    yield "ishi", block(-8.4, 8.4, 0.0, 0.55, -8.4, 8.4)
    yield "sangi", block(-7.6, 7.6, 0.55, 0.85, -7.6, 7.6)

    # 1) Sacred Central Heart Pillar (Shin-no-mihashira) rising straight from ground to the soaring ridge at y = 20.4!
    yield "shinbashira", taper_cylinder_y(0.0, 0.0, 0.0, 20.3, 0.66, 0.46, sections=18)

    # 2) Eight massive perimeter round cypress pillars (Uzubashira + corner posts) in the 3x3 sacred grid!
    for x in (-a, 0.0, a):
        for z in (-b, 0.0, b):
            if x == 0.0 and z == 0.0:
                continue
            # Central front & rear gable posts (Uzubashira) rise higher to support the gable ridge!
            top_h = 19.8 if (x == 0.0 and abs(z) == b) else y_eave
            yield "ishi", cylinder_y(x, z, 0.85, 1.25, 0.64, sections=14)
            yield "hashira", taper_cylinder_y(x, z, 1.25, top_h, 0.50, 0.42, sections=16)

    # Heavy under-floor stilted tie-beam lattice (koshi-nuki) & cantilevered floor beams supporting the raised sanctuary!
    for yn in (2.35, y_floor - 0.55):
        for z in (-b, 0.0, b):
            yield "nuki", block(-a - 0.8, a + 0.8, yn, yn + 0.38, z - 0.18, z + 0.18)
        for x in (-a, 0.0, a):
            yield "nuki", block(x - 0.18, x + 0.18, yn, yn + 0.38, -b - 0.8, b + 0.8)

    # Wide unpainted hinoki veranda (engawa) & sacred sanctuary planked floor deck at y = 4.35
    va, vb = a + 1.95, b + 1.95
    for x in np.linspace(-va + 0.3, va - 0.3, 14):
        yield "joist", block(x - 0.09, x + 0.09, y_floor - 0.32, y_floor - 0.12, -vb, vb)
    zs_fl = np.linspace(-vb, vb, 26)
    for z0, z1 in zip(zs_fl[:-1], zs_fl[1:]):
        yield "board", block(-va, va, y_floor - 0.12, y_floor, z0, z1 - 0.02)

    # Unpainted cypress koran veranda balustrade (leaving open landing on right/east south bay x in [0.5, 4.9] for Kizahashi stair!)
    yield from balustrade_run(-va, -vb, 0.4, -vb, y_floor, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(5.0, -vb, va, -vb, y_floor, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(-va, vb, va, vb, y_floor, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(-va, -vb, -va, vb, y_floor, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(va, -vb, va, vb, y_floor, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")

    # Sanctuary hinoki horizontal planked walls (itakabe) with gilded metal ornaments & right-bay sacred entrance doors!
    for z in (-b, b):
        for i, (x0, x1) in enumerate([(-a, 0.0), (0.0, a)]):
            if z < 0 and i == 1:
                # Right (East) South Bay: Double sacred cypress portal doors framed in gold fittings!
                yield "dark_wood", block(x0 + 0.45, x1 - 0.45, y_floor, y_eave - 1.35, z - 0.14, z + 0.14)
                yield "gold", block(x0 + 0.45, x1 - 0.45, y_eave - 1.35, y_eave - 1.10, z - 0.18, z + 0.18)
                yield "board", block(x0 + 0.45, x1 - 0.45, y_eave - 1.10, y_eave - 0.42, z - 0.12, z + 0.12)
            else:
                yield "board", block(x0 + 0.45, x1 - 0.45, y_floor, y_eave - 0.42, z - 0.14, z + 0.14)
                # Horizontal golden/dark wall band battens
                for yh in (y_floor + 1.8, y_floor + 3.8):
                    yield "nuki", block(x0 + 0.45, x1 - 0.45, yh, yh + 0.24, z - 0.22, z + 0.22)
    for x in (-a, a):
        for z0, z1 in [(-b, 0.0), (0.0, b)]:
            yield "board", block(x - 0.14, x + 0.14, y_floor, y_eave - 0.42, z0 + 0.45, z1 - 0.45)
            for yh in (y_floor + 1.8, y_floor + 3.8):
                yield "nuki", block(x - 0.22, x + 0.22, yh, yh + 0.24, z0 + 0.45, z1 - 0.45)

    # Interior sacred partition & gilded divine seat (Gozaza — facing west inside the SE quadrant, authentic Izumo plan!)
    yield "dais", block(-4.2, -0.8, y_floor, y_floor + 0.85, 0.6, 4.2)
    yield "gold", block(-3.6, -1.4, y_floor + 0.85, y_floor + 3.45, 1.2, 3.6)
    yield "vermilion", block(-3.8, -1.2, y_floor + 3.45, y_floor + 3.85, 1.0, 3.8)
    # Interior tie beams & stepped tokyo cornice brackets
    for z in (-b, 0.0, b):
        yield "keta", block(-a - 0.4, a + 0.4, y_eave - 0.42, y_eave, z - 0.22, z + 0.22)
    for x in (-a, 0.0, a):
        yield "keta", block(x - 0.22, x + 0.22, y_eave - 0.42, y_eave, -b - 0.4, b + 0.4)
    for sx in SIDES:
        for z in np.linspace(-b, b, 5):
            yield from tokyo_bracket(sx * a, y_eave, z, sx, scale=0.92, axis="x")

    # 3) MONUMENTAL ASYMMETRIC COVERED STAIRWAY (Kizahashi) descending on the East/Right South Bay (x in [0.5, 4.9])!
    sx_lo, sx_hi = 0.55, 4.85
    z_top, z_bot = -vb, -12.6
    n_st = 15
    for i in range(n_st):
        t0, t1 = i / n_st, (i + 1) / n_st
        za = z_bot + (z_top - z_bot) * t0
        zb = z_bot + (z_top - z_bot) * t1
        yt = 0.25 + (y_floor - 0.25) * t1
        yield "tread", block(sx_lo, sx_hi, yt - 0.24, yt, za, zb)
    # Stepped inclined stair stringers & crimson-tipped cypress handrails
    for sx in (sx_lo - 0.14, sx_hi + 0.14):
        xs = (sx - 0.10) + 0.20 * _U
        zs = z_bot + (z_top - z_bot) * _W
        ys = 0.25 + (y_floor - 0.25) * _W + 0.35 * _V
        yield "string", solid(np.column_stack((xs, ys, zs)))
        ys_r = 1.25 + (y_floor - 0.25) * _W + 0.14 * _V
        yield "hashira", solid(np.column_stack((xs, ys_r, zs)))
    # Four slender hinoki canopy columns & gracefully curving cypress-bark roof (Kizahashi-yane) over the staircase!
    for sx in (sx_lo - 0.15, sx_hi + 0.15):
        yield "ishi", cylinder_y(sx, z_bot - 0.2, 0.0, 0.45, 0.28, sections=10)
        yield "hashira", cylinder_y(sx, z_bot - 0.2, 0.45, 5.15, 0.20, sections=12)
        yield "hashira", cylinder_y(sx, -9.8, 1.85, 7.15, 0.20, sections=12)
    # Concave curving staircase canopy roof sweeping down from y = 9.4 (at z = -5.8) to y = 5.0 (at z = -13.4)
    n_cr = 10
    for j in range(n_cr):
        t0, t1 = j / n_cr, (j + 1) / n_cr
        t = t0 + (t1 - t0) * _W
        z = -13.5 + (7.8) * t
        h = 5.05 + 4.65 * (0.48 * t + 0.52 * t * t)
        x = (sx_lo - 1.15) + (sx_hi - sx_lo + 2.30) * _U
        yield "dark_wood", solid(np.column_stack((x, h + 0.24 * _V, z)))
        if j % 2 == 0:
            for rx in np.linspace(sx_lo - 0.8, sx_hi + 0.8, 7):
                yield "taruki", solid(np.column_stack((rx - 0.06 + 0.12 * _U, h - 0.16 + 0.16 * _V, z)))

    # 4) COLOSSAL SOARING CONCAVE KIRIZUMA GABLE ROOF (Hiwadabuki Cypress-Bark, y = 10.6..20.8 m!)
    roof_half_x = 10.4
    roof_half_z = 8.4
    y_eave_roof = 10.75
    roof_rise = 9.65

    def gable_y(u_abs: float) -> float:
        # u_abs = 0 at ridge (x=0), 1 at outer eave (|x|=roof_half_x): deep concave Taisha curve!
        s = 1.0 - u_abs
        return y_eave_roof + roof_rise * (0.36 * s + 0.64 * s * s)

    # Thick layered cypress-bark roof slopes running along Z from -roof_half_z to +roof_half_z!
    n_slope = 24
    n_len = 36
    for side_x in SIDES:
        for i in range(n_len):
            za = -roof_half_z + (2.0 * roof_half_z) * i / n_len
            zb = -roof_half_z + (2.0 * roof_half_z) * (i + 1) / n_len
            for j in range(n_slope):
                u0, u1 = j / n_slope, (j + 1) / n_slope
                u = u0 + (u1 - u0) * _U
                x = side_x * roof_half_x * u
                z = za + (zb - za) * _W
                # Subtle upward sweep at gable front/rear ends (minori)
                end_lift = 0.42 * ((abs(0.5 * (za + zb)) / roof_half_z) ** 4) * (1.0 - u)
                h = y_eave_roof + roof_rise * (0.36 * (1.0 - u) + 0.64 * ((1.0 - u) ** 2)) + end_lift
                yield "dark_wood", solid(np.column_stack((x, h + 0.34 * _V, z)))
                if j == n_slope - 1:
                    yield "hashira", solid(np.column_stack((x, h - 0.24 + 0.14 * _V, z)))
                if i % 2 == 0:
                    zc = 0.5 * (za + zb)
                    yield "taruki", solid(np.column_stack((x, h - 0.22 + 0.22 * _V, zc - 0.08 + 0.16 * _W)))

    # Gable end vertical hinoki boarding (tsuma-kabe) closed cleanly down to y_eave = 10.65 across [-a, +a]!
    u_wall = a / roof_half_x
    pts_gable = [(-a, y_eave)]
    for k in range(n_slope, -1, -1):
        u = u_wall * (k / n_slope)
        pts_gable.append((-roof_half_x * u, gable_y(u)))
    for k in range(1, n_slope + 1):
        u = u_wall * (k / n_slope)
        pts_gable.append((roof_half_x * u, gable_y(u)))
    pts_gable.append((a, y_eave))
    for sz in SIDES:
        yield "board", extrude_xy(pts_gable, sz * b - 0.16, sz * b + 0.16)
        # Heavy curved gable bargeboards (hafu) & gilded gegyo ornaments at z = ±roof_half_z
        for side_x in SIDES:
            for j in range(n_slope):
                u0, u1 = j / n_slope, (j + 1) / n_slope
                u = u0 + (u1 - u0) * _U
                x = side_x * roof_half_x * u
                h = y_eave_roof + roof_rise * (0.36 * (1.0 - u) + 0.64 * ((1.0 - u) ** 2)) + 0.42 * (1.0 - u)
                z_b0 = sz * (roof_half_z - 0.35)
                z_b1 = sz * (roof_half_z + 0.12)
                yield "soot", solid(np.column_stack((x, h - 0.45 + 0.52 * _V, min(z_b0, z_b1) + abs(z_b1 - z_b0) * _W)))
        yield "gold", block(-0.38, 0.38, y_eave_roof + roof_rise - 1.45, y_eave_roof + roof_rise - 0.25, sz * roof_half_z - 0.18, sz * roof_half_z + 0.18)

    # Massive Multi-Course Main Ridge (Omune) with Gilded Ridge Crest!
    y_ridge = y_eave_roof + roof_rise + 0.30  # 20.70
    yield "soot", block(-0.68, 0.68, y_ridge - 0.15, y_ridge + 0.65, -roof_half_z - 0.35, roof_half_z + 0.35)
    yield "gold", block(-0.74, 0.74, y_ridge + 0.65, y_ridge + 0.88, -roof_half_z - 0.42, roof_half_z + 0.42)

    # 5) GIANT CROSSED CHIGI FORKED RAFTERS at BOTH Gable Ends (South Chigi = explicit Panel 04 joinery specimen!)
    yield from chigi_ridge_cross_joint(CHIGI_STATION[0], CHIGI_STATION[1], CHIGI_STATION[2])
    yield from chigi_ridge_cross_joint(0.0, CHIGI_STATION[1], 5.8)

    # 6) THREE COLOSSAL GOLDEN-BANDED KATSUOGI RIDGE BILLETS resting along the 17-metre ridge!
    for kz in (-3.2, 0.0, 3.2):
        yield from _katsuogi_log(0.0, y_ridge + 1.38, kz, length=5.2, r_mid=0.56, r_end=0.38)


def _tamagaki_fence_and_shimenawa_gate():
    """Unpainted cypress Tamagaki sacred enclosure fence & front Hachiasu-mon gate with giant braided Shimenawa rope!"""
    fx, fz_s, fz_n = 15.2, -15.8, 13.0
    h_f = 2.65
    # Perimeter stone curbing & vertical hinoki palisade fence on North, East, West, and flanking South
    for s in SIDES:
        yield "ishi", block(s * fx - 0.28, s * fx + 0.28, 0.0, 0.42, fz_s, fz_n)
        yield "hashira", block(s * fx - 0.16, s * fx + 0.16, h_f - 0.25, h_f, fz_s, fz_n)
        yield "dark_wood", block(s * fx - 0.35, s * fx + 0.35, h_f, h_f + 0.24, fz_s, fz_n)
        for z in np.linspace(fz_s + 0.4, fz_n - 0.4, 34):
            yield "board", block(s * fx - 0.09, s * fx + 0.09, 0.42, h_f - 0.25, z - 0.18, z + 0.18)
    # North rear fence
    yield "ishi", block(-fx, fx, 0.0, 0.42, fz_n - 0.28, fz_n + 0.28)
    yield "dark_wood", block(-fx, fx, h_f, h_f + 0.24, fz_n - 0.35, fz_n + 0.35)
    for x in np.linspace(-fx + 0.4, fx - 0.4, 36):
        yield "board", block(x - 0.18, x + 0.18, 0.42, h_f, fz_n - 0.09, fz_n + 0.09)
    # South fence segments flanking the ceremonial front Shimenawa gate (open at x in [-4.0, 4.0])
    for xa, xb in ((-fx, -4.0), (4.0, fx)):
        yield "ishi", block(xa, xb, 0.0, 0.42, fz_s - 0.28, fz_s + 0.28)
        yield "dark_wood", block(xa, xb, h_f, h_f + 0.24, fz_s - 0.35, fz_s + 0.35)
        for x in np.linspace(xa + 0.4, xb - 0.4, 14):
            yield "board", block(x - 0.18, x + 0.18, 0.42, h_f, fz_s - 0.09, fz_s + 0.09)

    # Front Hachiasu-mon Gate (z = fz_s = -15.8) with Izumo's iconic giant braided Shimenawa sacred rope!
    gz = fz_s
    for sx in (-3.8, -1.8, 1.8, 3.8):
        for sz in (-1.2, 1.2):
            yield "hashira", cylinder_y(sx, gz + sz, 0.0, 4.8, 0.22, sections=10)
    yield "keta", block(-4.2, 4.2, 4.5, 4.88, gz - 1.35, gz - 1.05)
    yield "keta", block(-4.2, 4.2, 4.5, 4.88, gz + 1.05, gz + 1.35)
    # Gate sweeping dark bark gable roof
    for sz in SIDES:
        for j in range(6):
            t0, t1 = j / 6, (j + 1) / 6
            t = t0 + (t1 - t0) * _W
            z = gz + sz * 2.4 * (1.0 - t)
            h = 4.95 + 2.35 * (0.45 * t + 0.55 * t * t)
            x = -5.2 + 10.4 * _U
            yield "dark_wood", solid(np.column_stack((x, h + 0.22 * _V, z)))
    yield "soot", block(-5.4, 5.4, 7.35, 7.72, gz - 0.25, gz + 0.25)

    # Colossal Braided Golden-Straw SHIMENAWA Sacred Rope hanging across the front gate lintel!
    n_rope = 16
    for i in range(n_rope):
        u0 = -1.0 + 2.0 * i / n_rope
        u1 = -1.0 + 2.0 * (i + 1) / n_rope
        um = 0.5 * (u0 + u1)
        x0, x1 = u0 * 3.4, u1 * 3.4
        r_rope = 0.56 - 0.30 * (abs(um) ** 1.6)
        y_sag = 4.25 - 0.35 * (1.0 - um * um)
        seg = cylinder_y(0.0, 0.0, x0, x1, r_rope, sections=10)
        vs = seg.vertices.copy()
        seg.vertices = np.column_stack((vs[:, 1], y_sag + vs[:, 0], gz - 1.48 + vs[:, 2]))
        yield "screen", ensure_outward(seg)
    # Hanging white paper zigzag shide pendants beneath the shimenawa!
    for sx in (-1.6, 0.0, 1.6):
        yield "white_lacquer", block(sx - 0.10, sx + 0.10, 2.75, 3.65, gz - 1.56, gz - 1.44)
        yield "white_lacquer", block(sx - 0.16, sx + 0.04, 2.35, 2.85, gz - 1.56, gz - 1.44)

    # Inner Uchi-tamagaki low cypress fence & paired stone shrine lanterns (toro) flanking the approach!
    ix, iz_s, iz_n = 11.4, -12.6, 10.2
    for s in SIDES:
        for z in np.linspace(iz_s + 0.5, iz_n - 0.5, 22):
            yield "hashira", block(s * ix - 0.07, s * ix + 0.07, 0.0, 1.65, z - 0.12, z + 0.12)
        yield "dark_wood", block(s * ix - 0.16, s * ix + 0.16, 1.65, 1.82, iz_s, iz_n)
    for lx in (-5.4, 5.4):
        for lz in (-14.2, -18.2):
            yield "ishi", block(lx - 0.48, lx + 0.48, 0.0, 0.45, lz - 0.48, lz + 0.48)
            yield "sangi", cylinder_y(lx, lz, 0.45, 1.85, 0.20, sections=8)
            yield "gold", block(lx - 0.22, lx + 0.22, 1.85, 2.38, lz - 0.22, lz + 0.22)
            yield "ishi", taper_cylinder_y(lx, lz, 2.38, 2.85, 0.65, 0.16, sections=6)


def members():
    """Yield all watertight solid members of Izumo Taisha Grand Sanctuary (Taisha-zukuri)."""
    yield from _honden_sanctuary()
    yield from _tamagaki_fence_and_shimenawa_gate()
