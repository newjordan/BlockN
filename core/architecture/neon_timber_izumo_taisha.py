"""Izumo Taisha Honden Grand Shinto Sanctuary (Taisha-zukuri, Shimane, Japan) — Ancient Hinoki Masterwork.

Monumental 24-metre unpainted hinoki cypress ancient Japanese sanctuary in Y-up metres:
- Elevated 2x2-bay (9-column) Taisha-zukuri sanctuary raised high above a raked white-pebble sacred
  precinct surrounded by a cypress tamagaki fence and monumental front shinto torii gateway
- Signature asymmetric off-center covered grand processional staircase (kizahashi) beneath a sweeping
  cypress-bark canopy (kohai), opening onto the elevated wrap-around mawari-en balcony
- Colossal 1-metre-thick layered cypress-bark gable roof (hiwadabuki) crowned by soaring crossed
  chigi gable horns pierced with wind-slots and 3 massive gold-banded cylindrical katsuogi ridge billets
- Sacred unpainted hinoki interior anchored by the colossal central heart-pillar (shin-no-mihashira)
  and precision archaeological Uzubashira 3-log bundled super-column joinery!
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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.20, h=0.20):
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


def izumo_uzubashira_bundled_column_joint():
    """Precision archaeological Izumo Taisha Uzubashira 3-log bundled super-column, shear-keys, ring & nuki!

    Strictly disjoint interlocking solids:
    - Three massive sculpted hinoki trunk sectors (log_a, log_b, log_c) arranged at 120-deg symmetry
      around the column axis (r_center = 0.24, radius = 0.22, y = 0.0 .. 2.40) so each pair meets tangentially!
    - Central triangular cypress core-spline (core_pin, y = 0.0 .. 2.40) locking the central tri-seam!
    - Twin heavy octagonal bronze-and-cypress clamping bands (band) seated cleanly around the 3-log bundle
      at y = [0.55, 0.75] and y = [1.65, 1.85]!
    - Heavy horizontal hinoki tie-girder (nuki) seated cleanly against the bundled column collar at y = [1.10, 1.38]!
    """
    # 1. Three colossal bundled cypress logs (120-deg triad, centers on circle r=0.23, each log radius=0.215!)
    # Check pairwise distance: 2 * 0.23 * sin(60 deg) = 0.398; 2 * 0.195 = 0.390 -> strictly disjoint with crisp 8mm seam!
    r_c = 0.23
    r_log = 0.195
    for idx, role in enumerate(('log_a', 'log_b', 'log_c')):
        ang = 2.0 * pi * idx / 3.0 + pi / 6.0
        yield role, cylinder_y(r_log, 0.00, 2.40, x=r_c * cos(ang), z=r_c * sin(ang), sections=14)

    # 2. Central cypress shear-core dowel seated cleanly inside the central void between the 3 trunks (r=0.030)
    yield 'core_pin', cylinder_y(0.030, 0.00, 2.55, x=0.0, z=0.0, sections=9)

    # 3. Twin clamping bronze-and-cypress hoop bands encircling the 3-log Uzubashira bundle (r_in=0.435..0.505)!
    for yb in (0.55, 1.65):
        n_seg = 12
        for k in range(n_seg):
            a0 = 2.0 * pi * k / n_seg
            a1 = 2.0 * pi * (k + 1) / n_seg
            ang = a0 + (a1 - a0) * _U
            rv = 0.435 + 0.075 * _W
            yv = yb + 0.18 * _V
            yield 'band', hex_solid(np.column_stack((rv * np.cos(ang), yv, rv * np.sin(ang))))

    # 4. Horizontal hinoki structural tie-girder (nuki) bearing cleanly against outer collar face (z = -0.58..-0.44)
    yield 'nuki', block(-1.25, 1.25, 1.06, 1.38, -0.60, -0.44)


def _precinct_torii_and_elevated_honden():
    """Raked white-pebble precinct, tamagaki fence, monumental torii gate, elevated 9-column Honden & kizahashi stairs."""
    # Raked white gravel sacred precinct & stone foundation border (26 m x 30 m)
    yield 'gravel', block(-13.5, 13.5, -0.35, 0.0, -16.5, 13.5)
    yield 'stone', block(-7.6, 7.6, 0.0, 0.55, -8.2, 7.6)

    # 1. MONUMENTAL FRONT HINOKI SHINTO TORII GATEWAY AT z = -14.2 m!
    tz = -14.2
    for sx in (-1, 1):
        yield 'stoneDark', cylinder_y(0.46, 0.0, 0.72, x=sx * 3.35, z=tz, sections=12)
        yield 'hinoki', cylinder_y(0.34, 0.72, 7.65, x=sx * 3.35, z=tz, sections=14)
    # Lower horizontal nuki tie-beam with protruding wedges & grand gently-upturned kasagi top lintel!
    yield 'hinoki', block(-4.65, 4.65, 5.85, 6.28, tz - 0.16, tz + 0.16)
    yield 'hinokiDark', block(-0.22, 0.22, 6.28, 7.38, tz - 0.14, tz + 0.14)
    yield 'hinoki', block(-5.35, 5.35, 7.35, 7.82, tz - 0.34, tz + 0.34)
    yield 'barkDark', block(-5.55, 5.55, 7.82, 8.15, tz - 0.42, tz + 0.42)
    # Surrounding sacred cypress tamagaki perimeter fence (open around front torii!)
    for sx in (-1, 1):
        yield 'hinoki', block(sx * 11.4 - 0.14, sx * 11.4 + 0.14, 0.0, 2.35, -14.2, 11.6)
        for fz in np.linspace(-13.8, 11.2, 12):
            yield 'hinokiDark', block(sx * 11.4 - 0.20, sx * 11.4 + 0.20, 0.0, 2.65, fz - 0.14, fz + 0.14)
        yield 'bark', block(sx * 11.4 - 0.34, sx * 11.4 + 0.34, 2.35, 2.68, -14.3, 11.7)
    for x0, x1 in ((-11.5, -3.6), (3.6, 11.5)):
        yield 'hinoki', block(x0, x1, 0.0, 2.35, tz - 0.14, tz + 0.14)
        yield 'bark', block(x0, x1, 2.35, 2.68, tz - 0.34, tz + 0.34)
    yield 'hinoki', block(-11.5, 11.5, 0.0, 2.35, 11.45, 11.75)
    yield 'bark', block(-11.5, 11.5, 2.35, 2.68, 11.25, 11.95)

    # 2. COLOSSAL 9-COLUMN ELEVATED HONDEN SUBSTRUCTURE & SACRED SHIN-NO-MIHASHIRA HEART-PILLAR!
    y_floor = 3.25
    y_eave = 10.65
    hw = 5.45  # 10.9m x 10.9m sacred 2x2-bay square sanctuary!
    # 3x3 monumental hinoki trunks (outer 8 posts + colossal 1.1m-diameter central Shin-no-Mihashira!)
    col_coords = (-hw, 0.0, hw)
    for cx in col_coords:
        for cz in col_coords:
            is_heart = (abs(cx) < 0.01 and abs(cz) < 0.01)
            r_col = 0.56 if is_heart else 0.36
            y_top = 20.85 if is_heart else y_eave
            # Stone base + thick unpainted hinoki trunk + bronze collar ring!
            yield 'stoneDark', cylinder_y(r_col + 0.14, 0.55, 0.95, x=cx, z=cz, sections=14)
            yield ('heartPillar' if is_heart else 'hinoki'), cylinder_y(r_col, 0.95, y_top, x=cx, z=cz, sections=16)
            if is_heart:
                yield 'gold', cylinder_y(r_col + 0.05, 6.20, 6.45, x=cx, z=cz, sections=16)
                yield 'gold', cylinder_y(r_col + 0.05, 12.20, 12.45, x=cx, z=cz, sections=16)
    # Heavy underfloor grid of hinoki nuki tie-beams bracing the elevated stilt columns (y = 1.65 & 3.05)!
    for c in col_coords:
        yield 'nuki', block(-hw - 0.65, hw + 0.65, 1.55, 1.88, c - 0.14, c + 0.14)
        yield 'nuki', block(c - 0.14, c + 0.14, 1.55, 1.88, -hw - 0.65, hw + 0.65)
        yield 'hinoki', block(-hw - 1.65, hw + 1.65, 2.85, 3.22, c - 0.18, c + 0.18)
        yield 'hinoki', block(c - 0.18, c + 0.18, 2.85, 3.22, -hw - 1.65, hw + 1.65)

    # 3. ELEVATED WRAP-AROUND BALCONY (MAWARI-EN, 14.2m x 14.2m) & BRONZE GIBOSHI BALUSTRADE!
    bw = hw + 1.65
    yield 'hinoki', block(-bw, bw, y_floor, y_floor + 0.24, -bw, bw)
    # Surrounding railing posts & twin horizontal cypress handrails (leaving off-center stairs open at front-right!)
    for sz in (-1, 1):
        for seg in ((-bw, 0.65), (4.45, bw)) if sz < 0 else ((-bw, bw),):
            x0, x1 = seg
            yield 'hinoki', block(x0, x1, y_floor + 0.65, y_floor + 0.78, sz * bw - 0.10, sz * bw + 0.10)
            yield 'hinokiDark', block(x0, x1, y_floor + 1.15, y_floor + 1.32, sz * bw - 0.13, sz * bw + 0.13)
            for rx in np.linspace(x0 + 0.1, x1 - 0.1, max(2, int((x1 - x0) / 1.5) + 1)):
                yield 'hinoki', block(rx - 0.09, rx + 0.09, y_floor + 0.24, y_floor + 1.35, sz * bw - 0.11, sz * bw + 0.11)
                yield 'gold', cylinder_y(0.11, y_floor + 1.35, y_floor + 1.62, x=rx, z=sz * bw, sections=8)
    for sx in (-1, 1):
        yield 'hinoki', block(sx * bw - 0.10, sx * bw + 0.10, y_floor + 0.65, y_floor + 0.78, -bw, bw)
        yield 'hinokiDark', block(sx * bw - 0.13, sx * bw + 0.13, y_floor + 1.15, y_floor + 1.32, -bw, bw)
        for rz in np.linspace(-bw + 0.1, bw - 0.1, 10):
            yield 'hinoki', block(sx * bw - 0.11, sx * bw + 0.11, y_floor + 0.24, y_floor + 1.35, rz - 0.09, rz + 0.09)
            yield 'gold', cylinder_y(0.11, y_floor + 1.35, y_floor + 1.62, x=sx * bw, z=rz, sections=8)

    # 4. SIGNATURE ASYMMETRIC OFF-CENTER COVERED STAIRCASE (KIZAHASHI, x = +0.75..+4.35, z = -11.4..-7.1)!
    st_x0, st_x1 = 0.75, 4.35
    for k in range(13):
        yk = 0.55 + (k + 1) * ((y_floor + 0.20 - 0.55) / 13.0)
        zk = -11.35 + k * 0.33
        yield ('hinoki' if k % 2 == 0 else 'hinokiDark'), block(st_x0, st_x1, yk - 0.22, yk, zk, zk + 0.36)
    for sx_st in (st_x0 - 0.14, st_x1 + 0.14):
        yield 'hinokiDark', _beam_between([sx_st, 0.65, -11.35], [sx_st, y_floor + 1.25, -7.10], 0.22, 0.34)
        yield 'gold', cylinder_y(0.14, 1.55, 1.92, x=sx_st, z=-11.35, sections=8)
        yield 'hinoki', cylinder_y(0.24, 0.55, 6.95, x=sx_st, z=-11.20, sections=12)
    # Gracefully curved cypress-bark entrance canopy roof (kohai) sheltering the off-center stairs!
    for j in range(7):
        t = (j + _W) / 7.0
        zv = -12.35 + 5.65 * t
        yv = 6.55 + 3.25 * (0.45 * t + 0.55 * t * t) + 0.35 * _V
        for i in range(6):
            xa = st_x0 - 1.15 + (st_x1 - st_x0 + 2.30) * (i / 6.0)
            xb = st_x0 - 1.15 + (st_x1 - st_x0 + 2.30) * ((i + 1) / 6.0)
            xv = xa + (xb - xa) * _U
            yield ('bark' if (i + j) % 2 == 0 else 'barkDark'), hex_solid(np.column_stack((xv, yv, zv)))

    # 5. UNPAINTED HINOKI SANCTUARY WALLS, INNER GOSHINZA SHRINE CHAMBER & BRAIDED SHIMENAWA ROPE!
    # Horizontal thick cypress wall planks spanning between the 8 outer columns (y = 3.49..10.45 m)
    for sz in (-1, 1):
        for k in range(10):
            ya = y_floor + 0.24 + k * 0.68
            yb = ya + 0.64
            # Leave grand sacred double-doorway in front-right bay (x = 0.8..4.2, z = -hw, k < 6)
            if sz < 0 and k < 6:
                yield ('hinoki' if k % 2 == 0 else 'hinokiWarm'), block(-hw + 0.25, 0.65, ya, yb, sz * hw - 0.14, sz * hw + 0.14)
                yield 'hinokiDark', block(0.75, 4.35, ya, yb, sz * hw - 0.08, sz * hw + 0.08)
            else:
                yield ('hinoki' if k % 2 == 0 else 'hinokiWarm'), block(-hw + 0.25, hw - 0.25, ya, yb, sz * hw - 0.14, sz * hw + 0.14)
    for sx in (-1, 1):
        for k in range(10):
            ya = y_floor + 0.24 + k * 0.68
            yb = ya + 0.64
            yield ('hinoki' if k % 2 == 0 else 'hinokiWarm'), block(sx * hw - 0.14, sx * hw + 0.14, ya, yb, -hw + 0.25, hw - 0.25)
    # Horizontal gilded-bracket tie-beams wrapping the upper sanctuary walls & thick braided shimenawa rope over door!
    for sz in (-hw, hw):
        yield 'hinokiDark', block(-hw - 0.45, hw + 0.45, y_eave - 0.35, y_eave + 0.15, sz - 0.24, sz + 0.24)
    for sx in (-hw, hw):
        yield 'hinokiDark', block(sx - 0.24, sx + 0.24, y_eave - 0.35, y_eave + 0.15, -hw - 0.45, hw + 0.45)
    # Iconic braided golden-straw Shimenawa sacred rope draped proudly above the front-right sanctuary portal!
    for k in range(6):
        t0, t1 = k / 6.0, (k + 1) / 6.0
        p0 = [0.65 + 3.8 * t0, y_floor + 4.35 - 0.42 * sin(pi * t0), -hw - 0.38]
        p1 = [0.65 + 3.8 * t1, y_floor + 4.35 - 0.42 * sin(pi * t1), -hw - 0.38]
        yield 'straw', _beam_between(p0, p1, 0.34, 0.34)

    # Inner Sacred Sanctuary Chamber (Goshinza) nestled right behind the central heart-pillar (x = -4.2..-0.8, z = 0.8..4.2)!
    yield 'hinokiDark', block(-4.2, -0.8, y_floor + 0.24, y_floor + 0.85, 0.8, 4.2)
    yield 'hinoki', block(-3.8, -1.2, y_floor + 0.85, y_floor + 4.45, 1.2, 3.8)
    yield 'gold', block(-3.95, -1.05, y_floor + 4.35, y_floor + 4.65, 1.05, 3.95)


def _sweeping_hiwadabuki_roof_chigi_and_katsuogi():
    """Colossal 1m-thick concave hiwadabuki cypress-bark roof, crossed chigi horns & 3 gold-banded katsuogi!"""
    y_eave = 9.55
    y_ridge = 22.45
    hw_eave = 8.45    # Deep sweeping cypress-bark overhang!
    hd_gable = 5.45   # Gable wall Z-planes
    hd_roof = 8.85    # Deep projecting front & rear gable roof overhang!

    def _roof_xy(t):
        # Graceful sweeping concave Taisha-zukuri roof profile from eave (t=0) to summit ridge (t=1)!
        x = hw_eave * (1.0 - t)
        y = y_eave + (y_ridge - y_eave) * (0.48 * t + 0.52 * t * t)
        return x, y

    # 1. INTERIOR MASSIVE CYPRESS GABLE TRUSSES, DOUBLE KING-POSTS & LONGITUDINAL PURLINS!
    truss_zs = np.linspace(-5.4, 5.4, 5)
    for tz in truss_zs:
        yield 'nuki', block(-5.45, 5.45, 10.65, 11.15, tz - 0.22, tz + 0.22)
        yield 'nuki', block(-3.45, 3.45, 14.85, 15.30, tz - 0.20, tz + 0.20)
        yield 'nuki', block(-1.65, 1.65, 18.65, 19.05, tz - 0.18, tz + 0.18)
        for qx in (-2.55, 2.55):
            yield 'hinoki', block(qx - 0.18, qx + 0.18, 11.15, 14.85, tz - 0.18, tz + 0.18)
        for qx in (-1.25, 1.25):
            yield 'hinoki', block(qx - 0.16, qx + 0.16, 15.30, 18.65, tz - 0.16, tz + 0.16)
        # Sloping interior main cypress rafters following the concave roof soffit!
        for sx in (-1, 1):
            for seg in range(4):
                t0, t1 = seg / 4.0, (seg + 1) / 4.0
                x0, y0 = _roof_xy(t0)
                x1, y1 = _roof_xy(t1)
                yield 'hinoki', _beam_between([sx * x0, y0 - 0.18, tz], [sx * x1, y1 - 0.18, tz], 0.22, 0.26)
    # Massive longitudinal ridgepole (munagi) & 5 tiers of heavy cypress roof purlins!
    yield 'hinokiDark', block(-0.34, 0.34, y_ridge - 0.55, y_ridge + 0.05, -hd_roof + 0.15, hd_roof - 0.15)
    for fr in (0.15, 0.35, 0.55, 0.75, 0.90):
        px, py = _roof_xy(fr)
        for sx in (-1, 1):
            yield 'hinoki', block(sx * px - 0.16, sx * px + 0.16, py - 0.32, py - 0.04, -hd_roof + 0.25, hd_roof - 0.25)

    # 2. FRONT & REAR UNPAINTED HINOKI TRIANGULAR GABLE WALLS (z = +/- 5.45) WITH CARVED GABLE STRUTS!
    for sz in (-1, 1):
        gz = sz * hd_gable
        for k in range(12):
            t0, t1 = k / 12.0, (k + 1) / 12.0
            xa, ya = _roof_xy(t0)
            xb, yb = _roof_xy(t1)
            gw = max(0.32, min(hw_eave, xb) - 0.15)
            yield ('hinoki' if k % 2 == 0 else 'hinokiWarm'), block(-gw, gw, ya, yb, gz - 0.16, gz + 0.16)
        # Central king-post & side strut relief ribs along the front & rear gable faces!
        yield 'hinokiDark', block(-0.24, 0.24, 10.65, y_ridge - 0.35, gz - 0.24, gz + 0.24)
        for gx in (-2.6, 2.6):
            yield 'hinokiDark', block(gx - 0.18, gx + 0.18, 10.65, 16.45, gz - 0.22, gz + 0.22)

    # 3. COLOSSAL 0.95m-THICK STACKED CYPRESS-BARK ROOF (HIWADABUKI, 20 COURSES x 24 BAYS x 2 SIDES!)
    n_s = 20
    n_l = 24
    for sx in (-1, 1):
        for j in range(n_s):
            t0, t1 = j / n_s, (j + 1) / n_s
            t_v = t0 + (t1 - t0) * _W
            # Sweeping concave curve + sumptuous 0.92m thick cypress-bark eave stack!
            x_in = sx * (hw_eave * (1.0 - t_v))
            y_in = y_eave + (y_ridge - y_eave) * (0.48 * t_v + 0.52 * t_v * t_v)
            thick = 0.92 * (1.0 - 0.22 * t_v)
            # Outward normal tilts gently upward and outward
            xv = x_in + sx * (0.68 * thick * _V)
            yv = y_in + (0.74 * thick * _V)
            role = 'bark' if j % 2 == 0 else 'barkDark'
            for i in range(n_l):
                za = -hd_roof + (2.0 * hd_roof) * (i / n_l)
                zb = -hd_roof + (2.0 * hd_roof) * ((i + 1) / n_l)
                zv = za + (zb - za) * _U
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

        # Broad sculpted cypress verge bargeboards (hafu) framing the thick 1m cypress-bark gable ends!
        for sz in (-1, 1):
            gz_end = sz * hd_roof
            for seg in range(6):
                t0, t1 = seg / 6.0, (seg + 1) / 6.0
                x0, y0 = _roof_xy(t0)
                x1, y1 = _roof_xy(t1)
                yield 'hinoki', _beam_between([sx * (x0 + 0.28), y0 + 0.28, gz_end], [sx * (x1 + 0.28), y1 + 0.28, gz_end], 0.34, 0.56)

    # 4. HEAVY BOXED RIDGE CROWN, SOARING X-CROSSED CHIGI GABLE HORNS & 3 GOLD-BANDED KATSUOGI BILLETS!
    yield 'barkDark', block(-0.85, 0.85, y_ridge + 0.25, y_ridge + 1.45, -hd_roof - 0.15, hd_roof + 0.15)
    yield 'gold', block(-0.92, 0.92, y_ridge + 1.38, y_ridge + 1.62, -hd_roof - 0.22, hd_roof + 0.22)

    # Signature Colossal X-Crossed Chigi Gable Horns shooting 4.4m skyward at front & rear gables!
    for sz in (-1, 1):
        cz = sz * (hd_roof - 1.15)
        for sx in (-1, 1):
            # Massive inclined cypress horn crossing cleanly through ridge up to y = 26.8 m!
            yield 'hinoki', _beam_between([sx * 2.15, y_ridge - 1.55, cz], [-sx * 2.65, y_ridge + 4.35, cz], 0.24, 0.52)
            # Hammered-gold bronze protective end-cap crowning each soaring chigi tip!
            yield 'gold', _beam_between([-sx * 2.25, y_ridge + 3.85, cz], [-sx * 2.75, y_ridge + 4.48, cz], 0.28, 0.58)

    # Three Colossal Horizontal Cigar-Shaped Katsuogi Ridge Billets banded in hammered gold collars!
    for kz in (-3.6, 0.0, 3.6):
        kat = trimesh.creation.cylinder(radius=0.58, height=4.45, sections=14)
        kat.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
        kat.apply_translation([0.0, y_ridge + 1.98, kz])
        yield 'hinoki', kat
        # Gold bronze end-caps & twin central collar bands on every katsuogi billet!
        for bx in (-2.18, -0.85, 0.85, 2.18):
            ring = trimesh.creation.cylinder(radius=0.63, height=0.22, sections=14)
            ring.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
            ring.apply_translation([bx, y_ridge + 1.98, kz])
            yield 'gold', ring


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Izumo Taisha Honden Grand Sanctuary."""
    yield from _precinct_torii_and_elevated_honden()
    yield from _sweeping_hiwadabuki_roof_chigi_and_katsuogi()
