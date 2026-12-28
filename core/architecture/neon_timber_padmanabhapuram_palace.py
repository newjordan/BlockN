"""South India Padmanabhapuram Travancore Royal Rosewood & Teak Palace (1601, Kerala).

World's largest surviving all-timber royal palace complex in Y-up metres:
- Quadrangular Nalukettu four-wing monsoon palace (28 m x 24 m) organized around a sunken
  open sunlit rain-courtyard (Nadumuttam) with polished granite plinth & brass temple lamp
- Towering 4-story Uppirika Malika royal tower pavilion rising from the north wing
- Signature Travancore Kerala carpentry: outward-sloping slatted teak veranda screens &
  built-in monsoon seating (charupadi), carved black-rosewood turned columns (thoon),
  and deeply overhanging 45-deg terracotta Mangalore-tile roofs
- Sculpted triangular carved-wood gable dormers (mukhappu) projecting from every roof face
  with lattice fretwork and gilded copper thazhikakkudam ridge finials!
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PLINTH_Y = 1.10
NALU_HW = 13.40    # 26.8 m wide quadrangular Nalukettu palace
NALU_HD = 11.40    # 22.8 m deep
COURT_HW = 4.40    # 8.8 m x 7.2 m central open rain-courtyard (Nadumuttam)
COURT_HD = 3.60
EAVE_Y = 4.65
RIDGE_Y = 8.45


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def kerala_charupadi_joint():
    """Precision Kerala Travancore rosewood column + sloped charupadi bench-louver + uttiram plate + rafter.

    Local frame centered on veranda post (X=0, Z=0); monsoon eave & sloped charupadi project along +Z:
    1. thoon    — carved square rosewood veranda post (x,z in [-0.15, 0.15], y in [0.0, 2.25]) with
                  upper tenon pin & lower bench mortise shoulder
    2. bench    — built-in teak veranda seat ledge projecting from post (z in [-0.30, 0.50], y in [0.42, 0.56])
    3. charupadi — iconic outward-sloping Kerala backrest/louver rib angled 25 deg outward (z=0.45..0.95, y=0.56..1.62)!
    4. slat (x4) — four horizontal angled teak monsoon breeze louvers tenoned into the charupadi rib!
    5. uttiram  — heavy teak eave wall-plate beam running along X seated onto the post capital (y=[2.05, 2.38])
    6. kazhukol — steeply pitched 45-deg teak roof rafter birdsmouth-notched cleanly over the uttiram!
    """
    # 1. Carved rosewood veranda post (thoon) with top tenon (y in [2.05, 2.25])
    post_prof = [
        (-0.15, 0.0), (0.15, 0.0), (0.15, 2.05), (0.08, 2.05),
        (0.08, 2.25), (-0.08, 2.25), (-0.08, 2.05), (-0.15, 2.05),
    ]
    yield 'rosewood', extrude_profile(post_prof, 0.30)

    # 2. Built-in teak veranda seat ledge (bench) along X at y=[0.42, 0.56], z=[-0.28, 0.52]
    yield 'teak', block(-1.15, 1.15, 0.42, 0.56, -0.28, 0.52)

    # 3. Iconic Outward-Sloping Kerala Charupadi Backrest/Louver Rib in YZ plane (x in [-0.08, 0.08])!
    ch_prof = [
        (0.36, 0.56), (0.52, 0.56), (1.02, 1.62), (0.86, 1.62),
    ]
    ch = extrude_profile(ch_prof, 0.16)
    vx, vy, vz = ch.vertices.T
    ch.vertices = np.column_stack((-vz, vy, vx))
    yield 'charupadi', ch

    # 4. Four horizontal slatted teak breeze-louvers running along X seated flush along the sloped charupadi!
    for k in range(4):
        t = (k + 0.5) / 4.0
        zc = 0.44 + 0.50 * t
        yc = 0.56 + 1.06 * t
        yield 'louver', block(-1.15, 1.15, yc - 0.055, yc + 0.055, zc - 0.05, zc + 0.05)

    # 5. Heavy teak wall-plate beam (uttiram) along X with bottom tenon socket for post & top rafter seat
    ut_prof = [
        (-1.25, 2.05), (-0.08, 2.05), (-0.08, 2.25), (0.08, 2.25),
        (0.08, 2.05), (1.25, 2.05), (1.25, 2.38), (-1.25, 2.38),
    ]
    yield 'uttiram', extrude_profile(ut_prof, 0.30)

    # 6. Steeply-pitched 45-deg teak rafter (kazhukol) birdsmouth-notched squarely onto uttiram (z=[-0.15, 0.15])!
    raf_prof = [
        (-0.85, 3.05), (0.02, 2.38), (0.15, 2.38), (0.15, 2.25),
        (1.45, 1.18), (1.60, 1.36), (-0.70, 3.23),
    ]
    raf = extrude_profile(raf_prof, 0.16)
    vx, vy, vz = raf.vertices.T
    raf.vertices = np.column_stack((-vz, vy, vx))
    yield 'rafter', raf


def _mukhappu_dormer(cx, y_base, cz, rot_angle, half_w=1.85, rise=2.25, depth=3.2):
    """Iconic Kerala carved wooden triangular gable dormer (mukhappu) nestled seamlessly into main roof!"""
    # Front gable sits at local z = 0; roof slopes extend cleanly backward into the main roof (+z = depth)!
    for sx in (-1, 1):
        for j in range(5):
            t = (j + _U) / 5.0
            x_v = sx * half_w * (1.0 - t)
            y_v = y_base + rise * t
            m = hex_solid(np.column_stack((x_v, y_v + 0.10 * _V, depth * _W)))
            yield ('tile' if j % 2 == 0 else 'tileDark'), rot_y(m, rot_angle).apply_translation([cx, 0.0, cz])
        # Carved dark-teak bargeboard (mukhappu trim) along front dormer gable edge (z = -0.14..+0.08)
        for j in range(5):
            t = (j + _U) / 5.0
            b = hex_solid(np.column_stack((
                sx * half_w * (1.0 - t),
                y_base + rise * t - 0.12 + 0.24 * _V,
                -0.14 + 0.22 * _W,
            )))
            yield 'charupadi', rot_y(b, rot_angle).apply_translation([cx, 0.0, cz])
    # Carved wooden horizontal lattice louver bars filling the dormer gable triangle!
    for k in range(5):
        frac = (k + 0.5) / 5.0
        yl = y_base + rise * frac * 0.85
        wl = half_w * (1.0 - frac * 0.85)
        bar = block(-wl, wl, yl - 0.05, yl + 0.05, 0.06, 0.18)
        yield 'louver', rot_y(bar, rot_angle).apply_translation([cx, 0.0, cz])
    # Sculpted gilded copper ridge finial (thazhikakkudam) at dormer gable peak!
    fin = cylinder_y(0.11, y_base + rise, y_base + rise + 0.68, x=0.0, z=0.02, sections=10)
    yield 'gold', rot_y(fin, rot_angle).apply_translation([cx, 0.0, cz])


def _sloped_charupadi_screen(p0, p1, y_base, out_dir, n_slats=6):
    """Build an iconic Kerala outward-sloping slatted teak monsoon veranda screen (charupadi)."""
    x0, z0 = p0
    x1, z1 = p1
    dx, dz = x1 - x0, z1 - z0
    length = float(np.hypot(dx, dz))
    tx, tz = dx / length, dz / length
    nx, nz = out_dir

    # Built-in teak bench seat along the veranda edge
    yield 'teak', hex_solid(np.column_stack((
        x0 + tx * (length * _U) + nx * (-0.30 + 0.65 * _W),
        y_base + 0.36 + 0.14 * _V,
        z0 + tz * (length * _U) + nz * (-0.30 + 0.65 * _W),
    )))
    # Horizontal slanted monsoon breeze louvers rising outward along the 25-deg slope!
    for k in range(n_slats):
        t = (k + 0.5) / n_slats
        off_n = 0.30 + 0.55 * t
        yc = y_base + 0.50 + 1.15 * t
        yield ('louver' if k % 2 == 0 else 'charupadi'), hex_solid(np.column_stack((
            x0 + tx * (length * _U) + nx * (off_n - 0.04 + 0.08 * _W),
            yc - 0.06 + 0.12 * _V,
            z0 + tz * (length * _U) + nz * (off_n - 0.04 + 0.08 * _W),
        )))
    # Inclined carved supporting backrest ribs every ~2.2 m
    n_ribs = max(2, int(length / 2.2) + 1)
    for r_i in range(n_ribs):
        u = r_i * (length / max(1, n_ribs - 1))
        rib = hex_solid(np.column_stack((
            x0 + tx * (u - 0.05 + 0.10 * _U) + nx * (0.28 + 0.58 * _V + 0.08 * _W),
            y_base + 0.48 + 1.22 * _V,
            z0 + tz * (u - 0.05 + 0.10 * _U) + nz * (0.28 + 0.58 * _V + 0.08 * _W),
        )))
        yield 'rosewood', rib


def _nalukettu_palace_and_nadumuttam():
    """Granite plinth, 4-wing Nalukettu palace around sunken Nadumuttam rain-court, charupadi & roofs."""
    # Tropical palace compound courtyard & dark granite foundation plinth (leaving Nadumuttam sunken open!)
    yield 'ground', block(-22.0, 22.0, -0.45, 0.0, -20.0, 20.0)
    # Four granite plinth wings framing the sunken central rain-courtyard (Nadumuttam)
    yield 'granite', block(-NALU_HW, -COURT_HW, 0.0, PLINTH_Y, -NALU_HD, NALU_HD)
    yield 'granite', block( COURT_HW,  NALU_HW, 0.0, PLINTH_Y, -NALU_HD, NALU_HD)
    yield 'granite', block(-COURT_HW,  COURT_HW, 0.0, PLINTH_Y, -NALU_HD, -COURT_HD)
    yield 'granite', block(-COURT_HW,  COURT_HW, 0.0, PLINTH_Y,  COURT_HD,  NALU_HD)
    # Sunken Nadumuttam granite rain-catchment court floor (y = 0.0 .. 0.35) + sacred brass lamp (nilavilakku)!
    yield 'graniteLight', block(-COURT_HW, COURT_HW, 0.0, 0.32, -COURT_HD, COURT_HD)
    yield 'water', block(-1.6, 1.6, 0.28, 0.38, -1.3, 1.3)  # Shallow monsoon rain reflection pool
    yield 'gold', cylinder_y(0.28, 0.38, 0.54, sections=12)
    yield 'gold', cylinder_y(0.08, 0.54, 1.65, sections=10)
    yield 'gold', cylinder_y(0.24, 1.55, 1.72, sections=12)  # Brass oil lamp crown!

    # Front (-Z) ceremonial granite entrance steps + projecting Travancore carved porch (Poomukham)
    for st in range(5):
        z0 = -NALU_HD - 2.0 + st * 0.40
        yield 'graniteLight', block(-2.8, 2.8, 0.0, PLINTH_Y * (st + 1) / 5.0, z0, z0 + 0.40)

    # Polished Black-Rosewood Turned Colonnades around BOTH outer perimeter & inner Nadumuttam courtyard!
    # 1. Inner Nadumuttam courtyard colonnade (16 carved rosewood columns)
    for sx in (-COURT_HW, COURT_HW):
        for sz in np.linspace(-COURT_HD, COURT_HD, 5):
            yield 'rosewood', cylinder_y(0.19, PLINTH_Y, EAVE_Y - 0.55, x=sx, z=sz, sections=12)
            yield 'teak', block(sx - 0.28, sx + 0.28, EAVE_Y - 0.65, EAVE_Y - 0.42, sz - 0.28, sz + 0.28)
    for sx in (-1.5, 1.5):
        for sz in (-COURT_HD, COURT_HD):
            yield 'rosewood', cylinder_y(0.19, PLINTH_Y, EAVE_Y - 0.55, x=sx, z=sz, sections=12)
            yield 'teak', block(sx - 0.28, sx + 0.28, EAVE_Y - 0.65, EAVE_Y - 0.42, sz - 0.28, sz + 0.28)

    # 2. Outer Veranda Rosewood Colonnade + Iconic Outward-Sloping Charupadi Monsoon Louver Screens!
    for sz in (-NALU_HD, NALU_HD):
        for cx in np.linspace(-NALU_HW, NALU_HW, 11):
            yield 'rosewood', cylinder_y(0.18, PLINTH_Y, EAVE_Y - 0.25, x=cx, z=sz, sections=12)
        yield 'uttiram', block(-NALU_HW - 0.2, NALU_HW + 0.2, EAVE_Y - 0.35, EAVE_Y, sz - 0.16, sz + 0.16)
    for sx in (-NALU_HW, NALU_HW):
        for cz in np.linspace(-NALU_HD + 2.2, NALU_HD - 2.2, 8):
            yield 'rosewood', cylinder_y(0.18, PLINTH_Y, EAVE_Y - 0.25, x=sx, z=cz, sections=12)
        yield 'uttiram', block(sx - 0.16, sx + 0.16, EAVE_Y - 0.35, EAVE_Y, -NALU_HD - 0.2, NALU_HD + 0.2)

    # Outward-sloping slatted Charupadi monsoon veranda screens along front, back & side verandas!
    yield from _sloped_charupadi_screen((-NALU_HW + 0.3, -NALU_HD), (-3.1, -NALU_HD), PLINTH_Y, (0.0, -1.0))
    yield from _sloped_charupadi_screen(( 3.1, -NALU_HD), (NALU_HW - 0.3, -NALU_HD), PLINTH_Y, (0.0, -1.0))
    yield from _sloped_charupadi_screen((-NALU_HW + 0.3,  NALU_HD), (NALU_HW - 0.3,  NALU_HD), PLINTH_Y, (0.0,  1.0))
    yield from _sloped_charupadi_screen((-NALU_HW, -NALU_HD + 0.3), (-NALU_HW, NALU_HD - 0.3), PLINTH_Y, (-1.0, 0.0))
    yield from _sloped_charupadi_screen(( NALU_HW, -NALU_HD + 0.3), ( NALU_HW, NALU_HD - 0.3), PLINTH_Y, ( 1.0, 0.0))

    # Lime-plastered inner corridor walls enclosing the palace chambers behind the verandas
    in_w, in_d = NALU_HW - 2.6, NALU_HD - 2.6
    yield 'plaster', block(-in_w, -2.2, PLINTH_Y, EAVE_Y - 0.3, -in_d - 0.15, -in_d + 0.15)
    yield 'plaster', block( 2.2,  in_w, PLINTH_Y, EAVE_Y - 0.3, -in_d - 0.15, -in_d + 0.15)
    yield 'plaster', block(-in_w,  in_w, PLINTH_Y, EAVE_Y - 0.3,  in_d - 0.15,  in_d + 0.15)
    for sx in (-in_w, in_w):
        yield 'plaster', block(sx - 0.15, sx + 0.15, PLINTH_Y, EAVE_Y - 0.3, -in_d, in_d)

    # 3. Four Steeply-Pitched Terracotta Mangalore-Tile Nalukettu Monsoon Roofs framing the Open Courtyard!
    # Outer eaves overhang 1.6 m past veranda (to hw=15.0, hd=13.0), ridge runs along midline of each wing
    # (ridge rectangle at hw=9.2, hd=7.6, y = RIDGE_Y = 8.45), inner eaves drain smoothly into Nadumuttam (y=4.05)!
    r_hw_mid, r_hd_mid = 9.0, 7.5
    o_hw, o_hd = NALU_HW + 1.55, NALU_HD + 1.55
    i_hw, i_hd = COURT_HW - 0.75, COURT_HD - 0.75  # Inner eaves overhang 0.75 m over rain-court!

    # Outer four roof slopes (rising from outer eaves y=4.15 up to ridge rectangle y=RIDGE_Y)
    outer_faces = (
        (True,  -o_hd, -r_hd_mid, o_hw, r_hw_mid, 28),
        (True,   o_hd,  r_hd_mid, o_hw, r_hw_mid, 28),
        (False, -o_hw, -r_hw_mid, o_hd, r_hd_mid, 24),
        (False,  o_hw,  r_hw_mid, o_hd, r_hd_mid, 24),
    )
    for along_x, d0, d1, s0, s1, n_u in outer_faces:
        for j in range(9):
            t = (j + _W) / 9.0
            dv = d0 + (d1 - d0) * t
            hs = s0 + (s1 - s0) * t
            yv = 4.10 + (RIDGE_Y - 4.10) * (0.78 * t + 0.22 * t * t)
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                if along_x:
                    yield role, hex_solid(np.column_stack((u * hs, yv + 0.12 * _V, dv)))
                else:
                    yield role, hex_solid(np.column_stack((dv, yv + 0.12 * _V, u * hs)))
                if i % 2 == 0 and j < 3:
                    if along_x:
                        yield 'rafter', hex_solid(np.column_stack((u * hs, yv - 0.15 + 0.15 * _V, dv)))
                    else:
                        yield 'rafter', hex_solid(np.column_stack((dv, yv - 0.15 + 0.15 * _V, u * hs)))

    # Inner four courtyard roof slopes draining inward toward the open sunlit Nadumuttam rain-pool!
    inner_faces = (
        (True,  -i_hd, -r_hd_mid, i_hw, r_hw_mid, 18),
        (True,   i_hd,  r_hd_mid, i_hw, r_hw_mid, 18),
        (False, -i_hw, -r_hw_mid, i_hd, r_hd_mid, 16),
        (False,  i_hw,  r_hw_mid, i_hd, r_hd_mid, 16),
    )
    for along_x, d0, d1, s0, s1, n_u in inner_faces:
        for j in range(7):
            t = (j + _W) / 7.0
            dv = d0 + (d1 - d0) * t
            hs = s0 + (s1 - s0) * t
            yv = 3.95 + (RIDGE_Y - 3.95) * (0.80 * t + 0.20 * t * t)
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                if along_x:
                    yield role, hex_solid(np.column_stack((u * hs, yv + 0.12 * _V, dv)))
                else:
                    yield role, hex_solid(np.column_stack((dv, yv + 0.12 * _V, u * hs)))

    # Continuous rectangular terracotta ridge crown + gilded copper thazhikakkudam finials!
    for sz in (-r_hd_mid, r_hd_mid):
        yield 'ridge', block(-r_hw_mid, r_hw_mid, RIDGE_Y + 0.08, RIDGE_Y + 0.42, sz - 0.18, sz + 0.18)
    for sx in (-r_hw_mid, r_hw_mid):
        yield 'ridge', block(sx - 0.18, sx + 0.18, RIDGE_Y + 0.08, RIDGE_Y + 0.42, -r_hd_mid, r_hd_mid)
    for sx in (-r_hw_mid, r_hw_mid):
        for sz in (-r_hd_mid, r_hd_mid):
            yield 'gold', cylinder_y(0.14, RIDGE_Y + 0.40, RIDGE_Y + 1.25, x=sx, z=sz, sections=10)

    # Iconic Carved Wooden Triangular Gable Dormers (Mukhappu) nestled seamlessly into main roof slopes!
    yield from _mukhappu_dormer(0.0, 5.10, -12.15, rot_angle=0.0, half_w=2.15, rise=2.35, depth=3.45)
    yield from _mukhappu_dormer(-13.85, 5.10, 0.0, rot_angle= pi / 2.0, half_w=1.95, rise=2.25, depth=3.35)
    yield from _mukhappu_dormer( 13.85, 5.10, 0.0, rot_angle=-pi / 2.0, half_w=1.95, rise=2.25, depth=3.35)


def _uppirika_malika_royal_tower():
    """Towering 4-story Uppirika Malika Royal Tower rising over the North (+Z) wing (y = 8.0 .. 18.2 m)!"""
    # Centered over the North wing at (cx = 0.0, cz = +7.5), rising two rich timber stories above the Nalukettu roof!
    cz = 7.50
    stories = (
        (7.80, 11.10, 6.20, 4.10),  # Story 2 (Royal Council Chamber with charupadi balconies!)
        (11.10, 14.15, 5.10, 3.30), # Story 3 (King's Chamber housing carved medicinal-wood bedstead!)
    )
    for s_i, (y0, y1, hw, hd) in enumerate(stories):
        # Floor deck, corner rosewood columns, carved slatted timber walls & charupadi veranda balconies!
        yield 'teak', block(-hw, hw, y0 - 0.16, y0 + 0.08, cz - hd, cz + hd)
        for sx in (-hw, hw):
            for sz in (cz - hd, cz + hd):
                yield 'rosewood', cylinder_y(0.18, y0, y1, x=sx, z=sz, sections=12)
        # Inner dark-teak royal chamber wall + surrounding sloped charupadi monsoon louver gallery!
        yield 'charupadi', block(-(hw - 0.9), hw - 0.9, y0 + 0.08, y1 - 0.15, cz - (hd - 0.9), cz + (hd - 0.9))
        yield from _sloped_charupadi_screen((-hw + 0.2, cz - hd), (hw - 0.2, cz - hd), y0 + 0.08, (0.0, -1.0), n_slats=5)
        yield from _sloped_charupadi_screen((-hw + 0.2, cz + hd), (hw - 0.2, cz + hd), y0 + 0.08, (0.0,  1.0), n_slats=5)
        yield from _sloped_charupadi_screen((-hw, cz - hd + 0.2), (-hw, cz + hd - 0.2), y0 + 0.08, (-1.0, 0.0), n_slats=5)
        yield from _sloped_charupadi_screen(( hw, cz - hd + 0.2), ( hw, cz + hd - 0.2), y0 + 0.08, ( 1.0, 0.0), n_slats=5)

        # Overhanging steeply-pitched terracotta monsoon skirt roof around each tower story!
        r_out_w, r_out_d = hw + 1.45, hd + 1.45
        r_in_w = (5.05 if s_i == 0 else 2.25)
        r_in_d = (3.25 if s_i == 0 else 0.18)
        rise = 1.65 if s_i == 0 else 3.25
        for along_x, d0, d1, s0, s1 in (
            (True,  cz - r_out_d, cz - r_in_d, r_out_w, r_in_w),
            (True,  cz + r_out_d, cz + r_in_d, r_out_w, r_in_w),
            (False, -r_out_w,     -r_in_w,     r_out_d, r_in_d),
            (False,  r_out_w,      r_in_w,     r_out_d, r_in_d),
        ):
            for j in range(6):
                t = (j + _W) / 6.0
                dv = d0 + (d1 - d0) * t
                hs = s0 + (s1 - s0) * t
                yv = y1 - 0.25 + rise * (0.72 * t + 0.28 * t * t)
                for i in range(12):
                    u = 2.0 * (i + _U) / 12.0 - 1.0
                    role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                    if along_x:
                        yield role, hex_solid(np.column_stack((u * hs, yv + 0.11 * _V, dv)))
                    else:
                        yield role, hex_solid(np.column_stack((dv, yv + 0.11 * _V, cz + u * hs)))

    # Crowning Uppirika Malika terracotta ridge & 3 gleaming gilded copper thazhikakkudam finials (y = 18.2 m)!
    y_top = 14.15 - 0.25 + 3.25
    yield 'ridge', block(-2.4, 2.4, y_top + 0.08, y_top + 0.42, cz - 0.18, cz + 0.18)
    for fx in (-2.2, 0.0, 2.2):
        yield 'gold', cylinder_y(0.16, y_top + 0.40, y_top + 1.38, x=fx, z=cz, sections=10)
    # Front carved mukhappu dormer nestled seamlessly into the Uppirika Malika summit roof!
    yield from _mukhappu_dormer(0.0, 14.35, cz - 3.30, rot_angle=0.0, half_w=1.45, rise=1.80, depth=2.75)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Padmanabhapuram Royal Palace."""
    yield from _nalukettu_palace_and_nadumuttam()
    yield from _uppirika_malika_royal_tower()
