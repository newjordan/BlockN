"""Finland Petajavesi Old Log Church & Belfry Bridge (1763-1765, UNESCO) — Nordic Hand-Hewn Pine Masterwork.

Monumental 18th-century central-Finnish hand-hewn pine-log cruciform church & linked belfry in Y-up metres:
- Equal-armed Greek Cross cruciform church (17.6 m x 17.6 m) built from stacked hand-hewn weathered pine
  logs (hirsi) with projecting saddle-notched corners (salvos) over a lakeside granite boulder foundation
- Steep Baroque-Gothic tar-black split-pine shingle roofs (paanukatto) crowned by a central octagonal ridge
  lantern and gilded Nordic weathercock cross
- Dramatic interior octagonal pine-board vault accented with bold hand-painted red-ochre rib bands,
  carved gallery choir balconies, rustic hand-hewn nave pews, and sculpted corner pulpit
- Detached 1821 two-tier Nordic bell-tower (kellotapuli) with flared skirt roof & louvered belfry chamber
  connected directly to the West church portal by a covered timber bridge gallery!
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


def _beam_between(p0, p1, w=0.16, h=0.16):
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


def nordic_double_notch_log_joint():
    """Precision 18th-c. Finnish Petajavesi interlocking saddle-notched hand-hewn pine log corner & birch vaarna dowels!

    Strictly disjoint interlocking solids:
    - Lower X-log (log_x0, y=[0.00, 0.36], z=[-0.14, 0.14]) with top corner saddle-notch at x=[-0.14, 0.14], y=[0.18, 0.36]
    - Lower Z-log (log_z0, y=[0.18, 0.54], x=[-0.14, 0.14]) seated cleanly into log_x0's notch, with its own top
      corner saddle-notch at z=[-0.14, 0.14], y=[0.36, 0.54]!
    - Upper X-log (log_x1, y=[0.36, 0.72], z=[-0.14, 0.14]) locking cleanly down into log_z0's notch!
    - Upper Z-log (log_z1, y=[0.54, 0.90], x=[-0.14, 0.14]) crowning the interlocking log stack!
    - Twin vertical hand-riven birch shear-dowels (dowel) locking upper & lower logs cleanly at x=0.72 & z=0.72!
    """
    # 1. Lower X-log (x=[-0.55, 1.35], y=[0.00, 0.36], top notch at x=[-0.14, 0.14], y=[0.18, 0.36])
    lx0_prof = [
        (-0.55, 0.00), (1.35, 0.00), (1.35, 0.36), (0.14, 0.36),
        (0.14, 0.18), (-0.14, 0.18), (-0.14, 0.36), (-0.55, 0.36),
    ]
    yield 'log_x0', extrude_profile(lx0_prof, 0.28)

    # 2. Lower Z-log (z=[-0.55, 1.35], y=[0.18, 0.54], top notch at z=[-0.14, 0.14], y=[0.36, 0.54])
    lz0_prof = [
        (-0.55, 0.18), (1.35, 0.18), (1.35, 0.54), (0.14, 0.54),
        (0.14, 0.36), (-0.14, 0.36), (-0.14, 0.54), (-0.55, 0.54),
    ]
    lz0 = extrude_profile(lz0_prof, 0.28)
    vx, vy, vz = lz0.vertices.T
    lz0.vertices = np.column_stack((-vz, vy, vx))
    yield 'log_z0', lz0

    # 3. Upper X-log (x=[-0.55, 1.35], y=[0.36, 0.72], top notch at x=[-0.14, 0.14], y=[0.54, 0.72])
    lx1_prof = [
        (-0.55, 0.36), (1.35, 0.36), (1.35, 0.72), (0.14, 0.72),
        (0.14, 0.54), (-0.14, 0.54), (-0.14, 0.72), (-0.55, 0.72),
    ]
    yield 'log_x1', extrude_profile(lx1_prof, 0.28)

    # 4. Upper Z-log (z=[-0.55, 1.35], y=[0.54, 0.90], flat cap!)
    lz1 = block(-0.14, 0.14, 0.54, 0.90, -0.55, 1.35)
    yield 'log_z1', lz1

    # 5. Twin concealed birch shear-dowels (vaarna) placed cleanly along the X & Z log runs!
    yield 'dowel', cylinder_y(0.036, 0.24, 0.48, x=0.72, z=0.0, sections=10)
    yield 'dowel', cylinder_y(0.036, 0.42, 0.66, x=0.0, z=0.72, sections=10)


def _stacked_log_wall(x0, z0, x1, z1, y_bot, y_top, n_courses=14, overhang=0.38, win_range=None):
    """Build a crisp course-by-course hand-hewn pine log wall with projecting salvos ends & optional window opening."""
    dx, dz = x1 - x0, z1 - z0
    length = float(np.hypot(dx, dz))
    tx, tz = dx / length, dz / length
    nx, nz = -tz, tx
    dy = (y_top - y_bot) / n_courses
    for k in range(n_courses):
        ya = y_bot + k * dy
        yb = ya + dy - 0.015
        role = 'pine' if k % 2 == 0 else 'pineWarm'
        # Check if this course is broken by a centered multi-pane Nordic window
        if win_range is not None:
            w_y0, w_y1, w_hw = win_range
            if ya >= w_y0 and yb <= w_y1:
                mid = 0.5 * length
                for seg_a, seg_b in ((-overhang, mid - w_hw), (mid + w_hw, length + overhang)):
                    pts = np.column_stack((
                        x0 + tx * (seg_a + (seg_b - seg_a) * _U) + nx * (-0.15 + 0.30 * _W),
                        ya + (yb - ya) * _V,
                        z0 + tz * (seg_a + (seg_b - seg_a) * _U) + nz * (-0.15 + 0.30 * _W),
                    ))
                    yield role, hex_solid(pts)
                continue
        pts = np.column_stack((
            x0 + tx * (-overhang + (length + 2.0 * overhang) * _U) + nx * (-0.15 + 0.30 * _W),
            ya + (yb - ya) * _V,
            z0 + tz * (-overhang + (length + 2.0 * overhang) * _U) + nz * (-0.15 + 0.30 * _W),
        ))
        yield role, hex_solid(pts)
    # If window exists, frame it cleanly in crisp Nordic white/red wooden trim & mullions!
    if win_range is not None:
        w_y0, w_y1, w_hw = win_range
        mid = 0.5 * length
        wx, wz = x0 + tx * mid, z0 + tz * mid
        pts_g = np.column_stack((
            wx + tx * (w_hw * (2.0 * _U - 1.0)) + nx * (-0.06 + 0.12 * _W),
            w_y0 + (w_y1 - w_y0) * _V,
            wz + tz * (w_hw * (2.0 * _U - 1.0)) + nz * (-0.06 + 0.12 * _W),
        ))
        yield 'glass', hex_solid(pts_g)
        # White window frame perimeter & cross-mullions
        for s_off in (-w_hw, 0.0, w_hw):
            px, pz = wx + tx * s_off, wz + tz * s_off
            yield 'trim', block(px - 0.09, px + 0.09, w_y0 - 0.06, w_y1 + 0.06, pz - 0.09, pz + 0.09)
        for wy in (w_y0, 0.5 * (w_y0 + w_y1), w_y1):
            pts_h = np.column_stack((
                wx + tx * ((w_hw + 0.10) * (2.0 * _U - 1.0)) + nx * (-0.10 + 0.20 * _W),
                wy - 0.06 + 0.12 * _V,
                wz + tz * ((w_hw + 0.10) * (2.0 * _U - 1.0)) + nz * (-0.10 + 0.20 * _W),
            ))
            yield 'trim', hex_solid(pts_h)


def _cruciform_log_church_and_octagonal_vault():
    """Equal-armed Greek Cross hand-hewn pine-log church (17.6m x 17.6m), painted red-rib vault & shingle roofs."""
    # Lakeside peninsula lawn & blue Finnish lake edge!
    yield 'ground', block(-18.5, 18.5, -0.35, 0.0, -21.5, 16.5)
    yield 'lake', block(-18.5, 18.5, -0.32, -0.05, 13.5, 18.5)
    # Granite fieldstone boulder foundation under the cruciform plan (arm half-width = 3.85m, arm reach = 8.60m!)
    aw = 3.85
    ar = 8.60
    y0 = 0.65
    y_eave = 5.55
    y_ridge = 11.45
    yield 'stone', block(-ar - 0.25, ar + 0.25, 0.0, y0, -aw - 0.25, aw + 0.25)
    yield 'stone', block(-aw - 0.25, aw + 0.25, 0.0, y0, -ar - 0.25, ar + 0.25)
    # Wide hand-hewn pine plank interior sanctuary floor!
    yield 'pineFloor', block(-ar + 0.10, ar - 0.10, y0, y0 + 0.16, -aw + 0.10, aw - 0.10)
    yield 'pineFloor', block(-aw + 0.10, aw - 0.10, y0, y0 + 0.16, -ar + 0.10, ar - 0.10)

    # 1. TWELVE HAND-HEWN INTERLOCKING PINE LOG WALLS FORMING THE GREEK CROSS WITH PROJECTING SALVOS CORNERS!
    win_spec = (y0 + 1.45, y0 + 3.65, 0.85)
    # North (+Z), South (-Z), East (+X), West (-X) end-walls & flank walls!
    # West (-Z = -ar) entrance end-wall (door opening for bridge passage, no window)
    yield from _stacked_log_wall(-aw, -ar, aw, -ar, y0, y_eave, n_courses=13, overhang=0.38, win_range=(y0 + 0.16, y0 + 2.65, 1.05))
    # East (+Z = +ar) altar end-wall with tall central chancel window
    yield from _stacked_log_wall(-aw,  ar, aw,  ar, y0, y_eave, n_courses=13, overhang=0.38, win_range=win_spec)
    # Left (-X = -ar) & Right (+X = +ar) transept end-walls
    yield from _stacked_log_wall(-ar, -aw, -ar, aw, y0, y_eave, n_courses=13, overhang=0.38, win_range=win_spec)
    yield from _stacked_log_wall( ar, -aw,  ar, aw, y0, y_eave, n_courses=13, overhang=0.38, win_range=win_spec)
    # 8 flank walls connecting the 4 cross arms to the 4 inner re-entrant corners (+/- aw, +/- aw)!
    for sx in (-1, 1):
        yield from _stacked_log_wall(sx * aw, -ar, sx * aw, -aw, y0, y_eave, n_courses=13, overhang=0.36, win_range=win_spec)
        yield from _stacked_log_wall(sx * aw,  aw, sx * aw,  ar, y0, y_eave, n_courses=13, overhang=0.36, win_range=win_spec)
    for sz in (-1, 1):
        yield from _stacked_log_wall(-ar, sz * aw, -aw, sz * aw, y0, y_eave, n_courses=13, overhang=0.36, win_range=win_spec)
        yield from _stacked_log_wall( aw, sz * aw,  ar, sz * aw, y0, y_eave, n_courses=13, overhang=0.36, win_range=win_spec)

    # 2. SIGNATURE INTERIOR OCTAGONAL WOODEN DOME-VAULT WITH BOLD HAND-PAINTED RED-OCHRE RIBS!
    # Soars over the central crossing (r = 3.95 m, y = 5.45 .. 8.85 m) + barrel-vaulted cross arms!
    for arm_dir in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        ax, az = arm_dir
        # 5 curved transverse pine vault-ribs painted in signature Petajavesi red-ochre along each cross arm!
        for dist in np.linspace(3.9, 8.2, 4):
            for seg in range(6):
                a0 = pi * seg / 6.0
                a1 = pi * (seg + 1) / 6.0
                r_v = aw - 0.25
                if az != 0:
                    p0 = [r_v * cos(a0), 5.35 + 2.45 * sin(a0), az * dist]
                    p1 = [r_v * cos(a1), 5.35 + 2.45 * sin(a1), az * dist]
                else:
                    p0 = [ax * dist, 5.35 + 2.45 * sin(a0), r_v * cos(a0)]
                    p1 = [ax * dist, 5.35 + 2.45 * sin(a1), r_v * cos(a1)]
                yield 'redRib', _beam_between(p0, p1, 0.16, 0.18)

    # Central Octagonal Crossing Dome-Vault (8 soaring red-ochre ribs + honey-pine vault planking!)
    r_dome = 4.05
    y_dbase = 5.35
    y_dpeak = 9.05
    for i in range(8):
        ang = 2.0 * pi * i / 8.0 + pi / 8.0
        for seg in range(5):
            t0, t1 = seg / 5.0, (seg + 1) / 5.0
            r0 = max(0.18, r_dome * cos(t0 * pi * 0.48))
            r1 = max(0.14, r_dome * cos(t1 * pi * 0.48))
            y_a = y_dbase + (y_dpeak - y_dbase) * sin(t0 * pi * 0.50)
            y_b = y_dbase + (y_dpeak - y_dbase) * sin(t1 * pi * 0.50)
            yield 'redRib', _beam_between([r0 * cos(ang), y_a, r0 * sin(ang)], [r1 * cos(ang), y_b, r1 * sin(ang)], 0.18, 0.22)
    # Painted central red-ochre ceiling boss medallion at dome summit!
    yield 'redRib', cylinder_y(0.55, y_dpeak - 0.14, y_dpeak + 0.14, x=0.0, z=0.0, sections=8)

    # 3. AUTHENTIC NORDIC FOLK INTERIOR: CARVED ALTAR, PULPIT ON ST. CHRISTOPHER POST, BALCONY & LOG PEWS!
    # Raised chancel & painted red-and-pine altar rail in East arm (+Z = 5.2..8.2)
    yield 'pineWarm', block(-3.55, 3.55, y0 + 0.16, y0 + 0.52, 4.8, 8.35)
    yield 'redRib', block(-1.45, 1.45, y0 + 0.52, y0 + 1.55, 6.85, 7.65)
    yield 'trim', block(-1.55, 1.55, y0 + 1.55, y0 + 1.72, 6.80, 7.72)
    # Carved wooden corner pulpit standing proudly on its sculpted oak post at (x=-2.75, z=3.45)!
    yield 'pineDark', cylinder_y(0.24, y0 + 0.16, y0 + 1.85, x=-2.75, z=3.45, sections=8)
    yield 'redRib', cylinder_y(0.72, y0 + 1.85, y0 + 2.95, x=-2.75, z=3.45, sections=8)
    yield 'trim', cylinder_y(0.82, y0 + 2.95, y0 + 3.12, x=-2.75, z=3.45, sections=8)
    # Rustic hand-hewn pine pews in South (-Z), Left (-X) & Right (+X) cross arms!
    for pz in np.linspace(-7.4, -1.6, 6):
        for sx in (-1, 1):
            x0, x1 = sorted([sx * 0.85, sx * 3.35])
            yield 'pine', block(x0, x1, y0 + 0.16, y0 + 0.62, pz - 0.20, pz + 0.20)
            yield 'pineWarm', block(x0, x1, y0 + 0.62, y0 + 1.08, pz - 0.22, pz - 0.12)
    for px in np.linspace(-7.4, -4.4, 3):
        yield 'pine', block(px - 0.20, px + 0.20, y0 + 0.16, y0 + 0.62, -3.2, 3.2)
    for px in np.linspace(4.4, 7.4, 3):
        yield 'pine', block(px - 0.20, px + 0.20, y0 + 0.16, y0 + 0.62, -3.2, 3.2)

    # 4. STEEP BAROQUE-GOTHIC TAR-BLACK SPLIT-PINE SHINGLE ROOFS (PAANUKATTO) & CENTRAL RIDGE LANTERN!
    # Triangular gable infill boards at all 4 cross-arm ends!
    for sz in (-1, 1):
        gz = sz * ar
        for k in range(8):
            t0, t1 = k / 8.0, (k + 1) / 8.0
            ya, yb = y_eave + (y_ridge - y_eave) * t0, y_eave + (y_ridge - y_eave) * t1
            ghw = max(0.28, aw * (1.0 - t0))
            yield ('pine' if k % 2 == 0 else 'pineWarm'), block(-ghw, ghw, ya, yb, gz - 0.14, gz + 0.14)
    for sx in (-1, 1):
        gx = sx * ar
        for k in range(8):
            t0, t1 = k / 8.0, (k + 1) / 8.0
            ya, yb = y_eave + (y_ridge - y_eave) * t0, y_eave + (y_ridge - y_eave) * t1
            ghz = max(0.28, aw * (1.0 - t0))
            yield ('pine' if k % 2 == 0 else 'pineWarm'), block(gx - 0.14, gx + 0.14, ya, yb, -ghz, ghz)

    # Intersecting steep 56-deg tar-black pine shingle roof slopes over both arms (X-arm & Z-arm)!
    n_s = 12
    n_l = 16
    r_hw = aw + 0.65
    r_ar = ar + 0.65
    # Z-running main nave roof (x = +/- r_hw -> 0, z = -r_ar .. +r_ar)
    for sx in (-1, 1):
        for j in range(n_s):
            t = (j + _W) / n_s
            xv = sx * (r_hw * (1.0 - t) + 0.08 * t)
            yv = (y_eave - 0.45) + (y_ridge + 0.25 - y_eave + 0.45) * t + 0.16 * _V
            for i in range(n_l):
                za = -r_ar + (2.0 * r_ar) * (i / n_l)
                zb = -r_ar + (2.0 * r_ar) * ((i + 1) / n_l)
                zv = za + (zb - za) * _U
                yield ('shingle' if (i + j) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((xv, yv, zv)))
    # X-running transept roof (z = +/- r_hw -> 0, x = -r_ar .. +r_ar)
    for sz in (-1, 1):
        for j in range(n_s):
            t = (j + _W) / n_s
            zv = sz * (r_hw * (1.0 - t) + 0.08 * t)
            yv = (y_eave - 0.45) + (y_ridge + 0.25 - y_eave + 0.45) * t + 0.16 * _V
            for i in range(n_l):
                xa = -r_ar + (2.0 * r_ar) * (i / n_l)
                xb = -r_ar + (2.0 * r_ar) * ((i + 1) / n_l)
                xv = xa + (xb - xa) * _U
                yield ('shingle' if (i + j) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((xv, yv, zv)))
    # Ridge beams & central octagonal crossing ridge lantern (y = 11.4 .. 16.4 m) + gilded cross!
    yield 'shingleDark', block(-0.22, 0.22, y_ridge + 0.15, y_ridge + 0.48, -r_ar, r_ar)
    yield 'shingleDark', block(-r_ar, r_ar, y_ridge + 0.15, y_ridge + 0.48, -0.22, 0.22)
    yield 'pine', cylinder_y(1.35, y_ridge - 0.4, y_ridge + 1.85, x=0.0, z=0.0, sections=8)
    for k in range(8):
        ang = 2.0 * pi * k / 8.0
        yield 'glass', cylinder_y(0.18, y_ridge + 0.45, y_ridge + 1.55, x=1.28 * cos(ang), z=1.28 * sin(ang), sections=6)
    for j in range(5):
        t0, t1 = j / 5.0, (j + 1) / 5.0
        ya, yb = y_ridge + 1.80 + 2.65 * t0, y_ridge + 1.80 + 2.65 * t1
        r0 = max(0.12, 1.58 * (1.0 - 0.90 * t0))
        r1 = max(0.10, 1.58 * (1.0 - 0.90 * t1))
        for k in range(8):
            a0, a1 = 2.0 * pi * k / 8.0, 2.0 * pi * (k + 1) / 8.0
            ang = a0 + (a1 - a0) * _U
            rv = (r0 + (r1 - r0) * _W) * (0.85 + 0.15 * _V)
            yv = ya + (yb - ya) * _W
            yield ('shingle' if j % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((rv * np.cos(ang), yv, rv * np.sin(ang))))
    yield 'gold', cylinder_y(0.08, y_ridge + 4.35, y_ridge + 6.15, x=0.0, z=0.0, sections=8)
    yield 'gold', block(-0.52, 0.52, y_ridge + 5.35, y_ridge + 5.52, -0.07, 0.07)


def _detached_belfry_tower_and_covered_bridge():
    """Iconic 1821 two-tier Nordic pine belfry tower (kellotapuli, z = -15.2) & covered timber bridge passage!"""
    # 1. COVERED TIMBER BRIDGE GALLERY LINKING BELFRY TO WEST CHURCH PORTAL (z = -12.6 .. -8.6 m)!
    y0 = 0.65
    yield 'stone', block(-1.65, 1.65, 0.0, y0, -12.8, -8.5)
    yield 'pineFloor', block(-1.55, 1.55, y0, y0 + 0.16, -12.8, -8.5)
    for sx in (-1, 1):
        yield from _stacked_log_wall(sx * 1.48, -12.6, sx * 1.48, -8.6, y0, 3.65, n_courses=8, overhang=0.22)
        for j in range(5):
            t = (j + _W) / 5.0
            xv = sx * (2.05 * (1.0 - t) + 0.06 * t)
            yv = 3.45 + 1.85 * t + 0.14 * _V
            zv = -12.8 + 4.4 * _U
            yield ('shingle' if j % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((xv, yv, zv)))
    yield 'shingleDark', block(-0.18, 0.18, 5.25, 5.52, -12.8, -8.4)

    # 2. TWO-TIER NORDIC LOG BELFRY TOWER (KELLOTAPULI, centered at z = -15.4 m, rising to 18.8 m!)
    bz = -15.40
    bw = 2.65
    yield 'stone', block(-bw - 0.3, bw + 0.3, 0.0, y0, bz - bw - 0.3, bz + bw + 0.3)
    # Lower square hand-hewn log belfry base (y = 0.65 .. 5.25 m) with front arched entry portal!
    yield from _stacked_log_wall(-bw, bz - bw,  bw, bz - bw, y0, 5.25, n_courses=12, overhang=0.35, win_range=(y0 + 0.16, y0 + 2.65, 1.05))
    yield from _stacked_log_wall(-bw, bz + bw,  bw, bz + bw, y0, 5.25, n_courses=12, overhang=0.35, win_range=(y0 + 0.16, y0 + 2.65, 1.05))
    yield from _stacked_log_wall(-bw, bz - bw, -bw, bz + bw, y0, 5.25, n_courses=12, overhang=0.35)
    yield from _stacked_log_wall( bw, bz - bw,  bw, bz + bw, y0, 5.25, n_courses=12, overhang=0.35)

    # Stepped flaring tar-black shingle mid-tower skirt roof (y = 4.95 .. 7.65 m)!
    for side in range(4):
        for j in range(5):
            t = (j + _W) / 5.0
            d_v = (3.45 * (1.0 - t) + 1.88 * t)
            hs = (3.45 * (1.0 - t) + 1.88 * t)
            yv = 4.95 + 2.65 * t + 0.15 * _V
            u = 2.0 * _U - 1.0
            if side == 0:
                pts = np.column_stack((u * hs, yv, bz - d_v))
            elif side == 1:
                pts = np.column_stack((u * hs, yv, bz + d_v))
            elif side == 2:
                pts = np.column_stack((-d_v, yv, bz + u * hs))
            else:
                pts = np.column_stack(( d_v, yv, bz + u * hs))
            yield ('shingle' if j % 2 == 0 else 'shingleDark'), hex_solid(pts)

    # Upper Square Belfry Bell-Chamber (y = 7.55 .. 11.45 m) with dark louvered arches & bronze church bell inside!
    uw = 1.92
    yield 'pine', block(-uw, uw, 7.55, 11.45, bz - uw, bz + uw)
    for sx in (-1, 1):
        yield 'pineDark', block(sx * (uw + 0.04) - 0.08, sx * (uw + 0.04) + 0.08, 8.25, 10.75, bz - 0.85, bz + 0.85)
    for sz in (-1, 1):
        yield 'pineDark', block(-0.85, 0.85, 8.25, 10.75, bz + sz * (uw + 0.04) - 0.08, bz + sz * (uw + 0.04) + 0.08)
    # Steep pyramidal belfry shingle spire (y = 11.35 .. 17.25 m) + gilded Nordic cross finial (18.9 m)!
    for j in range(8):
        t0, t1 = j / 8.0, (j + 1) / 8.0
        ya, yb = 11.35 + 5.85 * t0, 11.35 + 5.85 * t1
        r0 = max(0.14, 2.75 * (1.0 - 0.92 * t0))
        r1 = max(0.12, 2.75 * (1.0 - 0.92 * t1))
        for k in range(4):
            a0 = 2.0 * pi * k / 4.0 + pi / 4.0
            a1 = 2.0 * pi * (k + 1) / 4.0 + pi / 4.0
            ang = a0 + (a1 - a0) * _U
            rv = (r0 + (r1 - r0) * _W) * (0.85 + 0.15 * _V)
            yv = ya + (yb - ya) * _W
            yield ('shingle' if j % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((rv * np.cos(ang), yv, bz + rv * np.sin(ang))))
    yield 'gold', cylinder_y(0.08, 17.15, 18.85, x=0.0, z=bz, sections=8)
    yield 'gold', block(-0.48, 0.48, 18.10, 18.26, bz - 0.07, bz + 0.07)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Finland Petajavesi Old Log Church."""
    yield from _cruciform_log_church_and_octagonal_vault()
    yield from _detached_belfry_tower_and_covered_bridge()
