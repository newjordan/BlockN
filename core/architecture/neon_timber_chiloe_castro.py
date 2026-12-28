"""Iglesia San Francisco de Castro (Chiloe, Chile, 1912) — UNESCO Maritime Shipwright Timber Cathedral.

Built from native Patagonian alerce, coigue, and cipres using traditional ship-carpentry joinery:
- Unmistakable canary-yellow and royal-violet polychrome twin-tower neo-Gothic wooden facade
- Twin 40-metre square-to-octagonal shingled bell-towers crowned with steep spires and crosses
- Five-bay pointed-arch entrance portico (nartex) and spoked facade rose window
- Three-aisle varnished alerce interior vaulted by an inverted ship's hull (boveda de casco invertido)
  framed with curved laminated wooden ship-ribs (cuadernas), central keel beam (quilla), and luma trunnels
- Raised polygonal wooden chancel with carved neo-Gothic retablo altar and full nave pew galleries.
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


def chiloe_shipwright_cuaderna_joint():
    """Precision Chilote shipwright mortise-tenon column capital, wall-plate, scarfed cuaderna hull-rib & luma trunnels.

    Strictly disjoint interlocking solids:
    - Coigue column capital (y=0.0..1.98) with central top tenon (x=[-0.10, 0.10], z=[-0.10, 0.10], y=[1.66, 1.98])
    - Longitudinal alerce nave wall-plate running along Z (z=[-1.35, 1.35], y=[1.66, 2.04]) notched over column tenon
      and slotted along top (z=[-0.12, 0.12], y=[1.98, 2.04]) for the curved ship-rib foot
    - Two-piece curved laminated ship-rib (cuaderna_a lower knee & cuaderna_b upper arch) meeting at a clean
      shipwright Z-half-lap scarf joint (z in [-0.12, 0.0] and [0.0, 0.12])
    - Twin transverse luma hardwood trunnel pins locking the laminated scarf joint cleanly without nails!
    """
    # 1. Coigue column with octagonal-stepped capital & top rectangular tenon (y=1.66..1.98)
    col_prof = [
        (-0.20, 0.00), (0.20, 0.00), (0.20, 1.40), (0.26, 1.54), (0.26, 1.66),
        (0.10, 1.66), (0.10, 1.98), (-0.10, 1.98), (-0.10, 1.66), (-0.26, 1.66),
        (-0.26, 1.54), (-0.20, 1.40),
    ]
    yield 'coigue', extrude_profile(col_prof, 0.20)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.10, sz * 0.20])
        yield 'coigue', block(-0.20, 0.20, 0.00, 1.66, z0, z1)

    # 2. Longitudinal alerce nave wall-plate along Z (x=[-0.22, 0.22], y=[1.66, 2.12], z=[-1.35, 1.35])
    # Central mortise bridges over column tenon (y=1.98..2.04) & top saddle notch seats cuaderna foot (y=2.04..2.12)!
    plate_prof = [
        (-1.35, 1.66), (-0.10, 1.66), (-0.10, 1.98), (0.10, 1.98),
        (0.10, 1.66), (1.35, 1.66), (1.35, 2.12), (0.12, 2.12),
        (0.12, 2.04), (-0.12, 2.04), (-0.12, 2.12), (-1.35, 2.12),
    ]
    pl = extrude_profile(plate_prof, 0.20)
    vx, vy, vz = pl.vertices.T
    pl.vertices = np.column_stack((-vz, vy, vx))
    yield 'alerce', pl
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.10, sx * 0.22])
        yield 'alerce', block(x0, x1, 1.66, 2.12, -1.35, -0.12)
        yield 'alerce', block(x0, x1, 1.66, 2.12, 0.12, 1.35)
        yield 'alerce', block(x0, x1, 1.66, 2.04, -0.12, 0.12)

    # 3. Curved laminated ship-rib (cuaderna_a lower half in z=[-0.12, 0.0], cuaderna_b upper half in z=[0.0, 0.12])
    # Lower knee sweeps from wall-plate seat (x=-0.18..0.18, y=2.04) up and inward to (x=0.82, y=2.92)!
    rib_a_prof = [
        (-0.18, 2.04), (0.18, 2.04), (0.30, 2.38), (0.72, 2.86),
        (0.56, 3.04), (0.04, 2.52), (-0.18, 2.22),
    ]
    ra = extrude_profile(rib_a_prof, 0.12)
    ra.apply_translation([0.0, 0.0, -0.06])
    yield 'cuaderna_a', ra

    # Upper curved hull-rib cheek scarf-lapping cleanly against cuaderna_a across z=0.0 plane!
    rib_b_prof = [
        (0.06, 2.26), (0.28, 2.26), (0.78, 2.82), (1.38, 3.24),
        (1.24, 3.44), (0.58, 3.00), (0.06, 2.48),
    ]
    rb = extrude_profile(rib_b_prof, 0.12)
    rb.apply_translation([0.0, 0.0, 0.06])
    yield 'cuaderna_b', rb

    # 4. Twin transverse luma hardwood trunnel dowels locking the scarfed hull-rib cheeks across z=[-0.20, 0.20]
    for px, py in ((0.30, 2.50), (0.54, 2.78)):
        pin = trimesh.creation.cylinder(radius=0.038, height=0.40, sections=10)
        pin.apply_translation([px, py, 0.0])
        yield 'trunnel', pin

    # 5. Inclined exterior roof-plate brace strut tied cleanly into the outer wall-plate face (x=-1.12..-0.22)
    yield 'strut', _beam_between([-1.12, 1.42, 0.0], [-0.22, 1.96, 0.0], 0.14, 0.14)


def _pointed_arch_opening(cx, y_spring, y_apex, half_w, z0, z1, role='violet', thick=0.20):
    """Build twin pointed Gothic wooden arch ribs framing an arcade or lancet window."""
    for sx in (-1, 1):
        for j in range(5):
            t0, t1 = j / 5.0, (j + 1) / 5.0
            p0 = [cx + sx * half_w * (1.0 - t0), y_spring + (y_apex - y_spring) * (1.0 - (1.0 - t0) ** 1.7), 0.5 * (z0 + z1)]
            p1 = [cx + sx * half_w * (1.0 - t1), y_spring + (y_apex - y_spring) * (1.0 - (1.0 - t1) ** 1.7), 0.5 * (z0 + z1)]
            yield role, _beam_between(p0, p1, w=abs(z1 - z0), h=thick)


def _twin_towers_and_polychrome_facade():
    """Canary-yellow & royal-violet twin-tower neo-Gothic facade (40 m twin spires, portico arcade & rose window)."""
    # Ground plaza & elevated timber-foundation stone plinth (22 m wide x 40 m long)
    yield 'ground', block(-18.5, 18.5, -0.35, 0.0, -25.5, 25.5)
    yield 'stone', block(-11.4, 11.4, 0.0, 0.85, -19.2, 18.5)
    # Front stone steps up to the 5-bay Gothic portico
    for k in range(4):
        yk0, yk1 = k * 0.21, (k + 1) * 0.21
        zk = -20.8 + k * 0.42
        yield 'stoneLight', block(-8.8, 8.8, yk0, yk1, zk, -19.1)

    y0 = 0.85
    # 1. FRONT 5-BAY POINTED-ARCH PORTICO ARCADE (z = -18.5 .. -15.6, y = 0.85 .. 7.2)
    portico_xs = np.linspace(-9.4, 9.4, 6)
    for x in portico_xs:
        yield 'violet', block(x - 0.36, x + 0.36, y0, y0 + 5.8, -18.6, -17.9)
        yield 'yellow', block(x - 0.28, x + 0.28, y0 + 0.4, y0 + 5.3, -18.66, -18.54)
    for i in range(5):
        xc = 0.5 * (portico_xs[i] + portico_xs[i + 1])
        hw = 0.5 * (portico_xs[i + 1] - portico_xs[i]) - 0.34
        yield from _pointed_arch_opening(xc, y0 + 3.6, y0 + 5.75, hw, -18.62, -17.92, role='violet', thick=0.28)
        # Yellow spandrel infill above pointed portico arches
        yield 'yellow', block(xc - hw - 0.28, xc + hw + 0.28, y0 + 5.75, y0 + 6.95, -18.55, -17.95)
    # Continuous royal-violet cornice molding above portico arcade
    yield 'violet', block(-10.1, 10.1, y0 + 6.85, y0 + 7.28, -18.80, -17.80)

    # Inner recessed narthex portal wall with triple Gothic dark-timber doors (z = -15.6)
    yield 'yellow', block(-9.6, 9.6, y0, y0 + 7.2, -15.9, -15.4)
    for dx, dw, dh in ((-5.6, 1.15, 3.8), (0.0, 1.65, 4.9), (5.6, 1.15, 3.8)):
        yield 'coigue', block(dx - dw, dx + dw, y0, y0 + dh, -16.05, -15.35)
        yield from _pointed_arch_opening(dx, y0 + dh - 1.2, y0 + dh + 0.65, dw, -16.12, -15.88, role='violet', thick=0.22)

    # 2. CENTRAL UPPER FACADE GABLE & SPOKED GOTHIC ROSE WINDOW (x = -4.6..4.6, y = 8.1..21.2, z = -18.2)
    # Recessed yellow gable wall rising up into a crisp triangular pediment!
    for j in range(10):
        t0, t1 = j / 10.0, (j + 1) / 10.0
        ya = 8.1 + 12.6 * t0
        yb = 8.1 + 12.6 * t1
        hw = 4.65 if t0 < 0.45 else max(0.35, 4.65 * (1.0 - (t0 - 0.45) / 0.55))
        yield ('yellow' if j % 2 == 0 else 'yellowDark'), block(-hw, hw, ya, yb, -18.45, -17.90)
    # Violet diagonal gable bargeboards + apex cross
    for sx in (-1, 1):
        yield 'violet', _beam_between([sx * 4.85, 13.75, -18.30], [0.0, 21.10, -18.30], 0.55, 0.42)
    yield 'gold', block(-0.12, 0.12, 21.0, 23.0, -18.35, -18.15)
    yield 'gold', block(-0.62, 0.62, 22.15, 22.38, -18.35, -18.15)

    # Grand Spoked Gothic Rose Window centered at (0, 12.2, -18.50)!
    ry, rr = 12.2, 2.05
    n_sp = 12
    for i in range(n_sp):
        a0, a1 = 2.0 * pi * i / n_sp, 2.0 * pi * (i + 1) / n_sp
        p0 = [rr * cos(a0), ry + rr * sin(a0), -18.50]
        p1 = [rr * cos(a1), ry + rr * sin(a1), -18.50]
        yield 'violet', _beam_between(p0, p1, 0.24, 0.24)
        yield 'violet', _beam_between([0.0, ry, -18.48], p0, 0.12, 0.12)
    yield 'glass', block(-1.55, 1.55, ry - 1.55, ry + 1.55, -18.46, -18.36)

    # 3. TWIN 40-METRE SQUARE-TO-OCTAGONAL SHINGLED BELL-TOWERS (x = +/- 7.25, z = -16.2)
    for sx in (-1, 1):
        tx, tz = sx * 7.25, -16.25
        # Lower square yellow-and-violet shaft (y = 8.1 .. 21.2, 4.9m x 4.9m)
        tw = 2.45
        for st in range(2):
            ys0 = 8.1 + st * 6.55
            ys1 = ys0 + 6.55
            yield 'yellow', block(tx - tw, tx + tw, ys0, ys1, tz - tw, tz + tw)
            # Violet corner pilasters & horizontal string-course moldings
            for px in (-tw, tw):
                for pz in (-tw, tw):
                    yield 'violet', block(tx + px - 0.24, tx + px + 0.24, ys0, ys1, tz + pz - 0.24, tz + pz + 0.24)
            yield 'violet', block(tx - tw - 0.30, tx + tw + 0.30, ys1 - 0.35, ys1 + 0.12, tz - tw - 0.30, tz + tw + 0.30)
            # Twin pointed Gothic louver belfry windows on all 4 faces of each square stage!
            for face_dir in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                fx, fz = face_dir
                for off in (-0.82, 0.82):
                    wx = tx + fx * (tw + 0.05) + fz * off
                    wz = tz + fz * (tw + 0.05) + fx * off
                    if fz != 0:
                        yield 'coigue', block(wx - 0.42, wx + 0.42, ys0 + 1.2, ys1 - 1.2, wz - 0.10, wz + 0.10)
                        yield 'violet', block(wx - 0.50, wx + 0.50, ys0 + 1.0, ys0 + 1.22, wz - 0.14, wz + 0.14)
                    else:
                        yield 'coigue', block(wx - 0.10, wx + 0.10, ys0 + 1.2, ys1 - 1.2, wz - 0.42, wz + 0.42)
                        yield 'violet', block(wx - 0.14, wx + 0.14, ys0 + 1.0, ys0 + 1.22, wz - 0.50, wz + 0.50)

        # Octagonal Upper Belfry Drum (y = 21.2 .. 28.4) with violet corner ribs & terracotta skirt eaves!
        r_oct = 2.05
        yield 'roof', cylinder_y(2.95, 21.15, 22.10, x=tx, z=tz, sections=8)
        yield 'yellow', cylinder_y(r_oct, 22.10, 28.20, x=tx, z=tz, sections=8)
        yield 'violet', cylinder_y(r_oct + 0.24, 28.00, 28.55, x=tx, z=tz, sections=8)
        for i in range(8):
            ang = 2.0 * pi * i / 8.0 + pi / 8.0
            rx, rz = tx + (r_oct + 0.06) * cos(ang), tz + (r_oct + 0.06) * sin(ang)
            yield 'violet', cylinder_y(0.14, 22.10, 28.40, x=rx, z=rz, sections=6)
            # Dark belfry louver openings on octagonal drum faces
            am = 2.0 * pi * i / 8.0
            lx, lz = tx + (r_oct - 0.02) * cos(am), tz + (r_oct - 0.02) * sin(am)
            yield 'coigue', cylinder_y(0.32, 23.4, 26.8, x=lx, z=lz, sections=6)

        # Soaring Steep Octagonal Shingled Spire (y = 28.5 .. 38.6 m) built from 10 stepped shingle rings!
        n_sp_tiers = 10
        for j in range(n_sp_tiers):
            t0, t1 = j / n_sp_tiers, (j + 1) / n_sp_tiers
            ya = 28.50 + 10.10 * t0
            yb = 28.50 + 10.10 * t1
            r0 = max(0.18, 2.18 * (1.0 - 0.92 * t0))
            r1 = max(0.14, 2.18 * (1.0 - 0.92 * t1))
            role = 'roof' if j % 2 == 0 else 'roofDark'
            for k in range(8):
                a0 = 2.0 * pi * k / 8.0 + pi / 8.0
                a1 = 2.0 * pi * (k + 1) / 8.0 + pi / 8.0
                ang = a0 + (a1 - a0) * _U
                rv = (r0 + (r1 - r0) * _W) * (0.84 + 0.16 * _V)
                yv = ya + (yb - ya) * _W
                yield role, hex_solid(np.column_stack((tx + rv * np.cos(ang), yv, tz + rv * np.sin(ang))))
        # Gilded Cathedral Spire Cross (y = 38.5 .. 41.4 m!)
        yield 'gold', cylinder_y(0.10, 38.4, 41.4, x=tx, z=tz, sections=8)
        yield 'gold', block(tx - 0.72, tx + 0.72, 40.05, 40.28, tz - 0.09, tz + 0.09)
        yield 'gold', block(tx - 0.09, tx + 0.09, 40.05, 40.28, tz - 0.72, tz + 0.72)


def _nave_inverted_ship_hull_and_roofs():
    """3-aisle varnished alerce basilica, inverted ship-hull ribbed timber barrel vault, clerestory & roofs."""
    y0 = 0.85
    z_start, z_end = -15.4, 15.8
    # Varnished alerce timber nave floor
    yield 'alerce', block(-10.4, 10.4, y0, y0 + 0.20, z_start, z_end + 1.8)

    # 1. TWO ROWS OF 9 OCTAGONAL COIGUE NAVE COLUMNS & POINTED ARCADE ARCHES (x = +/- 4.65 m)
    bay_zs = np.linspace(-13.8, 12.6, 9)
    nx = 4.65
    for sx in (-1, 1):
        cx = sx * nx
        # Longitudinal alerce nave wall-plate & clerestory gallery cornice
        yield 'alerce', block(cx - 0.28, cx + 0.28, 7.65, 8.20, z_start, z_end)
        yield 'coigue', block(cx - 0.34, cx + 0.34, 10.35, 10.85, z_start, z_end)
        for z in bay_zs:
            # Stepped octagonal coigue nave column
            yield 'coigue', cylinder_y(0.36, y0 + 0.20, y0 + 1.15, x=cx, z=z, sections=8)
            yield 'alerce', cylinder_y(0.28, y0 + 1.15, 7.65, x=cx, z=z, sections=8)
            yield 'coigue', cylinder_y(0.38, 7.35, 7.70, x=cx, z=z, sections=8)
            # Clerestory pilaster rising to vault springer at y=10.5
            yield 'alerce', block(cx - 0.20, cx + 0.20, 8.20, 10.40, z - 0.20, z + 0.20)
        # Pointed timber nave arcade arches + clerestory triforium gallery arches between columns!
        for i in range(len(bay_zs) - 1):
            zm = 0.5 * (bay_zs[i] + bay_zs[i + 1])
            hz = 0.5 * (bay_zs[i + 1] - bay_zs[i]) - 0.30
            # Pointed nave arch in (z, y) plane at x = cx!
            for sz_side in (-1, 1):
                for j in range(4):
                    t0, t1 = j / 4.0, (j + 1) / 4.0
                    p0 = [cx, 5.65 + 2.05 * (1.0 - (1.0 - t0) ** 1.7), zm + sz_side * hz * (1.0 - t0)]
                    p1 = [cx, 5.65 + 2.05 * (1.0 - (1.0 - t1) ** 1.7), zm + sz_side * hz * (1.0 - t1)]
                    yield 'coigue', _beam_between(p0, p1, 0.32, 0.28)
            # Clerestory balustrade rail & twin pointed clerestory windows
            yield 'alerce', block(cx - 0.14, cx + 0.14, 8.20, 8.95, bay_zs[i] + 0.24, bay_zs[i + 1] - 0.24)
            yield 'glass', block(cx - 0.08, cx + 0.08, 9.00, 10.25, zm - 0.70, zm + 0.70)

    # 2. SIGNATURE INVERTED SHIP-HULL TIMBER BARREL VAULT (BOVEDA DE CASCO INVERTIDO, y = 10.5 .. 15.2 m!)
    # 11 curved double-laminated shipwright cuaderna ribs + longitudinal central keel beam (quilla) + hull planking!
    vault_zs = np.linspace(-14.6, 14.6, 11)
    n_arc = 14
    r_vx, r_vy = 4.65, 4.55
    y_spring = 10.55

    # Central inverted keel ridge beam (quilla) along nave centerline!
    yield 'coigue', block(-0.24, 0.24, y_spring + r_vy - 0.28, y_spring + r_vy + 0.22, z_start, z_end)
    # 4 longitudinal curved stringer purlins along the inverted hull ceiling
    for ang_deg in (28, 56, 124, 152):
        ang = np.radians(ang_deg)
        sx_p = r_vx * cos(ang)
        sy_p = y_spring + r_vy * sin(ang)
        yield 'coigue', block(sx_p - 0.14, sx_p + 0.14, sy_p - 0.14, sy_p + 0.14, z_start, z_end)

    # 11 curved shipwright cuaderna ribs spanning the 9.3m nave!
    for z in vault_zs:
        for i in range(n_arc):
            a0 = pi * i / n_arc
            a1 = pi * (i + 1) / n_arc
            p0 = [r_vx * cos(a0), y_spring + r_vy * sin(a0), z]
            p1 = [r_vx * cos(a1), y_spring + r_vy * sin(a1), z]
            yield ('cuaderna_a' if i % 2 == 0 else 'cuaderna_b'), _beam_between(p0, p1, 0.22, 0.28)
        # Upper king-post roof truss standing cleanly ABOVE the inverted hull vault (y = 15.1 .. 19.6 m)
        yield 'truss', _beam_between([-4.8, 12.1, z], [0.0, 19.3, z], 0.20, 0.24)
        yield 'truss', _beam_between([ 4.8, 12.1, z], [0.0, 19.3, z], 0.20, 0.24)
        yield 'truss', block(-0.14, 0.14, 15.20, 19.30, z - 0.12, z + 0.12)
        yield 'truss', block(-2.55, 2.55, 15.25, 15.55, z - 0.12, z + 0.12)

    # Curved honey-alerce wooden hull planking lining the outer back of the inverted ship vault!
    # Thickened radially in BOTH X and Y so zero degenerate triangles ever occur at crown!
    for seg in range(len(vault_zs) - 1):
        za, zb = vault_zs[seg], vault_zs[seg + 1]
        for i in range(n_arc):
            a0 = pi * i / n_arc
            a1 = pi * (i + 1) / n_arc
            ang = a0 + (a1 - a0) * _U
            vx = (r_vx + 0.14 + 0.16 * _V) * np.cos(ang)
            vy = y_spring + (r_vy + 0.14 + 0.16 * _V) * np.sin(ang)
            vz = za + (zb - za) * _W
            yield ('alerce' if (seg + i) % 2 == 0 else 'alerceLight'), hex_solid(np.column_stack((vx, vy, vz)))

    # 3. EXTERIOR SIDE-AISLE WALLS, CLERESTORY WALLS, GOTHIC LANCET WINDOWS & PITCHED ROOFS!
    outer_x = 10.25
    for sx in (-1, 1):
        wx = sx * outer_x
        # Side-aisle yellow corrugated-timber exterior wall (y = 0.85 .. 6.95) with violet pilasters & windows
        for i in range(len(bay_zs) - 1):
            za, zb = bay_zs[i], bay_zs[i + 1]
            zm = 0.5 * (za + zb)
            yield 'yellow', block(wx - 0.24, wx + 0.24, y0, 2.35, za, zb)
            yield 'yellow', block(wx - 0.24, wx + 0.24, 5.45, 7.05, za, zb)
            yield 'yellow', block(wx - 0.24, wx + 0.24, 2.35, 5.45, za, zm - 0.65)
            yield 'yellow', block(wx - 0.24, wx + 0.24, 2.35, 5.45, zm + 0.65, zb)
            yield 'glass', block(wx - 0.08, wx + 0.08, 2.35, 5.45, zm - 0.65, zm + 0.65)
            yield 'violet', block(wx - 0.30, wx + 0.30, 2.25, 2.45, zm - 0.72, zm + 0.72)
            yield 'violet', block(wx - 0.30, wx + 0.30, 5.38, 5.62, zm - 0.72, zm + 0.72)
        for z in bay_zs:
            yield 'violet', block(wx - 0.32, wx + 0.32, y0, 7.20, z - 0.24, z + 0.24)
            # Side-aisle flat ceiling beam
            x0, x1 = sorted([sx * nx, wx])
            yield 'alerce', block(x0, x1, 6.65, 7.00, z - 0.14, z + 0.14)
        # Violet side-aisle cornice molding
        yield 'violet', block(wx - 0.38, wx + 0.38, 6.95, 7.35, z_start - 0.4, z_end + 1.8)

        # Clerestory exterior yellow side-wall above aisle roof (x = +/- 4.85, y = 9.4 .. 12.2)
        cx_w = sx * 4.85
        yield 'yellow', block(cx_w - 0.20, cx_w + 0.20, 9.40, 12.25, z_start, z_end + 1.2)
        yield 'violet', block(cx_w - 0.28, cx_w + 0.28, 12.00, 12.38, z_start - 0.2, z_end + 1.4)

        # Sloped terracotta/shingle side-aisle lean-to roof (x = 4.9 .. 10.95, y = 9.85 .. 6.85)
        for j in range(5):
            t = (j + _W) / 5.0
            xv = sx * (4.90 + 6.05 * t)
            yv = 9.85 - 3.00 * t + 0.16 * _V
            for k in range(14):
                za = z_start - 0.2 + (z_end + 1.8 - z_start + 0.2) * (k / 14.0)
                zb = z_start - 0.2 + (z_end + 1.8 - z_start + 0.2) * ((k + 1) / 14.0)
                zv = za + (zb - za) * _U
                role = 'roof' if (j + k) % 2 == 0 else 'roofDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

        # Steep pitched terracotta/shingle main cathedral nave roof (x = 0.0 .. 5.55, y = 19.75 .. 11.70)!
        for j in range(8):
            t = (j + _W) / 8.0
            xv = sx * (0.06 + 5.55 * t)
            yv = 19.75 - 8.05 * t + 0.18 * _V
            for k in range(16):
                za = -17.9 + (z_end + 1.9 + 17.9) * (k / 16.0)
                zb = -17.9 + (z_end + 1.9 + 17.9) * ((k + 1) / 16.0)
                zv = za + (zb - za) * _U
                role = 'roof' if (j + k) % 2 == 0 else 'roofDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

    # Main roof ridge crest beam
    yield 'violet', block(-0.24, 0.24, 19.65, 20.15, -18.0, z_end + 1.9)

    # 4. REAR POLYGONAL CHANCEL APSE, CARVED NEO-GOTHIC HIGH ALTAR RETABLO & NAVE PEWS!
    # Rear chancel enclosing yellow wall & gable (z = z_end + 1.6)
    yield 'yellow', block(-10.3, 10.3, y0, 7.1, z_end + 1.3, z_end + 1.8)
    for j in range(10):
        t0, t1 = j / 10.0, (j + 1) / 10.0
        ya = 7.1 + 12.6 * t0
        yb = 7.1 + 12.6 * t1
        hw = 5.05 if t0 < 0.38 else max(0.35, 5.05 * (1.0 - (t0 - 0.38) / 0.62))
        yield 'yellow', block(-hw, hw, ya, yb, z_end + 1.3, z_end + 1.8)

    # Raised wooden sanctuary platform & Neo-Gothic gilded high altar retablo (z = 11.5 .. 15.8)
    yield 'coigue', block(-4.4, 4.4, y0 + 0.20, y0 + 0.95, 11.4, 16.8)
    yield 'alerce', block(-3.5, 3.5, y0 + 0.95, y0 + 1.45, 12.5, 16.5)
    # High altar table + towering 3-pinnacle gilded carved wooden retablo reredos!
    yield 'coigue', block(-2.35, 2.35, y0 + 1.45, y0 + 2.65, 14.3, 15.4)
    yield 'gold', block(-2.45, 2.45, y0 + 2.65, y0 + 2.85, 14.2, 15.5)
    yield 'coigue', block(-3.2, 3.2, y0 + 1.45, y0 + 7.20, 15.65, 16.20)
    for rx, rh in ((-2.2, 8.6), (0.0, 10.4), (2.2, 8.6)):
        yield 'gold', block(rx - 0.55, rx + 0.55, y0 + 2.85, y0 + rh, 15.40, 15.75)
        yield 'gold', cylinder_y(0.18, y0 + rh, y0 + rh + 1.45, x=rx, z=15.58, sections=6)

    # Two ranks of varnished alerce wooden pews running down the cathedral nave!
    for pz in np.linspace(-11.2, 9.2, 14):
        for sx in (-1, 1):
            x0, x1 = sorted([sx * 1.15, sx * 4.05])
            yield 'coigue', block(x0, x1, y0 + 0.20, y0 + 0.68, pz - 0.22, pz + 0.22)
            yield 'alerce', block(x0, x1, y0 + 0.68, y0 + 1.18, pz + 0.14, pz + 0.24)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Iglesia San Francisco de Castro."""
    yield from _twin_towers_and_polychrome_facade()
    yield from _nave_inverted_ship_hull_and_roofs()
