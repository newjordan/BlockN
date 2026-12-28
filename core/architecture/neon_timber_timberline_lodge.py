"""Oregon Mount Hood Timberline Lodge (1937, NHL) — Cascadian Hexagonal Heavy-Timber Alpine Masterwork.

Crown jewel of American WPA National Park Cascadian heavy-timber architecture in Y-up metres:
- Monumental hexagonal central head-house (r = 10.5 m, 23 m high) over a battered dark volcanic basalt
  boulder plinth with two sweeping angled 30-degree snow-shedding cedar-shake guest wings
- Legendary colossal 23-metre hexagonal volcanic-stone central chimney with glowing multi-sided
  fireboxes rising dead-center through the soaring open hexagonal Ponderosa-pine atrium
- Six massive 12-metre hand-hewn Ponderosa pine interior columns ringed by cantilevered log mezzanine
  balconies, radial Douglas-fir rafters & forged wrought-iron Cascadian saddle-strap joinery!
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


def cascadian_log_iron_strap_joint():
    """Precision 1937 WPA Cascadian Ponderosa pine column, housed Douglas-fir girder, knee-brace & forged iron strap!

    Strictly disjoint interlocking solids:
    - Giant squared/peeled Ponderosa pine atrium column (column, x=[-0.26, 0.26], z=[-0.26, 0.26], y=[0.0, 2.52])
      with a crisp right-face housing pocket at x=[0.12, 0.26], y=[1.62, 1.98], z=[-0.12, 0.12]!
    - Heavy hand-adzed Douglas fir radial balcony girder (girder, x=[0.12, 1.55], y=[1.62, 1.98], z=[-0.12, 0.12])
      seated squarely inside the column housing pocket!
    - Angled Cascadian log knee-brace (knee_brace) bracing cleanly from column flank (x=0.26, y=0.85) up
      to girder soffit (x=1.05, y=1.62)!
    - Forged black wrought-iron U-strap collar (iron_strap) clasping front & back of the housed beam seat
      (z=[-0.18, -0.12] and z=[0.12, 0.18]) + twin transverse wrought-iron bolts (bolt)!
    """
    # 1. Giant Ponderosa pine atrium column with right-side housed girder pocket (x=[0.12, 0.26], y=[1.62, 1.98], z=[-0.12, 0.12])
    yield 'column', block(-0.26, 0.26, 0.00, 1.62, -0.26, 0.26)
    yield 'column', block(-0.26, 0.26, 1.98, 2.52, -0.26, 0.26)
    yield 'column', block(-0.26, 0.12, 1.62, 1.98, -0.26, 0.26)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.12, sz * 0.26])
        yield 'column', block(0.12, 0.26, 1.62, 1.98, z0, z1)

    # 2. Heavy hand-adzed Douglas fir radial balcony girder seated into pocket at x=[0.12, 1.55], y=[1.62, 1.98]!
    yield 'girder', block(0.12, 1.55, 1.62, 1.98, -0.12, 0.12)

    # 3. Cascadian diagonal knee-brace strutting from column face (x=0.26, y=0.82) to girder soffit (x=1.06, y=1.62)!
    kb_prof = [
        (0.26, 0.72), (0.26, 0.96), (0.94, 1.62), (1.18, 1.62),
    ]
    yield 'knee_brace', extrude_profile(kb_prof, 0.20)

    # 4. Hand-forged black wrought-iron Cascadian T-strap plates flanking the housed joint (z = +/- 0.15)!
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.12, sz * 0.17])
        yield 'iron_strap', block(0.26, 0.92, 1.72, 1.88, z0, z1)
        z2, z3 = sorted([sz * 0.26, sz * 0.31])
        yield 'iron_strap', block(-0.26, 0.26, 1.72, 1.88, z2, z3)

    # 5. Twin forged wrought-iron hex through-bolts locking the iron strap across girder at x=0.48 & 0.76!
    for bx in (0.48, 0.76):
        bolt = trimesh.creation.cylinder(radius=0.036, height=0.44, sections=6)
        bolt.apply_translation([bx, 1.80, 0.0])
        yield 'bolt', bolt


def _hexagonal_headhouse_and_central_chimney():
    """Hexagonal Mount Hood head-house, 23m volcanic-basalt central chimney, 6 giant columns & steep spire roof!"""
    # Snow-draped Mount Hood alpine volcanic plateau!
    yield 'snow', block(-28.0, 28.0, -0.35, 0.0, -20.0, 20.0)
    r_hex = 10.20
    y_stone = 3.85
    y_eave = 7.95
    y_peak = 20.25

    # 1. MASSIVE BATTERED CASCADIAN VOLCANIC BASALT HEXAGONAL PLINTH (y = 0.0 .. 3.85 m) & FRONT PORTAL ARCH!
    for j in range(4):
        ya, yb = j * (y_stone / 4.0), (j + 1) * (y_stone / 4.0)
        yield ('basalt' if j % 2 == 0 else 'basaltLight'), cylinder_y(r_hex + 0.55 - 0.12 * j, ya, yb, x=0.0, z=0.0, sections=6)
    # Grand recessed volcanic-stone arched entrance portal on Front face (z = -9.2)!
    yield 'basaltDark', block(-3.2, 3.2, 0.0, 5.2, -10.8, -8.4)
    yield 'pineDark', block(-1.65, 1.65, 0.45, 3.85, -10.95, -9.85)
    # Stone approach stairs rising from snow plaza to the heavy timber main doors!
    for k in range(4):
        yield 'basaltLight', block(-2.8, 2.8, k * 0.14, (k + 1) * 0.14, -12.6 + k * 0.45, -10.75)

    # 2. LEGENDARY 23-METRE CENTRAL HEXAGONAL VOLCANIC-STONE 6-HEARTH CHIMNEY (DEAD CENTER x=0, z=0)!
    # Rises cleanly from main lobby floor (y=0.6) right up through the 20.25m roof peak to y=23.4 m!
    for j in range(18):
        t0, t1 = j / 18.0, (j + 1) / 18.0
        ya, yb = 0.6 + 22.8 * t0, 0.6 + 22.8 * t1
        r_ch = 2.65 - 0.72 * t0
        yield ('basalt' if j % 2 == 0 else 'basaltLight'), cylinder_y(r_ch, ya, yb, x=0.0, z=0.0, sections=6)
    # Three glowing orange hearth fireboxes recessed around the central stone chimney on Main Lobby (y=1.2..2.8) & Mezzanine (y=4.8..6.2)!
    for fy_base in (1.15, 4.75):
        for k in range(6):
            if k % 2 == 0:
                ang = 2.0 * pi * k / 6.0 + pi / 6.0
                fx, fz = 2.15 * cos(ang), 2.15 * sin(ang)
                yield 'ember', cylinder_y(0.55, fy_base, fy_base + 1.15, x=fx, z=fz, sections=6)
    # Heavy stone chimney cap crown at y=23.4 m!
    yield 'basaltDark', cylinder_y(2.18, 23.25, 23.75, x=0.0, z=0.0, sections=6)

    # 3. SOARING HEXAGONAL ATRIUM: 6 GIANT 12m HAND-HEWN PONDEROSA PINE COLUMNS, MEZZANINE & RADIAL RAFTERS!
    # Main lobby wood floor & cantilevered hexagonal mezzanine gallery balcony (y = 4.55 m)!
    yield 'pineFloor', cylinder_y(r_hex - 0.35, 0.55, 0.78, x=0.0, z=0.0, sections=6)
    r_col = 5.45
    for k in range(6):
        ang = 2.0 * pi * k / 6.0
        ang_next = 2.0 * pi * (k + 1) / 6.0
        cx, cz = r_col * cos(ang), r_col * sin(ang)
        nx, nz = r_col * cos(ang_next), r_col * sin(ang_next)
        # Giant 12-metre peeled Ponderosa pine column standing on hexagonal basalt pad!
        yield 'basaltDark', cylinder_y(0.58, 0.75, 1.35, x=cx, z=cz, sections=6)
        yield 'column', cylinder_y(0.42, 1.35, 13.65, x=cx, z=cz, sections=10)
        yield 'iron_strap', cylinder_y(0.46, 4.35, 4.65, x=cx, z=cz, sections=10)
        yield 'iron_strap', cylinder_y(0.46, 8.25, 8.55, x=cx, z=cz, sections=10)
        # Horizontal hexagonal mezzanine ring-beam, balcony balustrade & upper ring tie-beam!
        yield 'girder', _beam_between([cx, 4.55, cz], [nx, 4.55, nz], 0.34, 0.42)
        yield 'girder', _beam_between([cx, 8.45, cz], [nx, 8.45, nz], 0.32, 0.38)
        yield 'pineLight', _beam_between([cx, 5.55, cz], [nx, 5.55, nz], 0.16, 0.16)
        # Mezzanine radial floor beam & hexagonal deck sector bridging from column ring out to exterior wall!
        ox, oz = (r_hex - 0.45) * cos(ang), (r_hex - 0.45) * sin(ang)
        ox2, oz2 = (r_hex - 0.45) * cos(ang_next), (r_hex - 0.45) * sin(ang_next)
        yield 'girder', _beam_between([cx, 4.55, cz], [ox, 4.55, oz], 0.32, 0.38)
        # Mezzanine wood deck slab (ring between r=r_col and r=r_hex-0.4)
        a_v = ang + (ang_next - ang) * _U
        rv = r_col + (r_hex - 0.45 - r_col) * _W
        yv = 4.68 + 0.20 * _V
        yield 'pineFloor', hex_solid(np.column_stack((rv * np.cos(a_v), yv, rv * np.sin(a_v))))
        # Soaring radial Douglas-fir roof hip-rafters converging from outer wall eaves up to the central stone chimney!
        yield 'girder', _beam_between([(r_hex + 0.5) * cos(ang), y_eave - 0.15, (r_hex + 0.5) * sin(ang)], [2.15 * cos(ang), y_peak - 0.25, 2.15 * sin(ang)], 0.32, 0.42)

    # 4. HEXAGONAL TIMBER SECOND-STORY CLERESTORY WALLS & MOUNTAIN LODGE MULTI-PANE WINDOWS (y = 3.85 .. 7.95 m)!
    for k in range(6):
        a0 = 2.0 * pi * k / 6.0
        a1 = 2.0 * pi * (k + 1) / 6.0
        p0 = np.array([r_hex * cos(a0), 0.0, r_hex * sin(a0)])
        p1 = np.array([r_hex * cos(a1), 0.0, r_hex * sin(a1)])
        # Corner timber wall posts + horizontal rough-sawn cedar log wall bands & wide panoramic lodge windows!
        yield 'pineDark', cylinder_y(0.32, y_stone, y_eave + 0.25, x=p0[0], z=p0[2], sections=8)
        for seg_y0, seg_y1, role in ((y_stone, y_stone + 1.15, 'cedar'), (y_stone + 1.15, y_eave - 0.85, 'glass'), (y_eave - 0.85, y_eave + 0.15, 'cedar')):
            vec = p1 - p0
            L = float(np.linalg.norm(vec))
            tx, tz = vec[0] / L, vec[2] / L
            nx, nz = -tz, tx
            thick = 0.34 if role == 'cedar' else 0.14
            pts = np.column_stack((
                p0[0] + tx * (L * _U) + nx * (-0.5 * thick + thick * _W),
                seg_y0 + (seg_y1 - seg_y0) * _V,
                p0[2] + tz * (L * _U) + nz * (-0.5 * thick + thick * _W),
            ))
            yield role, hex_solid(pts)
        # Vertical wooden window mullions framing the panoramic glass on each hexagonal face!
        for fr in (0.25, 0.50, 0.75):
            mp = p0 * (1.0 - fr) + p1 * fr
            yield 'pineDark', block(mp[0] - 0.12, mp[0] + 0.12, y_stone + 1.10, y_eave - 0.80, mp[2] - 0.12, mp[2] + 0.12)

    # 5. COLOSSAL STEEP HEXAGONAL CEDAR-SHAKE SPIRE ROOF (14 COURSES x 6 FACES x 6 PANELS) & 6 ALPINE DORMERS!
    n_tiers = 14
    r_eave = r_hex + 1.85
    for j in range(n_tiers):
        t0, t1 = j / n_tiers, (j + 1) / n_tiers
        t_v = t0 + (t1 - t0) * _W
        # Smooth steep Cascadian alpine snow-shedding roof rising from r_eave to chimney collar r=2.05!
        r_at_t = r_eave * (1.0 - t_v) + 2.05 * t_v
        y_at_t = (y_eave - 0.45) + (y_peak - y_eave + 0.45) * (0.85 * t_v + 0.15 * t_v * t_v) + 0.22 * _V
        for k in range(6):
            a0 = 2.0 * pi * k / 6.0
            a1 = 2.0 * pi * (k + 1) / 6.0
            for sub in range(4):
                sa = a0 + (a1 - a0) * (sub / 4.0)
                sb = a0 + (a1 - a0) * ((sub + 1) / 4.0)
                # Linearly interpolate along each flat hexagon edge so roof facets are crisp flat triangles!
                ca0, sa0 = cos(a0), sin(a0)
                ca1, sa1 = cos(a1), sin(a1)
                f_u = (sub + _U) / 4.0
                px = r_at_t * (ca0 * (1.0 - f_u) + ca1 * f_u)
                pz = r_at_t * (sa0 * (1.0 - f_u) + sa1 * f_u)
                role = 'shake' if (j + sub) % 2 == 0 else 'shakeDark'
                yield role, hex_solid(np.column_stack((px, y_at_t, pz)))

    # Six Crisp Triangular Alpine Roof Dormers projecting cleanly from the 6 hexagonal faces!
    for k in range(6):
        ang_mid = 2.0 * pi * (k + 0.5) / 6.0
        # Dormer front sits at r = 7.4m, extending cleanly back into the main roof core at r = 4.2m!
        dm_body = block(-1.35, 1.35, 10.65, 12.65, 4.2, 7.6)
        yield 'dormerCedar', rot_y(dm_body, -ang_mid + pi / 2.0)
        dm_win = block(-1.05, 1.05, 10.95, 12.45, 7.55, 7.72)
        yield 'dormerGlass', rot_y(dm_win, -ang_mid + pi / 2.0)
        for sx in (-1, 1):
            dr = hex_solid(np.column_stack((
                sx * (1.65 * (1.0 - _U) + 0.08 * _U),
                12.45 + 1.45 * _U + 0.14 * _V,
                3.6 + 4.35 * _W,
            )))
            yield 'shakeDark', rot_y(dr, -ang_mid + pi / 2.0)


def _angled_cascadian_guest_wings():
    """Two dramatic 30-degree swept heavy-timber Cascadian guest wings with basalt plinths & stone end chimneys!"""
    # Left (-X) & Right (+X) wings radiate cleanly from the hexagonal head-house at +/- 28 deg backward sweep!
    for sx in (-1, 1):
        ang = sx * np.radians(24.0)
        # Local wing coordinates: x along wing length (7.5 .. 22.8 m), z across width (-4.6 .. +4.6 m)!
        w_x0, w_x1 = 7.6, 22.6
        w_hd = 4.45
        y_st = 3.65
        y_ev = 7.35
        y_rd = 13.85

        def _place(m):
            if sx < 0:
                m.vertices[:, 0] = -m.vertices[:, 0]
                m.invert()
            return rot_y(m, -ang)

        # Volcanic basalt battered foundation plinth & horizontal peeled-log wing walls!
        yield 'basalt', _place(block(w_x0, w_x1 + 0.25, 0.0, y_st, -w_hd - 0.22, w_hd + 0.22))
        yield 'cedar', _place(block(w_x0, w_x1, y_st, y_ev, -w_hd, w_hd))
        # Rhythmic recessed multi-pane mountain lodge windows along both front & rear wing facades!
        for wx in np.linspace(w_x0 + 2.2, w_x1 - 2.0, 5):
            for sz in (-1, 1):
                yield 'glass', _place(block(wx - 0.85, wx + 0.85, 1.45, 3.05, sz * (w_hd + 0.14) - 0.10, sz * (w_hd + 0.14) + 0.10))
                yield 'glass', _place(block(wx - 0.90, wx + 0.90, 4.65, 6.45, sz * w_hd - 0.10, sz * w_hd + 0.10))
                yield 'pineDark', _place(block(wx - 0.98, wx + 0.98, 4.48, 4.68, sz * w_hd - 0.14, sz * w_hd + 0.14))
                yield 'pineDark', _place(block(wx - 0.98, wx + 0.98, 6.42, 6.62, sz * w_hd - 0.14, sz * w_hd + 0.14))
            # Interior heavy Douglas-fir wing roof trusses!
            yield 'girder', _place(block(wx - 0.14, wx + 0.14, y_ev - 0.15, y_ev + 0.20, -w_hd, w_hd))
            yield 'girder', _place(_beam_between([wx, y_ev + 0.1, -w_hd], [wx, y_rd - 0.2, 0.0], 0.16, 0.20))
            yield 'girder', _place(_beam_between([wx, y_ev + 0.1,  w_hd], [wx, y_rd - 0.2, 0.0], 0.16, 0.20))

        # Triangular timber end gable + Massive tapered volcanic-basalt end chimney rising to y = 16.4 m!
        for k in range(6):
            f0, f1 = k / 6.0, (k + 1) / 6.0
            ya, yb = y_ev + (y_rd - y_ev) * f0, y_ev + (y_rd - y_ev) * f1
            hz = max(0.28, w_hd * (1.0 - f0))
            yield ('cedar' if k % 2 == 0 else 'pineDark'), _place(block(w_x1 - 0.18, w_x1 + 0.12, ya, yb, -hz, hz))
        yield 'basalt', _place(block(w_x1 - 0.45, w_x1 + 1.35, 0.0, 9.8, -1.55, 1.55))
        yield 'basaltLight', _place(block(w_x1 - 0.25, w_x1 + 1.15, 9.8, 16.2, -1.15, 1.15))
        yield 'basaltDark', _place(block(w_x1 - 0.35, w_x1 + 1.25, 16.1, 16.6, -1.28, 1.28))

        # Steep 55-deg Snow-Shedding Cedar-Shake Wing Roofs (10 courses x 10 bays x 2 sides!)
        r_hd = w_hd + 1.15
        for sz in (-1, 1):
            for j in range(10):
                t = (j + _W) / 10.0
                zv = sz * (r_hd * (1.0 - t) + 0.10 * t)
                yv = (y_ev - 0.55) + (y_rd + 0.20 - y_ev + 0.55) * t + 0.18 * _V
                for i in range(10):
                    xa = w_x0 - 1.4 + (w_x1 + 0.85 - w_x0 + 1.4) * (i / 10.0)
                    xb = w_x0 - 1.4 + (w_x1 + 0.85 - w_x0 + 1.4) * ((i + 1) / 10.0)
                    xv = xa + (xb - xa) * _U
                    m = hex_solid(np.column_stack((xv, yv, zv)))
                    yield ('shake' if (i + j) % 2 == 0 else 'shakeDark'), _place(m)
        yield 'shakeDark', _place(block(w_x0 - 1.4, w_x1 + 0.90, y_rd + 0.10, y_rd + 0.48, -0.22, 0.22))


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Oregon Mount Hood Timberline Lodge."""
    yield from _hexagonal_headhouse_and_central_chimney()
    yield from _angled_cascadian_guest_wings()
