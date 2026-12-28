"""Kizhi Transfiguration 22-Dome Log Cathedral (1714, Karelia, Russia).

Nail-free monumental Russian crib-log architecture in Y-up metres:
- Three stacked octagonal log drums (lower a=7.6m, middle a=5.4m, upper a=3.2m)
- Four cruciform projecting prirub arms + eastern pentagonal altar apse
- Exact 22 graduated silver-aspen-shingle onion cupolas (lemekh) with Orthodox crosses:
    1 eastern altar apse + 4 outer arm bochkas + 4 inner arm bochkas
    + 8 lower-octagon bochkas + 4 middle-octagon bochkas + 1 grand crowning cupola
- Interlocking saddle-notched crib logs (v chashu / oblo) with oak nagel dowels
- Twin-flight covered west kryltso porch stairs, flared politsy drip eaves,
  internal radial nebo ceiling, 4-tier gilded iconostasis, and transfer cribbing.
"""
from math import cos, pi, sin, sqrt, tan, tau
import numpy as np
import trimesh

from .kigumi import _U, _V, _W, block, solid

T = tan(pi / 8)  # tan(22.5 deg)
COURSE = 0.40    # Vertical rise per log course (m)
THICK = 0.36     # Log wall thickness (m)
TAIL = 0.72      # Projecting log tail beyond outer corner (m)

# Octagonal tiers: (apothem, base_y, num_courses)
OCT_TIERS = (
    (7.6, 0.0, 35),   # Lower main octagon: y = 0.0 .. 14.0
    (5.4, 14.0, 18),  # Middle octagon:     y = 14.0 .. 21.2
    (3.2, 21.2, 16),  # Upper octagon:      y = 21.2 .. 27.6
)


def hex_solid(vertices):
    """Build a watertight hexahedral solid with guaranteed outward face winding."""
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    """Rotate mesh around Y-axis by angle (radians) in-place and return it."""
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def turn_oct(mesh, face_idx):
    return rot_y(mesh, face_idx * pi / 4)


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    """Vertical Y-axis solid cylinder."""
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    rot = np.array([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    m.apply_transform(rot)
    return m


def _cell_mesh(cells, coord_fn):
    """Build a watertight manifold Trimesh from an integer cell occupancy set."""
    vertices, ids, faces = [], {}, []

    def index(p):
        if p not in ids:
            ids[p] = len(vertices)
            vertices.append(coord_fn(*p))
        return ids[p]

    for cell in sorted(cells):
        for axis in range(3):
            for side in (-1, 1):
                other = list(cell)
                other[axis] += side
                if tuple(other) in cells:
                    continue
                quad = []
                for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = list(cell)
                    p[axis] += int(side > 0)
                    p[(axis + 1) % 3] += u
                    p[(axis + 2) % 3] += v
                    quad.append(index(tuple(p)))
                a, b, c, d = quad[::side]
                faces.extend(((a, b, c), (a, c, d)))
    return trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces, int), process=False)


def oct_saddle_log(apothem, upper, jamb=0):
    """Single octagonal crib log with twin 45-deg skew saddle notches (oblo).

    upper=False: log sits in lower half-course; saddle cutouts are on the TOP
                 half at both corners so the crossing upper log seats flush.
    upper=True:  log sits in upper half-course; saddle cutouts are on the BOTTOM
                 half at both corners to straddle the lower log.
    jamb in (-1, 1): splits the log for a doorway reveal of half-width 1.25 m.
    """
    cells = {(i, j, 0) for i in range(5) for j in range(2)
             if i % 2 == 0 or j == int(upper)}
    if jamb:
        cells = {p for p in cells if jamb * (p[0] - 2) >= 0}

    half_t = THICK * 0.5
    notch_half = half_t * sqrt(2.0)

    def coord(i, j, k):
        z_off = half_t * (2 * k - 1)
        corner_x = apothem * T - z_off
        end_x = apothem * T + TAIL
        xs = (-end_x, -corner_x - notch_half, -corner_x + notch_half,
              corner_x - notch_half, corner_x + notch_half, end_x)
        x = xs[i]
        if jamb and i == 2 + int(jamb < 0):
            x = jamb * 1.25
        y = 0.5 * COURSE * j
        return (x, y, apothem + z_off)

    return _cell_mesh(cells, coord)


def rect_saddle_log(span_half, z_pos, upper, jamb=0, jamb_half=1.15):
    """Orthogonal 90-deg saddle-notched crib log for prirub wings along X at z=z_pos."""
    cells = {(i, j, 0) for i in range(5) for j in range(2)
             if i % 2 == 0 or j == int(upper)}
    if jamb:
        cells = {p for p in cells if jamb * (p[0] - 2) >= 0}

    half_t = THICK * 0.5

    def coord(i, j, k):
        z_off = half_t * (2 * k - 1)
        end_x = span_half + TAIL * 0.85
        xs = (-end_x, -span_half - half_t, -span_half + half_t,
              span_half - half_t, span_half + half_t, end_x)
        x = xs[i]
        if jamb and i == 2 + int(jamb < 0):
            x = jamb * jamb_half
        return (x, 0.5 * COURSE * j, z_pos + z_off)

    return _cell_mesh(cells, coord)


def joinery_corner_assembly(apothem=7.6, base_y=0.0):
    """Reference 3-course interlocking octagonal saddle-notch joint with oak dowels.

    Positioned at the front-right corner (faces 0 and 1 meeting near +x, +z)
    for deterministic structural testing and exploded joinery closeups.
    Returns list of (role, mesh) with two crossing logs per course + vertical nagel dowels.
    """
    parts = []
    # Course 0: face 0 (lower saddle) & face 1 (upper saddle straddling face 0)
    m0 = turn_oct(oct_saddle_log(apothem, upper=False), 0).apply_translation([0.0, base_y, 0.0])
    m1 = turn_oct(oct_saddle_log(apothem, upper=True), 1).apply_translation([0.0, base_y, 0.0])
    # Course 1: face 0 (lower saddle above) & face 1 (upper saddle above)
    m2 = turn_oct(oct_saddle_log(apothem, upper=False), 0).apply_translation([0.0, base_y + COURSE, 0.0])
    m3 = turn_oct(oct_saddle_log(apothem, upper=True), 1).apply_translation([0.0, base_y + COURSE, 0.0])
    parts.extend([
        ('silllog', m0),
        ('caplog', m1),
        ('locklog', m2),
        ('caplogDark', m3),
    ])
    # Two oak nagel dowels pinning face 0 courses and face 1 courses near the corner
    cx = apothem * T - 0.68
    dowel0 = block(cx - 0.045, cx + 0.045, base_y + 0.14, base_y + COURSE + 0.26,
                   apothem - 0.045, apothem + 0.045)
    dowel1 = turn_oct(
        block(-cx - 0.045, -cx + 0.045, base_y + 0.14, base_y + COURSE + 0.26,
              apothem - 0.045, apothem + 0.045),
        1,
    )
    parts.append(('nagel', dowel0))
    parts.append(('nagel', dowel1))
    return parts


def onion_cupola(radius, drum_h=None, cross_h=None):
    """Silver-aspen shingle (lemekh) onion cupola on octagonal timber drum + Orthodox cross."""
    if drum_h is None:
        drum_h = max(1.15, radius * 0.92)
    if cross_h is None:
        cross_h = max(1.35, radius * 1.12)

    # Octagonal/16-sided timber drum (sheya) with base collar & eave flare
    drum_r = radius * 0.44
    for i in range(16):
        a0 = i * tau / 16
        a1 = (i + 1) * tau / 16
        ang = a0 + (a1 - a0) * _U
        rho = drum_r * (0.90 + 0.10 * _W)
        # Main drum stave
        yield 'drum', hex_solid(np.column_stack((
            rho * np.sin(ang),
            drum_h * _V,
            rho * np.cos(ang),
        )))
        # Decorative collar belt at top of drum
        rho_b = drum_r * (0.96 + 0.12 * _W)
        yield 'trim', hex_solid(np.column_stack((
            rho_b * np.sin(ang),
            drum_h - 0.18 + 0.18 * _V,
            rho_b * np.cos(ang),
        )))

    # Bulbous ogee onion profile: 15 stepped courses of individual aspen shingles (lemekh)
    profile = [
        0.46, 0.56, 0.74, 0.90, 0.99, 1.02, 0.99, 0.92,
        0.81, 0.67, 0.52, 0.37, 0.24, 0.14, 0.08, 0.04,
    ]
    n_seg = 24 if radius >= 1.8 else 16
    step_h = radius * 0.145
    y0 = drum_h - 0.05
    for j, (ra, rb) in enumerate(zip(profile, profile[1:])):
        y_lo = y0 + j * step_h
        for i in range(n_seg):
            ang = (i + _U) * tau / n_seg
            # Slight shingle overlap flare at outer edge
            rho = radius * (ra + (rb - ra) * _V - 0.065 + 0.065 * _W)
            role = ('silver', 'aspen', 'pearl')[(i * 5 + j * 3 + i // 3) % 3]
            yield role, hex_solid(np.column_stack((
                rho * np.sin(ang),
                y_lo + step_h * 1.04 * _V,
                rho * np.cos(ang),
            )))

    # Gilded apple (yabloko) & 8-pointed Russian Orthodox cross
    apex_y = y0 + (len(profile) - 1) * step_h
    yield 'gold', cylinder_y(radius * 0.12, apex_y - 0.05, apex_y + 0.24, sections=12)
    shaft_w = max(0.045, radius * 0.032)
    yield 'spire', block(-shaft_w, shaft_w, apex_y + 0.15, apex_y + cross_h, -shaft_w, shaft_w)
    # Three horizontal crossbars: upper titulus, main crossbar, slanted lower footrest (podnozhie)
    bars = (
        (0.28 * cross_h, 0.20 * cross_h, True),   # slanted footrest
        (0.62 * cross_h, 0.38 * cross_h, False),  # main crossbar
        (0.84 * cross_h, 0.16 * cross_h, False),  # upper titulus
    )
    bar_t = max(0.038, radius * 0.028)
    for bh, bw, slant in bars:
        arm = block(-bw, bw, apex_y + bh, apex_y + bh + bar_t * 2.0, -bar_t, bar_t)
        if slant:
            arm.vertices[:, 1] += 0.36 * arm.vertices[:, 0]
        yield 'spire', arm


def bochka_gable(half_w, z_back, z_front, rise=2.45, n_u=18, n_z=10):
    """Keel-shaped Russian ogee barrel gable (bochka) spanning X in [-half_w, half_w]."""
    # Corbelled console brackets (pomochi) supporting the projecting gable face
    for s in (-1, 1):
        bx = s * (half_w - 0.34)
        for k in range(3):
            yield 'corbel', block(
                bx - 0.13, bx + 0.13,
                0.22 * k, 0.22 * (k + 1),
                z_back, z_front - 0.55 + 0.28 * k,
            )

    y_eave = 0.66
    # Swept ogee barrel shingle courses (pointed keel crest at u=0)
    for j in range(n_u):
        u = 2.0 * (j + _U) / n_u - 1.0
        # Classic Russian bochka keel profile: swells outward slightly, then sweeps to sharp ridge
        au = np.abs(u)
        y_surf = y_eave + rise * (1.0 - au ** 0.72) ** 0.62
        for k in range(n_z):
            z = z_back + (z_front - z_back) * (k + _W) / n_z
            role = 'shake' if (j + k) % 3 else 'bark'
            yield role, hex_solid(np.column_stack((half_w * u, y_surf + 0.11 * _V, z)))
        # Carved timber gable tympanum & projecting vergeboard (prichelina) at front face
        yield 'verge', hex_solid(np.column_stack((
            half_w * u,
            y_eave + (y_surf - y_eave + 0.13) * _V,
            z_front - 0.14 + 0.14 * _W,
        )))
    # Ridge keel beam (knyazek) along the bochka spine
    yield 'trim', block(-0.14, 0.14, y_eave + rise, y_eave + rise + 0.24, z_back, z_front + 0.22)


def _prirub_arm(face_idx, length, half_w, courses, open_west=False):
    """Projecting rectangular crib-log arm (prirub) attached to a cardinal face of lower octagon."""
    angle = face_idx * pi / 4  # 0 (+Z East), 2 (+X North), 4 (-Z West), 6 (-X South)
    z_inner = 7.6
    z_outer = z_inner + length

    # Interlocking side walls (along Z, at x = +/- half_w) and outer end wall (along X, at z = z_outer)
    for j in range(courses):
        y = j * COURSE
        dark = 'Dark' if j % 2 else ''
        # Outer gable end log (upper half-course)
        if open_west and j < 8:
            for jamb in (-1, 1):
                m = rect_saddle_log(half_w, z_outer, upper=True, jamb=jamb, jamb_half=1.20)
                yield 'caplog' + dark, rot_y(m.apply_translation([0.0, y, 0.0]), angle)
        else:
            m = rect_saddle_log(half_w, z_outer, upper=True)
            yield 'caplog' + dark, rot_y(m.apply_translation([0.0, y, 0.0]), angle)

        # Two side walls spanning z_inner - 0.35 .. z_outer + TAIL*0.85 (lower half-course)
        half_t = THICK * 0.5
        for s in (-1, 1):
            x_wall = s * half_w
            # Right-handed (X, Y, Z) cell occupancy: i=0 (X thick), jj in 0..1 (Y), k in 0..2 (Z length)
            cells = {(0, jj, k) for jj in range(2) for k in range(3) if k != 1 or jj == 0}

            def coord(i, jj, k, xw=x_wall):
                x = xw + half_t * (2 * i - 1)
                zs = (z_inner - 0.35, z_outer - half_t, z_outer + half_t, z_outer + TAIL * 0.85)
                return (x, 0.5 * COURSE * jj, zs[k])

            side_log = _cell_mesh(cells, coord).apply_translation([0.0, y, 0.0])
            yield 'silllog' + dark, rot_y(side_log, angle)

    # Flared skirt eaves (politsa) around the arm at y = courses*COURSE
    top_y = courses * COURSE
    for s in (-1, 1):
        for k in range(8):
            z0 = z_inner + (z_outer - z_inner) * k / 8
            z1 = z_inner + (z_outer - z_inner) * (k + 1) / 8
            skirt = hex_solid(np.column_stack((
                s * (half_w + 0.15 + 1.15 * _U),
                top_y + 0.10 - 0.55 * _U + 0.11 * _V,
                z0 + (z1 - z0) * _W,
            )))
            yield 'shake' if k % 2 else 'bark', rot_y(skirt, angle)


def _oct_roof_deck(inner_a, outer_a, y_low, y_high):
    """Octagonal sloped shingled roof deck (politsa) connecting outer_a down to inner_a up."""
    for face_idx in range(8):
        for j in range(10):
            t0 = j / 10.0
            t1 = (j + 1) / 10.0
            z = outer_a + 1.05 - (outer_a + 1.05 - inner_a + 0.2) * (t0 + (t1 - t0) * _W)
            # Slight concave Russian roof curve
            t = t0 + (t1 - t0) * _W
            y = y_low + (y_high - y_low) * (0.65 * t + 0.35 * t * t)
            x = (2.0 * _U - 1.0) * T * z
            m = hex_solid(np.column_stack((x, y + 0.14 * _V, z)))
            yield ('shake' if (face_idx + j) % 2 else 'bark'), turn_oct(m, face_idx)


def _west_kryltso_porch():
    """Twin-flight covered west entrance porch (kryltso) + landing at -Z (z = -12.6 .. -17.4)."""
    # Raised timber landing deck at z = -12.6 .. -15.4, y = 1.65
    y_deck = 1.65
    for i in range(12):
        z0 = -15.4 + i * (2.8 / 12)
        yield 'board', block(-2.6, 2.6, y_deck - 0.16, y_deck, z0, z0 + 0.22)
    # Four heavy carved porch posts supporting the landing gable roof
    for x in (-2.35, 2.35):
        for z in (-15.1, -12.9):
            yield 'mast', cylinder_y(0.20, 0.0, y_deck + 3.2, x=x, z=z, sections=12)
            yield 'trim', block(x - 0.26, x + 0.26, y_deck + 0.85, y_deck + 1.05, z - 0.26, z + 0.26)
    # Landing parapet & gable roof
    for x in (-2.45, 2.45):
        yield 'trim', block(x - 0.12, x + 0.12, y_deck, y_deck + 0.95, -15.3, -12.7)
    yield 'trim', block(-2.55, 2.55, y_deck + 3.1, y_deck + 3.4, -15.3, -15.0)
    # Porch pitched roof
    for s in (-1, 1):
        for j in range(10):
            u = (j + _U) / 10.0
            m = hex_solid(np.column_stack((
                s * (2.95 * u),
                y_deck + 5.1 - 1.95 * u + 0.12 * _V,
                -15.6 + 3.2 * _W,
            )))
            yield ('shake' if j % 2 else 'bark'), m

    # Symmetrical twin covered stair flights descending laterally along +/- X from landing
    for s in (-1, 1):
        n_steps = 10
        for k in range(n_steps):
            x0 = s * (2.6 + k * 0.42)
            x1 = s * (2.6 + (k + 1) * 0.42)
            lo_x, hi_x = min(x0, x1), max(x0, x1)
            step_y = y_deck * (1.0 - (k + 1) / n_steps)
            yield 'tread', block(lo_x, hi_x, max(0.0, step_y - 0.14), step_y + 0.06, -15.2, -13.0)
            # Side stair stringers & balustrade posts every 3 steps
            if k % 3 == 0:
                for z in (-15.1, -13.1):
                    yield 'mast', block(lo_x, lo_x + 0.18, 0.0, step_y + 2.55, z - 0.09, z + 0.09)
        # Sloping covered stair canopy
        for side_z in (-1, 1):
            for k in range(10):
                t = (k + _U) / 10.0
                x_pos = s * (2.5 + 4.5 * t)
                z_pos = -14.1 + side_z * 1.45 * _W
                y_roof = (y_deck + 3.25) - 1.65 * t - 0.65 * _W
                m = hex_solid(np.column_stack((x_pos, y_roof + 0.10 * _V, z_pos)))
                yield ('shake' if k % 2 else 'bark'), m


def _interior_nebo_and_iconostasis():
    """Interior wooden floor, radial 'nebo' heaven ceiling, 4-tier gilded iconostasis, and framing."""
    # Main octagonal timber plank floor & floor joists (y = -0.2 .. 0.0)
    for j in range(44):
        z = -7.2 + j * (14.4 / 44)
        half_x = min(7.2, 7.2 * (1.0 + T) - abs(z))
        if half_x > 0.5:
            yield 'board', block(-half_x, half_x, -0.18, 0.0, z, z + 0.30)

    # Interior 'nebo' (heaven) pyramidal radial timber ceiling at y = 10.6 .. 13.4
    # Central carved medallion ring
    yield 'gold', cylinder_y(1.25, 13.15, 13.45, sections=16)
    yield 'blue', cylinder_y(1.05, 13.08, 13.18, sections=16)
    # 16 radial chamfered oak ceiling ribs (tyabla) from outer octagon wall (r=7.2, y=10.8) to center
    for i in range(16):
        ang = i * tau / 16
        rib = hex_solid(np.column_stack((
            1.15 + 6.15 * _U,
            13.25 - 2.35 * _U + 0.24 * _V,
            -0.11 + 0.22 * _W,
        )))
        yield 'trim', rot_y(rib, ang)
        # Painted ceiling sector boards between ribs
        a0 = i * tau / 16
        a1 = (i + 1) * tau / 16
        a = a0 + (a1 - a0) * _W
        rho = 1.18 + 6.10 * _U
        y_panel = 13.38 - 2.35 * _U
        panel = hex_solid(np.column_stack((
            rho * np.cos(a),
            y_panel + 0.09 * _V,
            rho * np.sin(a),
        )))
        yield ('blue' if i % 2 else 'ochre'), panel

    # Grand 4-tier gilded Russian iconostasis across the eastern side of the nave (z = 4.6)
    # Tier heights: local (2.3m), Deesis (1.8m), Festivals (1.35m), Prophets (1.35m)
    tiers = ((0.0, 2.30), (2.30, 4.10), (4.10, 5.45), (5.45, 6.80))
    for tier_idx, (y0, y1) in enumerate(tiers):
        # Horizontal gilded carved frieze rail (tyablo)
        yield 'gold', block(-6.2, 6.2, y1 - 0.14, y1 + 0.04, 4.42, 4.78)
        for col in range(-6, 7):
            x = col * 0.94
            # Open Royal Doors (Tsarskie Vrata) in the center of tier 0
            if tier_idx == 0 and abs(col) <= 1:
                if abs(col) == 1:
                    # Gilded royal door jambs
                    yield 'gold', block(x - 0.14, x + 0.14, 0.0, 2.30, 4.44, 4.76)
                continue
            # Icon panel frame, gilded border, and painted icon board
            yield 'frame', block(x - 0.45, x + 0.45, y0 + 0.04, y1 - 0.14, 4.54, 4.76)
            yield 'gold', block(x - 0.40, x + 0.40, y0 + 0.10, y1 - 0.20, 4.48, 4.54)
            icon_role = ('wine', 'ochre', 'blue')[(col + tier_idx) % 3]
            yield icon_role, block(x - 0.32, x + 0.32, y0 + 0.18, y1 - 0.28, 4.44, 4.48)
    # Iconostasis crowning crucifix
    yield 'gold', block(-0.08, 0.08, 6.80, 8.20, 4.48, 4.66)
    yield 'gold', block(-0.48, 0.48, 7.55, 7.72, 4.48, 4.66)

    # Heavy internal structural timber transfer cribbing & central mast frame inside upper octagons
    for a, base_y, n_c in OCT_TIERS:
        top_y = base_y + n_c * COURSE
        if base_y > 0:
            # Cross-girders (perevodi) clipped cleanly inside the lower octagonal log walls
            prev_a = a + 2.2
            for k in range(-4, 5):
                x = k * (a * 0.40)
                max_z = min(prev_a - 0.25, prev_a * (1.0 + T) - abs(x) - 0.45)
                if max_z > 0.6:
                    yield 'girder', block(x - 0.17, x + 0.17, base_y - 0.48, base_y - 0.08, -max_z, max_z)
            for k in range(-3, 4):
                z = k * (a * 0.46)
                max_x = min(prev_a - 0.25, prev_a * (1.0 + T) - abs(z) - 0.45)
                if max_x > 0.6:
                    yield 'girder', block(-max_x, max_x, base_y - 0.88, base_y - 0.48, z - 0.17, z + 0.17)
        # 8 interior corner bracing masts supporting each upper tier
        if a > 3.5:
            inner_a = a - 2.2
            for face_idx in range(8):
                for s in (-1, 1):
                    x = s * (inner_a * T * 0.62)
                    yield 'mast', turn_oct(
                        block(x - 0.17, x + 0.17, base_y, top_y - 0.4, inner_a - 0.17, inner_a + 0.17),
                        face_idx,
                    )
    # Central axial timber king-mast running through upper octagons up into the grand cupola
    yield 'mast', cylinder_y(0.28, 13.4, 30.8, sections=12)
    # Radial diagonal wind-braces inside upper octagon
    for face_idx in range(8):
        brace = hex_solid(np.column_stack((
            -0.12 + 0.24 * _U,
            21.4 + 5.2 * _W + 0.22 * _V,
            0.25 + 2.8 * _W,
        )))
        yield 'girder', turn_oct(brace, face_idx)


def dome_centers():
    """Return exact (x, y, z, radius, tier_label) for all 22 onion cupolas."""
    centers = []
    # 1. Eastern altar apse cupola (+Z)
    centers.append((0.0, 7.65, 14.3, 1.18, 'apse'))
    # 2-5. Four outer cardinal prirub arm bochka cupolas
    for face_idx in (0, 2, 4, 6):
        ang = face_idx * pi / 4
        d = 11.4
        centers.append((d * sin(ang), 9.65, d * cos(ang), 1.40, 'arm_outer'))
    # 6-9. Four inner cardinal prirub arm bochka cupolas
    for face_idx in (0, 2, 4, 6):
        ang = face_idx * pi / 4
        d = 8.6
        centers.append((d * sin(ang), 12.65, d * cos(ang), 1.48, 'arm_inner'))
    # 10-17. Eight lower-octagon crown bochka cupolas (all 8 faces!)
    for face_idx in range(8):
        ang = face_idx * pi / 4
        d = 6.75
        centers.append((d * sin(ang), 16.55, d * cos(ang), 1.42, 'oct_lower'))
    # 18-21. Four middle-octagon cardinal bochka cupolas
    for face_idx in (0, 2, 4, 6):
        ang = face_idx * pi / 4
        d = 4.55
        centers.append((d * sin(ang), 23.65, d * cos(ang), 1.50, 'oct_middle'))
    # 22. Grand central crowning cupola
    centers.append((0.0, 27.60, 0.0, 2.55, 'crown'))
    return centers


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Kizhi Transfiguration Cathedral."""
    # Lake Onega water plane & rocky island meadow mound + dry-stone rubble plinth
    yield 'lake', block(-34.0, 34.0, -1.7, -1.2, -34.0, 34.0)
    yield 'islet', cylinder_y(21.5, -1.25, -0.35, sections=24)
    yield 'stone', cylinder_y(16.2, -0.45, 0.0, sections=16)

    # 1. Three stacked octagonal crib-log drums with interlocking saddle-notched corners
    for a, base_y, n_courses in OCT_TIERS:
        for j in range(n_courses):
            y = base_y + j * COURSE
            dark = 'Dark' if j % 2 else ''
            for face_idx in range(8):
                # West doorway opening on face 4 (z = -a) in lower octagon
                if base_y == 0.0 and face_idx == 4 and j < 8:
                    for jamb in (-1, 1):
                        m = turn_oct(oct_saddle_log(a, upper=bool(face_idx % 2), jamb=jamb), face_idx)
                        role = ('caplog' if face_idx % 2 else 'silllog') + dark
                        yield role, m.apply_translation([0.0, y, 0.0])
                # East sanctuary opening on face 0 (z = +a) in lower octagon into apse
                elif base_y == 0.0 and face_idx == 0 and j < 10:
                    for jamb in (-1, 1):
                        m = turn_oct(oct_saddle_log(a, upper=bool(face_idx % 2), jamb=jamb), face_idx)
                        role = ('caplog' if face_idx % 2 else 'silllog') + dark
                        yield role, m.apply_translation([0.0, y, 0.0])
                else:
                    m = turn_oct(oct_saddle_log(a, upper=bool(face_idx % 2)), face_idx)
                    role = ('caplog' if face_idx % 2 else 'silllog') + dark
                    yield role, m.apply_translation([0.0, y, 0.0])

        # Vertical oak nagel dowels at the 8 corners of the lower drum for structural authenticity
        if base_y == 0.0:
            cx = a * T - 0.68
            for face_idx in range(8):
                for j in (0, 8, 16, 24):
                    y0 = base_y + j * COURSE
                    dowel = block(cx - 0.045, cx + 0.045, y0 + 0.14, y0 + COURSE + 0.26,
                                  a - 0.045, a + 0.045)
                    yield 'nagel', turn_oct(dowel, face_idx)

    # 2. Four cruciform cardinal prirub arms (two stepped crib heights) + eastern altar apse
    for face_idx in (0, 2, 4, 6):
        # Outer prirub extension (z = 7.6 .. 12.6, height = 17 courses = 6.8 m)
        yield from _prirub_arm(face_idx, length=5.0, half_w=2.95, courses=17, open_west=(face_idx == 4))
        # Inner higher prirub step (z = 7.6 .. 9.8, height = 24 courses = 9.6 m)
        yield from _prirub_arm(face_idx, length=2.2, half_w=2.75, courses=24, open_west=False)

    # Eastern altar apse extension (+Z, z = 12.6 .. 15.2, 13 courses = 5.2 m)
    yield from _prirub_arm(0, length=7.6, half_w=2.35, courses=13, open_west=False)

    # 3. Sloped octagonal shingle roof decks (politsy) between tiers
    yield from _oct_roof_deck(inner_a=5.4, outer_a=7.6, y_low=13.55, y_high=14.45)
    yield from _oct_roof_deck(inner_a=3.2, outer_a=5.4, y_low=20.75, y_high=21.65)
    yield from _oct_roof_deck(inner_a=1.1, outer_a=3.2, y_low=27.25, y_high=28.15)

    # 4. Stepped ogee bochka barrel gables supporting the 21 perimeter cupolas
    # 4a. Eastern altar apse bochka
    for role, m in bochka_gable(half_w=2.15, z_back=12.4, z_front=15.65, rise=2.15, n_u=14, n_z=8):
        yield role, m.apply_translation([0.0, 4.95, 0.0])

    # 4b. Four outer cardinal prirub bochkas (y_base = 6.75)
    for face_idx in (0, 2, 4, 6):
        ang = face_idx * pi / 4
        for role, m in bochka_gable(half_w=2.75, z_back=9.6, z_front=13.1, rise=2.45, n_u=16, n_z=9):
            yield role, rot_y(m.apply_translation([0.0, 6.70, 0.0]), ang)

    # 4c. Four inner cardinal prirub bochkas (y_base = 9.60)
    for face_idx in (0, 2, 4, 6):
        ang = face_idx * pi / 4
        for role, m in bochka_gable(half_w=2.65, z_back=7.0, z_front=10.3, rise=2.55, n_u=16, n_z=9):
            yield role, rot_y(m.apply_translation([0.0, 9.55, 0.0]), ang)

    # 4d. Eight lower-octagon crown bochkas (all 8 faces, y_base = 13.70)
    for face_idx in range(8):
        ang = face_idx * pi / 4
        for role, m in bochka_gable(half_w=2.60, z_back=5.1, z_front=8.25, rise=2.35, n_u=16, n_z=8):
            yield role, rot_y(m.apply_translation([0.0, 13.65, 0.0]), ang)

    # 4e. Four middle-octagon cardinal bochkas (y_base = 20.85)
    for face_idx in (0, 2, 4, 6):
        ang = face_idx * pi / 4
        for role, m in bochka_gable(half_w=2.15, z_back=2.9, z_front=5.95, rise=2.25, n_u=14, n_z=8):
            yield role, rot_y(m.apply_translation([0.0, 20.80, 0.0]), ang)

    # 5. All 22 graduated silver-aspen-shingle onion cupolas (lemekh) + Orthodox crosses
    for cx, cy, cz, rad, label in dome_centers():
        drum_h = 2.25 if label == 'crown' else rad * 0.95
        cross_h = 3.25 if label == 'crown' else rad * 1.15
        for role, m in onion_cupola(rad, drum_h=drum_h, cross_h=cross_h):
            yield role, m.apply_translation([cx, cy, cz])

    # 6. Carved timber windows (nalichniki) on cardinal arms & lower octagon
    for face_idx in (1, 3, 5, 7):
        ang = face_idx * pi / 4
        for wy in (3.2, 8.4):
            yield 'trim', rot_y(block(-0.72, 0.72, wy - 0.12, wy + 1.48, 7.62, 7.90), ang)
            yield 'blue', rot_y(block(-0.52, 0.52, wy + 0.06, wy + 1.30, 7.66, 7.92), ang)
            yield 'trim', rot_y(block(-0.92, 0.92, wy + 1.46, wy + 1.72, 7.62, 7.98), ang)

    # 7. West covered twin-flight kryltso entrance porch
    yield from _west_kryltso_porch()

    # 8. Interior floor, radial nebo ceiling, 4-tier gilded iconostasis & internal transfer framing
    yield from _interior_nebo_and_iconostasis()
