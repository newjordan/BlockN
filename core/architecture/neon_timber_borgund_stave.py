"""Borgund Multi-Tier Norwegian Stave Cathedral (Laerdal, c. 1180).

Iconic medieval Nordic pine heavy timber & stave-frame masterwork in Y-up metres:
- Six cascading pitched tar-black pine shingle (spon) roof tiers:
    1) Surrounding arcaded svalgang ambulatory gallery roof
    2) Lower nave/choir aisle skirts & conical eastern apse roof
    3) Steep upper raised-nave gable roof with carved dragon-head finials & ridge crest
    4) Lower square louvered ridge-turret (takrytter) roof tier
    5) Middle arcaded ridge-turret roof tier
    6) Upper octagonal lantern & conical spire crowned by a medieval iron cross
- Dry-stone plinth foundation carrying interlocking half-lap sleeper sill beams (grunnstokker)
- 12 towering cylindrical heartwood pine mast staves, carved arcade arches (arkadebuer),
  twin clamping tongs (tenger), St. Andrew's X-braces (andreaskors), and steep
  notched half-lap scissor-truss roof framing (saksesperrer) with tapered oak drift pins.
"""
from itertools import product
from math import cos, pi, sin, sqrt, tau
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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def _cell_mesh(cells, coord_fn):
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


def scissor_blade(side=1):
    """Notched half-lap scissor-truss blade (saksesperre) with central tapered mortise hole.

    In local coordinates centered on the scissor crossing at (0, 9.8, 0):
    - Blades cross at 45 deg; each blade has its front half removed at the crossing
      so the two blades lock flush in Z in [-0.14, +0.14] with a central broached pin bore.
    """
    cells = {(i, j, k) for i, j, k in product(range(5), range(3), range(2))
             if i in (0, 4) or (k == 1 and (i, j) != (2, 1))}

    def coord(i, j, k):
        z = side * (k - 1) * 0.14
        r = 0.065 - 0.03 * z
        u = (-2.95, -0.15, -r, r, 0.15, 1.55)[i]
        v = (-0.15, -r, r, 0.15)[j]
        return (side * (u - v) * 0.7071, 9.8 + (u + v) * 0.7071, z)

    m = _cell_mesh(cells, coord)
    if m.volume < 0.0:
        m.invert()
    return m


def scissor_and_cross_assembly():
    """Precision interlocking Borgund scissor-truss crossing + St. Andrew's cross & clamping tongs.

    Centered at x=0, z=0:
    1. rising  — right-leaning scissor blade with half-lap crossing & broached pin bore
    2. falling — left-leaning scissor blade locking flush into rising blade
    3. drift   — tapered square oak drift pin wedging both scissor blades through the bore
    4. tong_f / tong_b — twin horizontal clamping tongs clasping the nave wall plates
    5. collar  — horizontal collar tie beam below the scissor crossing
    """
    yield 'rising', scissor_blade(1)
    yield 'falling', scissor_blade(-1)
    # Tapered square oak drift pin passing through z in [-0.28, +0.28]
    z = -0.28 + 0.56 * _W
    r = 0.065 - 0.03 * z
    drift = hex_solid(np.column_stack((
        1.4142 * r * (_U - _V),
        9.8 + 1.4142 * r * (_U + _V - 1.0),
        z,
    )))
    yield 'drift', drift
    # Twin horizontal clamping tongs (tenger) at y = 7.75 .. 8.05 straddling the upper wall
    yield 'tong', block(-2.65, 2.65, 7.75, 8.05, -0.26, -0.10)
    yield 'tong', block(-2.65, 2.65, 7.75, 8.05, 0.10, 0.26)
    # Central notched collar tie beam at y = 8.45 .. 8.73
    yield 'collar', block(-2.45, 2.45, 8.45, 8.73, -0.10, 0.10)


def _dragon_finial(z_sign, y_base, z_base, scale=1.0):
    """Sculpted Viking-style carved dragon head (dragehode) sweeping outward from a gable ridge."""
    s = scale
    # Sweeping curved dragon neck, open fanged jaws, sweeping back-horn & curled crest (strictly simple polygon)
    neck_prof = [
        (0.0, 0.0), (0.42 * s, 0.0), (0.95 * s, 0.46 * s), (1.30 * s, 0.68 * s),
        (1.72 * s, 0.60 * s), (1.80 * s, 0.74 * s), (1.36 * s, 0.86 * s),
        (1.84 * s, 1.02 * s), (1.74 * s, 1.18 * s), (1.28 * s, 1.10 * s),
        (0.88 * s, 1.06 * s), (0.50 * s, 1.48 * s), (0.32 * s, 1.38 * s),
        (0.56 * s, 0.92 * s), (0.0, 0.44 * s),
    ]
    m = extrude_profile(neck_prof, 0.18 * s)
    # Orient so +X profile runs along z_sign * Z, depth along X
    x, y, z = m.vertices.T
    m.vertices = np.column_stack((z, y + y_base, z_base + z_sign * x))
    if m.volume < 0.0:
        m.invert()
    yield 'dragon', m
    # Protruding curled dragon tongue & carved cheek crest
    tongue = hex_solid(np.column_stack((
        -0.05 * s + 0.10 * s * _U,
        y_base + 0.82 * s + 0.07 * s * _V + 0.08 * s * _W,
        z_base + z_sign * (1.28 * s + 0.62 * s * _W),
    )))
    yield 'crest', tongue


def _pitched_shingle_roof(x_half, z0, z1, y_eave, y_ridge, n_x=8, n_z=16, eave_flare=0.22):
    """Steep twin-slope tar-black pine shingle (spon) roof along Z in [z0, z1] with ridge crest."""
    for s in (-1, 1):
        for j in range(n_x):
            t0, t1 = j / n_x, (j + 1) / n_x
            t = t0 + (t1 - t0) * _U  # 0 at eave, 1 at ridge
            x = s * x_half * (1.0 - t)
            # Subtle medieval Norse eave kick
            y = y_eave + (y_ridge - y_eave) * t + eave_flare * ((1.0 - t) ** 3)
            for k in range(n_z):
                z = z0 + (z1 - z0) * (k + _W) / n_z
                role = ('tar', 'pitch', 'charcoal')[(j * 3 + k * 5) % 3]
                yield role, hex_solid(np.column_stack((x, y + 0.11 * _V, z)))
        # Carved gable bargeboards (vindskier) at both ends z0 and z1
        for z_end in (z0 - 0.12, z1 + 0.02):
            for j in range(n_x):
                t = (j + _U) / n_x
                x = s * x_half * (1.0 - t)
                y = y_eave + (y_ridge - y_eave) * t + eave_flare * ((1.0 - t) ** 3)
                yield 'barge', hex_solid(np.column_stack((
                    x, y - 0.14 + 0.30 * _V, z_end + 0.12 * _W
                )))
    # Ridge timber cap & openwork carved ridge cresting (mønekam)
    yield 'crest', block(-0.16, 0.16, y_ridge + 0.04, y_ridge + 0.36, z0 - 0.2, z1 + 0.2)
    n_teeth = max(4, int((z1 - z0) * 2.2))
    for k in range(n_teeth):
        zt = z0 + 0.25 + k * ((z1 - z0 - 0.5) / max(1, n_teeth - 1))
        yield 'crest', block(-0.07, 0.07, y_ridge + 0.36, y_ridge + 0.72, zt - 0.11, zt + 0.11)


def _hip_skirt(x_out, z_out_lo, z_out_hi, x_in, z_in_lo, z_in_hi, y_eave, y_top, n_r=5, n_s=14):
    """Four-sided continuous pitched shingle pent-roof (svalgang / aisle skirt) around a rectangle."""
    # Four trapezoidal roof faces: West (-Z), East (+Z), South (-X), North (+X)
    faces = (
        # (u_axis_is_x, fixed_out, fixed_in, span_out_lo, span_out_hi, span_in_lo, span_in_hi)
        (True,  z_out_lo, z_in_lo, -x_out, x_out, -x_in, x_in),  # West (-Z)
        (True,  z_out_hi, z_in_hi, -x_out, x_out, -x_in, x_in),  # East (+Z)
        (False, -x_out,   -x_in,   z_out_lo, z_out_hi, z_in_lo, z_in_hi),  # South (-X)
        (False, x_out,    x_in,    z_out_lo, z_out_hi, z_in_lo, z_in_hi),  # North (+X)
    )
    for f_i, (u_is_x, f_out, f_in, s_out0, s_out1, s_in0, s_in1) in enumerate(faces):
        for j in range(n_r):
            t = (j + _W) / n_r  # 0 at outer eave, 1 at inner wall
            fixed = f_out + (f_in - f_out) * t
            lo = s_out0 + (s_in0 - s_out0) * t
            hi = s_out1 + (s_in1 - s_out1) * t
            y = y_eave + (y_top - y_eave) * (0.85 * t + 0.15 * t * t)
            for k in range(n_s):
                u = (k + _U) / n_s
                along = lo + (hi - lo) * u
                role = ('tar', 'pitch', 'charcoal')[(f_i + j * 3 + k) % 3]
                if u_is_x:
                    yield role, hex_solid(np.column_stack((along, y + 0.11 * _V, fixed)))
                else:
                    yield role, hex_solid(np.column_stack((fixed, y + 0.11 * _V, along)))


def _conical_shingle_roof(cx, cz, r_bot, r_top, y_bot, y_top, n_r=6, n_seg=16):
    """Steep conical tar-shingle roof (for eastern apse, apse turret, and central spire)."""
    for j in range(n_r):
        t0, t1 = j / n_r, (j + 1) / n_r
        t = t0 + (t1 - t0) * _V
        rho = (r_bot + (r_top - r_bot) * t) * (0.93 + 0.07 * _W)
        y = y_bot + (y_top - y_bot) * t
        for i in range(n_seg):
            ang = (i + _U) * tau / n_seg
            role = ('tar', 'pitch', 'charcoal')[(i + j * 3) % 3]
            yield role, hex_solid(np.column_stack((
                cx + rho * np.cos(ang),
                y,
                cz + rho * np.sin(ang),
            )))


def _foundation_and_sill_frame():
    """Fjord valley turf ground, dry-stone foundation, and interlocking sleeper sill frame."""
    # Green Nordic valley churchyard mound & dry-stone perimeter plinth
    yield 'meadow', cylinder_y(16.5, -0.95, -0.35, z=1.5, sections=24)
    yield 'stone', block(-6.8, 6.8, -0.40, 0.42, -7.8, 5.8)      # Nave stone foundation
    yield 'stone', block(-4.8, 4.8, -0.40, 0.42, 5.4, 9.9)       # Choir stone foundation
    yield 'stone', cylinder_y(3.4, -0.40, 0.42, x=0.0, z=9.9, sections=16)  # Apse stone foundation

    # Massive interlocking pine sleeper sills (grunnstokker) with extending half-lap corners!
    # Main inner stave nave frame: x = +/- 2.8, z in [-4.0, 2.0]
    for sx in (-2.8, 2.8):
        yield 'sill', block(sx - 0.22, sx + 0.22, 0.42, 0.78, -5.6, 3.6)
    for sz in (-4.0, 2.0):
        yield 'sill', block(-4.4, 4.4, 0.56, 0.92, sz - 0.22, sz + 0.22)
    # Outer aisle sleeper sills
    for sx in (-4.6, 4.6):
        yield 'sill', block(sx - 0.18, sx + 0.18, 0.42, 0.74, -5.9, 4.1)
    for sz in (-5.6, 3.8):
        yield 'sill', block(-4.8, 4.8, 0.48, 0.78, sz - 0.18, sz + 0.18)

    # Heavy hand-adzed pine plank nave & choir floor
    for j in range(32):
        z0 = -5.4 + j * (9.0 / 32)
        yield 'board', block(-4.4, 4.4, 0.44, 0.58, z0, z0 + 0.26)
    for j in range(18):
        z0 = 3.8 + j * (5.6 / 18)
        yield 'board', block(-3.0, 3.0, 0.54, 0.68, z0, z0 + 0.29)


def _nave_stave_frame_and_interior():
    """12 tall cylindrical mast staves, arcade arches, clamping tongs, St. Andrew's crosses & scissor trusses."""
    # 12 towering cylindrical pine mast staves around central raised nave (x=+/-2.8, z in [-4.0, 2.0])
    nave_staves = [
        (-2.8, -4.0), (-2.8, -2.0), (-2.8, 0.0), (-2.8, 2.0),
        (2.8,  -4.0), (2.8,  -2.0), (2.8,  0.0), (2.8,  2.0),
        (-1.0, -4.0), (1.0,  -4.0), (-1.0, 2.0), (1.0,  2.0),
    ]
    for sx, sz in nave_staves:
        yield 'stave', cylinder_y(0.20, 0.58, 8.35, x=sx, z=sz, sections=14)
        # Carved Romanesque cushion capital & base ring on each mast stave
        yield 'trim', cylinder_y(0.25, 0.58, 0.86, x=sx, z=sz, sections=14)
        yield 'trim', cylinder_y(0.26, 4.80, 5.06, x=sx, z=sz, sections=14)
        yield 'trim', cylinder_y(0.25, 8.05, 8.35, x=sx, z=sz, sections=14)

    # Choir corner staves + altar
    for sx in (-2.6, 2.6):
        for sz in (4.2, 8.2):
            yield 'stave', cylinder_y(0.18, 0.65, 5.8, x=sx, z=sz, sections=12)
    # Stone medieval altar & gilded wooden cross in eastern choir/apse
    yield 'stone', block(-0.95, 0.95, 0.68, 1.65, 7.6, 8.6)
    yield 'gold', block(-0.07, 0.07, 1.65, 2.75, 8.05, 8.17)
    yield 'gold', block(-0.34, 0.34, 2.28, 2.40, 8.05, 8.17)

    # Twin horizontal clamping beams (tenger - "tongs") clasping the 12 staves at y=5.1 and y=6.9
    for ty in (5.06, 6.85):
        for sx in (-2.8, 2.8):
            for off in (-0.23, 0.23):
                yield 'tong', block(sx + off - 0.07, sx + off + 0.07, ty, ty + 0.26, -4.3, 2.3)
        for sz in (-4.0, 2.0):
            for off in (-0.23, 0.23):
                yield 'tong', block(-3.1, 3.1, ty + 0.04, ty + 0.30, sz + off - 0.07, sz + off + 0.07)

    # Upper wall-plate ring (stavlegje) at y = 8.15 .. 8.50
    for sx in (-2.8, 2.8):
        yield 'plate', block(sx - 0.22, sx + 0.22, 8.15, 8.50, -4.3, 2.3)
    for sz in (-4.0, 2.0):
        yield 'plate', block(-3.05, 3.05, 8.15, 8.50, sz - 0.22, sz + 0.22)

    # Carved Romanesque arcade arches (arkadebuer) & St. Andrew's X-braces (andreaskors) in every bay!
    # Side nave bays (along Z at x = +/- 2.8)
    for sx in (-2.8, 2.8):
        for z0, z1 in ((-4.0, -2.0), (-2.0, 0.0), (0.0, 2.0)):
            zm = 0.5 * (z0 + z1)
            # Semicircular wooden arcade arch linking adjacent mast staves (y = 4.05 .. 4.95)
            for seg in range(8):
                a0 = seg * pi / 8.0
                a1 = (seg + 1) * pi / 8.0
                ang = a0 + (a1 - a0) * _U
                rr = 0.84 - 0.22 * _V
                yield 'arch', hex_solid(np.column_stack((
                    sx - 0.11 + 0.22 * _W,
                    4.10 + rr * np.sin(ang),
                    zm + rr * np.cos(ang),
                )))
            # St. Andrew's X-brace (andreaskors) between lower and upper tongs (y = 5.32 .. 6.85)
            for d in (-1, 1):
                xb = hex_solid(np.column_stack((
                    sx - 0.09 + 0.18 * _W,
                    5.34 + 1.48 * _U + 0.14 * _V,
                    zm + d * (-0.82 + 1.64 * _U),
                )))
                yield 'cross', xb
            # Upper triforium circular peephole wall plank panel above upper tong (y = 7.1 .. 8.15)
            yield 'wainscot', block(sx - 0.08, sx + 0.08, 7.10, 8.15, z0 + 0.18, z1 - 0.18)

    # End nave bays (along X at z = -4.0 and z = +2.0)
    for sz in (-4.0, 2.0):
        for x0, x1 in ((-2.8, -1.0), (-1.0, 1.0), (1.0, 2.8)):
            xm = 0.5 * (x0 + x1)
            span_h = 0.5 * (x1 - x0) - 0.14
            for seg in range(8):
                a0 = seg * pi / 8.0
                a1 = (seg + 1) * pi / 8.0
                ang = a0 + (a1 - a0) * _U
                rr = span_h - 0.20 * _V
                yield 'arch', hex_solid(np.column_stack((
                    xm + rr * np.cos(ang),
                    4.10 + rr * np.sin(ang),
                    sz - 0.11 + 0.22 * _W,
                )))
            for d in (-1, 1):
                xb = hex_solid(np.column_stack((
                    xm + d * (-span_h + 2.0 * span_h * _U),
                    5.34 + 1.48 * _U + 0.14 * _V,
                    sz - 0.09 + 0.18 * _W,
                )))
                yield 'cross', xb
            yield 'wainscot', block(x0 + 0.18, x1 - 0.18, 7.10, 8.15, sz - 0.08, sz + 0.08)

    # Steep interior Scissor-Truss Roof Framing (saksesperrer) along the raised nave!
    for z in (-3.6, -2.8, -2.0, -1.2, -0.4, 0.4, 1.2, 1.8):
        # Notched interlocking scissor crossing + drift pin + collar tie
        for role, m in scissor_and_cross_assembly():
            if role in ('rising', 'falling', 'drift', 'collar'):
                yield role, m.apply_translation([0.0, 0.0, z])
        # Steep outer principal rafters tucked cleanly inside the Tier 3 shingle roof envelope
        for s in (-1, 1):
            rafter = hex_solid(np.column_stack((
                s * (2.85 * (1.0 - _U)),
                8.25 + 4.25 * _U + 0.18 * _V,
                z - 0.08 + 0.16 * _W,
            )))
            yield 'rafter', rafter

    # Outer nave stave walls (vertical tongue-and-groove planks veggies/veggtiljer at x=+/-4.6, z=-5.6..3.8)
    for s in (-1, 1):
        for k in range(30):
            z0 = -5.6 + k * (9.4 / 30)
            # Small doorway opening on South (-X) side
            if s == -1 and -1.8 <= z0 <= -0.2:
                continue
            yield 'wall', block(s * 4.6 - 0.10, s * 4.6 + 0.10, 0.72, 4.75, z0, z0 + 0.30)
    # West and East outer nave walls (with carved Urnes west portal opening at x in [-0.95, 0.95])
    for sz in (-5.6, 3.8):
        for k in range(28):
            x0 = -4.6 + k * (9.2 / 28)
            if sz == -5.6 and -1.05 <= x0 <= 0.85:
                continue
            if sz == 3.8 and -1.55 <= x0 <= 1.35:
                continue  # Chancel arch into eastern choir
            yield 'wall', block(x0, x0 + 0.31, 0.72, 4.75, sz - 0.10, sz + 0.10)

    # Carved Urnes-style West Portal surround (at z = -5.65)
    for s in (-1, 1):
        yield 'trim', block(s * 1.15 - 0.24, s * 1.15 + 0.24, 0.58, 3.35, -5.82, -5.52)
    yield 'trim', block(-1.42, 1.42, 3.15, 3.82, -5.85, -5.50)

    # Choir walls (z = 3.8 .. 8.2, x = +/- 3.0) + curved semicircular apse stave wall (center (0, 9.6), r=2.4)
    for s in (-1, 1):
        for k in range(14):
            z0 = 3.8 + k * (4.4 / 14)
            yield 'wall', block(s * 3.0 - 0.10, s * 3.0 + 0.10, 0.68, 4.55, z0, z0 + 0.30)
    for i in range(14):
        ang = -pi / 2 + (i + 0.5) * pi / 14.0
        ax, az = 2.45 * sin(ang), 8.2 + 2.45 * cos(ang)
        yield 'wall', rot_y(block(-0.24, 0.24, 0.68, 4.25, -0.09, 0.09), ang).apply_translation([ax, 0.0, az])


def _svalgang_gallery():
    """Surrounding arcaded svalgang ambulatory gallery wrapping nave, choir & semicircular apse."""
    # Nave svalgang outer wall at x = +/- 6.2, z in [-7.1, 5.1]
    # Solid lower dado wainscot (y=0.42..1.65) + open dwarf stave colonnade & arches (y=1.65..2.75)
    for s in (-1, 1):
        gx = s * 6.2
        for k in range(24):
            z0 = -7.1 + k * (12.2 / 24)
            if s == -1 and -1.8 <= z0 <= -0.1:
                continue  # South entrance porch opening
            yield 'gallery', block(gx - 0.09, gx + 0.09, 0.42, 1.58, z0, z0 + 0.49)
            # Dwarf turned stave colonnettes every 0.85 m
            if k % 2 == 0:
                yield 'stave', cylinder_y(0.08, 1.58, 2.65, x=gx, z=z0 + 0.15, sections=8)
                yield 'arch', block(gx - 0.09, gx + 0.09, 2.48, 2.75, z0 - 0.35, z0 + 0.65)

    # West svalgang facade (z = -7.1, x in [-6.2, 6.2], open central portal at x in [-1.1, 1.1])
    for k in range(22):
        x0 = -6.2 + k * (12.4 / 22)
        if -1.25 <= x0 <= 0.85:
            continue
        yield 'gallery', block(x0, x0 + 0.54, 0.42, 1.58, -7.19, -7.01)
        if k % 2 == 0:
            yield 'stave', cylinder_y(0.08, 1.58, 2.65, x=x0 + 0.2, z=-7.1, sections=8)
            yield 'arch', block(x0 - 0.35, x0 + 0.70, 2.48, 2.75, -7.19, -7.01)

    # Choir & semicircular apse svalgang arcade
    for s in (-1, 1):
        for k in range(8):
            z0 = 5.1 + k * (4.1 / 8)
            yield 'gallery', block(s * 4.4 - 0.09, s * 4.4 + 0.09, 0.42, 1.55, z0, z0 + 0.50)
            if k % 2 == 0:
                yield 'stave', cylinder_y(0.07, 1.55, 2.55, x=s * 4.4, z=z0 + 0.15, sections=8)
                yield 'arch', block(s * 4.4 - 0.09, s * 4.4 + 0.09, 2.38, 2.64, z0 - 0.35, z0 + 0.65)
    for i in range(12):
        ang = -pi / 2 + (i + 0.5) * pi / 12.0
        ax, az = 3.25 * sin(ang), 9.4 + 3.25 * cos(ang)
        yield 'gallery', rot_y(block(-0.42, 0.42, 0.42, 1.55, -0.08, 0.08), ang).apply_translation([ax, 0.0, az])
        yield 'stave', cylinder_y(0.07, 1.55, 2.55, x=ax, z=az, sections=8)

    # Projecting West & South gabled entrance porch canopies
    yield from _pitched_shingle_roof(x_half=1.65, z0=-8.5, z1=-6.8, y_eave=2.55, y_ridge=4.25, n_x=5, n_z=5)
    for sx in (-1.35, 1.35):
        yield 'stave', cylinder_y(0.11, 0.42, 2.65, x=sx, z=-8.3, sections=10)


def _six_cascading_roof_tiers():
    """All six iconic Borgund cascading tar-black pine shingle roof tiers + dragon finials + 3-tier turret."""
    # TIER 1: Surrounding Svalgang Ambulatory Gallery Roof (y = 2.55 .. 4.15)
    yield from _hip_skirt(6.65, -7.55, 5.45, 4.55, -5.55, 3.85, y_eave=2.50, y_top=4.15, n_r=7, n_s=20)
    # Choir svalgang roof + conical apse gallery skirt
    yield from _hip_skirt(4.75, 5.05, 9.45, 2.95, 3.85, 8.25, y_eave=2.45, y_top=3.95, n_r=6, n_s=12)
    yield from _conical_shingle_roof(0.0, 9.4, r_bot=3.65, r_top=2.35, y_bot=2.40, y_top=3.85, n_r=6, n_seg=24)

    # TIER 2: Lower Nave Aisle Roof, Choir Gable Roof & Conical Apse Roof + Apse Turret (y = 4.35 .. 7.45)
    yield from _hip_skirt(5.15, -6.15, 4.35, 2.75, -4.05, 2.05, y_eave=4.35, y_top=7.45, n_r=8, n_s=18)
    # Choir steep gable roof (z = 3.6 .. 8.5, y = 4.35 .. 8.55) + dragon finial on east choir peak!
    yield from _pitched_shingle_roof(x_half=3.35, z0=3.5, z1=8.55, y_eave=4.35, y_ridge=8.55, n_x=8, n_z=14)
    yield from _dragon_finial(1, y_base=8.45, z_base=8.55, scale=0.82)
    # Eastern semicircular apse steep conical roof + iconic round mini-turret!
    yield from _conical_shingle_roof(0.0, 8.8, r_bot=2.75, r_top=0.88, y_bot=4.10, y_top=6.65, n_r=7, n_seg=20)
    yield 'wall', cylinder_y(0.84, 6.55, 8.15, x=0.0, z=8.8, sections=14)
    yield from _conical_shingle_roof(0.0, 8.8, r_bot=1.18, r_top=0.06, y_bot=8.05, y_top=10.65, n_r=8, n_seg=18)
    yield 'gold', cylinder_y(0.05, 10.60, 11.45, x=0.0, z=8.8, sections=8)

    # TIER 3: Upper Raised-Nave Steep Pitched Gable Roof (y = 8.00 .. 13.05) + Viking Dragon Finials!
    # Vertical gable-end timber planks filling the triangular pediments at z = -4.0 and z = +2.0
    for sz in (-4.0, 2.0):
        for k in range(-9, 9):
            x0 = k * 0.31
            x1 = x0 + 0.30
            y_hi = 12.95 - abs(0.5 * (x0 + x1)) * (12.95 - 8.15) / 2.95
            if y_hi > 8.20:
                yield 'wall', block(x0, x1, 8.15, y_hi, sz - 0.10, sz + 0.10)
    yield from _pitched_shingle_roof(x_half=3.35, z0=-4.35, z1=2.35, y_eave=7.95, y_ridge=13.05, n_x=10, n_z=18)
    # Four iconic Borgund carved Viking dragon-head finials seated solidly on actual gable ridges!
    yield from _dragon_finial(-1, y_base=12.95, z_base=-4.30, scale=1.12)
    yield from _dragon_finial(1,  y_base=12.95, z_base=2.30,  scale=1.12)
    yield from _dragon_finial(-1, y_base=4.18,  z_base=-8.45, scale=0.72)

    # TIERS 4, 5, 6: Three-Tiered Cascading Central Ridge Turret (Takrytter, centered at x=0, z=-1.0)
    tc = -1.0
    # Tier 4: Lower square belfry drum (w=2.4m, y=11.8..13.8) + flared shingle roof skirt (y=13.6..15.2)
    yield 'wall', block(-1.15, 1.15, 11.8, 13.75, tc - 1.15, tc + 1.15)
    for side in (-1, 1):
        for lx in (-0.6, 0.0, 0.6):
            yield 'trim', block(lx - 0.06, lx + 0.06, 12.4, 13.5, tc + side * 1.18 - 0.04, tc + side * 1.18 + 0.04)
    yield from _hip_skirt(1.75, tc - 1.75, tc + 1.75, 0.85, tc - 0.85, tc + 0.85, y_eave=13.55, y_top=15.15, n_r=4, n_s=8)

    # Tier 5: Middle narrow arcaded belfry stage (w=1.7m, y=15.0..16.5) + second flared shingle skirt (y=16.3..17.6)
    yield 'wall', block(-0.82, 0.82, 15.0, 16.45, tc - 0.82, tc + 0.82)
    yield from _hip_skirt(1.32, tc - 1.32, tc + 1.32, 0.56, tc - 0.56, tc + 0.56, y_eave=16.30, y_top=17.55, n_r=4, n_s=6)

    # Tier 6: Upper octagonal belfry lantern + steep conical tar-shingle spire + medieval ring cross!
    yield 'wall', cylinder_y(0.55, 17.45, 18.55, x=0.0, z=tc, sections=8)
    yield from _conical_shingle_roof(0.0, tc, r_bot=0.92, r_top=0.05, y_bot=18.40, y_top=20.95, n_r=6, n_seg=12)
    # Medieval wrought-iron spire cross
    yield 'gold', cylinder_y(0.045, 20.90, 22.15, x=0.0, z=tc, sections=8)
    yield 'gold', block(-0.34, 0.34, 21.55, 21.65, tc - 0.04, tc + 0.04)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Borgund Stave Cathedral."""
    yield from _foundation_and_sill_frame()
    yield from _nave_stave_frame_and_interior()
    yield from _svalgang_gallery()
    yield from _six_cascading_roof_tiers()
