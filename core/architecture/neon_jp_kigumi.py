"""Authentic Japanese kigumi carpentry primitives and monumental roof/stonework builders.

All meshes are Y-up, strictly watertight solids (`is_volume == True`) in metres.
Every yielded `(role, trimesh.Trimesh)` member is removable and independently positioned.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block as _raw_block, solid as _raw_solid
from .timberwright import through_bent

SIDES = (-1, 1)


def ensure_outward(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Guarantee positive signed volume so GLB reload volume checks always pass."""
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def solid(vertices: np.ndarray) -> trimesh.Trimesh:
    return ensure_outward(_raw_solid(np.asarray(vertices, dtype=float)))


def block(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if z1 < z0:
        z0, z1 = z1, z0
    return _raw_block(x0, x1, y0, y1, z0, z1)


def cylinder_y(cx: float, cz: float, y0: float, y1: float, radius: float, sections: int = 16) -> trimesh.Trimesh:
    if y1 <= y0 or radius <= 0:
        raise ValueError("Invalid cylinder dimensions")
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1, 0, 0, cx],
        [0, 0, 1, (y0 + y1) / 2],
        [0, -1, 0, cz],
        [0, 0, 0, 1],
    ])
    return ensure_outward(m)


def taper_cylinder_y(
    cx: float, cz: float, y0: float, y1: float, r0: float, r1: float, sections: int = 16
) -> trimesh.Trimesh:
    """Watertight frustum along Y (for entasis columns, lanterns, finials)."""
    if y1 <= y0 or r0 <= 0 or r1 <= 0:
        raise ValueError("Invalid frustum dimensions")
    angles = np.linspace(0, tau, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    bot = np.column_stack((cx + r0 * ca, np.full(sections, y0), cz + r0 * sa))
    top = np.column_stack((cx + r1 * ca, np.full(sections, y1), cz + r1 * sa))
    c_bot = np.array([[cx, y0, cz]])
    c_top = np.array([[cx, y1, cz]])
    verts = np.vstack((bot, top, c_bot, c_top))
    ib, it = 2 * sections, 2 * sections + 1
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        faces.append((i, j, sections + j))
        faces.append((i, sections + j, sections + i))
        faces.append((ib, j, i))
        faces.append((it, sections + i, sections + j))
    return ensure_outward(trimesh.Trimesh(verts, np.array(faces, dtype=np.int64), process=False))


def extrude_xy(profile, z0: float, z1: float) -> trimesh.Trimesh:
    depth = z1 - z0
    if depth <= 0:
        raise ValueError("extrude_xy requires z1 > z0")
    m = extrude_profile(profile, depth)
    m.apply_translation([0.0, 0.0, (z0 + z1) / 2.0])
    return ensure_outward(m)


def extrude_zy(profile, x0: float, x1: float) -> trimesh.Trimesh:
    """Extrude a 2D (z, y) profile along X from x0 to x1."""
    depth = x1 - x0
    if depth <= 0:
        raise ValueError("extrude_zy requires x1 > x0")
    m = extrude_profile(profile, depth)
    # extrude_profile puts 2D (u, v) in (x, y) and extrudes along z in [-depth/2, depth/2]
    # Map (x, y, z) -> (z + (x0+x1)/2, y, x) with det = -1 so invert or use (-z, y, x)
    verts = m.vertices.copy()
    m.vertices = np.column_stack((-verts[:, 2] + (x0 + x1) / 2.0, verts[:, 1], verts[:, 0]))
    return ensure_outward(m)


def translate(stream, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0):
    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        yield from stream
        return
    shift = np.array([dx, dy, dz], dtype=float)
    for role, mesh in stream:
        mesh.vertices = mesh.vertices + shift
        yield role, mesh


def turn90(stream, quarter_turns: int, cx: float = 0.0, cz: float = 0.0):
    """Rotate stream by quarter_turns * 90 deg around vertical axis (cx, cz)."""
    k = quarter_turns % 4
    if k == 0:
        yield from stream
        return
    for role, mesh in stream:
        v = mesh.vertices.copy()
        x = v[:, 0] - cx
        z = v[:, 2] - cz
        if k == 1:
            nx, nz = -z, x
        elif k == 2:
            nx, nz = -x, -z
        else:
            nx, nz = z, -x
        v[:, 0] = nx + cx
        v[:, 2] = nz + cz
        mesh.vertices = v
        yield role, mesh


def rotate_y(stream, angle: float, cx: float = 0.0, cz: float = 0.0):
    c, s = cos(angle), sin(angle)
    for role, mesh in stream:
        v = mesh.vertices.copy()
        x = v[:, 0] - cx
        z = v[:, 2] - cz
        v[:, 0] = c * x - s * z + cx
        v[:, 2] = s * x + c * z + cz
        mesh.vertices = v
        yield role, mesh


# ---------------------------------------------------------------------------
# Authentic Japanese Kigumi Joinery Primitives
# ---------------------------------------------------------------------------

def kanawa_tsugi(
    cx: float,
    y: float,
    cz: float,
    half_span: float,
    axis: str = "x",
    width: float = 0.36,
    height: float = 0.40,
    role_a: str = "kanawa_a",
    role_b: str = "kanawa_b",
    role_pin: str = "shachi_sen",
):
    """Keyed stepped T-head scarf joint (kanawa-tsugi) with draw-pin (shachi-sen).

    Two identical-length opposing notched timber halves meet at center (cx, y+height/2, cz)
    along `axis` ('x' or 'z'), leaving a central rectangular keyway filled by a transverse
    hardwood draw-pin (`shachi_sen`) projecting slightly on both sides.
    """
    h = height / 2.0
    l_out = 0.68
    l_in = 0.48
    step = h * 0.34
    key_h = h * 0.42
    key_w = 0.065

    # Upper-right / lower-left interlocking stepped profile in (longitudinal, vertical)
    seam_common = [
        (l_out, -h),
        (l_out, -h + step),
        (l_in, -h + step),
        (l_in, 0.0),
    ]
    seam_tail = [
        (-l_in, h - step),
        (-l_out, h - step),
        (-l_out, h),
    ]

    # Half A extends to -half_span; Half B extends to +half_span
    prof_a = [
        (-half_span, -h),
        *seam_common,
        (-key_w, 0.0),
        (-key_w, key_h),
        (-l_in, key_h),
        *seam_tail,
        (-half_span, h),
    ]
    prof_b = [
        (half_span, h),
        (-l_out, h),
        (-l_out, h - step),
        (-l_in, h - step),
        (-l_in, key_h),
        (key_w, key_h),
        (key_w, 0.0),
        (l_in, 0.0),
        (l_in, -h + step),
        (l_out, -h + step),
        (l_out, -h),
        (half_span, -h),
    ]

    yc = y + h
    if axis == "x":
        ma = extrude_xy([(u + cx, v + yc) for u, v in prof_a], cz - width / 2, cz + width / 2)
        mb = extrude_xy([(u + cx, v + yc) for u, v in prof_b], cz - width / 2, cz + width / 2)
        pin = block(
            cx - key_w, cx + key_w,
            yc, yc + key_h,
            cz - width / 2 - 0.07, cz + width / 2 + 0.07,
        )
    else:
        ma = extrude_zy([(u + cz, v + yc) for u, v in prof_a], cx - width / 2, cx + width / 2)
        mb = extrude_zy([(u + cz, v + yc) for u, v in prof_b], cx - width / 2, cx + width / 2)
        pin = block(
            cx - width / 2 - 0.07, cx + width / 2 + 0.07,
            yc, yc + key_h,
            cz - key_w, cz + key_w,
        )
    yield role_a, ma
    yield role_b, mb
    yield role_pin, pin


def ari_tsugi(
    cx: float,
    y: float,
    cz: float,
    half_span: float,
    axis: str = "x",
    width: float = 0.34,
    height: float = 0.38,
    role_male: str = "ari_o",
    role_female: str = "ari_me",
):
    """Dovetail scarf joint (ari-tsugi) — resists tension along the beam axis."""
    w = width / 2.0
    neck = w * 0.36
    head = w * 0.72
    l_cut = 0.28
    # Plan profile in (longitudinal u, transverse v)
    seam = [
        (-l_cut, -w), (-l_cut, -neck), (l_cut, -head),
        (l_cut, head), (-l_cut, neck), (-l_cut, w),
    ]
    prof_male = [(-half_span, -w), *seam, (-half_span, w)]
    prof_female = [(half_span, w), *reversed(seam), (half_span, -w)]

    def _plan_extrude(pts):
        m = extrude_profile(pts, height)
        # Map (u, v, z_extr) -> (u, z_extr, v)
        verts = m.vertices.copy()
        if axis == "x":
            m.vertices = np.column_stack((verts[:, 0] + cx, verts[:, 2] + y + height / 2.0, -verts[:, 1] + cz))
        else:
            m.vertices = np.column_stack((verts[:, 1] + cx, verts[:, 2] + y + height / 2.0, verts[:, 0] + cz))
        return ensure_outward(m)

    yield role_male, _plan_extrude(prof_male)
    yield role_female, _plan_extrude(prof_female)


def wedged_nuki_bent(
    half_span: float,
    z: float,
    y0: float,
    y1: float,
    cx: float = 0.0,
    post_w: float = 0.40,
    depth: float = 0.40,
    rise: float = 0.36,
    tongue: float = 0.20,
    seat_drop: float = 0.65,
    role_post: str = "hashira",
    role_tie: str = "nuki",
    role_wedge: str = "kusabi",
):
    """Two pierced columns with shouldered through-tie (nuki) and opposed tapered wedges (kusabi)."""
    seat = y1 - seat_drop
    left, right, tie = through_bent(
        half_span + post_w / 2.0, z, y0, y1, seat,
        post_width=post_w, depth=depth, rise=rise, tongue=tongue,
    )
    tie.vertices[tie.vertices[:, 1] > seat + rise * 0.5, 1] = seat + rise * 0.72
    if cx != 0.0:
        for m in (left, right, tie):
            m.vertices[:, 0] += cx
    yield role_post, ensure_outward(left)
    yield role_post, ensure_outward(right)
    yield role_tie, ensure_outward(tie)
    for sign in SIDES:
        for top in (False, True):
            key = block(
                cx + sign * half_span - post_w / 2.0,
                cx + sign * half_span + post_w / 2.0,
                seat + rise * 0.72,
                seat + rise,
                z - tongue / 2.0,
                z + tongue / 2.0,
            )
            mask = _V == int(not top)
            mid_y = seat + rise * 0.86
            key.vertices[mask, 1] = mid_y + sign * (_U[mask] - 0.5) * (rise * 0.16)
            yield role_wedge, ensure_outward(key)


def tokyo_bracket(
    x: float,
    y: float,
    z: float,
    side: int,
    scale: float = 1.0,
    axis: str = "z",
    role_masu: str = "masu",
    role_hijiki: str = "hijiki",
):
    """Two-tier Japanese tokyo / degumi bracket complex."""
    s = scale
    parts = []
    yy = y
    for i in range(2):
        c = side * i * 0.32 * s
        parts.append((role_masu, block(-0.18 * s, 0.18 * s, yy, yy + 0.15 * s, c - 0.18 * s, c + 0.18 * s)))
        parts.append((role_hijiki, block(-0.12 * s, 0.12 * s, yy + 0.15 * s, yy + 0.33 * s, c - 0.54 * s, c + 0.54 * s)))
        if i == 1:
            # Transverse eave arm (makito + hijiki parallel to wall)
            parts.append((role_hijiki, block(-0.56 * s, 0.56 * s, yy + 0.15 * s, yy + 0.33 * s, c - 0.12 * s, c + 0.12 * s)))
            for end in SIDES:
                parts.append((role_masu, block(end * 0.44 * s - 0.12 * s, end * 0.44 * s + 0.12 * s,
                                               yy + 0.33 * s, yy + 0.45 * s, c - 0.14 * s, c + 0.14 * s)))
        yy += 0.33 * s
    if axis == "x":
        parts = list(turn90(parts, 1 if side > 0 else 3))
        if side < 0:
            # keep projection along -x when axis='x' and side=-1
            pass
    # Actually place cleanly: local +Z is outward when side=+1.
    if axis == "z":
        yield from translate(parts, x, 0.0, z)
    else:
        # Rotate local Z -> +X (turn90 with k=3 maps (x,z)->(z,-x), so local +Z goes to +X)
        rot = turn90(parts, 3)
        yield from translate(rot, x, 0.0, z)


def mitesaki_bracket(
    x: float,
    y: float,
    z: float,
    side: int,
    tiers: int = 3,
    step: float = 0.48,
    scale: float = 1.0,
    axis: str = "z",
    include_odaruki: bool = True,
    role_masu: str = "masu",
    role_hijiki: str = "hijiki",
    role_makito: str = "makito",
    role_odaruki: str = "odaruki",
):
    """Authentic multi-stepped mitesaki-tokyo bracket complex with sloped tail rafter (odaruki)."""
    s = scale
    parts = []
    yy = y
    for t in range(tiers):
        outer = side * step * t * s
        # Bearing blocks (daito / makito) along the arm
        for j in range(t + 1):
            c = side * step * j * s
            mw = (0.24 if t == 0 else 0.19) * s
            parts.append((role_masu, block(-mw, mw, yy, yy + 0.16 * s, c - mw, c + mw)))
            hw = (0.58 + 0.22 * t) * s
            parts.append((role_makito, block(-hw, hw, yy + 0.16 * s, yy + 0.32 * s, c - 0.13 * s, c + 0.13 * s)))
            if t >= 1 and j == t:
                for end in SIDES:
                    parts.append((role_masu, block(
                        end * (hw - 0.12 * s) - 0.12 * s, end * (hw - 0.12 * s) + 0.12 * s,
                        yy + 0.32 * s, yy + 0.44 * s, c - 0.13 * s, c + 0.13 * s,
                    )))
        z_lo = min(0.0, outer + side * step * s) - 0.24 * s
        z_hi = max(0.0, outer + side * step * s) + 0.24 * s
        parts.append((role_hijiki, block(-0.14 * s, 0.14 * s, yy + 0.32 * s, yy + 0.54 * s, z_lo, z_hi)))
        yy += 0.54 * s

    if include_odaruki:
        # Sloped cantilevered tail-rafter (odaruki) cutting down through the bracket stack
        z_in = -side * 0.75 * s
        z_out = side * (step * (tiers + 0.55)) * s
        y_in = yy + 0.25 * s
        y_out = y + 0.28 * s
        th = 0.18 * s
        prof = [(z_in, y_in), (z_out, y_out), (z_out, y_out + th), (z_in, y_in + th)]
        parts.append((role_odaruki, extrude_zy(prof, -0.10 * s, 0.10 * s)))

    if axis == "z":
        yield from translate(parts, x, 0.0, z)
    else:
        yield from translate(turn90(parts, 3), x, 0.0, z)


def daibutsuyo_mast(
    x: float,
    y_base: float,
    z: float,
    head: float,
    side: int = 1,
    tiers: int = 6,
    axis: str = "z",
    radius: float = 0.58,
    step_y: float = 0.62,
    role_column: str = "hashira",
    role_arm: str = "sashi_hijiki",
    role_masu: str = "masu",
    role_hoop: str = "hoop",
    role_base: str = "ishi",
):
    """Authentic Todai-ji Daibutsuyo column pierced by six-tier stepped through-brackets (sashi-hijiki)."""
    parts = []
    # Stone plinth (soseki)
    r = radius
    parts.append((role_base, block(-r * 1.45, r * 1.45, y_base, y_base + 0.55, -r * 1.45, r * 1.45)))
    # Laminated cheek staves forming the mortised socket channel
    arm_half = r * 0.26
    for x0, x1 in ((-r, -arm_half), (arm_half, r)):
        parts.append((role_column, block(x0, x1, y_base + 0.55, head, -r, r)))
    # Heart core pieces between the pierced through-arms
    y_start = head - tiers * step_y - 0.15
    foot = y_base + 0.55
    for i in range(tiers):
        ya = y_start + i * step_y
        if ya > foot + 0.02:
            parts.append((role_column, block(-arm_half, arm_half, foot, ya, -r, r)))
        proj_out = r + 0.55 + i * 0.56
        proj_in = r + 0.55 + max(0, i - 1) * 0.28
        z0 = -proj_in if side > 0 else -proj_out
        z1 = proj_out if side > 0 else proj_in
        arm_h = step_y * 0.56
        parts.append((role_arm, block(-arm_half, arm_half, ya, ya + arm_h, z0, z1)))
        # Bearing block (makito / sara-to) on the outer tip supporting the next tier
        tip_z = side * (proj_out - 0.28)
        parts.append((role_masu, block(-r * 0.48, r * 0.48, ya + arm_h, ya + step_y, tip_z - 0.26, tip_z + 0.26)))
        # Inner balancing block on alternating tiers
        if i % 2 == 1:
            in_z = -side * (proj_in - 0.26)
            parts.append((role_masu, block(-r * 0.42, r * 0.42, ya + arm_h, ya + step_y, in_z - 0.22, in_z + 0.22)))
        foot = ya + arm_h
    if head > foot + 0.02:
        parts.append((role_column, block(-arm_half, arm_half, foot, head, -r, r)))
    # Binding iron hoops (kanagu) around the composite mast
    for yh in (y_base + 1.4, (y_base + y_start) * 0.52, y_start - 0.45):
        if yh > y_base + 0.8 and yh < head - 0.2:
            for s in SIDES:
                parts.append((role_hoop, block(-r - 0.05, r + 0.05, yh, yh + 0.16, s * (r + 0.025) - 0.025, s * (r + 0.025) + 0.025)))
                parts.append((role_hoop, block(s * (r + 0.025) - 0.025, s * (r + 0.025) + 0.025, yh, yh + 0.16, -r, r)))

    if axis == "z":
        yield from translate(parts, x, 0.0, z)
    else:
        yield from translate(turn90(parts, 3), x, 0.0, z)


# ---------------------------------------------------------------------------
# Curved Japanese Roofs, Gables, Stonework & Finials
# ---------------------------------------------------------------------------

def sori_roof(
    a: float,
    b: float,
    run: float,
    rise: float,
    y: float,
    rows: int = 7,
    corner_lift: float = 0.60,
    tile_density: float = 3.8,
    cx: float = 0.0,
    cz: float = 0.0,
    role_tile: str = "kawara",
    role_roll: str = "kawara_roll",
    role_rafter: str = "taruki",
    role_fascia: str = "fascia",
    include_rolls: bool = True,
):
    """Curved four-sided hip roof skirt with upturned sori corners, tile rolls, and exposed rafters."""
    for turn in range(4):
        half, depth = (a, b) if turn % 2 == 0 else (b, a)
        count = max(6, round(half * tile_density))
        for i in range(count):
            u = 2.0 * (i + _U) / count - 1.0
            for j in range(rows):
                t = (j + _W) / rows
                x = u * (half - run * t)
                z = -depth + run * t
                h = y + rise * (0.46 * t + 0.54 * t * t) + corner_lift * (u ** 8) * ((1.0 - t) ** 2)
                for _ in range(turn):
                    x, z = -z, x
                yield role_tile, solid(np.column_stack((x + cx, h + 0.14 * _V, z + cz)))
                if j == 0:
                    yield role_fascia, solid(np.column_stack((x + cx, h - 0.26 + 0.11 * _V, z + cz)))
                if i % 2 == 0:
                    # Exposed rafter (taruki) beneath the soffit
                    v = (u - (2 * i + 1) / count + 1) * 0.28 + (2 * i + 1) / count - 1
                    hr = y + rise * (0.46 * t + 0.54 * t * t) + corner_lift * (v ** 8) * ((1.0 - t) ** 2)
                    xx, zz = v * (half - run * t), -depth + run * t
                    for _ in range(turn):
                        xx, zz = -zz, xx
                    yield role_rafter, solid(np.column_stack((xx + cx, hr - 0.18 + 0.16 * _V, zz + cz)))
                    if include_rolls:
                        # Raised cylindrical-style hongawara tile rib (marugawara)
                        vr = (u - (2 * i + 1) / count + 1) * 0.24 + (2 * i + 1) / count - 1
                        hroll = y + rise * (0.46 * t + 0.54 * t * t) + corner_lift * (vr ** 8) * ((1.0 - t) ** 2)
                        rx, rz = vr * (half - run * t), -depth + run * t
                        for _ in range(turn):
                            rx, rz = -rz, rx
                        yield role_roll, solid(np.column_stack((rx + cx, hroll + 0.14 + 0.08 * _V, rz + cz)))


def irimoya_upper_gable(
    half_x: float,
    half_z: float,
    y_base: float,
    rise: float,
    cx: float = 0.0,
    cz: float = 0.0,
    steps: int = 10,
    role_roof: str = "kawara",
    role_gable: str = "gable",
    role_barge: str = "barge",
    role_ridge: str = "ridge",
    role_gegyo: str = "gold",
    ridge_extend: float = 0.65,
):
    """Upper triangular hip-and-gable crown (irimoya) spanning X with gable ends at ±half_x."""
    def z_curve(t: float) -> float:
        # t in [0, 1] from eave to ridge: slightly concave Japanese roof curve
        return y_base + rise * (0.55 * t + 0.45 * t * t)

    # Sloped upper roof panels on both Z faces
    x_lo = cx - half_x - ridge_extend
    x_hi = cx + half_x + ridge_extend
    n_x = max(8, round((x_hi - x_lo) / 0.55))
    for side in SIDES:
        for i in range(n_x):
            xa = x_lo + (x_hi - x_lo) * i / n_x
            xb = x_lo + (x_hi - x_lo) * (i + 1) / n_x
            for j in range(steps):
                t0, t1 = j / steps, (j + 1) / steps
                z0 = cz + side * half_z * (1.0 - t0)
                z1 = cz + side * half_z * (1.0 - t1)
                y0, y1 = z_curve(t0), z_curve(t1)
                x = xa + (xb - xa) * _U
                t = t0 + (t1 - t0) * _W
                z = cz + side * half_z * (1.0 - t)
                h = y_base + rise * (0.55 * t + 0.45 * t * t)
                yield role_roof, solid(np.column_stack((x, h + 0.18 * _V, z)))

    # Gable tympanum walls, bargeboards (hafu), and gilded pendant (gegyo) at ±half_x
    pts_gable = []
    for k in range(steps + 1):
        t = k / steps
        pts_gable.append((-half_z * (1.0 - t), z_curve(t)))
    for k in range(steps - 1, -1, -1):
        t = k / steps
        pts_gable.append((half_z * (1.0 - t), z_curve(t)))
    for s in SIDES:
        gx = cx + s * half_x
        yield role_gable, extrude_zy([(z + cz, y) for z, y in pts_gable], gx - 0.16, gx + 0.16)
        # Concave bargeboard strips
        bx0, bx1 = (gx + 0.16, gx + ridge_extend) if s > 0 else (gx - ridge_extend, gx - 0.16)
        for side in SIDES:
            for j in range(steps):
                t0, t1 = j / steps, (j + 1) / steps
                t = t0 + (t1 - t0) * _W
                z = cz + side * half_z * (1.0 - t)
                h = y_base + rise * (0.55 * t + 0.45 * t * t)
                x = bx0 + (bx1 - bx0) * _U
                yield role_barge, solid(np.column_stack((x, h - 0.24 + 0.24 * _V, z)))
        # Pendant ornament (gegyo) under apex
        yield role_gegyo, block(
            gx + s * 0.20 - 0.12, gx + s * 0.20 + 0.12,
            y_base + rise - 0.85, y_base + rise - 0.10,
            cz - 0.26, cz + 0.26,
        )

    # Heavy multi-course tiled main ridge (omune)
    yield role_ridge, block(x_lo - 0.15, x_hi + 0.15, y_base + rise + 0.10, y_base + rise + 0.58, cz - 0.28, cz + 0.28)
    yield role_ridge, block(x_lo - 0.25, x_hi + 0.25, y_base + rise + 0.58, y_base + rise + 0.82, cz - 0.34, cz + 0.34)


def karahafu_gable(
    cx: float,
    y: float,
    z: float,
    half_w: float,
    rise: float,
    depth: float,
    side: int = -1,
    axis: str = "z",
    steps: int = 24,
    role_gable: str = "gable",
    role_barge: str = "barge",
    role_cap: str = "kawara",
    role_gegyo: str = "gold",
):
    """Undulating cusped karahafu gable (smooth inflection curve) with pendant gegyo."""
    def height(u: float) -> float:
        t = abs(u) / half_w
        return y + rise * 0.5 * (1.0 + cos(pi * t))

    xs = np.linspace(-half_w, half_w, steps + 1)
    parts = []
    # Front face is at local z = 0; projects back along -side * depth
    z_front = 0.0
    z_back = -side * depth
    z0, z1 = min(z_front, z_back), max(z_front, z_back)
    z_barge0 = z_front + side * 0.24
    zb0, zb1 = min(z_front, z_barge0), max(z_front, z_barge0)
    z_wall_back = z_front - side * 0.22
    zw0, zw1 = min(z_front, z_wall_back), max(z_front, z_wall_back)

    for l, r in zip(xs[:-1], xs[1:]):
        hl, hr = height(l), height(r)
        # Tympanum infill
        if max(hl, hr) > y + 0.06:
            prof = [(l, y - 0.12), (r, y - 0.12), (r, hr), (l, hl)]
            parts.append((role_gable, extrude_xy(prof, zw0, zw1)))
        # Curved bargeboard
        prof_b = [(l, hl - 0.22), (r, hr - 0.22), (r, hr + 0.08), (l, hl + 0.08)]
        parts.append((role_barge, extrude_xy(prof_b, zb0, zb1)))
        # Roof cap shell extending back into main roof slope
        prof_c = [(l, hl + 0.08), (r, hr + 0.08), (r, hr + 0.26), (l, hl + 0.26)]
        parts.append((role_cap, extrude_xy(prof_c, min(zb0, z0), max(zb1, z1))))

    # Gilded gegyo pendant at apex
    parts.append((role_gegyo, block(-0.22, 0.22, y + rise - 0.72, y + rise - 0.08, zb0, zb1)))

    if axis == "z":
        yield from translate(parts, cx, 0.0, z)
    else:
        yield from translate(turn90(parts, 3), cx, 0.0, z)


def chidori_hafu(
    cx: float,
    y: float,
    z: float,
    half_w: float,
    rise: float,
    depth: float,
    side: int = -1,
    axis: str = "z",
    steps: int = 16,
    role_gable: str = "gable",
    role_barge: str = "barge",
    role_cap: str = "kawara",
    role_gegyo: str = "gold",
):
    """Sharp concave triangular chidori-hafu dormer gable."""
    def height(u: float) -> float:
        t = 1.0 - abs(u) / half_w
        return y + rise * (0.58 * t + 0.42 * t * t)

    xs = np.linspace(-half_w, half_w, steps + 1)
    parts = []
    z_front = 0.0
    z_back = -side * depth
    z0, z1 = min(z_front, z_back), max(z_front, z_back)
    z_barge0 = z_front + side * 0.24
    zb0, zb1 = min(z_front, z_barge0), max(z_front, z_barge0)
    z_wall_back = z_front - side * 0.22
    zw0, zw1 = min(z_front, z_wall_back), max(z_front, z_wall_back)

    for l, r in zip(xs[:-1], xs[1:]):
        hl, hr = height(l), height(r)
        if max(hl, hr) > y + 0.06:
            parts.append((role_gable, extrude_xy([(l, y - 0.14), (r, y - 0.14), (r, hr), (l, hl)], zw0, zw1)))
        parts.append((role_barge, extrude_xy([(l, hl - 0.22), (r, hr - 0.22), (r, hr + 0.08), (l, hl + 0.08)], zb0, zb1)))
        parts.append((role_cap, extrude_xy([(l, hl + 0.08), (r, hr + 0.08), (r, hr + 0.26), (l, hl + 0.26)], min(zb0, z0), max(zb1, z1))))
    parts.append((role_gegyo, block(-0.20, 0.20, y + rise - 0.65, y + rise - 0.06, zb0, zb1)))

    if axis == "z":
        yield from translate(parts, cx, 0.0, z)
    else:
        yield from translate(turn90(parts, 3), cx, 0.0, z)


def curved_ishigaki(
    a: float,
    b: float,
    y0: float,
    y1: float,
    courses: int = 12,
    batter_max: float = 4.2,
    power: float = 2.2,
    cx: float = 0.0,
    cz: float = 0.0,
    gate_turn: int | None = None,
    gate_half: float = 1.6,
    gate_courses: tuple[int, int] = (4, 9),
    role_stone: str = "ishi",
    role_quoin: str = "sangi",
    role_core: str = "cellar",
):
    """Monumental sweeping Japanese battered stone base (ogi-no-kobai / musha-gaeshi) with sangi-zumi quoins."""
    dy = (y1 - y0) / courses

    def batter(c_idx: float) -> float:
        t = max(0.0, 1.0 - c_idx / courses)
        return batter_max * (t ** power)

    for k in range(courses):
        yk = y0 + k * dy
        for turn in range(4):
            ha, hb = (a, b) if turn % 2 == 0 else (b, a)
            is_long = (turn % 2) == (k % 2)
            inset = 0.0 if is_long else 1.15
            end_w = 2.5 if is_long else 1.4
            is_gate = gate_turn is not None and turn == gate_turn and gate_courses[0] <= k < gate_courses[1]
            n_seg = max(3, int(round(ha / 1.9)))
            for sign in SIDES:
                def edges(offset: float):
                    r = ha + offset - inset
                    start = gate_half if is_gate else 0.0
                    inner_end = max(start + 0.5, r - end_w)
                    return [*np.linspace(start, inner_end, n_seg + 1), r]

                for i in range(n_seg + 1):
                    stone = block(0.0, 1.0, yk, yk + dy, 0.0, 1.0)
                    verts = stone.vertices.copy()
                    for p in verts:
                        c_pos = k + round((p[1] - yk) / dy)
                        off = batter(c_pos)
                        x = sign * edges(off)[i + int(round(p[0]))]
                        z = -hb - off + 1.25 * p[2]
                        for _ in range(turn):
                            x, z = -z, x
                        p[0], p[2] = x + cx, z + cz
                    stone.vertices = verts
                    yield (role_quoin if (is_long and i == n_seg) else role_stone), ensure_outward(stone)

    # Solid inner masonry fill / cellar plinth
    yield role_core, block(cx - a + 0.9, cx + a - 0.9, y0, y1 - 0.25, cz - b + 0.9, cz + b - 0.9)


def shachihoko(x: float, y: float, z: float, facing: int = 1, scale: float = 1.0, role: str = "shachi"):
    """Sculpted golden carp-dragon roof finial (shachihoko)."""
    s = scale
    # Curved ascending body segments + flared dorsal fin + forked tail
    segs = [
        (0.00, 0.00, 0.34, 0.24, 0.26),
        (0.06, 0.24, 0.30, 0.24, 0.24),
        (0.14, 0.48, 0.27, 0.24, 0.22),
        (0.24, 0.72, 0.24, 0.24, 0.20),
        (0.34, 0.96, 0.22, 0.22, 0.18),
        (0.42, 1.18, 0.26, 0.20, 0.16),
        (0.36, 1.38, 0.36, 0.18, 0.14),
    ]
    for dx, dy, w, h, d in segs:
        cx = x + facing * dx * s
        yield role, block(cx - w * s / 2, cx + w * s / 2, y + dy * s, y + (dy + h) * s, z - d * s / 2, z + d * s / 2)
    # Side fins
    for sz in SIDES:
        yield role, block(
            x - 0.10 * s, x + 0.18 * s,
            y + 0.38 * s, y + 0.70 * s,
            z + sz * 0.18 * s - 0.05 * s, z + sz * 0.18 * s + 0.05 * s,
        )


def shibi_horn(x: float, y: float, z: float, facing: int = 1, scale: float = 1.0, role: str = "gold"):
    """Monumental golden shibi ridge horn (Todai-ji / Nara classic silhouette)."""
    s = scale
    # Sweeping crescent owl-tail profile extruded in Z
    pts = [
        (-0.55, 0.0), (0.55, 0.0), (0.85, 0.70), (0.98, 1.55),
        (0.86, 2.35), (0.52, 2.85), (0.05, 2.98), (-0.28, 2.68),
        (-0.10, 2.25), (0.20, 1.70), (0.18, 0.95), (-0.42, 0.55),
    ]
    pts_scaled = [(x + facing * u * s, y + v * s) for u, v in pts]
    yield role, extrude_xy(pts_scaled, z - 0.26 * s, z + 0.26 * s)
    # Sculpted inner ribs
    for rib in (0.65, 1.35, 2.05):
        cx = x + facing * (0.45 + 0.10 * rib) * s
        yield role, block(cx - 0.22 * s, cx + 0.22 * s, y + rib * s, y + (rib + 0.14) * s, z - 0.32 * s, z + 0.32 * s)


def phoenix_finial(x: float, y: float, z: float, scale: float = 1.0, facing_z: int = -1, role: str = "gold"):
    """Sculpted spread-winged golden Ho-o phoenix roof finial."""
    s = scale
    # Pedestal & legs
    yield role, cylinder_y(x, z, y, y + 0.30 * s, 0.26 * s, sections=12)
    # Body & arched neck & crested head
    yield role, taper_cylinder_y(x, z, y + 0.30 * s, y + 0.95 * s, 0.28 * s, 0.18 * s, sections=12)
    yield role, block(x - 0.12 * s, x + 0.12 * s, y + 0.92 * s, y + 1.48 * s,
                      z + facing_z * 0.18 * s - 0.12 * s, z + facing_z * 0.18 * s + 0.12 * s)
    yield role, block(x - 0.14 * s, x + 0.14 * s, y + 1.42 * s, y + 1.66 * s,
                      z + facing_z * 0.32 * s - 0.16 * s, z + facing_z * 0.32 * s + 0.16 * s)
    # Spread layered wings
    for sx in SIDES:
        for feather in range(4):
            fx = x + sx * (0.30 + feather * 0.26) * s
            fy = y + (0.68 + feather * 0.24) * s
            yield role, block(fx - 0.15 * s, fx + 0.15 * s, fy, fy + 0.42 * s, z - 0.08 * s, z + 0.10 * s)
    # Sweeping tail plumes
    for plume in range(3):
        py = y + (0.75 + plume * 0.34) * s
        pz = z - facing_z * (0.35 + plume * 0.26) * s
        yield role, block(x - (0.20 - 0.04 * plume) * s, x + (0.20 - 0.04 * plume) * s,
                          py, py + 0.36 * s, pz - 0.12 * s, pz + 0.12 * s)


def balustrade_run(
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    y: float,
    height: float = 1.05,
    post_step: float = 1.8,
    role_rail: str = "vermilion",
    role_cap: str = "black",
    role_giboshi: str = "gold",
):
    """Axis-aligned Japanese koran balustrade with rails, balusters, and giboshi finial posts."""
    along_x = abs(x1 - x0) >= abs(z1 - z0)
    length = abs(x1 - x0) if along_x else abs(z1 - z0)
    if length < 0.2:
        return
    lo, hi = (min(x0, x1), max(x0, x1)) if along_x else (min(z0, z1), max(z0, z1))
    fixed = (z0 + z1) / 2.0 if along_x else (x0 + x1) / 2.0

    def _bar(a0, a1, y0, y1, half_t, role):
        if along_x:
            return role, block(a0, a1, y0, y1, fixed - half_t, fixed + half_t)
        return role, block(fixed - half_t, fixed + half_t, y0, y1, a0, a1)

    # Bottom sill, mid rail (hirageta), top handrail (hokogi), and dark cap
    yield _bar(lo, hi, y, y + 0.10, 0.09, role_rail)
    yield _bar(lo, hi, y + height * 0.48, y + height * 0.58, 0.075, role_rail)
    yield _bar(lo, hi, y + height - 0.14, y + height, 0.11, role_rail)
    yield _bar(lo, hi, y + height, y + height + 0.06, 0.12, role_cap)

    # Newel posts with bronze/gold giboshi caps
    n_posts = max(2, round(length / post_step) + 1)
    for i in range(n_posts):
        u = lo + (hi - lo) * i / (n_posts - 1)
        yield _bar(u - 0.075, u + 0.075, y, y + height + 0.12, 0.08, role_rail)
        px, pz = (u, fixed) if along_x else (fixed, u)
        yield role_giboshi, taper_cylinder_y(px, pz, y + height + 0.12, y + height + 0.34, 0.095, 0.035, sections=10)
    # Intermediate balusters
    n_bal = max(3, round(length / 0.28))
    for i in range(1, n_bal):
        u = lo + (hi - lo) * i / n_bal
        yield _bar(u - 0.035, u + 0.035, y + 0.10, y + height - 0.14, 0.035, role_rail)


def katomado_bay(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
    axis: str = "z",
    role_wall: str = "gold",
    role_frame: str = "dark_wood",
    role_lattice: str = "shoji",
):
    """Zen arched cusped flame window (katomado) set inside a bay wall."""
    w = x1 - x0
    h = y1 - y0
    cx = (x0 + x1) / 2.0
    win_w = min(w * 0.56, 1.55)
    win_h = min(h * 0.68, 2.05)
    sill = y0 + h * 0.18
    head = sill + win_h
    parts = []
    # Lower & side solid wall strips
    parts.append((role_wall, block(x0, x1, y0, sill, -0.09, 0.09)))
    parts.append((role_wall, block(x0, cx - win_w / 2, sill, y1, -0.09, 0.09)))
    parts.append((role_wall, block(cx + win_w / 2, x1, sill, y1, -0.09, 0.09)))
    parts.append((role_wall, block(cx - win_w / 2, cx + win_w / 2, head, y1, -0.09, 0.09)))
    # Cusped arch spandrels & stepped dark timber surround
    steps = 6
    arch_y0 = sill + win_h * 0.56
    for k in range(steps):
        t0, t1 = k / steps, (k + 1) / steps
        ya = arch_y0 + (head - arch_y0) * t0
        yb = arch_y0 + (head - arch_y0) * t1
        # Bell/flame inward curve
        inset = (win_w * 0.42) * (t1 ** 1.6)
        for s in SIDES:
            ax0 = cx + s * (win_w / 2 - inset)
            ax1 = cx + s * (win_w / 2)
            parts.append((role_frame, block(min(ax0, ax1), max(ax0, ax1), ya, yb, -0.13, 0.13)))
    # Frame sill & jambs
    parts.append((role_frame, block(cx - win_w / 2 - 0.10, cx + win_w / 2 + 0.10, sill - 0.10, sill, -0.14, 0.14)))
    for s in SIDES:
        parts.append((role_frame, block(cx + s * (win_w / 2) - 0.06, cx + s * (win_w / 2) + 0.06, sill, head, -0.13, 0.13)))
    # Inner fine lattice bars
    for i in range(5):
        u = cx - win_w * 0.36 + win_w * 0.72 * i / 4
        parts.append((role_lattice, block(u - 0.025, u + 0.025, sill, arch_y0 + 0.25, -0.04, 0.04)))
    for j in range(4):
        v = sill + win_h * 0.16 * (j + 1)
        parts.append((role_lattice, block(cx - win_w * 0.44, cx + win_w * 0.44, v - 0.022, v + 0.022, -0.04, 0.04)))

    if axis == "z":
        yield from translate(parts, 0.0, 0.0, z)
    else:
        # Local X runs along world Z, local Z at world X = z
        yield from translate(turn90(parts, 3), z, 0.0, 0.0)
