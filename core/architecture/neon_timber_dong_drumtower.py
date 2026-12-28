"""Guizhou Dong Ethnic 13-Tier Cantilevered Cedar Drum Tower (Gulou, China — 30 m tall).

Iconic southern Chinese fir-tree-silhouette nail-free Chuandou timber masterwork in Y-up metres:
- Octagonal dressed flagstone plaza & ground-floor communal council hall with perimeter elder
  benches, central stone-rimmed fire-pit hearth & glowing embers
- Four colossal unbroken central cedar 'Thunder God' masts (leigongzhu, 24 m tall) encircled by
  ring columns and pierced through at 13 stacked levels by interlocking Chuandou radial tie-beams
- Exact 13 cascading odd-numbered octagonal dark-tile roof eaves tapering gracefully like a
  sacred Guizhou fir tree, each tier banded with painted white-and-indigo friezes and dramatically
  upturned horned corner eaves (feiyan)
- Suspended hollowed-cedar village council drum inside the upper drum loft, crowned by an
  octagonal pavilion cupola and gleaming gilded multi-bulb gourd finial (hulu, y = 29.8 m).
"""
from math import cos, pi, sin, tan, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

T = tan(pi / 8)
PLINTH_Y = 0.70
NUM_TIERS = 13


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def turn_oct(mesh, face_idx):
    return rot_y(mesh, face_idx * pi / 4)


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def chuandou_pierced_hub():
    """Precision Guizhou Dong Chuandou pierced-column 4-way radial cantilever hub.

    Local frame centered on a central leigongzhu cedar mast (X=0, Z=0):
    1. mast segments (6 solids) — slotted 0.42x0.42 m cedar mast forming orthogonal through-mortises
       at y=[0.0, 0.28] (X-slot) and y=[0.42, 0.70] (Z-slot)
    2. chuanX — pierced horizontal cedar tie-beam along X (x in [-1.25, +2.05]) with top seat notch
       for the outer eave strut at x in [1.15, 1.45]
    3. chuanZ — orthogonal pierced cedar tie-beam along Z (z in [-1.65, +1.65])
    4. guazhu — stepped vertical Chuandou eave strut seated cleanly in chuanX notch (y=0.20..1.10)
    5. rafter — sloping cantilevered eave rafter resting across mast head & guazhu top!
    6. pin (x2) — twin hardwood cross-pins locking chuanX and chuanZ outside the mast cheeks!
    """
    # 1. Slotted central cedar mast (y in [-0.70, 1.60])
    yield 'coreMast', block(-0.21, 0.21, -0.70, 0.0, -0.21, 0.21)
    for sz in (-1, 1):
        lo_z, hi_z = sorted((sz * 0.08, sz * 0.21))
        yield 'coreMast', block(-0.21, 0.21, 0.0, 0.28, lo_z, hi_z)
    yield 'coreMast', block(-0.21, 0.21, 0.28, 0.42, -0.21, 0.21)
    for sx in (-1, 1):
        lo_x, hi_x = sorted((sx * 0.08, sx * 0.21))
        yield 'coreMast', block(lo_x, hi_x, 0.42, 0.70, -0.21, 0.21)
    yield 'coreMast', block(-0.21, 0.21, 0.70, 1.65, -0.21, 0.21)

    # 2. Pierced X tie-beam (chuanX) with top mortise pocket for outer guazhu strut at x=[1.15, 1.45]
    cx_prof = [
        (-1.25, 0.0), (2.05, 0.0), (2.05, 0.28), (1.45, 0.28),
        (1.45, 0.20), (1.15, 0.20), (1.15, 0.28), (-1.25, 0.28),
    ]
    yield 'chuanX', extrude_profile(cx_prof, 0.16)

    # 3. Orthogonal pierced Z tie-beam (chuanZ)
    yield 'chuanZ', block(-0.08, 0.08, 0.42, 0.70, -1.65, 1.65)

    # 4. Vertical Chuandou short strut (guazhu) seated into chuanX pocket at x=[1.15, 1.45], y=[0.20, 1.05]
    yield 'guazhu', block(1.15, 1.45, 0.20, 1.05, -0.09, 0.09)

    # 5. Sloping cantilevered eave rafter descending from mast (x=0.21, y=1.42) over guazhu (x=1.30, y=1.05) to x=2.20
    slope = (1.05 - 1.42) / (1.30 - 0.21)  # ~ -0.339
    raf_prof = [
        (0.21, 1.42), (2.25, 1.42 + slope * (2.25 - 0.21)),
        (2.25, 1.62 + slope * (2.25 - 0.21)), (0.21, 1.62),
    ]
    yield 'rafter', extrude_profile(raf_prof, 0.16)

    # 6. Twin hardwood locking pins (pasak) outside the mast cheeks preventing tie pull-out
    yield 'pin', block(0.25, 0.35, -0.08, 0.36, -0.045, 0.045)
    yield 'pin', block(-0.045, 0.045, 0.34, 0.78, 0.25, 0.35)


def tier_geometry(tier_idx):
    """Return (y_eave, r_body, r_eave_out, rise) for tier_idx in 0..12 (13 cascading tiers)."""
    # Tier 0 starts at y=3.85 m, then 12 slender stepped cedar-tree tiers rising to y=24.4 m!
    if tier_idx == 0:
        return (3.85, 6.20, 8.20, 1.65)
    t = (tier_idx - 1) / 11.0  # 0.0 .. 1.0 for tiers 1..12
    y_eave = 5.65 + (tier_idx - 1) * 1.62
    # Gentle concave fir-tree taper from r_body=5.35 m down to 2.25 m
    r_body = 5.35 - 3.10 * (0.65 * t + 0.35 * t * t)
    overhang = 1.85 - 0.42 * t
    rise = 1.42 - 0.18 * t
    return (y_eave, r_body, r_body + overhang, rise)


def _plaza_hearth_and_masts():
    """Octagonal stone plaza, elders' veranda benches, fire-pit hearth, 4 core masts & ring columns."""
    # Octagonal village cobble plaza + stepped stone plinth (y = 0 .. PLINTH_Y)
    yield 'plaza', cylinder_y(13.5, -0.45, 0.0, sections=16)
    for face_idx in range(8):
        r_w = 0.08 + 7.25 * _W
        yield 'stone', turn_oct(hex_solid(np.column_stack((
            (2.0 * _U - 1.0) * (T * r_w), PLINTH_Y * _V, r_w
        ))), face_idx)
        hw = 7.35 * T
        yield 'stoneLight', turn_oct(block(-hw, hw, PLINTH_Y - 0.16, PLINTH_Y, 6.85, 7.35), face_idx)
        # Perimeter stepped stone approach & wooden elders' communal bench along every face (skip South entrance)
        if face_idx != 4:
            yield 'bench', turn_oct(block(-hw * 0.88, hw * 0.88, PLINTH_Y + 0.42, PLINTH_Y + 0.56, 5.55, 6.25), face_idx)
            for bx in (-hw * 0.65, 0.0, hw * 0.65):
                yield 'outerCol', turn_oct(block(bx - 0.10, bx + 0.10, PLINTH_Y, PLINTH_Y + 0.42, 5.65, 6.15), face_idx)
        else:
            # Front South (-Z) ceremonial steps
            for step in range(3):
                z0 = 7.35 + step * 0.42
                yield 'stoneLight', turn_oct(block(-2.2, 2.2, 0.0, PLINTH_Y * (3 - step) / 3.0, z0, z0 + 0.42), face_idx)

    # Central octagonal stone-rimmed communal fire-pit hearth (huotang) + glowing embers!
    yield 'stoneDark', cylinder_y(1.45, PLINTH_Y, PLINTH_Y + 0.42, sections=8)
    yield 'ember', cylinder_y(1.05, PLINTH_Y + 0.36, PLINTH_Y + 0.52, sections=8)

    # FOUR COLOSSAL UNBROKEN CORE CEDAR MASTS (Leigongzhu — "Thunder God Pillars", 24.5 m tall!)
    for sx in (-1.95, 1.95):
        for sz in (-1.95, 1.95):
            yield 'stoneDark', cylinder_y(0.46, PLINTH_Y, PLINTH_Y + 0.34, x=sx, z=sz, sections=12)
            yield 'coreMast', cylinder_y(0.30, PLINTH_Y + 0.34, 25.0, x=sx, z=sz, sections=14)

    # 8 Mid-Ring Columns rising through lower 6 tiers + 8 Outer Ground Veranda Columns!
    for face_idx in range(8):
        ang = face_idx * pi / 4 + pi / 8
        # 8 outer veranda ground columns (r = 6.25 m, y = PLINTH_Y .. 4.4 m)
        ox, oz = 6.25 * cos(ang), 6.25 * sin(ang)
        yield 'stone', cylinder_y(0.32, PLINTH_Y, PLINTH_Y + 0.24, x=ox, z=oz, sections=10)
        yield 'outerCol', cylinder_y(0.20, PLINTH_Y + 0.24, 4.45, x=ox, z=oz, sections=12)
        # 8 mid-ring columns (r = 4.15 m, rising through tiers 0..5 up to y = 13.8 m)
        mx, mz = 4.15 * cos(ang), 4.15 * sin(ang)
        yield 'stone', cylinder_y(0.34, PLINTH_Y, PLINTH_Y + 0.26, x=mx, z=mz, sections=10)
        yield 'outerCol', cylinder_y(0.22, PLINTH_Y + 0.26, 13.8, x=mx, z=mz, sections=12)

    # Suspended Hollowed-Cedar Village Council Drum inside the Upper Drum Loft (y = 14.5 .. 16.0 m)!
    drum = trimesh.creation.cylinder(radius=0.82, height=1.85, sections=16)
    drum.apply_translation([0.0, 15.2, 0.0])  # Axis along Z
    yield 'drum', drum
    for sz in (-0.94, 0.94):
        yield 'frieze', block(-0.70, 0.70, 14.48, 15.92, sz - 0.05, sz + 0.05)


def _thirteen_chuandou_tiers():
    """All 13 cascading Chuandou pierced-tie levels, painted friezes, and horned octagonal tile eaves."""
    for t_i in range(NUM_TIERS):
        y_eave, r_body, r_out, rise = tier_geometry(t_i)
        y_top = y_eave + rise

        # 1. Pierced Chuandou Horizontal Tie-Beams linking the 4 core masts & cantilevering out to r_body!
        for sx in (-1.95, 1.95):
            yield 'chuanZ', block(sx - 0.11, sx + 0.11, y_eave - 0.35, y_eave - 0.05, -(r_body + 0.3), r_body + 0.3)
        for sz in (-1.95, 1.95):
            yield 'chuanX', block(-(r_body + 0.3), r_body + 0.3, y_eave - 0.12, y_eave + 0.18, sz - 0.11, sz + 0.11)

        # 2. Octagonal Drum Wall & Painted White-and-Indigo Dong Frieze Band beneath each eave!
        hw_b = r_body * T
        for face_idx in range(8):
            if t_i > 0:
                # Dark cedar plank drum wall + crisp painted white-and-indigo decorative frieze!
                y_prev_top = tier_geometry(t_i - 1)[0] + tier_geometry(t_i - 1)[3] - 0.25
                yield 'wall', turn_oct(block(-hw_b, hw_b, y_prev_top, y_eave - 0.28, r_body - 0.10, r_body + 0.10), face_idx)
                yield 'frieze', turn_oct(block(-hw_b, hw_b, y_eave - 0.30, y_eave + 0.08, r_body - 0.11, r_body + 0.12), face_idx)
                yield 'indigo', turn_oct(block(-hw_b * 0.92, hw_b * 0.92, y_eave - 0.22, y_eave - 0.02, r_body + 0.10, r_body + 0.14), face_idx)
                # Carved wooden vertical frieze struts (guazhu) framing each bay
                for gx in (-hw_b * 0.6, 0.0, hw_b * 0.6):
                    yield 'guazhu', turn_oct(block(gx - 0.07, gx + 0.07, y_prev_top, y_eave + 0.08, r_body - 0.12, r_body + 0.14), face_idx)
            else:
                # Ground-floor open-air ceremonial fascia & painted frieze
                yield 'frieze', turn_oct(block(-hw_b, hw_b, y_eave - 0.55, y_eave + 0.05, r_body - 0.12, r_body + 0.14), face_idx)
                yield 'indigo', turn_oct(block(-hw_b * 0.92, hw_b * 0.92, y_eave - 0.44, y_eave - 0.14, r_body + 0.12, r_body + 0.16), face_idx)

            # 3. Sweeping Octagonal Dark Clay-Tile Eave with Dramatically Upturned Horned Corners (Feiyan)!
            r_in = tier_geometry(t_i + 1)[1] - 0.08 if t_i < NUM_TIERS - 1 else 0.42
            n_r = 5 if t_i == 0 else (7 if t_i == NUM_TIERS - 1 else 4)
            n_u = 10 if t_i < 4 else 8
            flare = 0.68 - 0.025 * t_i
            for j in range(n_r):
                t = (j + _W) / n_r
                z_d = r_out - (r_out - r_in) * t
                hw_s = z_d * T
                for i in range(n_u):
                    u = 2.0 * (i + _U) / n_u - 1.0
                    y_s = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                    yield ('tile' if (i + j) % 2 else 'tileDark'), turn_oct(
                        hex_solid(np.column_stack((u * hw_s, y_s + 0.11 * _V, z_d))), face_idx
                    )
            # Crisp white-plastered upturned horned corner ridge (feiyan — signature Dong drum tower curl!)
            for k in range(5):
                t = (k + _W) / 5.0
                z_d = r_out - (r_out - r_in) * t
                xc = z_d * T
                yc = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * ((1.0 - t) ** 2)
                yield 'frieze', turn_oct(hex_solid(np.column_stack((
                    xc - 0.10 + 0.20 * _U, yc + 0.11 + 0.18 * _V, z_d - 0.10 + 0.20 * _W
                ))), face_idx)
            # Soaring upturned dragon-horn tip at every corner of every one of the 13 eaves!
            xh, zh = r_out * T, r_out
            yh = y_eave + flare + 0.22
            yield 'frieze', turn_oct(block(xh - 0.09, xh + 0.12, yh, yh + 0.42, zh - 0.09, zh + 0.12), face_idx)

    # 4. Crowning Octagonal Pavilion Apex & Gleaming Multi-Bulb Gilded Gourd Finial (Hulu, y = 25.0 .. 29.8 m)!
    y_apex = tier_geometry(NUM_TIERS - 1)[0] + tier_geometry(NUM_TIERS - 1)[3] + 0.10
    # Steep crowning octagonal pyramid cap above Tier 13 (y_apex .. y_apex + 1.8)
    for face_idx in range(8):
        for j in range(5):
            t = (j + _W) / 5.0
            z_d = 1.65 - 1.45 * t
            hw_c = z_d * T
            y_c = y_apex - 0.4 + 2.15 * t
            yield ('tile' if (face_idx + j) % 2 else 'tileDark'), turn_oct(
                hex_solid(np.column_stack(((2.0 * _U - 1.0) * hw_c, y_c + 0.11 * _V, z_d))), face_idx
            )
    # Multi-bulb gilded bronze gourd spire (hulu) reaching y = 29.8 m!
    yc = y_apex + 1.70
    for rad, h in ((0.55, 0.36), (0.36, 0.30), (0.48, 0.42), (0.28, 0.32), (0.38, 0.42), (0.18, 0.40), (0.07, 0.72)):
        yield 'gold', cylinder_y(rad, yc, yc + h, sections=12)
        yc += h


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Guizhou Dong 13-Tier Drum Tower."""
    yield from _plaza_hearth_and_masts()
    yield from _thirteen_chuandou_tiers()
