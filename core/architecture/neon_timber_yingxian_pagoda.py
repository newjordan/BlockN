"""Shanxi Yingxian Sakyamuni Timber Pagoda (Fogongsi Muta, 1056, China — 67.3 m tall).

Oldest and tallest surviving all-timber pagoda in the world, built nail-free in Y-up metres:
- Two-tier square-and-octagonal stone terrace podium (y = 0 .. 4.4 m) with front ceremonial ramp
- Authentic 'ming wu an si' (5 visible octagonal stories + 4 hidden seismic braced mezzanine
  stories = 9 timber structural stories) built as a double concentric octagonal tube-in-tube
  frame (24 outer ring columns + 8 inner core columns tied by radial caofu beams & X-bracing)
- Six sweeping concave octagonal dark-tile roofs (ground-floor fujie cloister skirt + 5 main
  stories) carried by Liao Dynasty dougong bracket bands, with carved lattice balconies
- Monumental 11 m seated gilded Sakyamuni Buddha on lotus throne inside the ground sanctuary
- 14 m cast-iron & gilded lotus spire (tasha) braced by 8 diagonal iron guy-chains (y = 67.2 m).
"""
from math import cos, pi, sin, tan, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

T = tan(pi / 8)
PODIUM_Y = 4.4

# 5 visible exterior stories: (base_y, visible_h, mezz_h, outer_apothem, inner_apothem)
STORIES = (
    (4.4,  10.8, 2.8, 13.6, 8.2),   # Story 1 (plus ground fujie skirt at y=9.4!)
    (18.0,  6.2, 2.5, 11.8, 7.3),   # Story 2
    (26.7,  5.6, 2.3, 10.6, 6.6),   # Story 3
    (34.6,  5.2, 2.1,  9.5, 5.9),   # Story 4
    (41.9,  4.8, 0.0,  8.5, 5.2),   # Story 5 -> crowning octagonal pyramid roof at y=46.7..53.5
)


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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def tube_in_tube_mezzanine_node():
    """Precision Liao Dynasty tube-in-tube mezzanine (pingzuo) seismic timber joint.

    Local frame centered at outer column head (0, 0, 0):
    - X runs tangentially along the octagonal perimeter face
    - Z runs radially inward (-Z) to the inner core & outward (+Z) to the eave bracket
    1. col_stub — cylindrical outer crimson column capital supporting the node (y in [-1.1, 0.0])
    2. lan_e    — octagonal perimeter ring-beam along X, top-notched at center (y in [0.0, 0.36])
    3. caofu    — radial tie-beam linking outer tube to inner core along Z, bottom-notched onto lan_e
    4. ludou    — Liao capital block seated atop the lap crossing (y in [0.46, 0.72])
    5. huagong  — cantilevered projecting Liao bracket arm along Z seated in ludou (y in [0.60, 0.90])
    6. xiecheng — diagonal mezzanine seismic shear strut rising from lower column toward inner core
    7. anchuan  — vertical hardwood blind dowel pinning caofu, lan_e & ludou into one rigid hub!
    """
    # 1. Outer column capital shaft
    yield 'column', cylinder_y(0.28, -1.15, 0.0, sections=16)

    # 2. Octagonal perimeter ring-beam (lan_e) along X with top cross-lap notch in x in [-0.14, 0.14]
    lan_prof = [
        (-1.45, 0.0), (1.45, 0.0), (1.45, 0.36), (0.14, 0.36),
        (0.14, 0.22), (-0.14, 0.22), (-0.14, 0.36), (-1.45, 0.36),
    ]
    yield 'ring', extrude_profile(lan_prof, 0.30)

    # 3. Radial tie-beam (caofu) along Z (z in [-1.95, +0.95]), bottom-notched at z in [-0.15, 0.15]
    # to interlock over lan_e at y=0.22, top flat at y=0.46
    cao_prof = [
        (-1.95, 0.12), (-0.15, 0.12), (-0.15, 0.22), (0.15, 0.22),
        (0.15, 0.12), (0.95, 0.12), (0.95, 0.46), (-1.95, 0.46),
    ]
    caofu = extrude_profile(cao_prof, 0.28)
    x, y, z = caofu.vertices.T
    caofu.vertices = np.column_stack((-z, y, x))
    yield 'caofu', caofu

    # 4. Liao capital block (ludou) seated directly atop caofu at y=0.46..0.72, top rebate at y=0.60
    lu_prof = [
        (-0.24, 0.46), (0.24, 0.46), (0.28, 0.72), (0.12, 0.72),
        (0.12, 0.60), (-0.12, 0.60), (-0.12, 0.72), (-0.28, 0.72),
    ]
    yield 'dou', extrude_profile(lu_prof, 0.48)

    # 5. Liao cantilevered huagong bracket arm projecting radially along +Z (z in [-0.65, +1.25])
    hua_prof = [
        (-0.65, 0.60), (1.05, 0.60), (1.25, 0.72), (1.25, 0.90), (-0.65, 0.90),
    ]
    hua = extrude_profile(hua_prof, 0.24)
    x, y, z = hua.vertices.T
    hua.vertices = np.column_stack((-z, y, x))
    yield 'gong', hua

    # 6. Diagonal mezzanine seismic shear strut (xiecheng) bracing column (-0.95, z=0) to caofu (y=0.12, z=-1.55)
    brace_prof = [
        (-0.28, -1.05), (-0.28, -0.72), (-1.42, 0.12), (-1.82, 0.12),
    ]
    brace = extrude_profile(brace_prof, 0.22)
    x, y, z = brace.vertices.T
    brace.vertices = np.column_stack((-z, y, x))
    yield 'brace', brace

    # 7. Vertical oak blind dowel pin (anchuan) locking lan_e, caofu & ludou along column centerline
    yield 'pin', block(-0.055, 0.055, -0.15, 0.62, -0.055, 0.055)


def _oct_ring_wall(apothem, y0, y1, thick=0.28, role='wall', door_faces=()):
    """Octagonal ring of vertical wall panels or horizontal beams around apothem."""
    hw = apothem * T
    for face_idx in range(8):
        if face_idx in door_faces:
            # Leave central doorway x in [-1.6, 1.6] open!
            yield role, turn_oct(block(-hw, -1.65, y0, y1, apothem - thick / 2, apothem + thick / 2), face_idx)
            yield role, turn_oct(block(1.65, hw, y0, y1, apothem - thick / 2, apothem + thick / 2), face_idx)
        else:
            yield role, turn_oct(block(-hw, hw, y0, y1, apothem - thick / 2, apothem + thick / 2), face_idx)


def _oct_eave_roof(r_inner, r_outer, y_eave, rise, flare=0.68, n_r=6, n_u=14):
    """Sweeping concave octagonal Liao clay-tile roof skirt with upturned hip ridges & rafters."""
    for face_idx in range(8):
        for j in range(n_r):
            t = (j + _W) / n_r  # 0 at outer eave, 1 at inner wall
            z_d = r_outer - (r_outer - r_inner) * t
            half_w = z_d * T
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                x = u * half_w
                y = y_eave + rise * (0.44 * t + 0.56 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                role = 'wa' if (i + j) % 2 else 'waDark'
                yield role, turn_oct(hex_solid(np.column_stack((x, y + 0.14 * _V, z_d))), face_idx)
                if i % 2 == 0:
                    ur = 2.0 * (i + 0.30 + 0.40 * _U) / n_u - 1.0
                    xr = ur * half_w
                    yr = y_eave + rise * (0.44 * t + 0.56 * t * t) + flare * (ur ** 6) * ((1.0 - t) ** 2)
                    yield 'roll', turn_oct(hex_solid(np.column_stack((xr, yr + 0.14 + 0.08 * _V, z_d))), face_idx)
                    yield 'rafter', turn_oct(hex_solid(np.column_stack((xr, yr - 0.18 + 0.18 * _V, z_d))), face_idx)
        # Upturned corner hip ridge at x = +half_w
        for k in range(8):
            t = (k + _W) / 8.0
            z_d = r_outer - (r_outer - r_inner) * t
            x_c = z_d * T
            y_c = y_eave + rise * (0.44 * t + 0.56 * t * t) + flare * ((1.0 - t) ** 2)
            yield 'ridge', turn_oct(hex_solid(np.column_stack((
                x_c - 0.16 + 0.32 * _U, y_c + 0.14 + 0.28 * _V, z_d - 0.16 + 0.32 * _W
            ))), face_idx)
        # Corner wind-bell hanging beneath upturned eave tip
        yield 'gold', turn_oct(cylinder_y(0.11, y_eave + flare - 0.55, y_eave + flare - 0.18,
                                          x=r_outer * T, z=r_outer, sections=8), face_idx)


def _oct_dougong_band(apothem, y_base, n_per_face=3, scale=0.82):
    """Liao Dynasty dougong eave bracket band around all 8 faces of an octagonal story."""
    hw = apothem * T
    xs = np.linspace(-hw * 0.72, hw * 0.72, n_per_face)
    s = scale
    for face_idx in range(8):
        for x in xs:
            # Stepped 3-tier Liao dougong block + cantilevered huagong & transverse gong
            yield 'dou', turn_oct(block(x - 0.22 * s, x + 0.22 * s, y_base, y_base + 0.24 * s,
                                        apothem - 0.22 * s, apothem + 0.22 * s), face_idx)
            yield 'gong', turn_oct(block(x - 0.75 * s, x + 0.75 * s, y_base + 0.24 * s, y_base + 0.46 * s,
                                         apothem - 0.14 * s, apothem + 0.14 * s), face_idx)
            yield 'caofu', turn_oct(block(x - 0.14 * s, x + 0.14 * s, y_base + 0.44 * s, y_base + 0.70 * s,
                                          apothem - 0.40 * s, apothem + 1.15 * s), face_idx)
            yield 'gong', turn_oct(block(x - 0.95 * s, x + 0.95 * s, y_base + 0.70 * s, y_base + 0.94 * s,
                                         apothem + 0.52 * s, apothem + 0.84 * s), face_idx)


def _podium_and_buddha():
    """Two-tier square/octagonal stone terrace podium + monumental 11 m seated Sakyamuni Buddha."""
    # Lower square flagstone plaza & upper octagonal stone terrace (y = 0 .. 4.4 m)
    yield 'stoneDark', block(-22.0, 22.0, -0.5, 0.0, -22.0, 22.0)
    yield 'stone', block(-19.5, 19.5, 0.0, 1.8, -19.5, 19.5)
    for face_idx in range(8):
        # Upper octagonal stone terrace wall (apothem 17.6 m, y = 1.8 .. 4.4)
        r_w = 0.05 + 17.55 * _W
        wedge = hex_solid(np.column_stack((
            (2.0 * _U - 1.0) * (T * r_w),
            1.8 + 2.6 * _V,
            r_w,
        )))
        yield 'stoneLight', turn_oct(wedge, face_idx)
        # Carved terrace stone coping & parapet rail
        hw = 17.6 * T
        if face_idx != 4:  # Leave South (-Z) ceremonial entrance ramp open
            yield 'stone', turn_oct(block(-hw, hw, 4.4, 5.15, 17.15, 17.55), face_idx)
    # Grand South (-Z) ceremonial staircase & royal ramp (yuedao) ascending to y = 4.4 m
    for k in range(12):
        z0 = -17.6 - 5.4 + k * (5.4 / 12.0)
        z1 = z0 + (5.4 / 12.0)
        sy = (k + 1) * (PODIUM_Y / 12.0)
        yield 'stoneLight', block(-3.8, 3.8, 0.0, sy, z0, z1)
    for sx in (-4.1, 4.1):
        yield 'stone', block(sx - 0.35, sx + 0.35, 0.0, PODIUM_Y + 0.45, -23.1, -17.4)

    # Monumental 11-Metre Seated Gilded Sakyamuni Buddha inside Ground Sanctuary (y = 4.4 .. 15.2 m)!
    yb = PODIUM_Y
    # Octagonal stepped lotus throne pedestal (xumizuo & lianhuazuo, y = 4.4 .. 7.6)
    for idx, (rad, h) in enumerate(((4.2, 0.75), (3.4, 0.75), (3.9, 0.65), (3.1, 0.55), (3.5, 0.50))):
        y0 = yb + sum(hh for _, hh in ((4.2, 0.75), (3.4, 0.75), (3.9, 0.65), (3.1, 0.55), (3.5, 0.50))[:idx])
        yield ('gold' if idx % 2 == 0 else 'column'), cylinder_y(rad, y0, y0 + h, sections=16)
    yt = yb + 3.20
    # Crossed lotus legs, broad gilded torso, raised shoulders, serene head & ushnisha topknot!
    yield 'gold', cylinder_y(2.65, yt, yt + 1.45, sections=16)
    yield 'gold', cylinder_y(1.68, yt + 1.45, yt + 4.85, sections=16)
    yield 'gold', block(-2.15, 2.15, yt + 3.65, yt + 4.95, -0.85, 0.85)  # Broad shoulders
    yield 'gold', cylinder_y(0.95, yt + 4.95, yt + 6.75, sections=16)   # Head
    yield 'gold', cylinder_y(0.42, yt + 6.75, yt + 7.45, sections=12)   # Ushnisha crown
    # Radiant gilded lotus mandorla halo (beiguang) rising behind the Buddha
    yield 'ochre', block(-2.95, 2.95, yt + 0.6, yt + 7.8, 1.55, 1.85)
    yield 'gold', block(-2.45, 2.45, yt + 1.1, yt + 7.3, 1.45, 1.56)


def _pagoda_stories_and_mezzanines():
    """All 5 visible octagonal stories + 4 hidden seismic tube-in-tube mezzanine floors + 6 roofs."""
    for s_idx, (y_base, vis_h, mezz_h, r_out, r_in) in enumerate(STORIES):
        y_vis_top = y_base + vis_h
        y_mezz_top = y_vis_top + mezz_h

        # 1. Outer 24-column octagonal ring (3 columns per face) + Inner 8-column octagonal core!
        hw_out = r_out * T
        for face_idx in range(8):
            # 3 outer crimson columns per face (24 total per story!)
            for cx in (-hw_out * 0.72, 0.0, hw_out * 0.72):
                yield 'column', turn_oct(cylinder_y(0.32 - 0.02 * s_idx, y_base, y_vis_top, x=cx, z=r_out, sections=12), face_idx)
            # 1 inner core column at each inner octagonal vertex (8 total per story!)
            vx, vz = r_in * T, r_in
            yield 'column', turn_oct(cylinder_y(0.34 - 0.02 * s_idx, y_base, y_mezz_top if mezz_h else y_vis_top, x=vx, z=vz, sections=12), face_idx)

            # Story 1 extra outer wraparound cloister colonnade (fujie) at r = r_out + 2.6 m!
            if s_idx == 0:
                r_fu = r_out + 2.6
                hw_fu = r_fu * T
                for cx in (-hw_fu * 0.75, -hw_fu * 0.25, hw_fu * 0.25, hw_fu * 0.75):
                    yield 'column', turn_oct(cylinder_y(0.26, y_base, y_base + 5.0, x=cx, z=r_fu, sections=10), face_idx)
                yield 'ring', turn_oct(block(-hw_fu, hw_fu, y_base + 4.75, y_base + 5.15, r_fu - 0.18, r_fu + 0.18), face_idx)

            # Exterior white-plaster walls & carved crimson lattice doors/windows on visible story
            if s_idx == 0:
                # Ground floor brick/plaster lower wall with South/North open arched sanctuary doors
                if face_idx in (0, 4):
                    yield 'wall', turn_oct(block(-hw_out, -1.9, y_base, y_vis_top - 1.2, r_out - 0.22, r_out + 0.22), face_idx)
                    yield 'wall', turn_oct(block(1.9, hw_out, y_base, y_vis_top - 1.2, r_out - 0.22, r_out + 0.22), face_idx)
                else:
                    yield 'wall', turn_oct(block(-hw_out, hw_out, y_base, y_vis_top - 1.2, r_out - 0.22, r_out + 0.22), face_idx)
            else:
                # Upper stories: carved crimson lattice doors on cardinal faces + plaster flank panels + balcony!
                if face_idx % 2 == 0:
                    yield 'lattice', turn_oct(block(-1.55, 1.55, y_base, y_vis_top - 1.1, r_out - 0.08, r_out + 0.08), face_idx)
                    yield 'wall', turn_oct(block(-hw_out, -1.55, y_base, y_vis_top - 1.1, r_out - 0.14, r_out + 0.14), face_idx)
                    yield 'wall', turn_oct(block(1.55, hw_out, y_base, y_vis_top - 1.1, r_out - 0.14, r_out + 0.14), face_idx)
                else:
                    yield 'wall', turn_oct(block(-hw_out, hw_out, y_base, y_vis_top - 1.1, r_out - 0.14, r_out + 0.14), face_idx)
                # Carved crimson octagonal balcony balustrade (pingzuo railing) wrapping the story!
                r_bal = r_out + 1.15
                hw_bal = r_bal * T
                yield 'lattice', turn_oct(block(-hw_bal, hw_bal, y_base + 0.95, y_base + 1.12, r_bal - 0.08, r_bal + 0.08), face_idx)
                yield 'lattice', turn_oct(block(-hw_bal, hw_bal, y_base + 0.12, y_base + 0.26, r_bal - 0.08, r_bal + 0.08), face_idx)
                for bx in np.linspace(-hw_bal * 0.9, hw_bal * 0.9, 6):
                    yield 'lattice', turn_oct(block(bx - 0.06, bx + 0.06, y_base, y_base + 1.12, r_bal - 0.07, r_bal + 0.07), face_idx)

            # Perimeter ring-beam (lan_e) & radial tie-beams (caofu) at top of visible story
            yield 'ring', turn_oct(block(-hw_out, hw_out, y_vis_top - 0.65, y_vis_top - 0.15, r_out - 0.20, r_out + 0.20), face_idx)
            yield 'caofu', turn_oct(block(-0.18, 0.18, y_vis_top - 0.55, y_vis_top - 0.05, r_in - 0.2, r_out + 0.2), face_idx)

            # Octagonal timber floor deck between outer and inner tubes for upper stories
            if s_idx > 0:
                deck = hex_solid(np.column_stack((
                    (2.0 * _U - 1.0) * T * (r_in + (r_out + 1.2 - r_in) * _W),
                    y_base - 0.22 + 0.22 * _V,
                    r_in + (r_out + 1.2 - r_in) * _W,
                )))
                yield 'board', turn_oct(deck, face_idx)

        # Upper story solid inner sanctuary floor & seated gilded Buddha inside the inner core (stories 2-5)
        if s_idx > 0:
            yield 'board', cylinder_y(r_in + 0.15, y_base - 0.22, y_base, sections=8)
            yield 'gold', cylinder_y(1.35, y_base, y_base + 0.65, sections=12)
            yield 'gold', cylinder_y(0.72, y_base + 0.65, y_base + 2.45, sections=12)
            yield 'gold', cylinder_y(0.42, y_base + 2.45, y_base + 3.25, sections=10)

        # 2. HIDDEN STRUCTURAL SEISMIC MEZZANINE STORY (an ceng / pingzuo) between stories!
        if mezz_h > 0.0:
            r_next = STORIES[s_idx + 1][3]
            hw_m = r_out * T
            for face_idx in range(8):
                # Short mezzanine perimeter posts + upper ring-beam
                for cx in (-hw_m * 0.72, 0.0, hw_m * 0.72):
                    yield 'column', turn_oct(block(cx - 0.16, cx + 0.16, y_vis_top, y_mezz_top,
                                                   r_next - 0.16, r_next + 0.16), face_idx)
                yield 'ring', turn_oct(block(-r_next * T, r_next * T, y_mezz_top - 0.42, y_mezz_top,
                                             r_next - 0.20, r_next + 0.20), face_idx)
                # RADIAL X-BRACED SEISMIC SHEAR STRUTS (xiecheng) linking outer tube to inner core!
                for d in (-1, 1):
                    xb = hex_solid(np.column_stack((
                        -0.11 + 0.22 * _U,
                        y_vis_top + (mezz_h - 0.2) * (_W if d > 0 else 1.0 - _W) + 0.20 * _V,
                        r_in + (r_next - r_in) * _W,
                    )))
                    yield 'brace', turn_oct(xb, face_idx)
                # Tangential perimeter diagonal shear struts along each mezzanine face!
                for d in (-1, 1):
                    tb = hex_solid(np.column_stack((
                        d * (-r_next * T * 0.7 + 1.4 * r_next * T * _U),
                        y_vis_top + (mezz_h - 0.2) * _U + 0.18 * _V,
                        r_next - 0.10 + 0.20 * _W,
                    )))
                    yield 'brace', turn_oct(tb, face_idx)

        # 3. Liao Dougong Bracket Bands & Sweeping Octagonal Clay-Tile Roof Eaves!
        if s_idx == 0:
            # Ground-floor extra fujie cloister eave roof (eave #1 of 6!)
            yield from _oct_dougong_band(r_out + 2.6, y_base + 5.05, n_per_face=4, scale=0.72)
            yield from _oct_eave_roof(r_inner=r_out - 0.1, r_outer=r_out + 4.9, y_eave=y_base + 5.55,
                                      rise=2.35, flare=0.68, n_r=5, n_u=14)
        # Main story dougong band & sweeping octagonal roof eave
        yield from _oct_dougong_band(r_out, y_vis_top - 0.15, n_per_face=3, scale=0.84 - 0.04 * s_idx)
        if s_idx < 4:
            r_next = STORIES[s_idx + 1][3]
            yield from _oct_eave_roof(r_inner=r_next - 0.1, r_outer=r_out + 3.1 - 0.18 * s_idx,
                                      y_eave=y_vis_top + 0.50, rise=mezz_h + 0.35,
                                      flare=0.78 - 0.05 * s_idx, n_r=5, n_u=12)
        else:
            # Story 5 Crowning Octagonal Pyramidal Roof (y = 47.2 .. 53.6 m)!
            yield from _oct_eave_roof(r_inner=0.65, r_outer=r_out + 2.8,
                                      y_eave=y_vis_top + 0.50, rise=6.35,
                                      flare=0.88, n_r=8, n_u=12)


def _iron_spire_and_guy_chains():
    """14-metre Liao cast-iron & gilded lotus spire (tasha, y = 53.4 .. 67.2 m) + 8 iron guy-chains."""
    y0 = 53.3
    # Stepped cast-iron lotus base (fubo) & 9-ring bronze xianglun wheels + gilded flame pearl
    tiers = (
        (1.65, 0.95, 'iron'),
        (1.25, 0.95, 'gold'),
        (1.42, 0.75, 'iron'),
        (0.92, 0.90, 'iron'),
        (0.56, 3.60, 'iron'),
        (0.40, 3.40, 'iron'),
        (0.24, 2.20, 'gold'),
        (0.11, 1.15, 'gold'),
    )
    yc = y0
    for rad, h, role in tiers:
        yield role, cylinder_y(rad, yc, yc + h, sections=14)
        yc += h
    # Nine projecting bronze相轮 (xianglun) sacred rings along the spire shaft
    for k in range(9):
        yr = y0 + 4.1 + k * 0.62
        rr = 0.98 - k * 0.045
        yield 'gold', cylinder_y(rr, yr, yr + 0.18, sections=14)

    # 8 Taut Diagonal Iron Guy-Chains (langfengsuo) anchoring the spire crown to the 8 roof corners!
    r_tip = (8.5 + 2.6) / cos(pi / 8) * 0.96
    y_roof_corner = 48.05
    y_chain_top = 64.6
    for i in range(8):
        ang = (i + 0.5) * pi / 4
        cx, cz = r_tip * sin(ang), r_tip * cos(ang)
        # Slanted taut iron chain rod from (0, y_chain_top, 0) down to (cx, y_roof_corner, cz)
        chain = hex_solid(np.column_stack((
            cx * _W + (-0.05 + 0.10 * _U) * cos(ang),
            y_chain_top + (y_roof_corner - y_chain_top) * _W + 0.08 * _V,
            cz * _W - (-0.05 + 0.10 * _U) * sin(ang),
        )))
        yield 'iron', chain


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Shanxi Yingxian Pagoda."""
    yield from _podium_and_buddha()
    yield from _pagoda_stories_and_mezzanines()
    yield from _iron_spire_and_guy_chains()
