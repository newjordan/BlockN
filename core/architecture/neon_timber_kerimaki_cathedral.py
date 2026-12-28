"""Finland Kerimaki World's Largest All-Wooden Christian Church (1847, Savonia — 37 m tall).

Monumental 5,000-seat Nordic Scots-pine Neoclassical Greek-cross dome cathedral in Y-up metres:
- Dressed Karelian granite plinth with 4 cardinal ceremonial stairways and white tetrastyle
  Neoclassical timber entrance porticoes with triangular pediments
- Honey-ochre clapboard timber Greek-cross walls (40 m x 40 m) articulated by crisp white
  pilasters, classical entablatures, and two-tier arched windows
- Soaring 14 m-diameter octagonal timber drum & 16-rib laminated pine dome crowned by an
  octagonal sunlit lantern cupola and gilded Nordic cross (y = 37.5 m)
- Luminous all-pine interior with 24 monumental turned columns, double-tier wraparound
  congregational galleries, long Nordic pews, Neoclassical white-and-gold altar, and
  exposed radial laminated dome ribs converging onto an octagonal timber compression oculus!
"""
from math import cos, pi, sin, tan, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

T = tan(pi / 8)
PLINTH_Y = 1.20
EAVE_Y = 12.60
RIDGE_Y = 17.80
ARM_HW = 8.40      # Each Greek-cross arm is 16.8 m wide!
ARM_HL = 19.60     # Full 39.2 m x 39.2 m Greek-cross span!
DRUM_R = 7.40      # 14.8 m diameter octagonal dome drum!
DRUM_TOP_Y = 23.40
DOME_TOP_Y = 30.80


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
    return rot_y(mesh, face_idx * pi / 4.0)


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def nordic_dome_oculus_joint():
    """Precision Finnish heavy-pine dome compression oculus ring + radial ribs + lantern king-post.

    Local frame centered on the wooden dome compression oculus ring (radius = 1.15 m, y = 0.0):
    1. ring_seg (x4) — four scarf-notched heavy pine quadrant beams forming the octagonal compression ring
       (y in [0.0, 0.44]) with stepped outer rib pockets!
    2. rib_l / rib_r — twin opposing curved laminated pine dome ribs (spanning X in [-2.6, -1.0] and [1.0, 2.6])
       with stepped birdsmouth tenons locking squarely into the compression ring cheeks!
    3. lanternPost (x2) — twin vertical octagonal lantern posts tenoned cleanly onto the top of the ring!
    4. tie — horizontal radial collar tie-beam spanning directly beneath the oculus ring (y in [-0.34, 0.0])
    5. peg (x4) — four oak draw-bore pegs pinning the radial ribs & lantern posts into the compression ring!
    """
    # 1. Heavy pine compression ring hub (left & right outer notched cheeks + front & back chord bars)
    # Left cheek at x in [-1.15, -0.75], Right cheek at x in [0.75, 1.15], with outer rib mortise at y=[0.08, 0.36]
    for sx in (-1, 1):
        # Outer rib pocket cut 0.14 m deep from |x|=1.15 inward to |x|=1.01
        prof = [
            (0.75, 0.0), (1.15, 0.0), (1.15, 0.08), (1.01, 0.08),
            (1.01, 0.36), (1.15, 0.36), (1.15, 0.44), (0.75, 0.44),
        ]
        m = extrude_profile(prof, 0.80)
        if sx < 0:
            m.apply_scale([-1.0, 1.0, 1.0])
        yield 'oculus', m
    # Front and back closing ring chords spanning X in [-0.75, +0.75], Z in [-0.95, -0.55] and [0.55, 0.95]
    yield 'oculus', block(-0.95, 0.95, 0.0, 0.44, -0.95, -0.55)
    yield 'oculus', block(-0.95, 0.95, 0.0, 0.44,  0.55,  0.95)

    # 2. Twin opposing curved laminated pine dome ribs locking into the left & right oculus mortises (|x|=1.01)!
    rib_prof = [
        (1.01, 0.08), (1.15, 0.08), (1.62, -0.32), (2.36, -1.36),
        (2.68, -1.12), (1.85, -0.02), (1.15, 0.36), (1.01, 0.36),
    ]
    for sx in (-1, 1):
        rm = extrude_profile(rib_prof, 0.24)
        if sx < 0:
            rm.apply_scale([-1.0, 1.0, 1.0])
        yield 'domeRib', rm

    # 3. Twin vertical octagonal lantern cupola posts rising from the oculus ring top (x = +/- 0.92, y = [0.44, 1.55])
    for sx in (-0.92, 0.92):
        yield 'lanternPost', block(sx - 0.12, sx + 0.12, 0.44, 1.55, -0.12, 0.12)

    # 4. Horizontal pine collar tie-beam spanning directly beneath the oculus ring (y = [-0.34, 0.0])
    yield 'tie', block(-1.25, 1.25, -0.34, 0.0, -0.14, 0.14)

    # 5. Four oak draw-bore pegs locking both ribs & both ring-tie corners
    for px, py in ((-1.08, 0.22), (1.08, 0.22), (-0.92, -0.17), (0.92, -0.17)):
        yield 'peg', block(px - 0.04, px + 0.04, py - 0.04, py + 0.04, -0.46, 0.46)


def _greek_cross_body_and_porticoes():
    """Granite plinth, 40m x 40m honey-ochre Greek-cross clapboard walls, white pilasters & 4 porticoes."""
    # Savonian birch-hill meadow & Karelian granite Greek-cross foundation plinth (y = 0 .. PLINTH_Y)
    yield 'meadow', block(-27.0, 27.0, -0.45, 0.0, -27.0, 27.0)
    yield 'granite', block(-ARM_HW - 0.5, ARM_HW + 0.5, 0.0, PLINTH_Y, -ARM_HL - 0.5, ARM_HL + 0.5)
    yield 'granite', block(-ARM_HL - 0.5, ARM_HL + 0.5, 0.0, PLINTH_Y, -ARM_HW - 0.5, ARM_HW + 0.5)

    # Build all 4 symmetric Greek-cross arms by rotating a canonical arm pointing along -Z (z in [-ARM_HL, -ARM_HW])!
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        # 1. Two Side Flank Clapboard Walls of the Arm (x = +/- ARM_HW, z in [-ARM_HL, -ARM_HW])
        for sx in (-1, 1):
            xw = sx * ARM_HW
            # 16 horizontal honey-ochre Nordic pine clapboard courses!
            for c_i in range(16):
                y0 = PLINTH_Y + c_i * ((EAVE_Y - PLINTH_Y) / 16.0)
                y1 = y0 + (EAVE_Y - PLINTH_Y) / 16.0 - 0.02
                yield ('wallYellow' if c_i % 2 == 0 else 'wallOchre'), rot_y(
                    block(xw - 0.16, xw + 0.16, y0, y1, -ARM_HL, -ARM_HW), ang
                )
            # Crisp white Neoclassical vertical pilasters & entablature cornice along flank wall
            for pz in (-ARM_HL + 0.25, -15.8, -12.1, -ARM_HW - 0.25):
                yield 'white', rot_y(block(xw - 0.24, xw + 0.24, PLINTH_Y, EAVE_Y, pz - 0.28, pz + 0.28), ang)
            yield 'white', rot_y(block(xw - 0.34, xw + 0.34, EAVE_Y - 0.85, EAVE_Y + 0.18, -ARM_HL - 0.2, -ARM_HW), ang)
            # Two-tier arched Neoclassical church windows lighting both ground floor & upper gallery!
            for wz in (-17.6, -13.95, -10.3):
                for wy in (2.65, 7.65):
                    yield 'white', rot_y(block(xw - 0.24, xw + 0.24, wy - 0.12, wy + 3.25, wz - 0.92, wz + 0.92), ang)
                    yield 'glass', rot_y(block(xw - 0.27, xw + 0.27, wy, wy + 3.12, wz - 0.78, wz + 0.78), ang)
                    yield 'white', rot_y(block(xw - 0.29, xw + 0.29, wy, wy + 3.12, wz - 0.04, wz + 0.04), ang)
                    yield 'white', rot_y(block(xw - 0.29, xw + 0.29, wy + 1.50, wy + 1.58, wz - 0.78, wz + 0.78), ang)

        # 2. End Facade Wall at z = -ARM_HL + Grand White Tetrastyle Neoclassical Entrance Portico!
        for c_i in range(16):
            y0 = PLINTH_Y + c_i * ((EAVE_Y - PLINTH_Y) / 16.0)
            y1 = y0 + (EAVE_Y - PLINTH_Y) / 16.0 - 0.02
            yield ('wallYellow' if c_i % 2 == 0 else 'wallOchre'), rot_y(
                block(-ARM_HW, ARM_HW, y0, y1, -ARM_HL - 0.16, -ARM_HL + 0.16), ang
            )
        # Double painted wooden cathedral portal doors + white fanlight arch on cardinal facade
        yield 'pineDark', rot_y(block(-1.75, 1.75, PLINTH_Y, PLINTH_Y + 3.85, -ARM_HL - 0.22, -ARM_HL + 0.18), ang)
        yield 'white', rot_y(block(-1.95, 1.95, PLINTH_Y + 3.85, PLINTH_Y + 4.18, -ARM_HL - 0.26, -ARM_HL + 0.20), ang)
        # Flanking facade windows
        for wx in (-5.2, 5.2):
            for wy in (2.65, 7.65):
                yield 'white', rot_y(block(wx - 0.90, wx + 0.90, wy - 0.12, wy + 3.25, -ARM_HL - 0.24, -ARM_HL + 0.18), ang)
                yield 'glass', rot_y(block(wx - 0.76, wx + 0.76, wy, wy + 3.12, -ARM_HL - 0.27, -ARM_HL + 0.18), ang)

        # Projecting Tetrastyle White Neoclassical Timber Portico (z in [-ARM_HL - 3.2, -ARM_HL]) & Granite Steps!
        yield 'granite', rot_y(block(-5.6, 5.6, 0.0, PLINTH_Y, -ARM_HL - 3.4, -ARM_HL), ang)
        for st in range(5):
            zs = -ARM_HL - 3.4 - (st + 1) * 0.42
            yield 'graniteLight', rot_y(block(-5.6, 5.6, 0.0, PLINTH_Y * (5 - st) / 5.0, zs, zs + 0.42), ang)
        # 4 tall white turned Neoclassical timber portico columns + entablature + triangular pediment!
        for px in (-4.8, -1.65, 1.65, 4.8):
            yield 'white', rot_y(cylinder_y(0.36, PLINTH_Y, EAVE_Y - 0.95, x=px, z=-ARM_HL - 2.95, sections=14), ang)
            yield 'white', rot_y(block(px - 0.48, px + 0.48, PLINTH_Y, PLINTH_Y + 0.35, -ARM_HL - 3.43, -ARM_HL - 2.47), ang)
            yield 'white', rot_y(block(px - 0.48, px + 0.48, EAVE_Y - 1.15, EAVE_Y - 0.85, -ARM_HL - 3.43, -ARM_HL - 2.47), ang)
        yield 'white', rot_y(block(-5.45, 5.45, EAVE_Y - 0.85, EAVE_Y + 0.18, -ARM_HL - 3.5, -ARM_HL), ang)
        # Triangular Neoclassical gable tympanum above portico & end facade (y = EAVE_Y .. RIDGE_Y)
        for k in range(-12, 12):
            x0 = k * (ARM_HW / 12.0)
            x1 = x0 + (ARM_HW / 12.0)
            y_t = EAVE_Y + (RIDGE_Y - EAVE_Y) * (1.0 - abs(0.5 * (x0 + x1)) / ARM_HW)
            yield 'wallYellow', rot_y(block(x0, x1, EAVE_Y, y_t, -ARM_HL - 0.14, -ARM_HL + 0.14), ang)
            if abs(0.5 * (x0 + x1)) < 5.35:
                y_p = EAVE_Y + 3.45 * (1.0 - abs(0.5 * (x0 + x1)) / 5.45)
                yield 'white', rot_y(block(x0, x1, EAVE_Y, y_p, -ARM_HL - 3.45, -ARM_HL - 3.15), ang)

        # 3. Pitched Slate-Grey Timber-Framed Cross-Arm Roof (z in [-ARM_HL - 0.5, 0.0])
        hw_r = ARM_HW + 0.75
        for sx in (-1, 1):
            for j in range(10):
                t = (j + _U) / 10.0  # 0 at eave, 1 at ridge
                x_v = sx * hw_r * (1.0 - t)
                y_v = (EAVE_Y - 0.10) + (RIDGE_Y - EAVE_Y + 0.25) * t
                for k in range(14):
                    z0 = -(ARM_HL + 0.45) + k * ((ARM_HL + 0.45) / 14.0)
                    z1 = z0 + (ARM_HL + 0.45) / 14.0
                    yield ('slate' if (j + k) % 2 == 0 else 'slateDark'), rot_y(
                        hex_solid(np.column_stack((x_v, y_v + 0.14 * _V, z0 + (z1 - z0) * _W))), ang
                    )
            # Crisp white Neoclassical raking gable cornice along the front roof verge!
            for j in range(8):
                t = (j + _U) / 8.0
                yield 'white', rot_y(hex_solid(np.column_stack((
                    sx * hw_r * (1.0 - t),
                    EAVE_Y + (RIDGE_Y - EAVE_Y + 0.2) * t + 0.24 * _V,
                    -ARM_HL - 0.65 + 0.35 * _W,
                ))), ang)
        # Portico pitched pediment roof
        for sx in (-1, 1):
            yield 'slate', rot_y(hex_solid(np.column_stack((
                sx * 5.75 * (1.0 - _U),
                EAVE_Y + 3.65 * _U + 0.14 * _V,
                -ARM_HL - 3.65 + 3.75 * _W,
            ))), ang)


def _all_pine_interior_galleries_and_altar():
    """5,000-seat Nordic pine interior: 24 columns, double-tier galleries, pews, High Altar & trusses."""
    # Pine plank cathedral floor
    yield 'board', block(-ARM_HW + 0.2, ARM_HW - 0.2, PLINTH_Y - 0.04, PLINTH_Y + 0.14, -ARM_HL + 0.2, ARM_HL - 0.2)
    yield 'board', block(-ARM_HL + 0.2, ARM_HL - 0.2, PLINTH_Y - 0.04, PLINTH_Y + 0.14, -ARM_HW + 0.2, ARM_HW - 0.2)

    # 8 Colossal Central Crossing Pine Columns carrying the 14.8 m Octagonal Timber Drum & Dome!
    for face_idx in range(8):
        ang = (face_idx + 0.5) * pi / 4.0
        cx, cz = (DRUM_R + 0.3) * cos(ang), (DRUM_R + 0.3) * sin(ang)
        yield 'column', cylinder_y(0.42, PLINTH_Y + 0.14, EAVE_Y + 2.8, x=cx, z=cz, sections=14)
        yield 'white', cylinder_y(0.50, EAVE_Y + 2.4, EAVE_Y + 2.85, x=cx, z=cz, sections=14)

    # 16 Arm Gallery Columns (4 per Greek-cross arm -> 24 monumental columns total!), Double-Tier Galleries & Pews!
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        for sx in (-5.4, 5.4):
            for sz in (-16.2, -11.4):
                yield 'column', rot_y(cylinder_y(0.28, PLINTH_Y + 0.14, EAVE_Y - 0.2, x=sx, z=sz, sections=12), ang)
                yield 'white', rot_y(cylinder_y(0.34, 5.5, 5.8, x=sx, z=sz, sections=12), ang)
                yield 'white', rot_y(cylinder_y(0.34, 9.2, 9.5, x=sx, z=sz, sections=12), ang)
        # Double-tier wraparound pine congregational balconies (y = 5.5 m & y = 9.2 m) along each arm's flanks!
        for gy in (5.45, 9.15):
            for sx in (-1, 1):
                lo_x, hi_x = sorted((sx * 5.3, sx * (ARM_HW - 0.2)))
                yield 'board', rot_y(block(lo_x, hi_x, gy - 0.18, gy, -ARM_HL + 0.25, -ARM_HW - 0.2), ang)
                bx = sx * 5.30
                yield 'white', rot_y(block(bx - 0.10, bx + 0.10, gy, gy + 1.05, -ARM_HL + 0.25, -ARM_HW - 0.2), ang)
                yield 'gold', rot_y(block(bx - 0.13, bx + 0.13, gy + 0.95, gy + 1.08, -ARM_HL + 0.25, -ARM_HW - 0.2), ang)
        # Long Nordic pine pews filling the ground nave arms (skip East altar arm face_idx==2 at far end)
        for z_pew in np.linspace(-17.2, -9.2, 8):
            if face_idx == 2 and z_pew < -13.5:
                continue
            for sx in (-1, 1):
                lo_x, hi_x = sorted((sx * 1.15, sx * 4.85))
                yield 'pew', rot_y(block(lo_x, hi_x, PLINTH_Y + 0.14, PLINTH_Y + 0.94, z_pew - 0.18, z_pew + 0.18), ang)

        # Exposed Pine Collar Roof Trusses spanning each arm's upper attic (y = EAVE_Y .. RIDGE_Y)
        for zt in (-16.2, -12.4, -8.8):
            yield 'tie', rot_y(block(-ARM_HW, ARM_HW, EAVE_Y - 0.25, EAVE_Y + 0.18, zt - 0.16, zt + 0.16), ang)
            yield 'column', rot_y(block(-0.16, 0.16, EAVE_Y + 0.18, RIDGE_Y - 0.15, zt - 0.16, zt + 0.16), ang)

    # Grand Neoclassical White-and-Gold High Altar & Altarpiece in the East Arm (+Z, z = +15.8 .. +18.2)!
    yield 'white', block(-4.2, 4.2, PLINTH_Y + 0.14, PLINTH_Y + 0.62, 13.8, 18.8)
    yield 'white', block(-2.2, 2.2, PLINTH_Y + 0.62, PLINTH_Y + 1.75, 16.0, 17.4)
    yield 'gold', block(-2.4, 2.4, PLINTH_Y + 1.75, PLINTH_Y + 1.98, 15.9, 17.5)
    yield 'white', block(-2.8, 2.8, PLINTH_Y + 1.98, PLINTH_Y + 7.2, 17.6, 18.2)
    yield 'gold', block(-1.6, 1.6, PLINTH_Y + 2.6, PLINTH_Y + 6.2, 17.48, 17.62)
    for sx in (-2.4, 2.4):
        yield 'gold', cylinder_y(0.20, PLINTH_Y + 1.98, PLINTH_Y + 7.0, x=sx, z=17.4, sections=10)


def _octagonal_drum_16rib_dome_and_lantern():
    """14.8 m-diameter octagonal timber drum, 16 laminated curved pine dome ribs, oculus & lantern."""
    # 1. Octagonal Timber Crossing Drum (y = 14.8 .. DRUM_TOP_Y = 23.4 m, apothem = DRUM_R = 7.4 m)!
    hw_d = DRUM_R * T
    # Heavy octagonal timber drum base ring-beam transferring load onto the 8 crossing columns
    for face_idx in range(8):
        yield 'oculus', turn_oct(block(-hw_d - 0.2, hw_d + 0.2, 14.6, 15.35, DRUM_R - 0.35, DRUM_R + 0.35), face_idx)
        # Honey-ochre clapboard drum wall + white Neoclassical corner pilasters & arched clerestory windows!
        yield 'wallYellow', turn_oct(block(-hw_d, hw_d, 15.35, 17.8, DRUM_R - 0.18, DRUM_R + 0.18), face_idx)
        yield 'wallOchre', turn_oct(block(-hw_d, -1.35, 17.8, 21.8, DRUM_R - 0.18, DRUM_R + 0.18), face_idx)
        yield 'wallOchre', turn_oct(block(1.35, hw_d, 17.8, 21.8, DRUM_R - 0.18, DRUM_R + 0.18), face_idx)
        yield 'wallYellow', turn_oct(block(-hw_d, hw_d, 21.8, DRUM_TOP_Y, DRUM_R - 0.18, DRUM_R + 0.18), face_idx)
        # Grand sunlit clerestory window on every one of the 8 drum faces!
        yield 'white', turn_oct(block(-1.42, 1.42, 17.7, 21.9, DRUM_R - 0.22, DRUM_R + 0.24), face_idx)
        yield 'glass', turn_oct(block(-1.25, 1.25, 17.85, 21.75, DRUM_R - 0.24, DRUM_R + 0.26), face_idx)
        yield 'white', turn_oct(block(-0.05, 0.05, 17.85, 21.75, DRUM_R - 0.26, DRUM_R + 0.28), face_idx)
        # Crisp white Neoclassical drum pilasters & crowning drum cornice ring
        yield 'white', turn_oct(block(-hw_d - 0.18, -hw_d + 0.32, 15.35, DRUM_TOP_Y, DRUM_R - 0.22, DRUM_R + 0.28), face_idx)
        yield 'white', turn_oct(block(-hw_d - 0.35, hw_d + 0.35, DRUM_TOP_Y - 0.55, DRUM_TOP_Y + 0.25, DRUM_R - 0.28, DRUM_R + 0.52), face_idx)

    # 2. SOARING 14.8 m-DIAMETER TIMBER-RIBBED OCTAGONAL DOME (y = DRUM_TOP_Y .. DOME_TOP_Y = 30.8 m)!
    # 16 Exposed Laminated Curved Pine Radial Dome Ribs converging onto the Octagonal Compression Oculus!
    r_oc = 1.95
    n_seg = 12
    for rib_i in range(16):
        ang_r = rib_i * tau / 16.0
        ca, sa = cos(ang_r), sin(ang_r)
        for j in range(n_seg):
            a0 = (j / n_seg) * (pi / 2.0)
            a1 = ((j + 1) / n_seg) * (pi / 2.0)
            # Elliptical dome meridian from r=DRUM_R at y=DRUM_TOP_Y up to r=r_oc at y=DOME_TOP_Y!
            theta = a0 + (a1 - a0) * _U
            rr_in = r_oc + (DRUM_R - r_oc) * np.cos(theta)
            rr_rib = rr_in - 0.38 * _V
            yy = DRUM_TOP_Y + (DOME_TOP_Y - DRUM_TOP_Y) * np.sin(theta) - 0.38 * _V * np.sin(theta)
            rib_m = hex_solid(np.column_stack((
                rr_rib * ca - (-0.12 + 0.24 * _W) * sa,
                yy,
                rr_rib * sa + (-0.12 + 0.24 * _W) * ca,
            )))
            yield 'domeRib', rib_m

    # Exterior Octagonal Patinated Slate-Grey Dome Shell (8 faces * 12 courses * 8 panels = 768 dome panels!)
    for face_idx in range(8):
        for j in range(12):
            a0 = (j / 12.0) * (pi / 2.0)
            a1 = ((j + 1) / 12.0) * (pi / 2.0)
            theta = a0 + (a1 - a0) * _W
            r_surf = r_oc + (DRUM_R + 0.35 - r_oc) * np.cos(theta)
            y_surf = DRUM_TOP_Y + (DOME_TOP_Y - DRUM_TOP_Y) * np.sin(theta)
            hw_s = r_surf * T
            for i in range(8):
                u = 2.0 * (i + _U) / 8.0 - 1.0
                yield ('slate' if (i + j + face_idx) % 2 == 0 else 'slateDark'), turn_oct(
                    hex_solid(np.column_stack((u * hw_s, y_surf + 0.16 * _V, r_surf))), face_idx
                )
        # Octagonal wooden compression oculus ring crowning the dome ribs at y = DOME_TOP_Y!
        yield 'oculus', turn_oct(block(-r_oc * T - 0.1, r_oc * T + 0.1, DOME_TOP_Y - 0.35, DOME_TOP_Y + 0.25,
                                       r_oc - 0.25, r_oc + 0.25), face_idx)

    # 3. Sunlit Octagonal Timber Lantern Cupola & Gilded Nordic Cross (y = DOME_TOP_Y .. 37.6 m)!
    y_lan = DOME_TOP_Y + 0.20
    for face_idx in range(8):
        ang = (face_idx + 0.5) * pi / 4.0
        lx, lz = r_oc * cos(ang), r_oc * sin(ang)
        yield 'white', cylinder_y(0.14, y_lan, y_lan + 3.2, x=lx, z=lz, sections=10)
        yield 'glass', turn_oct(block(-0.55, 0.55, y_lan + 0.3, y_lan + 2.85, r_oc - 0.22, r_oc - 0.08), face_idx)
        # Curved octagonal lantern cap dome (y_lan + 3.2 .. y_lan + 4.9)
        for j in range(5):
            t = (j + _W) / 5.0
            r_c = (r_oc + 0.35) * (1.0 - 0.90 * t)
            y_c = y_lan + 3.15 + 1.85 * np.sin(t * pi / 2.0)
            yield ('slate' if (face_idx + j) % 2 == 0 else 'slateDark'), turn_oct(
                hex_solid(np.column_stack(((2.0 * _U - 1.0) * (r_c * T), y_c + 0.10 * _V, r_c))), face_idx
            )
    # Gilded Nordic orb & cross reaching y = 37.6 m!
    y_cr = y_lan + 4.95
    yield 'gold', cylinder_y(0.32, y_cr, y_cr + 0.45, sections=12)
    yield 'gold', cylinder_y(0.08, y_cr + 0.40, y_cr + 2.35, sections=8)
    yield 'gold', block(-0.68, 0.68, y_cr + 1.55, y_cr + 1.72, -0.07, 0.07)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Kerimaki Wooden Cathedral."""
    yield from _greek_cross_body_and_porticoes()
    yield from _all_pine_interior_galleries_and_altar()
    yield from _octagonal_drum_16rib_dome_and_lantern()
