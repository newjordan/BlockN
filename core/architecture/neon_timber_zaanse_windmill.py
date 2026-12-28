"""Dutch Zaanse Schans Monumental Octagonal Timber Smock Windmill (1664, Netherlands).

Masterpiece of 17th-century Dutch mechanical heavy carpentry in Y-up metres:
- Zaan polder canal bank, timber quay & Zaan-green boarded mill barn base (onderbouw)
- Elevated octagonal cantilevered timber reefing stage (stelling, y = 5.0 m) braced by
  16 diagonal oak shore-struts (schoren) with crisp white timber guard railings
- Battered 8-sided oak smock tower frame (achtkant) clad in golden-brown Dutch reed thatch
- Rotating thatched timber cap (kap) with external A-frame tailpole (staartwerk) & spoked
  turning wheel (kruiwiel), plus 25 m lattice-framed Dutch sails (wieken) with russet linen
- Complete all-wooden geared interior machinery: inclined windshaft, 2.8 m cogged oak brake
  wheel (bovenwiel), lantern pinion (bonkelaar), 12 m vertical king-shaft (koningsspil),
  great spur wheel, and twin millstone grinding drums!
"""
from math import cos, pi, sin, tan, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

T = tan(pi / 8)
STAGE_Y = 5.0
CAP_BASE_Y = 16.4
SHAFT_Y = 17.85
SAIL_RADIUS = 12.6  # 25.2 m tip-to-tip Dutch lattice sails!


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


def dutch_cogwheel_joint():
    """Precision 17th-century Dutch millwright wooden cog-wheel rim + compass spoke + mortised cogs.

    Local frame centered on a horizontal wheel rim arc segment (radius ~1.4 m, X tangent, Y radial, Z axial):
    1. rim_back / rim_front (3 solids) — twin laminated elm rim felloes forming mortise pockets
       for 3 hardwood gear teeth (kammen) along X at x = -0.55, 0.0, +0.55!
    2. spoke — heavy oak radial compass-arm (kruisarm) mortised cleanly into the rim underside (y in [-1.1, 0.14])
    3. cog (x3) — three tapered applewood gear teeth (kammen) with rectangular shanks piercing the rim
       and rounded-trapezoid tooth heads projecting along +Z!
    4. wedge (x3) — three rear hardwood locking pins (spieen) pinning each cog shank behind the rim!
    """
    # 1. Laminated wooden gear-wheel rim segment (x in [-0.95, 0.95], y in [0.0, 0.42], z in [-0.16, 0.16])
    # Built as lower & upper elm rim cheeks leaving 3 clean cog mortise slots at x in [cx-0.07, cx+0.07], y=[0.14, 0.28]
    # plus central spoke mortise in bottom y=[0.0, 0.14], x=[-0.12, 0.12]
    yield 'rim', block(-0.95, -0.12, 0.0, 0.14, -0.16, 0.16)
    yield 'rim', block( 0.12,  0.95, 0.0, 0.14, -0.16, 0.16)
    yield 'rim', block(-0.95,  0.95, 0.28, 0.42, -0.16, 0.16)
    # Four web piers separating the 3 gear-tooth mortise slots at x = -0.55, 0.0, +0.55
    for x0, x1 in ((-0.95, -0.62), (-0.48, -0.07), (0.07, 0.48), (0.62, 0.95)):
        yield 'rim', block(x0, x1, 0.14, 0.28, -0.16, 0.16)

    # 2. Radial oak compass-arm spoke (kruisarm) seated into underside mortise x=[-0.12, 0.12], y=[-1.15, 0.14]
    spoke_prof = [
        (-0.16, -1.15), (0.16, -1.15), (0.16, 0.0), (0.12, 0.0),
        (0.12, 0.14), (-0.12, 0.14), (-0.12, 0.0), (-0.16, 0.0),
    ]
    yield 'spoke', extrude_profile(spoke_prof, 0.26)

    # 3. Three tapered applewood gear teeth (kammen) piercing the rim along +Z & 3 rear locking pins!
    for cx in (-0.55, 0.0, 0.55):
        # Tooth profile in YZ plane (shank z=[-0.32, 0.16], tapered tooth head z=[0.16, 0.46])
        cog_prof = [
            (-0.32, 0.14), (0.16, 0.14), (0.20, 0.11), (0.46, 0.15),
            (0.46, 0.27), (0.20, 0.31), (0.16, 0.28), (-0.32, 0.28),
        ]
        cm = extrude_profile(cog_prof, 0.14)
        vx, vy, vz = cm.vertices.T
        cm.vertices = np.column_stack((cx - vz, vy, vx))
        yield 'cog', cm
        # Rear hardwood locking wedge-pin (spie) behind the rim at z in [-0.28, -0.20]
        yield 'gold', block(cx - 0.10, cx + 0.10, 0.17, 0.25, -0.27, -0.21)


def _canal_barn_and_stelling():
    """Zaan polder canal, green timber mill barn (onderbouw) & cantilevered octagonal reefing stage."""
    # Dutch canal water (-Z front), wooden sheet-piling quay, and green polder embankment
    yield 'canal', block(-19.0, 19.0, -1.25, -0.70, -18.0, -7.2)
    yield 'polder', block(-19.0, 19.0, -0.80, 0.0, -7.2, 18.0)
    yield 'oak', block(-19.0, 19.0, -0.95, 0.15, -7.45, -7.10)  # Canal timber quay wall
    # Brick dwarf foundation plinth
    yield 'brick', block(-5.6, 5.6, 0.0, 0.85, -5.6, 5.6)

    # Zaan-Green Timber Boarded Mill Barn Base (Onderbouw, x,z in [-5.3, 5.3], y in [0.85, STAGE_Y])
    hw = 5.30
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        # Horizontal overlapping Zaan-green clapboards (10 courses)
        for c_i in range(10):
            y0 = 0.85 + c_i * ((STAGE_Y - 0.85) / 10.0)
            y1 = y0 + (STAGE_Y - 0.85) / 10.0 - 0.02
            if face_idx == 0 and c_i < 7:
                # Double Dutch barn loading doors on front (-Z)
                yield 'zaanGreen', rot_y(block(-hw, -1.35, y0, y1, -hw, -hw + 0.18), ang)
                yield 'zaanGreen', rot_y(block(1.35, hw, y0, y1, -hw, -hw + 0.18), ang)
            else:
                yield ('zaanGreen' if c_i % 2 == 0 else 'zaanDark'), rot_y(block(-hw, hw, y0, y1, -hw, -hw + 0.18), ang)
        # Crisp white Dutch corner trim boards & framed cottage windows!
        yield 'white', rot_y(block(-hw - 0.08, -hw + 0.18, 0.85, STAGE_Y, -hw - 0.08, -hw + 0.18), ang)
        for wx in (-3.2, 3.2):
            yield 'white', rot_y(block(wx - 0.72, wx + 0.72, 2.05, 3.65, -hw - 0.08, -hw + 0.06), ang)
            yield 'glass', rot_y(block(wx - 0.56, wx + 0.56, 2.20, 3.50, -hw - 0.10, -hw + 0.08), ang)
            yield 'white', rot_y(block(wx - 0.04, wx + 0.04, 2.20, 3.50, -hw - 0.12, -hw + 0.09), ang)
            yield 'white', rot_y(block(wx - 0.56, wx + 0.56, 2.82, 2.88, -hw - 0.12, -hw + 0.09), ang)
    # Front white-trimmed dark-green Dutch double mill doors
    for sx in (-1, 1):
        lo_x, hi_x = sorted((sx * 0.05, sx * 1.32))
        yield 'zaanDark', block(lo_x, hi_x, 0.85, 3.65, -hw + 0.02, -hw + 0.16)
    yield 'white', block(-1.45, 1.45, 3.65, 3.85, -hw - 0.08, -hw + 0.18)

    # ELEVATED OCTAGONAL CANTILEVERED TIMBER REEFING STAGE (STELLING, y = 5.0 m, apothem = 7.4 m)!
    r_st = 7.35
    hw_st = r_st * T
    for face_idx in range(8):
        # Planked octagonal stage walkway deck (r in [4.5, r_st])
        for k in range(8):
            rk = 4.5 + (r_st - 4.5) * (k + _W) / 8.0
            yield ('board' if k % 2 == 0 else 'oak'), turn_oct(hex_solid(np.column_stack((
                (2.0 * _U - 1.0) * (rk * T),
                STAGE_Y - 0.16 + 0.16 * _V,
                rk,
            ))), face_idx)
        # 16 Dramatic Diagonal Oak Shore-Braces (Schoren, 2 per octagonal face!) supporting the cantilevered stage!
        for bx in (-hw_st * 0.52, hw_st * 0.52):
            brace = hex_solid(np.column_stack((
                bx - 0.11 + 0.22 * _U,
                2.05 + (STAGE_Y - 2.15) * _W + 0.22 * _V,
                4.95 + (r_st - 5.15) * _W,
            )))
            yield 'oak', turn_oct(brace, face_idx)
        # Crisp white-painted Dutch stage guard railing (balustrade posts + top & mid rails)
        yield 'white', turn_oct(block(-hw_st, hw_st, STAGE_Y + 0.92, STAGE_Y + 1.06, r_st - 0.14, r_st), face_idx)
        yield 'white', turn_oct(block(-hw_st, hw_st, STAGE_Y + 0.45, STAGE_Y + 0.56, r_st - 0.12, r_st - 0.02), face_idx)
        for px in (-hw_st + 0.12, -hw_st * 0.35, hw_st * 0.35, hw_st - 0.12):
            yield 'white', turn_oct(block(px - 0.07, px + 0.07, STAGE_Y, STAGE_Y + 1.08, r_st - 0.14, r_st), face_idx)


def _octagonal_smock_tower_and_machinery():
    """Battered 8-sided oak smock frame, reed thatch cladding, and complete all-wooden geared machinery!"""
    r_bot = 4.65
    r_top = 2.75
    y0 = STAGE_Y
    y1 = CAP_BASE_Y

    # 1. Eight Colossal Inclined Corner Oak Masts (Achtkantstijlen) + 4 Horizontal Ring-Girts & X-Bracing!
    for face_idx in range(8):
        # Corner inclined oak post rising from (r_bot*T, y0, r_bot) to (r_top*T, y1, r_top)
        r_v = r_bot + (r_top - r_bot) * _V
        post = hex_solid(np.column_stack((
            r_v * T + (-0.16 + 0.32 * _U),
            y0 + (y1 - y0) * _V,
            r_v + (-0.16 + 0.32 * _W),
        )))
        yield 'oak', turn_oct(post, face_idx)

        # 4 horizontal octagonal tie-girts & interior timber floor joists inside the smock tower
        for lvl in range(4):
            frac = lvl / 3.0
            yl = y0 + 0.25 + frac * (y1 - y0 - 0.65)
            rl = r_bot + (r_top - r_bot) * frac
            hw_l = rl * T
            yield 'oak', turn_oct(block(-hw_l, hw_l, yl, yl + 0.24, rl - 0.16, rl + 0.16), face_idx)
            # Diagonal structural wind-braces between successive octagonal levels!
            if lvl < 3:
                frac_n = (lvl + 1) / 3.0
                yn = y0 + 0.25 + frac_n * (y1 - y0 - 0.65)
                rn = r_bot + (r_top - r_bot) * frac_n
                for d in (-1, 1):
                    xb = hex_solid(np.column_stack((
                        d * (-hw_l * 0.85 + 1.70 * hw_l * _U) + (-0.08 + 0.16 * _W),
                        yl + 0.22 + (yn - yl - 0.22) * _U + 0.16 * _V,
                        rl + (rn - rl) * _U + (-0.08 + 0.16 * _W),
                    )))
                    yield 'spoke', turn_oct(xb, face_idx)

        # Golden-brown Dutch Reed Thatch Cladding covering all 8 battered smock faces!
        n_c = 24
        for j in range(n_c):
            t0, t1 = j / n_c, (j + 1) / n_c
            t = t0 + (t1 - t0) * _V
            r_out = (r_bot + 0.22) + ((r_top + 0.22) - (r_bot + 0.22)) * t
            hw_t = r_out * T
            for k in range(10):
                u = 2.0 * (k + _U) / 10.0 - 1.0
                yield ('thatch' if (j + k + face_idx) % 2 == 0 else 'thatchDark'), turn_oct(
                    hex_solid(np.column_stack((
                        u * hw_t,
                        y0 + (y1 - y0) * t,
                        r_out - 0.18 + 0.18 * _W,
                    ))), face_idx
                )
        # Small white-framed Dutch smock tower window on alternating faces
        if face_idx % 2 == 0:
            rm = 0.5 * (r_bot + r_top) + 0.24
            ym = 0.5 * (y0 + y1)
            yield 'white', turn_oct(block(-0.55, 0.55, ym - 0.65, ym + 0.65, rm - 0.08, rm + 0.14), face_idx)
            yield 'glass', turn_oct(block(-0.42, 0.42, ym - 0.52, ym + 0.52, rm - 0.06, rm + 0.16), face_idx)

    # Interior Timber Grinding Floors (Maalzolder at y = 5.0 m & Steenzolder at y = 9.0 m)
    yield 'board', cylinder_y(4.5, 4.82, 5.00, sections=8)
    yield 'board', cylinder_y(3.8, 8.85, 9.02, sections=8)
    # Heavy Oak Cap Friction Ring Curb (Kruivloer) at y = CAP_BASE_Y
    yield 'oak', cylinder_y(r_top + 0.35, CAP_BASE_Y - 0.25, CAP_BASE_Y + 0.15, sections=16)

    # 2. COMPLETE ALL-WOODEN GEARED MECHANICAL INTERIOR!
    # Vertical Central Octagonal Oak King-Shaft (Koningsspil, y = 4.9 .. 17.5 m!)
    yield 'oak', cylinder_y(0.24, 4.95, 17.55, sections=8)

    # Inclined Main Windshaft (Bovenas, sloping 12 deg upward from rear cap z=+2.2 to front sails z=-3.6)
    tilt = 0.18
    ws = hex_solid(np.column_stack((
        -0.28 + 0.56 * _U,
        SHAFT_Y - tilt * (2.2 - 6.0 * _W) + (-0.28 + 0.56 * _V),
        2.2 - 6.0 * _W,
    )))
    yield 'iron', ws

    # Colossal 2.8m-diameter Wooden Brake Wheel (Bovenwiel) mounted vertically on the Windshaft at z = -0.85!
    r_bw = 1.42
    z_bw = -0.85
    y_bw = SHAFT_Y - tilt * (2.2 - (2.2 - z_bw))  # Center on windshaft
    y_bw = SHAFT_Y - tilt * (-z_bw)               # Windshaft height at z = -0.85
    # Rim segments + 4 radial oak compass spokes + 20 mortised applewood gear cogs!
    for i in range(20):
        a0, a1 = i * tau / 20.0, (i + 1) * tau / 20.0
        ang = a0 + (a1 - a0) * _U
        rr = (r_bw - 0.26) + 0.26 * _V
        yield 'rim', hex_solid(np.column_stack((
            rr * np.cos(ang),
            y_bw + rr * np.sin(ang),
            z_bw - 0.14 + 0.28 * _W,
        )))
        # Projecting applewood gear cog (kam) on rear face (+Z) meshing with the wallower pinion!
        am = 0.5 * (a0 + a1)
        rc = r_bw - 0.13
        yield 'cog', block(rc * cos(am) - 0.06, rc * cos(am) + 0.06,
                           y_bw + rc * sin(am) - 0.06, y_bw + rc * sin(am) + 0.06,
                           z_bw + 0.14, z_bw + 0.38)
    for k in range(4):
        ang = k * pi / 2.0
        yield 'spoke', hex_solid(np.column_stack((
            (-r_bw + 0.15 + (2.0 * r_bw - 0.30) * _U) * cos(ang) - (-0.09 + 0.18 * _V) * sin(ang),
            y_bw + (-r_bw + 0.15 + (2.0 * r_bw - 0.30) * _U) * sin(ang) + (-0.09 + 0.18 * _V) * cos(ang),
            z_bw - 0.11 + 0.22 * _W,
        )))

    # Horizontal Wallower Lantern Pinion (Bonkelaar) atop King-Shaft meshing with Brake Wheel at y = 16.55!
    yield 'rim', cylinder_y(0.78, 16.30, 16.62, sections=16)
    for i in range(12):
        ang = i * tau / 12.0
        yield 'cog', cylinder_y(0.055, 16.62, 16.92, x=0.66 * cos(ang), z=0.66 * sin(ang), sections=8)

    # Lower Great Spur Wheel (Spoorwiel) on King-Shaft at y = 9.6 m + Twin Cylindrical Millstones!
    yield 'rim', cylinder_y(1.35, 9.45, 9.78, sections=20)
    for i in range(16):
        ang = i * tau / 16.0
        yield 'cog', block(1.32 * cos(ang) - 0.06, 1.32 * cos(ang) + 0.06,
                           9.52, 9.72, 1.32 * sin(ang) - 0.06, 1.32 * sin(ang) + 0.06)
    # Twin heavy circular millstone drums (stenen) + wooden tun casings & grain hoppers on grinding floor!
    for sx in (-1.85, 1.85):
        yield 'millstone', cylinder_y(0.78, 9.02, 9.62, x=sx, z=0.0, sections=16)
        yield 'board', cylinder_y(0.84, 9.62, 10.22, x=sx, z=0.0, sections=16)  # Wooden stone vat (kuip)
        yield 'oak', cylinder_y(0.10, 9.02, 11.45, x=sx, z=0.0, sections=10)    # Stone spindle


def _cap_tailpole_and_25m_sails():
    """Rotating boat-shaped thatched cap (kap), A-frame tailpole (staartwerk) & 25.2 m lattice sails!"""
    # 1. Rotating Boat-Shaped Thatched Cap (Kap, y = CAP_BASE_Y .. 19.6 m)
    # Curved elliptical thatched roof dome crowning the octagonal smock tower
    n_z = 18
    n_a = 18
    for j in range(n_z):
        t0, t1 = j / n_z, (j + 1) / n_z
        t = t0 + (t1 - t0) * _W  # 0 at front (-Z=-3.1), 1 at rear (+Z=+3.4)
        z_v = -3.1 + 6.5 * t
        # Boat-cap silhouette tapers gracefully toward front & rear peaks
        w_cap = 3.05 * np.sqrt(np.maximum(0.08, 1.0 - ((2.0 * t - 1.0) * 0.88) ** 2))
        h_cap = 3.25 * np.sqrt(np.maximum(0.12, 1.0 - ((2.0 * t - 1.0) * 0.82) ** 2))
        for i in range(n_a):
            ang = (i + _U) * pi / n_a
            rx = (w_cap - 0.22 + 0.22 * _V) * np.cos(ang)
            ry = CAP_BASE_Y + (h_cap - 0.22 + 0.22 * _V) * np.sin(ang)
            yield ('thatch' if (i + j) % 2 == 0 else 'thatchDark'), hex_solid(np.column_stack((rx, ry, z_v)))
    # Crisp Zaan-green & white painted ornamental front gable board (baard) on cap face z = -3.15
    yield 'zaanGreen', block(-1.85, 1.85, CAP_BASE_Y + 0.1, CAP_BASE_Y + 2.35, -3.22, -3.02)
    yield 'white', block(-1.95, 1.95, CAP_BASE_Y + 0.05, CAP_BASE_Y + 0.30, -3.28, -3.00)
    yield 'gold', block(-0.95, 0.95, CAP_BASE_Y + 0.32, CAP_BASE_Y + 0.82, -3.30, -3.20)  # Gilded 1664 date-board!

    # 2. Iconic Dutch External A-Frame Tailpole (Staartwerk) & Spoked Turning Wheel (Kruiwiel) at rear (+Z)!
    # Main tailbeam (staartbalk) plunging diagonally from rear cap (0, 17.6, 3.0) down to stage (0, 5.4, 7.6)
    tail = hex_solid(np.column_stack((
        -0.14 + 0.28 * _U,
        17.65 + (5.55 - 17.65) * _W + 0.26 * _V,
        2.95 + (7.65 - 2.95) * _W,
    )))
    yield 'white', tail
    # Cross-beams (korte & lange spruit) projecting horizontally through the cap + 4 diagonal braces!
    yield 'white', block(-4.4, 4.4, 16.9, 17.16, 2.55, 2.85)
    yield 'white', block(-3.8, 3.8, 17.5, 17.74, -1.2, -0.92)
    for sx in (-1, 1):
        # Upper & lower A-frame tailpole diagonal braces converging onto tailbeam bottom
        for x_top, z_top, y_top in ((sx * 4.2, 2.7, 17.0), (sx * 3.6, -1.0, 17.6)):
            br = hex_solid(np.column_stack((
                x_top * (1.0 - _W) + (-0.08 + 0.16 * _U),
                y_top + (6.1 - y_top) * _W + 0.16 * _V,
                z_top + (7.45 - z_top) * _W,
            )))
            yield 'white', br
    # Spoked wooden turning winch wheel (kruiwiel) hanging at the foot of the tailpole (y=6.1, z=7.75)
    for i in range(12):
        ang = (i + _U) * tau / 12.0
        rr = 0.72 + 0.10 * _V
        yield 'white', hex_solid(np.column_stack((
            rr * np.cos(ang),
            6.15 + rr * np.sin(ang),
            7.72 + 0.10 * _W,
        )))
    for k in range(6):
        ang = k * pi / 3.0
        yield 'oak', hex_solid(np.column_stack((
            (-0.78 + 1.56 * _U) * cos(ang) - (-0.04 + 0.08 * _V) * sin(ang),
            6.15 + (-0.78 + 1.56 * _U) * sin(ang) + (-0.04 + 0.08 * _V) * cos(ang),
            7.74 + 0.06 * _W,
        )))

    # 3. COLOSSAL 25.2-METRE LATTICE-FRAMED DUTCH WINDMILL SAILS (WIEKEN, centered at (0, 18.55, -3.75))!
    # Tilted slightly backward at 10 deg to clear the battered thatched smock tower!
    cx, cy, cz = 0.0, SHAFT_Y + 0.68, -3.78
    # Classic picturesque Dutch X-pose (resting/working 24 deg tilt so sails don't hit ground & look dynamic!)
    base_rot = np.deg2rad(26.0)
    # Cast-iron sail head canister (askop)
    yield 'iron', block(-0.42, 0.42, cy - 0.42, cy + 0.42, cz - 0.48, cz + 0.35)

    for arm_i in range(4):
        ang = base_rot + arm_i * pi / 2.0
        ca, sa = cos(ang), sin(ang)
        # Main oak sail stock (roede) running radially from hub (r=0) out to SAIL_RADIUS = 12.6 m!
        stock = hex_solid(np.column_stack((
            (SAIL_RADIUS * _U) * ca - (-0.11 + 0.22 * _V) * sa,
            cy + (SAIL_RADIUS * _U) * sa + (-0.11 + 0.22 * _V) * ca,
            cz - 0.10 + 0.20 * _W - 0.14 * (SAIL_RADIUS * _U) * sin(ang) * 0.0,
        )))
        # Apply subtle 9-deg upward windshaft tilt around X-axis so lower sails clear the stage!
        dy = stock.vertices[:, 1] - cy
        stock.vertices[:, 2] += 0.14 * dy
        yield 'sailStock', stock

        # 16 Transverse wooden sail lattice bars (heklatten) per arm (64 total!) + longitudinal uplongs!
        n_bars = 16
        for k in range(n_bars):
            rk = 2.2 + k * ((SAIL_RADIUS - 2.3) / (n_bars - 1))
            # Asymmetric trailing sail lattice (1.65 m trailing side, 0.32 m leading windboard)
            bar = hex_solid(np.column_stack((
                (rk - 0.045 + 0.09 * _U) * ca - (-0.32 + 1.98 * _V) * sa,
                cy + (rk - 0.045 + 0.09 * _U) * sa + (-0.32 + 1.98 * _V) * ca,
                cz - 0.04 + 0.08 * _W,
            )))
            bar.vertices[:, 2] += 0.14 * (bar.vertices[:, 1] - cy)
            yield 'white', bar

        # Three longitudinal wooden sail laths (zoomlatten) linking all 16 lattice bars!
        for off_w in (-0.30, 0.85, 1.62):
            lath = hex_solid(np.column_stack((
                (2.2 + (SAIL_RADIUS - 2.3) * _U) * ca - (off_w - 0.035 + 0.07 * _V) * sa,
                cy + (2.2 + (SAIL_RADIUS - 2.3) * _U) * sa + (off_w - 0.035 + 0.07 * _V) * ca,
                cz - 0.035 + 0.07 * _W,
            )))
            lath.vertices[:, 2] += 0.14 * (lath.vertices[:, 1] - cy)
            yield 'white', lath

        # Half-reefed traditional russet-red Dutch linen sailcloth draped along the outer 65% of each sail!
        cloth = hex_solid(np.column_stack((
            (3.2 + (SAIL_RADIUS - 3.3) * _U) * ca - (0.08 + 1.15 * _V) * sa,
            cy + (3.2 + (SAIL_RADIUS - 3.3) * _U) * sa + (0.08 + 1.15 * _V) * ca,
            cz - 0.08 + 0.05 * _W,
        )))
        cloth.vertices[:, 2] += 0.14 * (cloth.vertices[:, 1] - cy)
        yield 'sail', cloth


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Zaanse Schans Windmill."""
    yield from _canal_barn_and_stelling()
    yield from _octagonal_smock_tower_and_machinery()
    yield from _cap_tailpole_and_25m_sails()
