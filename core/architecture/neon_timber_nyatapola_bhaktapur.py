"""Nepal Bhaktapur Nyatapola 5-Tier Himalayan Pagoda Temple (1702, Kathmandu Valley — 31 m tall).

Tallest surviving timber-and-brick Newari pagoda in the Himalayas in Y-up metres:
- Monumental 5-tier stepped terracotta brick pyramid plinth (pindi, y = 0 .. 11.0 m)
  ascended by a central ceremonial stone stairway flanked by 5 pairs of colossal guardian
  statues (wrestlers, elephants, lions, griffins & goddesses)
- Ground-floor wraparound carved sal-wood colonnade (dalan) with ornate carved torana portal
- Five cascading steeply-pitched terracotta-tile (jhingati) pagoda roofs propped by dense
  arrays of 45-deg angled carved sal-wood tundal roof struts projecting from seismic
  timber wall-bands (nidal)
- Intricate carved wooden triple-bay Newari lattice windows (sanjhya), gilded corner bells,
  cascading ceremonial gilded banner (pataka), and crowning gilded gajur finial (y = 31.4 m).
"""
from math import cos, pi, sin
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PLINTH_TOP = 11.0
PLINTH_TIERS = (
    (13.6, 0.0, 2.2),
    (11.5, 2.2, 4.4),
    ( 9.6, 4.4, 6.6),
    ( 7.9, 6.6, 8.8),
    ( 6.4, 8.8, 11.0),
)
# 5 pagoda roof stories: (y_wall_lo, y_eave, wall_hw, roof_out_hw, roof_rise)
PAGODA_TIERS = (
    (11.0, 14.3, 4.85, 7.65, 2.55),
    (16.6, 18.7, 3.85, 6.45, 2.25),
    (20.7, 22.5, 3.05, 5.25, 2.00),
    (24.3, 25.8, 2.35, 4.15, 1.75),
    (27.3, 28.4, 1.65, 3.05, 2.15),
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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def newari_tundal_strut_joint():
    """Precision Bhaktapur Newari seismic wall-band (nidal) + angled tundal roof strut + eave purlin.

    Local frame: wall runs along X at Z=0, eave projects outward along +Z, Y is up:
    1. nidal  — horizontal sal-wood seismic wall-plate beam along X (y=[0.0, 0.34], z=[-0.18, 0.18])
                with recessed lower corbel pocket & top floor-joist notch
    2. dhalin — transverse interior floor-joist beam along Z (z=[-1.45, 0.25], y=[0.24, 0.54])
                interlocking over nidal and pinned by twin vertical chuku wedges!
    3. tundal — 45-deg angled carved sal-wood roof strut rising from lower wall pocket (z=0.18, y=0.08)
                outward to support the overhanging eave purlin (z=1.55, y=1.45)!
    4. purlin — horizontal overhanging eave purlin (nas) seated cleanly in tundal top birdsmouth cradle
    5. rafter — sloping sal-wood roof rafter riding over nidal & purlin out to the eave overhang
    6. chuku (x2) — twin traditional Newari tapered wooden seismic pins locking dhalin & nidal!
    """
    # 1. Horizontal seismic wall-band beam (nidal) along X with top notch for dhalin at x=[-0.12, 0.12]
    nidal_prof = [
        (-1.45, 0.0), (1.45, 0.0), (1.45, 0.34), (0.12, 0.34),
        (0.12, 0.24), (-0.12, 0.24), (-0.12, 0.34), (-1.45, 0.34),
    ]
    yield 'nidal', extrude_profile(nidal_prof, 0.36)

    # 2. Transverse floor joist (dhalin) along Z locked into nidal top notch y=[0.24, 0.54]
    yield 'dhalin', block(-0.12, 0.12, 0.24, 0.54, -1.45, 0.26)

    # 3. 45-deg angled carved Newari tundal strut in YZ plane (x in [-0.11, 0.11])
    # Base heel seats flush against nidal front face z=0.18, top cradle holds purlin at z=[1.32, 1.62], y=1.34
    tundal_prof = [
        (0.18, 0.04), (0.48, 0.04), (1.62, 1.18), (1.62, 1.44),
        (1.32, 1.44), (1.32, 1.34), (0.18, 0.34),
    ]
    tun = extrude_profile(tundal_prof, 0.22)
    vx, vy, vz = tun.vertices.T
    tun.vertices = np.column_stack((-vz, vy, vx))
    yield 'tundal', tun

    # 4. Horizontal overhanging eave purlin (nas) along X seated into tundal cradle (z=[1.32, 1.62], y=[1.34, 1.62])
    yield 'purlin', block(-1.45, 1.45, 1.34, 1.62, 1.32, 1.62)

    # 5. Sloping sal-wood roof rafter descending from (z=-0.55, y=2.55) across purlin top (z=1.47, y=1.62) to eave
    slope = (1.62 - 2.55) / (1.47 - (-0.55))  # ~ -0.460
    raf_prof = [
        (-0.55, 2.55), (2.05, 2.55 + slope * (2.05 + 0.55)),
        (2.05, 2.75 + slope * (2.05 + 0.55)), (-0.55, 2.75),
    ]
    raf = extrude_profile(raf_prof, 0.16)
    vx, vy, vz = raf.vertices.T
    raf.vertices = np.column_stack((-vz, vy, vx))
    yield 'rafter', raf

    # 6. Twin Newari seismic wooden wedges (chuku) straddling nidal through dhalin (z = -0.24, +0.22)
    yield 'gold', block(-0.05, 0.05, 0.14, 0.64, -0.26, -0.18)
    yield 'gold', block(-0.05, 0.05, 0.14, 0.64,  0.18,  0.26)


def _five_tier_pyramid_plinth_and_guardians():
    """Five-tier stepped terracotta brick pyramid plinth (pindi), central stair & 10 guardian statues."""
    # Taumadhi Square brick courtyard apron
    yield 'plaza', block(-20.0, 20.0, -0.45, 0.0, -20.0, 20.0)

    # 5 stepped terracotta brick terraces (y = 0.0 .. 11.0 m)
    for t_i, (hw, y0, y1) in enumerate(PLINTH_TIERS):
        yield ('brick' if t_i % 2 == 0 else 'brickDark'), block(-hw, hw, y0, y1 - 0.22, -hw, hw)
        # Molded stepped stone/brick terrace coping ledge
        yield 'stone', block(-hw - 0.18, hw + 0.18, y1 - 0.22, y1, -hw - 0.18, hw + 0.18)

        # Central ceremonial South (-Z) stone stair flight climbing this terrace!
        hw_next = PLINTH_TIERS[t_i + 1][0] if t_i < 4 else 4.9
        n_st = 7
        for k in range(n_st):
            z0 = -hw - 0.1 + k * ((hw - hw_next + 0.1) / n_st)
            z1 = z0 + ((hw - hw_next + 0.1) / n_st)
            sy = y0 + (k + 1) * ((y1 - y0) / n_st)
            yield 'stoneLight', block(-1.75, 1.75, y0, sy, z0, z1)
        # Twin stepped masonry stair cheek walls
        for sx in (-1.95, 1.95):
            yield 'brickDark', block(sx - 0.22, sx + 0.22, y0, y1 + 0.35, -hw - 0.15, -hw_next)

        # FIVE PAIRS OF COLOSSAL GUARDIAN STATUES (10 total!) flanking the ceremonial stair on each tier!
        # Tier 0: Wrestlers Jaya & Phatta; 1: Elephants; 2: Lions; 3: Griffins; 4: Goddesses!
        statue_role = ('guardianStone', 'guardianGrey', 'guardianOchre', 'guardianStone', 'guardianGold')[t_i]
        for sx in (-1, 1):
            gx = sx * 2.95
            gz = -hw + 0.95
            # Carved stone pedestal + sculpted guardian figure (each 10x stronger than the tier below!)
            yield 'stone', block(gx - 0.62, gx + 0.62, y1, y1 + 0.42, gz - 0.62, gz + 0.62)
            yield statue_role, block(gx - 0.48, gx + 0.48, y1 + 0.42, y1 + 1.38, gz - 0.48, gz + 0.48)
            yield statue_role, cylinder_y(0.32, y1 + 1.38, y1 + 1.95, x=gx, z=gz, sections=10)
            yield 'gold', cylinder_y(0.14, y1 + 1.95, y1 + 2.22, x=gx, z=gz, sections=8)


def _pagoda_core_colonnade_and_roofs():
    """Ground colonnade, brick core walls, seismic timber bands, tundal struts & 5 terracotta roofs."""
    # 1. Ground-Floor Wraparound Carved Sal-Wood Colonnade (Dalan) around the top terrace (hw=5.75 m)!
    c_hw = 5.75
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        for cx in (-c_hw, -3.45, -1.15, 1.15, 3.45):
            yield 'stone', block(cx - 0.24, cx + 0.24, PLINTH_TOP, PLINTH_TOP + 0.22, -c_hw - 0.24, -c_hw + 0.24)
            col = block(cx - 0.15, cx + 0.15, PLINTH_TOP + 0.22, 14.15, -c_hw - 0.15, -c_hw + 0.15)
            yield 'nidal', rot_y(col, ang)
            # Carved winged capital bracket (meth) crowning each colonnade post
            cap = block(cx - 0.44, cx + 0.44, 13.75, 14.15, -c_hw - 0.18, -c_hw + 0.18)
            yield 'tundal', rot_y(cap, ang)
        # Continuous carved sal-wood colonnade architrave beam
        yield 'nidal', rot_y(block(-c_hw - 0.2, c_hw + 0.2, 14.10, 14.42, -c_hw - 0.18, -c_hw + 0.18), ang)

    # Interior Siddhi Lakshmi Gilded Shrine Altar inside Ground Sanctuary (y = PLINTH_TOP .. 14.2 m)
    yield 'stone', block(-2.2, 2.2, PLINTH_TOP, PLINTH_TOP + 0.55, -1.8, 2.2)
    yield 'gold', block(-1.35, 1.35, PLINTH_TOP + 0.55, PLINTH_TOP + 1.45, -0.6, 1.6)
    yield 'gold', cylinder_y(0.55, PLINTH_TOP + 1.45, PLINTH_TOP + 2.85, x=0.0, z=0.5, sections=12)
    # Ornate Carved Gilded Torana Tympanum Arch above the South Sanctuary Entrance!
    yield 'gold', block(-1.45, 1.45, 13.35, 14.10, -4.98, -4.78)

    # 2. All 5 Diminishing Brick-and-Timber Pagoda Stories + Angled Tundal Struts + Terracotta Roofs!
    for s_idx, (y_lo, y_eave, hw_w, hw_out, rise) in enumerate(PAGODA_TIERS):
        y_wall_top = y_eave + 0.65
        hw_next = PAGODA_TIERS[s_idx + 1][2] if s_idx < 4 else 0.42

        # Four dachi-appa red terracotta brick walls + horizontal seismic sal-wood ring bands (nidal)!
        for face_idx in range(4):
            ang = face_idx * pi / 2.0
            if s_idx == 0 and face_idx == 0:
                # Open central sanctuary doorway on South (-Z) front face
                yield 'brick', rot_y(block(-hw_w, -1.15, y_lo, y_wall_top, -hw_w, -hw_w + 0.42), ang)
                yield 'brick', rot_y(block(1.15, hw_w, y_lo, y_wall_top, -hw_w, -hw_w + 0.42), ang)
                yield 'brick', rot_y(block(-1.15, 1.15, y_lo + 2.45, y_wall_top, -hw_w, -hw_w + 0.42), ang)
            else:
                yield 'brick', rot_y(block(-hw_w, hw_w, y_lo, y_wall_top, -hw_w, -hw_w + 0.42), ang)
                # Ornate carved Newari triple-bay lattice window (sanjhya) on center of each upper wall face!
                if s_idx > 0:
                    ww = min(1.35, hw_w * 0.52)
                    yield 'nidal', rot_y(block(-ww, ww, y_lo + 0.35, y_eave - 0.25, -hw_w - 0.14, -hw_w + 0.04), ang)
                    for mx in (-ww * 0.45, 0.0, ww * 0.45):
                        yield 'tundal', rot_y(block(mx - 0.05, mx + 0.05, y_lo + 0.42, y_eave - 0.32, -hw_w - 0.18, -hw_w - 0.06), ang)

            # Seismic sal-wood horizontal wall-plate bands (nidal) ringing every story!
            yield 'nidal', rot_y(block(-hw_w - 0.08, hw_w + 0.08, y_lo, y_lo + 0.28, -hw_w - 0.08, -hw_w + 0.46), ang)
            yield 'nidal', rot_y(block(-hw_w - 0.08, hw_w + 0.08, y_eave - 0.32, y_eave, -hw_w - 0.08, -hw_w + 0.46), ang)

            # DENSE ARRAY OF 45-DEG ANGLED CARVED SAL-WOOD TUNDAL ROOF STRUTS propping the overhanging eaves!
            n_struts = max(3, 7 - s_idx)
            strut_xs = np.linspace(-hw_w * 0.86, hw_w * 0.86, n_struts)
            eave_proj = hw_out - hw_w - 0.35
            for sx in strut_xs:
                st = hex_solid(np.column_stack((
                    sx - 0.09 + 0.18 * _U,
                    (y_eave - 1.35) + 1.40 * _W + 0.18 * _V,
                    -hw_w - eave_proj * _W,
                )))
                yield 'tundal', rot_y(st, ang)

            # Corner diagonal flying-dragon corner strut projecting 45-deg to the roof corner!
            c_st = hex_solid(np.column_stack((
                hw_w + eave_proj * _W + (-0.09 + 0.18 * _U),
                (y_eave - 1.35) + 1.45 * _W + 0.20 * _V,
                -(hw_w + eave_proj * _W) + (-0.09 + 0.18 * _U),
            )))
            yield 'tundal', rot_y(c_st, ang)

            # Overhanging sal-wood eave purlin (nas) supported on the tundal strut heads
            yield 'purlin', rot_y(block(-hw_out + 0.25, hw_out - 0.25, y_eave - 0.12, y_eave + 0.14,
                                         -(hw_out - 0.12), -(hw_out - 0.35)), ang)

            # Steeply-Pitched Terracotta-Tile (Jhingati) Pagoda Roof Slope!
            n_r = 8 if s_idx == 4 else 7
            n_u = max(12, 26 - 3 * s_idx)
            for j in range(n_r):
                t = (j + _W) / n_r  # 0 at outer eave, 1 at inner upper wall
                d_val = -(hw_out - (hw_out - hw_next) * t)
                half_s = hw_out - (hw_out - hw_next) * t
                for i in range(n_u):
                    u = 2.0 * (i + _U) / n_u - 1.0
                    # Steep crisp Himalayan pagoda roof pitch with subtle corner upturn
                    y_r = y_eave + rise * (0.58 * t + 0.42 * t * t) + 0.34 * (u ** 6) * ((1.0 - t) ** 2)
                    role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                    yield role, rot_y(hex_solid(np.column_stack((u * half_s, y_r + 0.11 * _V, d_val))), ang)
                    if i % 2 == 0 and j < 2:
                        yield 'rafter', rot_y(hex_solid(np.column_stack((
                            u * half_s, y_r - 0.14 + 0.14 * _V, d_val
                        ))), ang)

            # Terracotta corner hip ridge & gilded corner eave bell!
            for k in range(6):
                t = (k + _W) / 6.0
                d_c = hw_out - (hw_out - hw_next) * t
                y_c = y_eave + rise * (0.58 * t + 0.42 * t * t) + 0.34 * ((1.0 - t) ** 2)
                yield 'ridge', rot_y(hex_solid(np.column_stack((
                    d_c - 0.12 + 0.24 * _U, y_c + 0.11 + 0.22 * _V, -d_c - 0.12 + 0.24 * _W
                ))), ang)
            yield 'gold', rot_y(cylinder_y(0.11, y_eave - 0.22, y_eave + 0.22, x=hw_out - 0.05, z=-(hw_out - 0.05), sections=8), ang)

        # Interior crossed sal-wood floor beams (dhalin) & floor deck inside the pagoda shaft (for section & interior!)
        if s_idx > 0:
            for k in range(-2, 3):
                off = k * (hw_w * 0.34)
                yield 'dhalin', block(-hw_w + 0.3, hw_w - 0.3, y_lo - 0.28, y_lo, off - 0.10, off + 0.10)
            yield 'board', block(-hw_w + 0.35, hw_w - 0.35, y_lo, y_lo + 0.12, -hw_w + 0.35, hw_w - 0.35)

    # 3. Crowning Gilded Copper Umbrella & Bell-Spire Finial (Gajur, y = 30.4 .. 32.8 m) + Ceremonial Banner (Pataka)!
    y_top = PAGODA_TIERS[-1][1] + PAGODA_TIERS[-1][4]
    yc = y_top - 0.10
    for rad, h in ((0.88, 0.36), (0.62, 0.34), (0.76, 0.42), (0.48, 0.42), (0.30, 0.44), (0.12, 0.65)):
        yield 'gold', cylinder_y(rad, yc, yc + h, sections=14)
        yc += h
    # Gleaming gilded ceremonial banner strip (pataka) cascading down the front (-Z) roof centerline!
    for s_idx, (_, y_eave, _, hw_out, rise) in enumerate(PAGODA_TIERS):
        hw_next = PAGODA_TIERS[s_idx + 1][2] if s_idx < 4 else 0.42
        banner = hex_solid(np.column_stack((
            -0.26 + 0.52 * _U,
            y_eave + 0.22 + rise * _W + 0.06 * _V,
            -(hw_out - (hw_out - hw_next) * _W),
        )))
        yield 'gold', banner


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Bhaktapur Nyatapola Pagoda."""
    yield from _five_tier_pyramid_plinth_and_guardians()
    yield from _pagoda_core_colonnade_and_roofs()
