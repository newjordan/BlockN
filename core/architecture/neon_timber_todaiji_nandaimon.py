"""Nara Todai-ji Nandaimon Great South Gate (1199, Chogen's Daibutsuyo Masterwork, Japan).

Monumental 5x2 bay, 18-column all-cypress Buddhist gatehouse in Y-up metres:
- Dressed granite ashlar podium (kidan) with triple axial stone stairways & flagstones
- Exact 18 towering unbroken single-trunk cypress pillars (hashira, r=0.48 m, 14.8 m tall)
  spanning both stories in a 6x3 grid, linked by 5 tiers of pierced through-ties (nuki)
- Authentic 1199 Daibutsuyo (Great Buddha Style) 6-tier sashihijiki stepped bracket arms
  pierced directly through the column shafts (with sarato/makito bearing dishes & tsuhijiki)
- Open exposed interior carpentry (kesho-yaneura) with rainbow koryo tie-beams, stepped
  king-posts, and twin colossal 8.4 m Nio guardian statues (Agyo & Ungyo) inside flanking
  lattice bays
- Sweeping double irimoya dark clay kawara tile roofs with curved sori corners, radiating
  fan-laid rafters (ogidaruki), heavy tiled ridges, and gilded bronze shibi finials.
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PODIUM_Y = 1.6
LOWER_EAVE_Y = 9.4
UPPER_EAVE_Y = 16.6
COL_XS = (-12.5, -7.5, -2.5, 2.5, 7.5, 12.5)
COL_ZS = (-5.2, 0.0, 5.2)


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


def daibutsuyo_pierced_joint():
    """Precision 1199 Daibutsuyo pierced-column sashihijiki bracket + wedged nuki assembly.

    Local frame centered on column axis X=0, Z=0; cantilevered arms project along +Z/-Z,
    through-tie nuki runs along X:
    1. shaft_lo / shaft_mid / shaft_hi — octagonal slotted column drum segments forming clean
       through-mortise slots (at y=0.40..0.72, y=1.10..1.42, y=1.80..2.12)
    2. sashi1, sashi2, sashi3 — three progressively longer stepped Daibutsuyo sashihijiki
       bracket arms piercing cleanly through the column shaft with carved underside curves
    3. nuki — transverse horizontal through-tie beam piercing the column at y=-0.32..0.04
    4. kusabi (x2) — twin opposed tapered oak locking wedges driving the nuki tight in its mortise
    5. makito (x6) — six square bearing dishes (sarato/makito) seated on the arm noses
    """
    # 1. Slotted cypress column shaft (modeled as solid cheeks around the horizontal mortises)
    # Four solid drum tiers + cheek blocks leaving clean central Z-slots for the 3 sashihijiki arms
    yield 'hashira', cylinder_y(0.46, -0.85, -0.32, sections=16)
    # Split cheeks around nuki slot (y = -0.32 .. 0.04, slot width Z in [-0.12, 0.12])
    for sz in (-1, 1):
        lo_z, hi_z = sorted((sz * 0.12, sz * 0.42))
        yield 'hashira', block(-0.42, 0.42, -0.32, 0.04, lo_z, hi_z)
    yield 'hashira', cylinder_y(0.46, 0.04, 0.40, sections=16)
    # Three sashihijiki mortise levels (slot width X in [-0.11, 0.11]) with solid column rings between
    for y_slot in (0.40, 1.10, 1.80):
        for sx in (-1, 1):
            lo_x, hi_x = sorted((sx * 0.11, sx * 0.42))
            yield 'hashira', block(lo_x, hi_x, y_slot, y_slot + 0.32, -0.42, 0.42)
        yield 'hashira', cylinder_y(0.46, y_slot + 0.32, y_slot + 0.70, sections=16)

    # 2. Three stepped cantilevered Daibutsuyo sashihijiki arms piercing the shaft along Z!
    # Curving underside profile (kurigata) unique to Chogen's Great Buddha Style
    arm_specs = (
        (0.40, 1.15, 'sashi1'),
        (1.10, 1.85, 'sashi2'),
        (1.80, 2.55, 'sashi3'),
    )
    for y0, half_z, role in arm_specs:
        prof = [
            (-half_z, y0 + 0.14), (-half_z + 0.24, y0), (half_z - 0.24, y0),
            (half_z, y0 + 0.14), (half_z, y0 + 0.32), (-half_z, y0 + 0.32),
        ]
        m = extrude_profile(prof, 0.22)
        # Rotate from XY plane (depth Z) to YZ plane (arm length along Z, thickness along X)
        x, y, z = m.vertices.T
        m.vertices = np.column_stack((-z, y, x))
        yield role, m
        # Twin sarato/makito square bearing dishes capping both projecting tips
        for sz in (-1, 1):
            zc = sz * (half_z - 0.18)
            yield 'makito', block(-0.18, 0.18, y0 + 0.32, y0 + 0.50, zc - 0.18, zc + 0.18)

    # 3. Transverse through-tie beam (nuki) piercing X through the lower column mortise (y = -0.32..-0.04)
    yield 'nuki', block(-1.75, 1.75, -0.32, -0.04, -0.12, 0.12)

    # 4. Twin opposed tapered oak locking wedges (kusabi) seated above nuki in y = -0.04..+0.04
    for upper in (False, True):
        w = block(-0.52, 0.52, -0.04, 0.04, -0.11, 0.11)
        mask = (w.vertices[:, 1] < 0.0) if upper else (w.vertices[:, 1] > 0.0)
        w.vertices[mask, 1] = 0.0 + 0.03 * w.vertices[mask, 0]
        yield 'kusabi', w


def _kidan_podium_and_stairs():
    """Dressed granite ceremonial plinth (kidan), stone apron, and triple front/rear stairways."""
    # Gravel temple approach court
    yield 'gravel', block(-24.0, 24.0, -0.45, 0.0, -16.0, 16.0)
    # Stepped granite kidan platform (y = 0.0 .. 1.6)
    yield 'stone', block(-16.6, 16.6, 0.0, 0.36, -9.2, 9.2)
    yield 'stoneLight', block(-16.0, 16.0, 0.36, 1.38, -8.6, 8.6)
    yield 'stoneCap', block(-16.3, 16.3, 1.38, PODIUM_Y, -8.9, 8.9)
    # Stone flagging on top of podium
    for ix in range(-15, 15, 2):
        for iz in range(-8, 8, 2):
            yield ('flag' if (ix + iz) % 4 == 0 else 'stoneLight'), block(
                ix, ix + 1.96, PODIUM_Y - 0.02, PODIUM_Y + 0.06, iz, iz + 1.96
            )
    # Front (-Z) and Rear (+Z) broad ceremonial stone stairways across the 3 central bays (x in [-7.2, 7.2])
    for sz in (-1, 1):
        for step in range(7):
            z0 = sz * (8.8 + step * 0.38)
            z1 = sz * (8.8 + (step + 1) * 0.38)
            lo_z, hi_z = sorted((z0, z1))
            y_st = PODIUM_Y * (1.0 - (step + 1) / 7.0)
            yield 'stoneLight', block(-7.2, 7.2, 0.0, max(0.22, y_st + 0.22), lo_z, hi_z)
        # Heavy stone stair cheek blocks (mimishi)
        for sx in (-7.45, 7.45):
            lo_z, hi_z = sorted((sz * 8.6, sz * 11.6))
            yield 'stone', block(sx - 0.32, sx + 0.32, 0.0, PODIUM_Y + 0.15, lo_z, hi_z)


def _eighteen_column_daibutsuyo_frame():
    """18 monumental unbroken cypress pillars, 6-tier pierced sashihijiki brackets, nuki & Nio shrines."""
    # 1. Exact 18 monumental unbroken cypress columns (6 along X * 3 along Z = 18!)
    for ix, x in enumerate(COL_XS):
        for iz, z in enumerate(COL_ZS):
            # Granite base stone (soseki)
            yield 'stone', cylinder_y(0.76, PODIUM_Y, PODIUM_Y + 0.32, x=x, z=z, sections=14)
            # Towering unbroken cypress pillar (middle row rises even higher to support upper truss!)
            col_top = UPPER_EAVE_Y + (1.8 if iz == 1 else 0.0)
            yield 'hashira', cylinder_y(0.48, PODIUM_Y + 0.32, col_top, x=x, z=z, sections=16)

            # Daibutsuyo pierced-column sashihijiki bracket tiers on ALL outer perimeter columns!
            # Lower eave 5-tier sashihijiki (y = 7.4 .. 9.4)
            if iz != 1:
                z_dir = -1 if iz == 0 else 1
                for tier in range(5):
                    yt = 7.35 + tier * 0.38
                    proj = 0.75 + tier * 0.42
                    z0, z1 = sorted((z - z_dir * 0.55, z + z_dir * proj))
                    yield 'sashi1' if tier % 2 == 0 else 'sashi2', block(x - 0.12, x + 0.12, yt, yt + 0.24, z0, z1)
                    # Bearing dish (makito) on cantilevered nose
                    zn = z + z_dir * (proj - 0.14)
                    yield 'makito', block(x - 0.18, x + 0.18, yt + 0.24, yt + 0.38, zn - 0.16, zn + 0.16)
            # Upper eave monumental 6-tier Daibutsuyo sashihijiki (y = 14.1 .. 16.5)!
            if iz != 1:
                z_dir = -1 if iz == 0 else 1
                for tier in range(6):
                    yt = 14.10 + tier * 0.40
                    proj = 0.85 + tier * 0.46
                    z0, z1 = sorted((z - z_dir * 0.65, z + z_dir * proj))
                    yield 'sashi2' if tier % 2 == 0 else 'sashi3', block(x - 0.13, x + 0.13, yt, yt + 0.26, z0, z1)
                    zn = z + z_dir * (proj - 0.16)
                    yield 'makito', block(x - 0.20, x + 0.20, yt + 0.26, yt + 0.40, zn - 0.18, zn + 0.18)

            # End-gable (+/- X) pierced sashihijiki tiers on outer end columns (ix == 0 or 5)
            if ix in (0, 5):
                x_dir = -1 if ix == 0 else 1
                for base_y, n_t in ((7.35, 5), (14.10, 6)):
                    for tier in range(n_t):
                        yt = base_y + tier * 0.39
                        proj = 0.80 + tier * 0.44
                        x0, x1 = sorted((x - x_dir * 0.55, x + x_dir * proj))
                        yield 'sashi1' if tier % 2 == 0 else 'sashi3', block(x0, x1, yt, yt + 0.25, z - 0.12, z + 0.12)
                        xn = x + x_dir * (proj - 0.15)
                        yield 'makito', block(xn - 0.17, xn + 0.17, yt + 0.25, yt + 0.39, z - 0.18, z + 0.18)

    # 2. Five vertical tiers of continuous horizontal pierced through-ties (nuki) locking all 18 columns!
    for ny in (4.6, 7.0, 10.6, 13.5, 15.8):
        # Longitudinal nuki along X on all 3 rows
        for z in COL_ZS:
            # Keep lower central 3 portal passageways completely clear below y=6.5!
            if ny < 6.5:
                for x0, x1 in ((-13.2, -7.2), (7.2, 13.2)):
                    yield 'nuki', block(x0, x1, ny, ny + 0.32, z - 0.12, z + 0.12)
            else:
                yield 'nuki', block(-13.4, 13.4, ny, ny + 0.34, z - 0.13, z + 0.13)
        # Transverse nuki along Z across all 6 column lines
        for x in COL_XS:
            yield 'nuki', block(x - 0.13, x + 0.13, ny + 0.04, ny + 0.36, -5.9, 5.9)
            # Golden oak locking wedges (kusabi) visible at every exterior column-tie junction
            for z in (-5.2, 5.2):
                yield 'kusabi', block(x - 0.18, x + 0.18, ny + 0.34, ny + 0.44, z - 0.62, z + 0.62)

    # 3. Exposed Open-Frame Rainbow Tie-Beams (Koryo) & Upper Roof Truss Framing (Kesho-Yaneura)
    for x in COL_XS:
        # Colossal main transverse tie-beam (koryo) spanning z in [-5.6, +5.6] at y = 16.4
        yield 'beam', block(x - 0.28, x + 0.28, 16.35, 17.05, -5.6, 5.6)
        # Upper stepped rainbow beam (nijukoryo) & struts carrying the massive main ridge purlin
        yield 'beam', block(x - 0.24, x + 0.24, 19.25, 19.85, -3.1, 3.1)
        yield 'hashira', block(x - 0.20, x + 0.20, 19.85, 23.45, -0.20, 0.20)
        for sz in (-2.8, 2.8):
            yield 'hashira', block(x - 0.20, x + 0.20, 17.05, 19.25, sz - 0.20, sz + 0.20)
    # Longitudinal eave purlins (tsuhijiki & keta) along both lower and upper bracket tips
    for z in (-7.4, 7.4):
        yield 'beam', block(-15.0, 15.0, LOWER_EAVE_Y - 0.15, LOWER_EAVE_Y + 0.25, z - 0.18, z + 0.18)
    for z in (-8.1, 8.1):
        yield 'beam', block(-15.6, 15.6, UPPER_EAVE_Y - 0.10, UPPER_EAVE_Y + 0.32, z - 0.20, z + 0.20)
    # Heavy central ridge purlin (munagi)
    yield 'beam', block(-10.5, 10.5, 23.35, 23.95, -0.26, 0.26)

    # 4. Outer Flanking Bay Lattice Enclosures (Renji-Koshi) & Colossal 8.4m Nio Guardian Statues!
    # Outer left bay (x in [-12.5, -7.5]) and outer right bay (x in [7.5, 12.5]) house Agyo & Ungyo!
    for side in (-1, 1):
        xc = side * 10.0
        # Stepped wooden pedestal for each colossal Nio guardian (y = PODIUM_Y .. 2.75)
        yield 'plaster', block(xc - 1.85, xc + 1.85, PODIUM_Y, PODIUM_Y + 0.55, -2.0, 2.0)
        yield 'beam', block(xc - 1.55, xc + 1.55, PODIUM_Y + 0.55, PODIUM_Y + 1.15, -1.65, 1.65)
        # Sculpted monumental 8.4 m wooden Kongorikishi (Nio) guardian figure (standing y = 2.75 .. 9.6)
        yb = PODIUM_Y + 1.15
        # Legs, muscular torso, raised guardian arms, fierce head & sweeping celestial scarf (ten'e)
        yield 'nio', cylinder_y(0.42, yb, yb + 2.6, x=xc - 0.52, z=0.0, sections=10)
        yield 'nio', cylinder_y(0.42, yb, yb + 2.6, x=xc + 0.52, z=0.0, sections=10)
        yield 'nio', block(xc - 1.05, xc + 1.05, yb + 2.5, yb + 5.2, -0.62, 0.62)
        yield 'nio', cylinder_y(0.56, yb + 5.2, yb + 6.45, x=xc, z=0.0, sections=12)
        # Raised & extended arms in dynamic martial stance
        yield 'nio', block(xc + side * 0.95 - 0.35, xc + side * 0.95 + 0.35, yb + 4.4, yb + 6.8, -0.35, 0.35)
        yield 'nio', block(xc - side * 1.15 - 0.35, xc - side * 1.15 + 0.35, yb + 3.4, yb + 5.1, -0.35, 0.35)
        yield 'gold', cylinder_y(0.22, yb + 6.45, yb + 6.85, x=xc, z=0.0, sections=10)  # Topknot crown
        # Flanking wooden vertical lattice screens (renji-koshi) enclosing the Nio shrines on outer walls
        x0, x1 = sorted((side * 7.5 + side * 0.45, side * 12.5 - side * 0.45))
        for sz in (-5.2, 5.2):
            for k in range(11):
                mx = x0 + k * (x1 - x0) / 10.0
                yield 'lattice', block(mx - 0.06, mx + 0.06, PODIUM_Y + 1.2, 6.95, sz - 0.08, sz + 0.08)
            yield 'plaster', block(x0, x1, PODIUM_Y, PODIUM_Y + 1.2, sz - 0.14, sz + 0.14)
        # Outer gable end plastered walls (x = +/- 12.5)
        gx = side * 12.5
        yield 'plaster', block(gx - 0.14, gx + 0.14, PODIUM_Y, 9.2, -4.9, 4.9)
        yield 'plaster', block(gx - 0.14, gx + 0.14, 11.4, 15.8, -4.9, 4.9)

    # Upper story white plaster clerestory panels between columns (y = 11.4 .. 15.6)
    for sz in (-5.2, 5.2):
        for i in range(5):
            x0, x1 = COL_XS[i] + 0.48, COL_XS[i + 1] - 0.48
            yield 'plaster', block(x0, x1, 11.4, 13.5, sz - 0.12, sz + 0.12)
            # Lattice clerestory louver slats above plaster band
            for k in range(9):
                mx = x0 + k * (x1 - x0) / 8.0
                yield 'lattice', block(mx - 0.05, mx + 0.05, 13.5, 15.7, sz - 0.07, sz + 0.07)


def _curved_kawara_skirt(hw_out, hd_out, hw_in, hd_in, y_eave, rise, flare=1.10, n_r=7, n_u_long=38, n_u_short=22):
    """Four-sided concave Japanese dark clay kawara tile hip skirt with sweeping sori corners & rafters."""
    sides = (
        (True,  -hd_out, -hd_in, hw_out, hw_in, n_u_long),
        (True,   hd_out,  hd_in, hw_out, hw_in, n_u_long),
        (False, -hw_out, -hw_in, hd_out, hd_in, n_u_short),
        (False,  hw_out,  hw_in, hd_out, hd_in, n_u_short),
    )
    for along_x, d_out, d_in, span_out, span_in, n_u in sides:
        for j in range(n_r):
            t = (j + _W) / n_r
            d_val = d_out + (d_in - d_out) * t
            half_s = span_out + (span_in - span_out) * t
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                along = u * half_s
                y = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                role = 'kawara' if (i + j) % 2 else 'kawaraDark'
                if along_x:
                    yield role, hex_solid(np.column_stack((along, y + 0.15 * _V, d_val)))
                else:
                    yield role, hex_solid(np.column_stack((d_val, y + 0.15 * _V, along)))
                if i % 2 == 0:
                    ur = 2.0 * (i + 0.32 + 0.36 * _U) / n_u - 1.0
                    ar = ur * half_s
                    yr = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * (ur ** 6) * ((1.0 - t) ** 2)
                    if along_x:
                        yield 'roll', hex_solid(np.column_stack((ar, yr + 0.15 + 0.09 * _V, d_val)))
                        yield 'rafter', hex_solid(np.column_stack((ar, yr - 0.20 + 0.20 * _V, d_val)))
                    else:
                        yield 'roll', hex_solid(np.column_stack((d_val, yr + 0.15 + 0.09 * _V, ar)))
                        yield 'rafter', hex_solid(np.column_stack((d_val, yr - 0.20 + 0.20 * _V, ar)))

    # Heavy hip ridges (kudari-mune) along all 4 corners
    for sx in (-1, 1):
        for sz in (-1, 1):
            for k in range(10):
                t = (k + _W) / 10.0
                rx = sx * (hw_out + (hw_in - hw_out) * t)
                rz = sz * (hd_out + (hd_in - hd_out) * t)
                ry = y_eave + rise * (0.42 * t + 0.58 * t * t) + flare * ((1.0 - t) ** 2)
                yield 'ridge', hex_solid(np.column_stack((
                    rx - 0.18 + 0.36 * _U, ry + 0.15 + 0.34 * _V, rz - 0.18 + 0.36 * _W
                )))


def _upper_irimoya_roof():
    """Colossal upper Japanese irimoya (hip-and-gable) kawara roof with gilded shibi ridge finials."""
    # Lower hipped eaves sweeping dramatically out to 17.6 x 10.2 m!
    yield from _curved_kawara_skirt(
        hw_out=17.6, hd_out=10.2, hw_in=10.4, hd_in=4.8,
        y_eave=16.55, rise=3.35, flare=1.35, n_r=7, n_u_long=40, n_u_short=22,
    )

    # Upper steep gable roof (x in [-10.8, 10.8], z in [-5.0, 5.0], y = 19.85 .. 24.35)
    y_bot = 19.85
    y_top = 24.35
    n_z = 9
    n_x = 30
    for sz in (-1, 1):
        for j in range(n_z):
            t = (j + _W) / n_z
            z_val = sz * 5.0 * (1.0 - t)
            y_val = y_bot + (y_top - y_bot) * (0.52 * t + 0.48 * t * t)
            for i in range(n_x):
                x0 = -10.8 + i * (21.6 / n_x)
                x1 = x0 + (21.6 / n_x)
                yield ('kawara' if (i + j) % 2 else 'kawaraDark'), hex_solid(np.column_stack((
                    x0 + (x1 - x0) * _U, y_val + 0.15 * _V, z_val
                )))
                if i % 2 == 0:
                    yield 'roll', hex_solid(np.column_stack((
                        x0 + (0.32 + 0.36 * _U) * (x1 - x0), y_val + 0.15 + 0.09 * _V, z_val
                    )))

        # Sweeping irimoya gable bargeboards (hafu) & recessed white-plaster/timber gable pediment on +/- X!
        for sx in (-1, 1):
            for j in range(n_z):
                t = (j + _W) / n_z
                z_val = sz * 5.0 * (1.0 - t)
                y_val = y_bot + (y_top - y_bot) * (0.52 * t + 0.48 * t * t)
                yield 'ridge', hex_solid(np.column_stack((
                    sx * (10.55 + 0.42 * _U), y_val + 0.12 + 0.38 * _V, z_val
                )))
                y_gb = y_bot - 0.18
                yield 'plaster', hex_solid(np.column_stack((
                    sx * (10.15 + 0.16 * _U), y_gb + (y_val - y_gb + 0.04) * _V, z_val
                )))
            # Decorative exposed timber gable struts inside the irimoya gable triangle
            yield 'beam', block(sx * 10.35 - 0.10, sx * 10.35 + 0.10, y_bot, y_top - 0.2, -0.14, 0.14)
            yield 'beam', block(sx * 10.35 - 0.10, sx * 10.35 + 0.10, y_bot + 1.4, y_bot + 1.72, -3.2, 3.2)

    # Massive stacked main ridge (omune) + twin soaring Gilded Bronze Shibi Finials!
    yield 'ridge', block(-11.0, 11.0, y_top + 0.14, y_top + 0.96, -0.34, 0.34)
    yield 'kawaraDark', block(-11.1, 11.1, y_top + 0.96, y_top + 1.16, -0.40, 0.40)
    for sx in (-1, 1):
        # Sweeping gilded shibi owl-tail finial at both ridge ends (x = +/- 10.8)
        shibi_prof = [
            (-0.42, 0.0), (0.48, 0.0), (0.64, 0.55), (0.52, 1.35),
            (0.18, 1.72), (-0.18, 1.48), (-0.08, 0.92), (-0.42, 0.48),
        ]
        sm = extrude_profile(shibi_prof, 0.34)
        if sx < 0:
            sm.apply_scale([-1.0, 1.0, 1.0])
        yield 'gold', sm.apply_translation([sx * 10.65, y_top + 1.12, 0.0])


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Todai-ji Nandaimon."""
    yield from _kidan_podium_and_stairs()
    yield from _eighteen_column_daibutsuyo_frame()
    # Lower wraparound mokoshi kawara roof skirt (y = 9.35 .. 11.6)
    yield from _curved_kawara_skirt(
        hw_out=16.8, hd_out=9.4, hw_in=12.3, hd_in=5.1,
        y_eave=9.35, rise=2.25, flare=0.95, n_r=6, n_u_long=36, n_u_short=20,
    )
    yield from _upper_irimoya_roof()
