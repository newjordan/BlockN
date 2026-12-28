"""Westminster Hall 20m Oak Hammerbeam Great Hall (London, 1393, Hugh Herland).

Monumental medieval English heavy oak roof carpentry in Y-up metres:
- Clear interior span of 20.8 m (x in [-10.4, +10.4]) across 12 bays (13 grand trusses)
- Authentic Hugh Herland hammerbeam trusses: stone corbels, wall-posts, curved wall-braces,
  cantilevered hammerbeams tipped with carved winged angels, vertical hammer-posts,
  great soaring two-centred oak arch ribs, collar beams, upper curved collar-braces,
  crown-posts, and open Perpendicular Gothic tracery struts in every spandrel
- Longitudinal curved wind-braces, double purlins, common rafters, lead standing-seam roof,
  and crowning octagonal oak smoke-lantern flèche louver with spirelet
- Coursed ashlar masonry side walls with stepped exterior buttresses, crenellated parapets,
  9-light Perpendicular Gothic traceried gable windows, twin northern entrance towers,
  and checkered medieval stone floor with raised royal dais.
"""
from math import cos, pi, sin, sqrt, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

HALF_SPAN = 10.4   # Clear interior half-span -> 20.8 m clear span
WALL_THICK = 1.25  # Heavy medieval ashlar wall thickness
EAVE_Y = 12.4      # Top of stone wall / wall-plate seat
RIDGE_Y = 26.2     # Principal roof ridge height
SLOPE = (RIDGE_Y - EAVE_Y) / HALF_SPAN  # Steep ~53 deg medieval pitch (~1.327)
BAY_Z = 5.0        # 12 bays * 5.0 m = 60.0 m hall length
TRUSS_ZS = tuple(range(-30, 31, 5))  # 13 grand hammerbeam trusses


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


def roof_y(abs_x):
    """Height of principal rafter soffit at horizontal distance abs_x from ridge."""
    return RIDGE_Y - SLOPE * abs_x


def _slope_beam(x0, x1, y_off, thick, z0, z1, side=1):
    """Raking timber following the principal roof slope from x0 to x1 on +X or -X side."""
    x = x0 + (x1 - x0) * _U
    y = roof_y(x) + y_off + thick * _V
    z = z0 + (z1 - z0) * _W
    m = hex_solid(np.column_stack((side * x, y, z)))
    return m


def _curved_rib(cx, cy, rx, ry, a0, a1, rad_thick, z_center, z_thick, segs=12, side=1):
    """Elliptical/circular arched oak rib built from radial-jointed watertight voussoir segments."""
    for i in range(segs):
        t0 = a0 + (a1 - a0) * i / segs
        t1 = a0 + (a1 - a0) * (i + 1) / segs
        ang = t0 + (t1 - t0) * _U
        rr_x = rx - rad_thick * _V
        rr_y = ry - rad_thick * _V
        x = side * (cx + rr_x * np.cos(ang))
        y = cy + rr_y * np.sin(ang)
        z = z_center + z_thick * (_W - 0.5)
        yield hex_solid(np.column_stack((x, y, z)))


def hammerbeam_junction():
    """Precision interlocking oak hammerbeam-to-hammerpost-to-arch-rib mortise & pegged joint.

    Local frame centered near the right-side (+X) hammerbeam nose at x=6.2, y=12.0, z=0:
    1. hammer     — horizontal projecting oak hammerbeam with upper & lower mortise housings
    2. hammerpost — vertical hammer-post with stepped bottom tenon seated inside hammerbeam
    3. wallbrace  — curved lower oak brace with tenon seated cleanly into underside of hammerbeam
    4. greatarch  — diagonal laminated segment of the Great Arch Rib notched around the junction
    5. peg (x4)   — four transverse oak draw-bore pegs locking the upper & lower tenons
    """
    # 1. Horizontal hammerbeam (x in [4.9, 8.2], y in [11.95, 12.60], z in [-0.30, 0.30])
    # Top mortise slot cut from x in [5.95, 6.45], y down to 12.35; bottom mortise from x in [6.35, 6.85], y up to 12.20
    hb_prof = [
        (4.90, 11.95), (6.35, 11.95), (6.35, 12.18), (6.85, 12.18), (6.85, 11.95),
        (8.20, 11.95), (8.20, 12.60), (6.45, 12.60), (6.45, 12.36), (5.95, 12.36),
        (5.95, 12.60), (4.90, 12.60),
    ]
    yield 'hammer', extrude_profile(hb_prof, 0.60)

    # 2. Vertical hammer-post (x in [5.88, 6.52], y in [12.36, 15.20]) with bottom tenon fitting x in [5.95, 6.45]
    hp_prof = [
        (5.95, 12.36), (6.45, 12.36), (6.45, 12.60), (6.52, 12.60),
        (6.52, 15.20), (5.88, 15.20), (5.88, 12.60), (5.95, 12.60),
    ]
    yield 'hammerpost', extrude_profile(hp_prof, 0.44)

    # 3. Curved lower brace rising from (7.85, 10.10) into underside mortise x in [6.35, 6.85], y=12.18
    br_prof = [
        (6.35, 12.18), (6.35, 11.95), (7.15, 11.35), (7.65, 10.45), (7.90, 9.95),
        (8.35, 10.15), (7.95, 10.95), (7.40, 11.65), (6.85, 11.95), (6.85, 12.18),
    ]
    yield 'wallbrace', extrude_profile(br_prof, 0.36)

    # 4. Great Curved Arch Rib twin laminated cheeks straddling the hammerbeam & hammer-post
    arch_prof = [
        (7.90, 10.55), (8.32, 10.85), (6.70, 13.10), (5.35, 14.75),
        (4.95, 14.42), (6.30, 12.78),
    ]
    for sz in (-0.38, 0.38):
        rib = extrude_profile(arch_prof, 0.16).apply_translation([0.0, 0.0, sz])
        yield 'greatarch', rib

    # 5. Four oak draw-bore pegs locking the hammer-post tenon (y=12.48) and brace tenon (y=12.06)
    for px, py in ((6.10, 12.48), (6.30, 12.48), (6.50, 12.06), (6.70, 12.06)):
        yield 'peg', block(px - 0.035, px + 0.035, py - 0.035, py + 0.035, -0.42, 0.42)


def _carved_angel(side, z):
    """Carved winged royal heraldic angel bearing a shield at the nose of each hammerbeam."""
    x_nose = side * 5.25
    # Body & outstretched swept oak wings
    yield 'angel', block(min(x_nose, x_nose + side * 0.85), max(x_nose, x_nose + side * 0.85),
                         12.04, 12.64, z - 0.30, z + 0.30)
    # Carved wings sweeping backward along the hammerbeam flanks
    for sz in (-1, 1):
        wing = hex_solid(np.column_stack((
            side * (5.35 + 1.35 * _U),
            12.22 + 0.48 * _U + 0.24 * _V,
            z + sz * (0.28 + 0.24 * _U + 0.10 * _W),
        )))
        yield 'angel', wing
    # Heraldic royal shield held beneath the angel's hands
    sh_x0, sh_x1 = sorted((side * 5.08, side * 5.36))
    yield 'shield', block(sh_x0, sh_x1, 11.42, 12.24, z - 0.34, z + 0.34)
    yield 'gold', block(sh_x0 - 0.02, sh_x1 + 0.02, 11.62, 12.08, z - 0.22, z + 0.22)


def _truss(z):
    """Single monumental Hugh Herland Westminster Hall oak hammerbeam truss at position z."""
    collar_y = 18.75
    collar_half_x = (RIDGE_Y - collar_y) / SLOPE  # ~5.61 m

    # Heavy horizontal collar beam spanning between the two hammer-posts & principal rafters
    yield 'collar', block(-collar_half_x - 0.1, collar_half_x + 0.1, collar_y, collar_y + 0.56, z - 0.26, z + 0.26)
    # Central crown-post (king-post) rising from collar beam to ridge
    yield 'crownpost', block(-0.26, 0.26, collar_y + 0.56, RIDGE_Y - 0.10, z - 0.24, z + 0.24)
    # Carved pendant boss at the center apex of the Great Arch Rib under the collar
    yield 'gold', block(-0.28, 0.28, collar_y - 0.52, collar_y, z - 0.28, z + 0.28)

    for s in (-1, 1):
        def sblock(a, b, y0, y1, d=0.52):
            lo, hi = sorted((s * a, s * b))
            return block(lo, hi, y0, y1, z - d / 2.0, z + d / 2.0)

        # 1. Stepped carved stone wall corbels (y = 6.2 .. 7.6)
        for j in range(4):
            yield 'corbel', sblock(10.42 - 0.20 * j, 10.50, 6.20 + 0.35 * j, 6.55 + 0.35 * j, 0.86)

        # 2. Vertical oak wall-post against inner ashlar wall (x in [9.85, 10.40], y in [7.60, 12.00])
        yield 'wallpost', sblock(9.85, 10.40, 7.60, 12.00, 0.54)

        # 3. Massive cantilevered horizontal hammerbeam (x in [5.25, 11.10], y in [12.00, 12.64])
        yield 'hammer', sblock(5.25, 11.10, 12.00, 12.64, 0.62)

        # 4. Carved winged royal angel & heraldic shield at projecting hammerbeam nose
        yield from _carved_angel(s, z)

        # 5. Vertical hammer-post rising from hammerbeam to collar beam & principal rafter (x=5.65..6.25)
        hp_top = roof_y(5.95)
        yield 'hammerpost', sblock(5.65, 6.25, 12.64, hp_top, 0.56)
        # Decorative carved oak collar bands on hammer-post
        for by in (13.2, 15.6, 17.8):
            yield 'gold', sblock(5.59, 6.31, by, by + 0.12, 0.64)

        # 6. Principal rafter running continuously from wall-plate (x=10.6) to ridge (x=0)
        yield 'principal', _slope_beam(0.0, 10.8, 0.0, 0.58, z - 0.28, z + 0.28, side=s)

        # 7. Curved lower wall-brace (quarter-arch from wall-post foot to hammerbeam soffit)
        for seg in _curved_rib(cx=6.20, cy=7.60, rx=3.65, ry=4.40, a0=0.0, a1=pi / 2.0,
                               rad_thick=0.46, z_center=z, z_thick=0.38, segs=10, side=s):
            yield 'wallbrace', seg

        # 8. THE GREAT CURVED ARCH RIB: monumental two-centred pointed arch spanning full 20.8 m!
        # Rises from inner wall-post foot (x=9.85, y=7.60) through hammer-post up to collar center (x=0, y=18.75)
        # Center of circular/elliptical arc at (-1.8, 7.6), rx = 11.65, ry = 11.15 -> reaches (0, 18.6)
        for seg in _curved_rib(cx=-1.60, cy=7.60, rx=11.45, ry=11.30, a0=0.0, a1=1.43,
                               rad_thick=0.52, z_center=z, z_thick=0.48, segs=16, side=s):
            yield 'greatarch', seg

        # 9. Curved upper collar-brace from hammer-post to center crown-post beneath collar
        for seg in _curved_rib(cx=0.26, cy=12.64, rx=5.40, ry=6.11, a0=0.0, a1=pi / 2.0,
                               rad_thick=0.40, z_center=z, z_thick=0.34, segs=10, side=s):
            yield 'upperbrace', seg

        # 10. Upper queen-struts & crown-post curved braces above the collar beam
        for qx in (1.6, 3.0, 4.3):
            y_hi = roof_y(qx) - 0.05
            if y_hi > collar_y + 0.9:
                yield 'tracery', sblock(qx - 0.08, qx + 0.08, collar_y + 0.56, y_hi, 0.22)
        # Upper arch braces from crown-post to principal rafters (flush to soffit)
        for seg in _curved_rib(cx=2.40, cy=19.31, rx=2.14, ry=3.70, a0=pi / 2.0, a1=pi,
                               rad_thick=0.28, z_center=z, z_thick=0.24, segs=6, side=s):
            yield 'upperbrace', seg

        # 11. Open Perpendicular Gothic tracery mullions filling the hammerbeam spandrel!
        # Between wall-post (9.85) and hammer-post (6.25), from hammerbeam top (12.64) to principal rafter
        for tx in (6.95, 7.65, 8.35, 9.05):
            y_hi = roof_y(tx) - 0.05
            if y_hi > 13.0:
                yield 'tracery', sblock(tx - 0.07, tx + 0.07, 12.64, y_hi, 0.22)
        # Horizontal Gothic transom rail across spandrel mullions
        yield 'tracery', sblock(6.25, 8.80, 14.55, 14.73, 0.22)


def _roof_and_lantern():
    """Purlins, longitudinal curved wind-braces, common rafters, lead roof & smoke-lantern flèche."""
    for s in (-1, 1):
        # Molded oak wall cornice plate along top of ashlar wall
        lo, hi = sorted((s * 10.20, s * 10.95))
        yield 'purlin', block(lo, hi, EAVE_Y - 0.35, EAVE_Y + 0.15, -30.5, 30.5)

        # Longitudinal purlins (collar purlin at x=5.8, mid purlin at x=3.0, lower purlin at x=8.2)
        for px in (3.0, 5.8, 8.2):
            yield 'purlin', _slope_beam(px, px + 0.34, 0.56, 0.38, -30.6, 30.6, side=s)

        # Curved longitudinal wind-braces arching between adjacent trusses in the roof slope plane!
        for bay_i in range(12):
            z_mid = -27.5 + bay_i * BAY_Z
            for px in (3.2, 6.0):
                for dz_dir in (-1, 1):
                    # Sweeping diagonal/curved wind-brace running along slope & Z
                    wb = hex_solid(np.column_stack((
                        s * (px + 1.85 * _U),
                        roof_y(px + 1.85 * _U) + 0.58 + 0.26 * _V,
                        z_mid + dz_dir * (2.25 - 1.95 * _U + 0.18 * _W),
                    )))
                    yield 'windbrace', wb

        # Common oak rafters spaced every 0.625 m (97 rafters per side), skipping central lantern opening
        for k in range(97):
            z = -30.0 + k * 0.625
            start_x = 2.0 if -2.6 <= z <= 2.6 else 0.0
            yield 'common', _slope_beam(start_x, 11.2, 0.94, 0.20, z - 0.08, z + 0.08, side=s)

        # Weathered lead-sheathed & slate roof bays with standing seams
        for bay_i in range(24):
            z0 = -30.6 + bay_i * 2.55
            z1 = z0 + 2.55
            is_lantern_bay = (-2.6 <= 0.5 * (z0 + z1) <= 2.6)
            for strip in range(10):
                x0 = (2.1 if is_lantern_bay else 0.0) + strip * ((11.4 - (2.1 if is_lantern_bay else 0.0)) / 10.0)
                x1 = x0 + (11.4 - (2.1 if is_lantern_bay else 0.0)) / 10.0
                role = ('lead', 'slate', 'leadLight')[(bay_i * 3 + strip) % 3]
                yield role, _slope_beam(x0, x1, 1.14, 0.10, z0, z1, side=s)
            # Raised lead standing-seam roll between bays
            yield 'seam', _slope_beam(2.1 if is_lantern_bay else 0.0, 11.4, 1.24, 0.08, z0 - 0.04, z0 + 0.04, side=s)

    # Ridge beam & lead ridge cresting (broken cleanly for the central flèche)
    for z0, z1 in ((-30.6, -2.5), (2.5, 30.6)):
        yield 'purlin', block(-0.22, 0.22, RIDGE_Y + 0.45, RIDGE_Y + 1.05, z0, z1)
        yield 'seam', block(-0.18, 0.18, RIDGE_Y + 1.18, RIDGE_Y + 1.44, z0, z1)

    # Iconic Westminster Hall Central Octagonal Oak Smoke-Lantern Louver (flèche, y = 24.4 .. 35.6)
    r_lan = 2.15
    y_base = 24.2
    y_eave = 29.8
    # 8 corner lantern oak posts + slender flying mini-buttresses
    for i in range(8):
        ang = i * pi / 4
        px, pz = r_lan * cos(ang), r_lan * sin(ang)
        yield 'lantern', block(px - 0.15, px + 0.15, y_base, y_eave, pz - 0.15, pz + 0.15)
        # Decorative crocketed Gothic pinnacle above each corner post
        yield 'lantern', block(px - 0.11, px + 0.11, y_eave, y_eave + 1.45, pz - 0.11, pz + 0.11)
        yield 'gold', cylinder_y(0.10, y_eave + 1.45, y_eave + 1.85, x=px, z=pz, sections=8)
        # Open tilted oak smoke-louver blades on each of the 8 faces
        mid_ang = (i + 0.5) * pi / 4
        for j in range(9):
            yl = y_base + 1.25 + j * 0.44
            blade = hex_solid(np.column_stack((
                -0.78 + 1.56 * _U,
                yl + 0.08 * _V - 0.16 * _W,
                r_lan - 0.24 + 0.34 * _W,
            )))
            yield 'louvre', rot_y(blade, mid_ang)
    # Steep octagonal lead spirelet crowning the smoke-lantern (y = 29.8 .. 34.4)
    for j in range(10):
        t0, t1 = j / 10.0, (j + 1) / 10.0
        r0 = (r_lan + 0.28) * (1.0 - t0) + 0.06 * t0
        r1 = (r_lan + 0.28) * (1.0 - t1) + 0.06 * t1
        y0 = y_eave + 4.6 * t0
        y1 = y_eave + 4.6 * t1
        for i in range(8):
            a0 = i * pi / 4
            a1 = (i + 1) * pi / 4
            ang = a0 + (a1 - a0) * _U
            rho = (r0 + (r1 - r0) * _V) * (0.92 + 0.08 * _W)
            yield ('lead' if (i + j) % 2 else 'slate'), hex_solid(np.column_stack((
                rho * np.cos(ang),
                y0 + (y1 - y0) * _V,
                rho * np.sin(ang),
            )))
    # Gilded royal crown & weathervane finial on flèche apex
    yield 'gold', cylinder_y(0.08, 34.3, 35.8, sections=10)
    yield 'gold', block(-0.42, 0.42, 35.2, 35.5, -0.04, 0.04)


def _masonry_hall_and_windows():
    """Ashlar walls, stepped buttresses, lancet windows, grand 9-light gable windows & north towers."""
    # Checkered medieval Yorkstone & Purbeck marble paving floor + raised south royal dais
    for j in range(30):
        z0 = -30.0 + j * 2.0
        for i in range(10):
            x0 = -10.4 + i * 2.08
            yield ('paving' if (i + j) % 2 else 'flag'), block(x0, x0 + 2.08, -0.25, 0.0, z0, z0 + 2.0)
    # Raised royal ceremonial dais at South end (+Z)
    for step in range(4):
        yield 'paving', block(-9.8, 9.8, 0.0, 0.22 * (step + 1), 22.5 + step * 0.55, 29.8)

    # Side ashlar walls with clerestory Gothic windows, stringcourses, crenellated parapet & buttresses
    for s in (-1, 1):
        wx0, wx1 = sorted((s * HALF_SPAN, s * (HALF_SPAN + WALL_THICK)))
        # Continuous lower ashlar wall & upper cornice band
        for bay_i in range(12):
            z0 = -30.0 + bay_i * BAY_Z
            z1 = z0 + BAY_Z
            yield 'ashlar', block(wx0, wx1, 0.0, 5.2, z0, z1)
            yield 'ashlarLight', block(wx0, wx1, 5.2, 5.55, z0, z1)  # Carved stone stringcourse
            yield 'ashlar', block(wx0, wx1, 10.9, EAVE_Y + 0.2, z0, z1)
            # Wall piers flanking each 3-light clerestory window
            yield 'ashlar', block(wx0, wx1, 5.55, 10.9, z0, z0 + 1.15)
            yield 'ashlar', block(wx0, wx1, 5.55, 10.9, z1 - 1.15, z1)
            # 3-light Perpendicular Gothic clerestory window (mullions, transom, leaded glass)
            w_mid = 0.5 * (wx0 + wx1)
            for m_i in range(4):
                mz = z0 + 1.15 + m_i * (2.70 / 3.0)
                yield 'mullion', block(w_mid - 0.16, w_mid + 0.16, 5.55, 10.9, mz - 0.06, mz + 0.06)
            yield 'mullion', block(w_mid - 0.14, w_mid + 0.14, 8.10, 8.28, z0 + 1.15, z1 - 1.15)
            for light_i in range(3):
                lz0 = z0 + 1.21 + light_i * 0.90
                lz1 = lz0 + 0.78
                for pane_j in range(5):
                    py0 = 5.60 + pane_j * 1.04
                    yield ('glass' if (pane_j + light_i) % 2 else 'amber'), block(
                        w_mid - 0.04, w_mid + 0.04, py0, py0 + 1.00, lz0, lz1
                    )
            # Crenellated medieval stone parapet along eave walk
            px0, px1 = sorted((s * (HALF_SPAN + WALL_THICK - 0.36), s * (HALF_SPAN + WALL_THICK + 0.06)))
            yield 'ashlarLight', block(px0, px1, EAVE_Y + 0.2, EAVE_Y + 0.95, z0, z1)
            for merlon in (0.7, 2.5, 4.3):
                yield 'ashlar', block(px0, px1, EAVE_Y + 0.95, EAVE_Y + 1.55, z0 + merlon - 0.55, z0 + merlon + 0.55)

        # Stepped exterior masonry buttresses at every truss line (13 per side)
        for z in TRUSS_ZS:
            for stage in range(5):
                proj = 2.65 - 0.42 * stage
                bx0, bx1 = sorted((s * (HALF_SPAN + WALL_THICK), s * (HALF_SPAN + WALL_THICK + proj)))
                yield ('buttress' if stage % 2 == 0 else 'ashlarLight'), block(
                    bx0, bx1, stage * 2.45, (stage + 1) * 2.45, z - 0.65, z + 0.65
                )

    # Monumental North (-Z) and South (+Z) Gothic Gable End Walls with 9-Light Perpendicular Windows!
    for end_s in (-1, 1):
        z0, z1 = sorted((end_s * 30.0, end_s * 31.35))
        zm = 0.5 * (z0 + z1)
        # Solid gable flanks outside window opening (|x| in [5.4, 11.65])
        for s in (-1, 1):
            for strip in range(12):
                x0 = 5.4 + strip * ((HALF_SPAN + WALL_THICK - 5.4) / 12.0)
                x1 = x0 + (HALF_SPAN + WALL_THICK - 5.4) / 12.0
                y_top = max(EAVE_Y + 1.2, roof_y(x0) + 1.35)
                lo, hi = sorted((s * x0, s * x1))
                yield 'ashlar', block(lo, hi, 0.0, y_top, z0, z1)

        # Center lower wall below grand window (with arched Gothic entry portal on North end -Z)
        if end_s == -1:
            # North portal flanks + gothic archway
            yield 'ashlar', block(-5.4, -2.3, 0.0, 5.6, z0, z1)
            yield 'ashlar', block(2.3, 5.4, 0.0, 5.6, z0, z1)
            yield 'ashlarLight', block(-2.6, 2.6, 5.0, 5.6, z0 - 0.15, z1 + 0.15)
            # Heavy panelled oak double cathedral doors inside portal
            for k in range(12):
                yield 'hammer', block(-2.3 + k * 0.38, -2.3 + (k + 1) * 0.38 - 0.03, 0.0, 5.0, zm - 0.12, zm + 0.12)
        else:
            yield 'ashlar', block(-5.4, 5.4, 0.0, 5.6, z0, z1)

        # Grand 9-light Perpendicular Gothic gable window (x in [-5.4, 5.4], y in [5.6, 18.8])
        # Upper masonry gable triangle above pointed arch head of window
        for strip in range(-11, 11):
            x0 = strip * 0.49
            x1 = x0 + 0.49
            xm = 0.5 * (x0 + x1)
            # Pointed Gothic arch curve for top of 9-light window
            y_arch = 13.8 + 5.2 * sqrt(max(0.0, 1.0 - (abs(xm) / 5.45) ** 1.65))
            y_roof_g = roof_y(abs(xm)) + 1.35
            yield 'ashlar', block(x0, x1, y_arch, y_roof_g, z0, z1)
            # Leaded stained glass lights filling below arch head
            if abs(xm) < 5.25:
                for p in range(6):
                    py0 = 5.6 + p * ((y_arch - 5.6) / 6.0)
                    py1 = 5.6 + (p + 1) * ((y_arch - 5.6) / 6.0)
                    yield ('amber' if (strip + p) % 3 == 0 else 'glass'), block(
                        x0 + 0.05, x1 - 0.05, py0, py1 - 0.06, zm - 0.05, zm + 0.05
                    )
        # 10 tall stone mullions & 3 horizontal transoms dividing the 9 lights
        for m_i in range(10):
            mx = -5.4 + m_i * (10.8 / 9.0)
            y_arch = 13.8 + 5.2 * sqrt(max(0.0, 1.0 - (abs(mx) / 5.45) ** 1.65))
            yield 'mullion', block(mx - 0.09, mx + 0.09, 5.6, y_arch + 0.1, zm - 0.22, zm + 0.22)
        for ty in (9.2, 12.6, 15.6):
            half_tw = 5.4 if ty < 14.0 else 4.2
            yield 'mullion', block(-half_tw, half_tw, ty - 0.10, ty + 0.10, zm - 0.20, zm + 0.20)
        # Carved stone gable apex pinnacle
        yield 'ashlarLight', block(-0.45, 0.45, RIDGE_Y + 1.3, RIDGE_Y + 3.4, z0 - 0.1, z1 + 0.1)

    # Westminster Hall's famous Twin Battlemented North Entrance Towers flanking the North gable (-Z)!
    for s in (-1, 1):
        tx0, tx1 = sorted((s * 7.6, s * 13.4))
        yield 'ashlar', block(tx0, tx1, 0.0, 16.5, -34.8, -30.6)
        yield 'ashlarLight', block(tx0 - 0.15, tx1 + 0.15, 7.6, 8.0, -34.95, -30.45)
        yield 'ashlarLight', block(tx0 - 0.15, tx1 + 0.15, 16.2, 16.7, -34.95, -30.45)
        # Battlements capping each north tower
        for bx in np.linspace(tx0 + 0.4, tx1 - 0.4, 4):
            yield 'buttress', block(bx - 0.45, bx + 0.45, 16.7, 17.7, -34.8, -34.3)
            yield 'buttress', block(bx - 0.45, bx + 0.45, 16.7, 17.7, -31.1, -30.6)
        # Gothic recessed lancet window on tower front
        tmid = 0.5 * (tx0 + tx1)
        yield 'glass', block(tmid - 0.75, tmid + 0.75, 9.2, 14.2, -34.85, -34.65)
        yield 'mullion', block(tmid - 0.07, tmid + 0.07, 9.2, 14.2, -34.90, -34.62)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Westminster Hall."""
    # 1. Ground plaza apron
    yield 'flag', block(-18.5, 18.5, -0.55, -0.25, -38.0, 35.0)
    # 2. All 13 monumental Hugh Herland oak hammerbeam trusses
    for z in TRUSS_ZS:
        yield from _truss(z)
    # 3. Longitudinal purlins, curved wind-braces, common rafters, lead roof & smoke-lantern flèche
    yield from _roof_and_lantern()
    # 4. Ashlar masonry hall, stepped buttresses, clerestory & 9-light Gothic gable windows, north towers
    yield from _masonry_hall_and_windows()
