"""Swidnica Church of Peace (Kosciol Pokoju, 1657, Silesia, Poland — UNESCO World Heritage).

Largest timber-framed (Fachwerk) Baroque cathedral in Europe in Y-up metres:
- Monumental Greek-cross oak-and-clay Fachwerk shell (40 m nave x 28 m transept) built
  above a low fieldstone plinth with exposed dark-oak posts, girts, diagonal K/X-braces,
  lime-clay plaster infill, and 3-tier Baroque mullioned windows
- Steep double-pitched Silesian timber-shingle cross-roofs crowned by a copper-capped
  octagonal crossing ridge-turret (fleche) and attic double-collar king-post roof trusses
- Soaring 4-level Baroque interior with 3 stacked projecting wooden gallery balconies (Emporen)
  painted royal blue, cream & gold, sweeping coffered wooden barrel-vault ceiling, gilded
  Baroque High Altar in the East apse, and towering West gallery Pipe Organ!
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PLINTH_Y = 0.85
EAVE_Y = 11.40
RIDGE_Y = 21.80
NAVE_HW = 8.40       # Nave half-width X in [-8.4, +8.4] (16.8 m wide!)
NAVE_HL = 19.60      # Nave half-length Z in [-19.6, +19.6] (39.2 m long!)
TRANS_HW = 14.00     # Transept half-width X in [-14.0, +14.0] (28.0 m wide!)
TRANS_HL = 7.00      # Transept half-depth Z in [-7.0, +7.0] (14.0 m wide!)


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def fachwerk_corner_node():
    """Precision 1657 Silesian heavy-oak Fachwerk corner post + crossed girts + mortised K-braces.

    Local frame centered on corner post (X=0, Z=0); walls extend along +X and +Z:
    1. post_lo / post_cheeks / post_hi — heavy 0.36x0.36 m oak corner post with orthogonal mortises
    2. girtX — horizontal oak girt along +X (x in [-0.12, +1.85], y in [0.0, 0.30]) with top brace notch
    3. girtZ — horizontal oak girt along +Z (z in [-0.12, +1.85], y in [0.30, 0.60]) with top brace notch
    4. braceX — diagonal oak Fachwerk K-brace rising in XY plane from post (y=-1.25) to girtX (x=1.25)
    5. braceZ — diagonal oak Fachwerk K-brace rising in YZ plane from post (y=-0.95) to girtZ (z=1.25)
    6. peg (x4) — four oak draw-bore pegs locking both girts and both K-braces into the corner post!
    """
    # 1. Corner oak post (x, z in [-0.18, 0.18], y in [-1.60, 1.45])
    yield 'post', block(-0.18, 0.18, -1.60, 0.0, -0.18, 0.18)
    # X-girt cheeks (y in [0.0, 0.30], slot Z in [-0.09, 0.09])
    for sz in (-1, 1):
        lo_z, hi_z = sorted((sz * 0.09, sz * 0.18))
        yield 'post', block(-0.18, 0.18, 0.0, 0.30, lo_z, hi_z)
    # Z-girt cheeks (y in [0.30, 0.60], slot X in [-0.09, 0.09])
    for sx in (-1, 1):
        lo_x, hi_x = sorted((sx * 0.09, sx * 0.18))
        yield 'post', block(lo_x, hi_x, 0.30, 0.60, -0.18, 0.18)
    yield 'post', block(-0.18, 0.18, 0.60, 1.45, -0.18, 0.18)

    # 2. Horizontal oak girtX (y in [0.0, 0.30], Z in [-0.09, 0.09]) with bottom birdsmouth notch for braceX
    gx_prof = [
        (-0.14, 0.0), (1.02, 0.0), (1.02, 0.10), (1.38, 0.10),
        (1.38, 0.0), (1.85, 0.0), (1.85, 0.30), (-0.14, 0.30),
    ]
    yield 'girtX', extrude_profile(gx_prof, 0.18)

    # 3. Horizontal oak girtZ (y in [0.30, 0.60], X in [-0.09, 0.09]) with bottom birdsmouth notch for braceZ
    gz_prof = [
        (-0.14, 0.30), (1.02, 0.30), (1.02, 0.40), (1.38, 0.40),
        (1.38, 0.30), (1.85, 0.30), (1.85, 0.60), (-0.14, 0.60),
    ]
    gz = extrude_profile(gz_prof, 0.18)
    vx, vy, vz = gz.vertices.T
    gz.vertices = np.column_stack((-vz, vy, vx))
    yield 'girtZ', gz

    # 4. Diagonal K-braceX in XY plane rising from post (x=0.18, y=-1.28..-0.98) into girtX notch x=[1.02, 1.38]
    bx_prof = [
        (0.18, -1.28), (0.18, -0.96), (1.02, 0.0), (1.02, 0.10),
        (1.38, 0.10), (1.38, 0.0),
    ]
    yield 'braceX', extrude_profile(bx_prof, 0.16)

    # 5. Diagonal K-braceZ in YZ plane rising from post (z=0.18, y=-0.98..-0.66) into girtZ notch z=[1.02, 1.38]
    bz_prof = [
        (0.18, -0.98), (0.18, -0.66), (1.02, 0.30), (1.02, 0.40),
        (1.38, 0.40), (1.38, 0.30),
    ]
    bz = extrude_profile(bz_prof, 0.16)
    vx, vy, vz = bz.vertices.T
    bz.vertices = np.column_stack((-vz, vy, vx))
    yield 'braceZ', bz

    # 6. Four oak draw-bore locking pegs (2 through post-girts, 2 through girt-brace birdsmouth tenons)
    yield 'peg', block(-0.04, 0.04, 0.12, 0.18, -0.26, 0.26)
    yield 'peg', block(-0.26, 0.26, 0.42, 0.48, -0.04, 0.04)
    yield 'peg', block(1.16, 1.24, 0.02, 0.08, -0.22, 0.22)
    yield 'peg', block(-0.22, 0.22, 0.32, 0.38, 1.16, 1.24)


def _fachwerk_wall_bay(p0, p1, y0, y1, normal_axis, has_window=True, is_door=False):
    """Build one authentic Silesian oak Fachwerk structural bay between 2D plan points p0 and p1."""
    # p0, p1 are (x, z) along the wall face
    x0, z0 = p0
    x1, z1 = p1
    dx, dz = x1 - x0, z1 - z0
    length = float(np.hypot(dx, dz))
    # Wall unit direction (tx, tz) and outward normal (nx, nz)
    tx, tz = dx / length, dz / length
    nx, nz = -tz, tx
    t_half = 0.14  # Oak frame thickness

    def wall_box(u0, u1, ya, yb, off_in=-t_half, off_out=t_half):
        u = u0 + (u1 - u0) * _U
        y = ya + (yb - ya) * _V
        n = off_in + (off_out - off_in) * _W
        return hex_solid(np.column_stack((
            x0 + tx * u + nx * n,
            y,
            z0 + tz * u + nz * n,
        )))

    # 1. Lime-clay plaster wall infill recessed slightly inside the exposed oak frame
    if not is_door:
        if has_window:
            # Solid lower dado + piers flanking tall arched/rectangular Baroque window!
            yield 'plaster', wall_box(0.0, length, y0, y0 + 0.95, -0.08, 0.08)
            yield 'plaster', wall_box(0.0, length * 0.24, y0 + 0.95, y1, -0.08, 0.08)
            yield 'plaster', wall_box(length * 0.76, length, y0 + 0.95, y1, -0.08, 0.08)
            yield 'plaster', wall_box(length * 0.24, length * 0.76, y1 - 0.55, y1, -0.08, 0.08)
            # Leaded Baroque church window glass + cross-mullions
            yield 'glass', wall_box(length * 0.25, length * 0.75, y0 + 0.98, y1 - 0.58, -0.02, 0.02)
            yield 'post', wall_box(length * 0.48, length * 0.52, y0 + 0.95, y1 - 0.55, -0.06, 0.06)
            yield 'post', wall_box(length * 0.24, length * 0.76, 0.5 * (y0 + 0.95 + y1 - 0.55) - 0.04,
                                   0.5 * (y0 + 0.95 + y1 - 0.55) + 0.04, -0.06, 0.06)
        else:
            yield 'plaster', wall_box(0.0, length, y0, y1, -0.08, 0.08)
    else:
        # Portal bay with heavy panelled oak doors
        yield 'plaster', wall_box(0.0, length * 0.18, y0, y1, -0.08, 0.08)
        yield 'plaster', wall_box(length * 0.82, length, y0, y1, -0.08, 0.08)
        yield 'plaster', wall_box(length * 0.18, length * 0.82, y0 + 2.85, y1, -0.08, 0.08)
        yield 'girtX', wall_box(length * 0.18, length * 0.82, y0, y0 + 2.85, -0.06, 0.06)

    # 2. Exposed Dark-Oak Fachwerk Timber Frame: boundary posts, horizontal girts & diagonal K-braces!
    yield 'post', wall_box(0.0, 0.24, y0, y1)
    yield 'girtX', wall_box(0.0, length, y0, y0 + 0.22)
    yield 'girtX', wall_box(0.0, length, y1 - 0.22, y1)
    # Iconic Silesian diagonal corner K-braces in every bay (even framing the windows!)
    for side_u, dir_u in ((0.22, 1.0), (length - 0.22, -1.0)):
        u_span = min(0.75, length * 0.22)
        u_arr = side_u + dir_u * (u_span * _U) + (-0.07 + 0.14 * _V) * dir_u
        y_arr = y0 + 0.22 + (y1 - y0 - 0.44) * (0.45 * _U + 0.55 * _V)
        # Clean diagonal timber brace rising from lower post corner to upper girt/mullion
        b_u0 = side_u
        b_u1 = side_u + dir_u * u_span
        b = hex_solid(np.column_stack((
            x0 + tx * (b_u0 + (b_u1 - b_u0) * _U) + nx * (-0.12 + 0.24 * _W),
            y0 + 0.22 + (y1 - y0 - 0.65) * _U + 0.18 * _V,
            z0 + tz * (b_u0 + (b_u1 - b_u0) * _U) + nz * (-0.12 + 0.24 * _W),
        )))
        yield 'braceX', b


def _greek_cross_fachwerk_shell():
    """Fieldstone plinth & 3-story Greek-cross Silesian Fachwerk walls wrapping the cathedral."""
    # Churchyard meadow apron & stone plinth (y = 0 .. PLINTH_Y)
    yield 'meadow', block(-22.0, 22.0, -0.45, 0.0, -26.0, 26.0)
    yield 'stone', block(-NAVE_HW - 0.4, NAVE_HW + 0.4, 0.0, PLINTH_Y, -NAVE_HL - 0.4, NAVE_HL + 0.4)
    yield 'stone', block(-TRANS_HW - 0.4, TRANS_HW + 0.4, 0.0, PLINTH_Y, -TRANS_HL - 0.4, TRANS_HL + 0.4)

    # Ordered perimeter polyline of the Greek-cross cathedral plan (12 wall segments!)
    perimeter = [
        # West front (-Z)
        ((-NAVE_HW, -NAVE_HL), (NAVE_HW, -NAVE_HL), 6, True),
        # East-north nave flank (+X, z from -19.6 to -7.0)
        ((NAVE_HW, -NAVE_HL), (NAVE_HW, -TRANS_HL), 4, False),
        # North-side transept wing (+X)
        ((NAVE_HW, -TRANS_HL), (TRANS_HW, -TRANS_HL), 2, False),
        ((TRANS_HW, -TRANS_HL), (TRANS_HW, TRANS_HL), 4, False),
        ((TRANS_HW, TRANS_HL), (NAVE_HW, TRANS_HL), 2, False),
        # East nave flank (+X, z from +7.0 to +19.6)
        ((NAVE_HW, TRANS_HL), (NAVE_HW, NAVE_HL), 4, False),
        # East apse end (+Z)
        ((NAVE_HW, NAVE_HL), (-NAVE_HW, NAVE_HL), 6, False),
        # West-south nave flank (-X, z from +19.6 to +7.0)
        ((-NAVE_HW, NAVE_HL), (-NAVE_HW, TRANS_HL), 4, False),
        # South-side transept wing (-X)
        ((-NAVE_HW, TRANS_HL), (-TRANS_HW, TRANS_HL), 2, False),
        ((-TRANS_HW, TRANS_HL), (-TRANS_HW, -TRANS_HL), 4, True),
        ((-TRANS_HW, -TRANS_HL), (-NAVE_HW, -TRANS_HL), 2, False),
        # West-north nave flank (-X, z from -7.0 to -19.6)
        ((-NAVE_HW, -TRANS_HL), (-NAVE_HW, -NAVE_HL), 4, False),
    ]

    story_ys = ((PLINTH_Y, 4.35), (4.35, 7.85), (7.85, EAVE_Y))
    for p_start, p_end, n_bays, has_portal in perimeter:
        x0, z0 = p_start
        x1, z1 = p_end
        for b_i in range(n_bays):
            f0, f1 = b_i / n_bays, (b_i + 1) / n_bays
            bp0 = (x0 + (x1 - x0) * f0, z0 + (z1 - z0) * f0)
            bp1 = (x0 + (x1 - x0) * f1, z0 + (z1 - z0) * f1)
            for s_i, (ya, yb) in enumerate(story_ys):
                is_door = has_portal and s_i == 0 and (b_i == n_bays // 2 or b_i == (n_bays - 1) // 2)
                yield from _fachwerk_wall_bay(bp0, bp1, ya, yb, s_i, has_window=(not is_door), is_door=is_door)
        # Corner end post closing the last bay
        yield 'post', block(x1 - 0.16, x1 + 0.16, PLINTH_Y, EAVE_Y, z1 - 0.16, z1 + 0.16)


def _baroque_emporen_vault_and_altar():
    """4-tier Baroque wooden galleries (Emporen), coffered wooden barrel vault, High Altar & Organ!"""
    # Timber nave floor & pews
    yield 'board', block(-NAVE_HW + 0.2, NAVE_HW - 0.2, PLINTH_Y - 0.04, PLINTH_Y + 0.12, -NAVE_HL + 0.2, NAVE_HL - 0.2)
    yield 'board', block(-TRANS_HW + 0.2, TRANS_HW - 0.2, PLINTH_Y - 0.04, PLINTH_Y + 0.12, -TRANS_HL + 0.2, TRANS_HL - 0.2)

    # Rows of wooden nave pews along the central aisle (x in [-4.6, -1.2] and [1.2, 4.6])
    for z in np.linspace(-14.5, 11.5, 18):
        for sx in (-1, 1):
            lo_x, hi_x = sorted((sx * 1.15, sx * 4.55))
            yield 'pew', block(lo_x, hi_x, PLINTH_Y + 0.12, PLINTH_Y + 0.92, z - 0.18, z + 0.18)

    # Towering Interior Timber Arcade Columns framing the 10.6 m wide central nave (x = +/- 5.3 m)!
    col_zs = (-16.8, -13.6, -10.4, -7.0, -3.5, 0.0, 3.5, 7.0, 10.4, 13.6, 16.8)
    for sx in (-1, 1):
        cx = sx * 5.30
        for cz in col_zs:
            # Keep crossing transept open at z = 0, +/-3.5!
            if abs(cz) < 5.0:
                continue
            yield 'column', cylinder_y(0.24, PLINTH_Y + 0.12, EAVE_Y + 0.2, x=cx, z=cz, sections=12)
            yield 'gold', cylinder_y(0.29, 4.10, 4.35, x=cx, z=cz, sections=12)
            yield 'gold', cylinder_y(0.29, 7.60, 7.85, x=cx, z=cz, sections=12)
            yield 'gold', cylinder_y(0.29, EAVE_Y - 0.35, EAVE_Y - 0.05, x=cx, z=cz, sections=12)

    # THREE STACKED TIERS OF BAROQUE WOODEN BALCONY GALLERIES (EMPOREN) at y = 4.1, 7.6, 10.2!
    # Running along both nave flanks (|x| in [5.3, 8.2]) and across both transept ends & West organ loft!
    for gy in (4.10, 7.55):
        for sx in (-1, 1):
            lo_x, hi_x = sorted((sx * 5.25, sx * (NAVE_HW - 0.15)))
            for z0, z1 in ((-NAVE_HL + 0.2, -TRANS_HL), (TRANS_HL, NAVE_HL - 0.2)):
                yield 'board', block(lo_x, hi_x, gy - 0.18, gy, z0, z1)
                # Painted royal-blue, cream & gold Baroque balcony balustrade fronting the nave!
                bx = sx * 5.25
                yield 'emporeCream', block(bx - 0.10, bx + 0.10, gy, gy + 1.05, z0, z1)
                yield 'emporeBlue', block(bx - 0.13, bx + 0.13, gy + 0.18, gy + 0.86, z0 + 0.15, z1 - 0.15)
                yield 'gold', block(bx - 0.15, bx + 0.15, gy + 0.96, gy + 1.12, z0, z1)
            # Transept end balcony tiers (|x| in [8.4, 13.8], z in [-6.8, +6.8])
            t_lo, t_hi = sorted((sx * 8.4, sx * (TRANS_HW - 0.15)))
            yield 'board', block(t_lo, t_hi, gy - 0.18, gy, -TRANS_HL + 0.2, TRANS_HL - 0.2)
            bx_t = sx * 8.40
            yield 'emporeCream', block(bx_t - 0.10, bx_t + 0.10, gy, gy + 1.05, -TRANS_HL + 0.2, TRANS_HL - 0.2)
            yield 'emporeBlue', block(bx_t - 0.13, bx_t + 0.13, gy + 0.18, gy + 0.86, -TRANS_HL + 0.35, TRANS_HL - 0.35)
            yield 'gold', block(bx_t - 0.15, bx_t + 0.15, gy + 0.96, gy + 1.12, -TRANS_HL + 0.2, TRANS_HL - 0.2)

        # West Organ Loft Gallery spanning full nave width at z in [-19.4, -15.6]
        yield 'board', block(-5.3, 5.3, gy - 0.18, gy, -NAVE_HL + 0.2, -15.6)
        yield 'emporeCream', block(-5.3, 5.3, gy, gy + 1.05, -15.70, -15.50)
        yield 'emporeBlue', block(-5.1, 5.1, gy + 0.18, gy + 0.86, -15.73, -15.47)
        yield 'gold', block(-5.35, 5.35, gy + 0.96, gy + 1.12, -15.75, -15.45)

    # Sweeping Coffered Wooden Barrel-Vault Ceiling over Central Nave (y = 11.4 .. 14.8 m)!
    n_arc = 14
    for i in range(n_arc):
        a0 = i * pi / n_arc
        a1 = (i + 1) * pi / n_arc
        ang = a0 + (a1 - a0) * _U
        vx = (5.45 + 0.20 * _V) * np.cos(ang)
        vy = 11.20 + (3.45 + 0.20 * _V) * np.sin(ang)
        for z_seg in range(12):
            z0 = -NAVE_HL + 0.3 + z_seg * ((2.0 * NAVE_HL - 0.6) / 12.0)
            z1 = z0 + (2.0 * NAVE_HL - 0.6) / 12.0
            role = 'emporeCream' if (i + z_seg) % 2 == 0 else 'emporeBlue'
            yield role, hex_solid(np.column_stack((vx, vy, z0 + (z1 - z0) * _W)))
        # Gilded transverse vault ribs every 2 bays
        for zr in (-13.6, -7.0, 0.0, 7.0, 13.6):
            yield 'gold', hex_solid(np.column_stack((
                (5.36 + 0.16 * _V) * np.cos(ang),
                11.15 + (3.42 + 0.16 * _V) * np.sin(ang),
                zr - 0.12 + 0.24 * _W,
            )))

    # Grand Baroque Gilded High Altar in East Apse (z = +15.8 .. +18.2, y = PLINTH_Y .. 10.6 m)!
    for st in range(3):
        yield 'stone', block(-4.4 + st * 0.3, 4.4 - st * 0.3, PLINTH_Y + st * 0.24, PLINTH_Y + (st + 1) * 0.24,
                             14.2 + st * 0.4, 18.8)
    ya = PLINTH_Y + 0.72
    yield 'altar', block(-2.4, 2.4, ya, ya + 1.25, 16.0, 17.6)
    yield 'gold', block(-2.6, 2.6, ya + 1.25, ya + 1.48, 15.9, 17.7)
    # Towering Baroque carved retable screen with 4 gilded Corinthian columns & radiant sunburst pediment!
    yield 'altar', block(-3.2, 3.2, ya + 1.48, ya + 7.2, 17.3, 17.9)
    yield 'emporeBlue', block(-1.6, 1.6, ya + 2.0, ya + 5.8, 17.18, 17.32)
    for sx in (-2.8, -1.75, 1.75, 2.8):
        yield 'gold', cylinder_y(0.22, ya + 1.48, ya + 6.8, x=sx, z=17.0, sections=12)
    yield 'gold', block(-3.5, 3.5, ya + 6.8, ya + 7.4, 16.8, 18.0)
    yield 'gold', cylinder_y(1.35, ya + 7.4, ya + 8.6, x=0.0, z=17.3, sections=12)

    # Towering Baroque Pipe Organ on the Upper West Gallery (z = -18.2, y = 7.55 .. 13.6 m)!
    yo = 7.55
    yield 'altar', block(-4.2, 4.2, yo, yo + 1.65, -18.8, -17.2)
    # Central tall organ pipe tower + twin flanking towers with gleaming silver/gold pipe ranks!
    for px, ph in ((-3.2, 4.4), (-1.6, 3.4), (0.0, 5.2), (1.6, 3.4), (3.2, 4.4)):
        yield 'altar', block(px - 0.65, px + 0.65, yo + 1.65, yo + 1.65 + ph, -18.6, -17.6)
        yield 'gold', block(px - 0.72, px + 0.72, yo + 1.65 + ph, yo + 1.95 + ph, -18.7, -17.4)
        for k in range(-2, 3):
            yield 'pipe', cylinder_y(0.08, yo + 1.75, yo + 1.55 + ph, x=px + k * 0.22, z=-17.52, sections=8)


def _steep_silesian_roof_and_trusses():
    """Heavy attic king-post roof trusses, steep intersecting shingle cross-roofs & crossing flèche."""
    # 1. Monumental Multi-Tier Attic Roof Trusses cleanly clearing the wooden barrel vault (y >= 14.95)!
    for z in np.linspace(-18.2, 18.2, 13):
        # Outer wall-plate tie stubs flanking the barrel vault (|x| in [5.45, 8.6]) at EAVE_Y
        for sx in (-1, 1):
            lo_x, hi_x = sorted((sx * 5.45, sx * (NAVE_HW + 0.2)))
            yield 'girtX', block(lo_x, hi_x, EAVE_Y - 0.15, EAVE_Y + 0.35, z - 0.16, z + 0.16)
            # Outer queen-posts rising cleanly OUTSIDE the barrel vault (x = +/- 5.55) up to the main collar
            yield 'post', block(sx * 5.55 - 0.14, sx * 5.55 + 0.14, EAVE_Y + 0.35, 15.10, z - 0.14, z + 0.14)
        # Main clear-span collar tie-beam riding directly above the barrel-vault crown (y = 14.95 .. 15.42)
        yield 'girtX', block(-5.75, 5.75, 14.95, 15.42, z - 0.16, z + 0.16)
        yield 'girtX', block(-3.0, 3.0, 18.2, 18.56, z - 0.14, z + 0.14)
        yield 'post', block(-0.18, 0.18, 15.42, RIDGE_Y - 0.2, z - 0.16, z + 0.16)  # Attic king-post!
        for sx in (-1, 1):
            # Steep attic principal rafters
            raf = hex_solid(np.column_stack((
                sx * ((NAVE_HW + 0.4) * (1.0 - _U)),
                EAVE_Y + (RIDGE_Y - EAVE_Y) * _U + 0.32 * _V,
                z - 0.14 + 0.28 * _W,
            )))
            yield 'post', raf
            # Upper queen-posts above the main collar beam
            yield 'post', block(sx * 2.85 - 0.13, sx * 2.85 + 0.13, 15.42, 18.20, z - 0.13, z + 0.13)

    # 2. Steep Intersecting Silesian Timber-Shingle Cross-Roofs (Nave along Z + Transept along X!)
    # Nave steep roof (x in [-(NAVE_HW+0.9), +(NAVE_HW+0.9)], z in [-(NAVE_HL+0.8), +(NAVE_HL+0.8)])
    n_x_n = 12
    n_z_n = 36
    hw_roof = NAVE_HW + 0.95
    for sx in (-1, 1):
        for j in range(n_x_n):
            t = (j + _U) / n_x_n  # 0 at eave, 1 at ridge
            x_val = sx * hw_roof * (1.0 - t)
            # Subtle Silesian mansard/bell-cast eave kick near bottom!
            y_val = (EAVE_Y - 0.35) + (RIDGE_Y - EAVE_Y + 0.55) * (0.88 * t + 0.12 * t * t) + 0.25 * ((1.0 - t) ** 3)
            for k in range(n_z_n):
                z0 = -(NAVE_HL + 0.75) + k * ((2.0 * NAVE_HL + 1.50) / n_z_n)
                z1 = z0 + (2.0 * NAVE_HL + 1.50) / n_z_n
                yield ('shake' if (j + k) % 2 else 'shingleDark'), hex_solid(np.column_stack((
                    x_val, y_val + 0.13 * _V, z0 + (z1 - z0) * _W
                )))
    yield 'ridge', block(-0.22, 0.22, RIDGE_Y + 0.18, RIDGE_Y + 0.54, -(NAVE_HL + 0.85), NAVE_HL + 0.85)

    # Nave East & West Fachwerk Gable Triangles closing z = +/- NAVE_HL!
    for sz in (-1, 1):
        gz = sz * NAVE_HL
        for k in range(-14, 14):
            x0 = k * (NAVE_HW / 14.0)
            x1 = x0 + (NAVE_HW / 14.0)
            y_top = (EAVE_Y - 0.1) + (RIDGE_Y - EAVE_Y + 0.2) * (1.0 - abs(0.5 * (x0 + x1)) / hw_roof)
            yield ('plaster' if k % 3 != 0 else 'post'), block(x0, x1, EAVE_Y, y_top, gz - 0.12, gz + 0.12)

    # Intersecting Transept Steep Shingle Roof (x in [-(TRANS_HW+0.8), +(TRANS_HW+0.8)], z in [-(TRANS_HL+0.9), +(TRANS_HL+0.9)])
    hz_tr = TRANS_HL + 0.90
    y_ridge_tr = RIDGE_Y - 1.15
    for sz in (-1, 1):
        for j in range(10):
            t = (j + _W) / 10.0
            z_val = sz * hz_tr * (1.0 - t)
            y_val = (EAVE_Y - 0.35) + (y_ridge_tr - EAVE_Y + 0.55) * (0.88 * t + 0.12 * t * t) + 0.22 * ((1.0 - t) ** 3)
            for k in range(24):
                x0 = -(TRANS_HW + 0.75) + k * ((2.0 * TRANS_HW + 1.50) / 24.0)
                x1 = x0 + (2.0 * TRANS_HW + 1.50) / 24.0
                yield ('shake' if (j + k) % 2 else 'shingleDark'), hex_solid(np.column_stack((
                    x0 + (x1 - x0) * _U, y_val + 0.13 * _V, z_val
                )))
    yield 'ridge', block(-(TRANS_HW + 0.85), TRANS_HW + 0.85, y_ridge_tr + 0.18, y_ridge_tr + 0.52, -0.20, 0.20)
    # Transept North & South Fachwerk Gable Triangles closing x = +/- TRANS_HW!
    for sx in (-1, 1):
        gx = sx * TRANS_HW
        for k in range(-10, 10):
            z0 = k * (TRANS_HL / 10.0)
            z1 = z0 + (TRANS_HL / 10.0)
            y_top = (EAVE_Y - 0.1) + (y_ridge_tr - EAVE_Y + 0.2) * (1.0 - abs(0.5 * (z0 + z1)) / hz_tr)
            yield ('plaster' if k % 3 != 0 else 'post'), block(gx - 0.12, gx + 0.12, EAVE_Y, y_top, z0, z1)

    # 3. Delicate Baroque Octagonal Crossing Ridge-Turret (Fleche) with Patinated Copper Onion Cupola!
    yield 'post', cylinder_y(1.25, RIDGE_Y - 0.5, RIDGE_Y + 2.4, sections=8)
    for i in range(8):
        ang = i * pi / 4
        yield 'glass', block(1.12 * cos(ang) - 0.20, 1.12 * cos(ang) + 0.20,
                             RIDGE_Y + 0.4, RIDGE_Y + 2.1,
                             1.12 * sin(ang) - 0.20, 1.12 * sin(ang) + 0.20)
    # Patinated green-copper Baroque onion dome + gilded cross (y = 24.2 .. 28.6 m)
    profile = [1.45, 1.62, 1.48, 1.15, 0.72, 0.36, 0.16]
    yc = RIDGE_Y + 2.40
    for ra, rb in zip(profile, profile[1:]):
        for i in range(12):
            ang = (i + _U) * tau / 12.0
            rho = (ra + (rb - ra) * _V) * (0.90 + 0.10 * _W)
            yield 'copper', hex_solid(np.column_stack((rho * np.cos(ang), yc + 0.48 * _V, rho * np.sin(ang))))
        yc += 0.48
    yield 'gold', cylinder_y(0.07, yc, yc + 1.55, sections=8)
    yield 'gold', block(-0.48, 0.48, yc + 0.85, yc + 0.98, -0.05, 0.05)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Swidnica Church of Peace."""
    yield from _greek_cross_fachwerk_shell()
    yield from _baroque_emporen_vault_and_altar()
    yield from _steep_silesian_roof_and_trusses()
