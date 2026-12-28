"""Romania Maramures Surdesti 54m Gothic Wooden Spire Church (1766, Transylvania — UNESCO).

Iconic Carpathian heavy-oak nail-free church with needle spire in Y-up metres:
- Hewn oak crib-log walls (tali & barne) resting on a dry-stone plinth, interlocked at corners
  by authentic tapered Carpathian dovetail notches (cheotori in coada de randunica) and stepped
  wing corbels (console) carrying the eaves
- Double-tiered carved arcaded West entrance porch (pridvor) with semicircular timber arches
- Steep double-eaved oak-shingle roof (acoperis cu doua stresini) over the rectangular nave
  and polygonal eastern sanctuary apse
- Soaring 54 m square oak belfry tower (clopotnita) with cantilevered open watch-gallery
  (foisor), four flanking corner turret spirelets (turnulete), and a 24 m needle-sharp
  octagonal oak-shingle Gothic spire crowned by a wrought-iron cross!
- Interior wooden plank barrel vault (bolta), gilded iconostasis, and internal tower framing.
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PLINTH_Y = 0.70
COURSE = 0.36
NAVE_HW = 3.60    # 7.2 m wide oak-log nave (x in [-3.6, 3.6])
NAVE_Z0 = -6.80   # West nave wall
NAVE_Z1 = 5.60    # East nave wall (12.4 m nave length)
WALL_TOP = PLINTH_Y + 18 * COURSE  # 18 heavy oak log courses -> y = 7.18 m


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


def carpathian_dovetail_joint():
    """Exact 4-log Carpathian interlocking half-dovetail corner (cheotori) + twin oak trunnel dowels.

    Classic Maramures half-dovetail lap joint centered at (0, 0, 0):
    - Course 0 (y=0.00..0.36):
        logA0 (along +X, x in [-0.15, 1.95], z in [-0.15, 0.15]): lower half-lap at corner (y=0.00..0.18)
        with an outward-flaring dovetail shoulder at x=+0.15 (y drops to 0.18, dovetail lock wall angled
        from x=+0.15 at top to x=+0.21 at y=0.18) preventing logB0 from pulling outward along +Z!
        logB0 (along +Z, z in [-0.15, 1.95], x in [-0.15, 0.15]): upper half-lap (y=0.18..0.36) in corner
        with conjugate angled dovetail cheek seating dead-flush onto logA0 at y=0.18!
    - Course 1 (y=0.36..0.72):
        logA1 (along +X, y=0.36..0.72): exact repeat seated flush atop course 0!
        logB1 (along +Z, y=0.36..0.72): exact repeat locking course 1!
    - Twin vertical oak trunnel dowels (cuie) pinning logA0-logA1 (at x=0.72, z=0) & logB0-logB1 (at x=0, z=0.72)!
    """
    # Course 0: logA0 (lower corner lap, dovetail undercut shoulder at x=0.15..0.21)
    a0_prof = [
        (-0.15, 0.0), (1.95, 0.0), (1.95, 0.36), (0.21, 0.36),
        (0.15, 0.18), (-0.15, 0.18),
    ]
    yield 'logA', extrude_profile(a0_prof, 0.30)

    # Course 0: logB0 (upper corner lap in YZ plane, conjugate dovetail shoulder at z=0.15..0.21)
    b0_prof = [
        (-0.15, 0.18), (0.15, 0.18), (0.21, 0.0), (1.95, 0.0),
        (1.95, 0.36), (-0.15, 0.36),
    ]
    b0 = extrude_profile(b0_prof, 0.30)
    vx, vy, vz = b0.vertices.T
    b0.vertices = np.column_stack((-vz, vy, vx))
    yield 'logB', b0

    # Course 1: logA1 & logB1 stacked cleanly at y = 0.36 .. 0.72
    a1 = extrude_profile(a0_prof, 0.30).apply_translation([0.0, 0.36, 0.0])
    b1 = b0.copy().apply_translation([0.0, 0.36, 0.0])
    yield 'logADark', a1
    yield 'logBDark', b1

    # Twin vertical oak trunnel dowels (cuie de lemn) bridging course 0 -> course 1 seam y=0.36!
    yield 'peg', block(0.68, 0.76, 0.16, 0.56, -0.04, 0.04)
    yield 'peg', block(-0.04, 0.04, 0.16, 0.56, 0.68, 0.76)


def _plinth_and_crib_walls():
    """Carpathian churchyard meadow, stone plinth, interlocking oak crib-log walls & polygonal apse."""
    # Green Transylvanian foothill churchyard mound & dry-stone plinth
    yield 'meadow', cylinder_y(18.0, -0.85, -0.35, z=-1.0, sections=24)
    yield 'stone', block(-NAVE_HW - 0.55, NAVE_HW + 0.55, -0.38, PLINTH_Y, NAVE_Z0 - 2.9, NAVE_Z1 + 0.4)
    # Polygonal eastern apse stone plinth
    yield 'stone', block(-2.9, 2.9, -0.38, PLINTH_Y, NAVE_Z1, NAVE_Z1 + 3.4)

    # 18 stacked hewn-oak crib-log courses forming the nave walls (y = PLINTH_Y .. WALL_TOP)
    for j in range(18):
        y = PLINTH_Y + j * COURSE
        is_dark = (j % 2 == 1)
        role_a = 'logADark' if is_dark else 'logA'
        role_b = 'logBDark' if is_dark else 'logB'
        # Iconic Maramures stepped projecting wing corbels (console / aripi) on top 5 courses!
        wing = 0.24 * max(0, j - 12)

        # Side walls along Z at x = +/- NAVE_HW
        for sx in (-1, 1):
            xw = sx * NAVE_HW
            yield role_b, block(xw - 0.15, xw + 0.15, y, y + COURSE, NAVE_Z0 - 0.25 - wing, NAVE_Z1 + 0.25 + wing)
        # West front nave wall at z = NAVE_Z0 (open central entrance doorway on bottom 7 courses!)
        if j < 7:
            yield role_a, block(-NAVE_HW - 0.25 - wing, -0.95, y, y + COURSE, NAVE_Z0 - 0.15, NAVE_Z0 + 0.15)
            yield role_a, block(0.95, NAVE_HW + 0.25 + wing, y, y + COURSE, NAVE_Z0 - 0.15, NAVE_Z0 + 0.15)
        else:
            yield role_a, block(-NAVE_HW - 0.25 - wing, NAVE_HW + 0.25 + wing, y, y + COURSE, NAVE_Z0 - 0.15, NAVE_Z0 + 0.15)

        # Narrower polygonal eastern sanctuary apse walls (x = +/- 2.55, z = NAVE_Z1 .. NAVE_Z1 + 2.8, chamfered!)
        if j < 14:
            for sx in (-1, 1):
                yield role_b, block(sx * 2.55 - 0.14, sx * 2.55 + 0.14, y, y + COURSE, NAVE_Z1 - 0.15, NAVE_Z1 + 1.85)
                # Chamfered diagonal sanctuary apse cheeks closing toward east wall z = NAVE_Z1 + 3.0
                ch = hex_solid(np.column_stack((
                    sx * (2.55 - 1.15 * _W) + (-0.13 + 0.26 * _U),
                    y + COURSE * _V,
                    NAVE_Z1 + 1.80 + 1.25 * _W,
                )))
                yield role_a, ch
            yield role_a, block(-1.45, 1.45, y, y + COURSE, NAVE_Z1 + 2.95, NAVE_Z1 + 3.22)

    # Small recessed Carpathian framed windows along the oak side walls
    for sx in (-1, 1):
        for wz in (-3.6, -0.8, 2.2):
            for wy in (2.4, 5.0):
                yield 'trim', block(sx * (NAVE_HW + 0.08) - 0.10, sx * (NAVE_HW + 0.08) + 0.10, wy, wy + 0.95, wz - 0.42, wz + 0.42)
                yield 'glass', block(sx * (NAVE_HW + 0.12) - 0.06, sx * (NAVE_HW + 0.12) + 0.06, wy + 0.10, wy + 0.85, wz - 0.32, wz + 0.32)

    # Double-Tiered Carved Arcaded West Entrance Porch (Pridvor, z in [NAVE_Z0 - 2.6, NAVE_Z0])!
    zp = NAVE_Z0 - 2.45
    # Ground porch deck & upper gallery balcony deck at y = 3.85
    yield 'board', block(-NAVE_HW, NAVE_HW, PLINTH_Y - 0.05, PLINTH_Y + 0.15, zp - 0.2, NAVE_Z0)
    yield 'board', block(-NAVE_HW, NAVE_HW, 3.75, 3.95, zp - 0.2, NAVE_Z0)
    # Six carved oak porch arcade columns across West front (2 tiers!) + carved semicircular arches!
    p_xs = np.linspace(-NAVE_HW + 0.25, NAVE_HW - 0.25, 6)
    for tier_y0, tier_y1 in ((PLINTH_Y + 0.15, 3.75), (3.95, WALL_TOP)):
        for px in p_xs:
            yield 'trim', block(px - 0.11, px + 0.11, tier_y0, tier_y1, zp - 0.11, zp + 0.11)
        # Carved wooden parapet balustrade panels between posts
        for i in range(len(p_xs) - 1):
            if tier_y0 < 2.0 and i == 2:
                continue  # Central entrance opening on ground tier!
            yield 'logA', block(p_xs[i] + 0.11, p_xs[i + 1] - 0.11, tier_y0, tier_y0 + 0.95, zp - 0.07, zp + 0.07)
            # Semicircular wooden arcade arch linking adjacent porch posts!
            xm = 0.5 * (p_xs[i] + p_xs[i + 1])
            rr = 0.5 * (p_xs[i + 1] - p_xs[i]) - 0.08
            for seg in range(6):
                ang = (seg + _U) * pi / 6.0
                yield 'trim', hex_solid(np.column_stack((
                    xm + (rr - 0.16 * _V) * np.cos(ang),
                    tier_y1 - 0.65 + (rr - 0.16 * _V) * np.sin(ang),
                    zp - 0.09 + 0.18 * _W,
                )))


def _interior_vault_iconostasis_and_tower_frame():
    """Interior wooden floor, semicircular oak barrel vault (bolta), iconostasis & tower mast frame."""
    # Heavy plank nave floor
    yield 'board', block(-NAVE_HW + 0.15, NAVE_HW - 0.15, PLINTH_Y - 0.04, PLINTH_Y + 0.14, NAVE_Z0 + 0.15, NAVE_Z1 + 2.8)

    # Semicircular Timber Plank Barrel Vault (Bolta) spanning nave width (y = 5.4 .. 8.8 m)!
    for i in range(12):
        ang = (i + _U) * pi / 12.0
        vx = (3.35 + 0.16 * _V) * np.cos(ang)
        vy = 5.45 + (3.25 + 0.16 * _V) * np.sin(ang)
        for k in range(10):
            z0 = NAVE_Z0 + 0.2 + k * ((NAVE_Z1 - NAVE_Z0 - 0.4) / 10.0)
            z1 = z0 + (NAVE_Z1 - NAVE_Z0 - 0.4) / 10.0
            yield ('board' if (i + k) % 2 == 0 else 'trim'), hex_solid(np.column_stack((vx, vy, z0 + (z1 - z0) * _W)))

    # Gilded Carpathian Wooden Iconostasis (Catapeteasma) at East end of nave (z = NAVE_Z1 - 0.35)!
    zi = NAVE_Z1 - 0.35
    for tier_i, (y0, y1) in enumerate(((PLINTH_Y + 0.14, 2.85), (2.85, 4.35), (4.35, 5.65))):
        yield 'gold', block(-3.2, 3.2, y1 - 0.12, y1 + 0.04, zi - 0.14, zi + 0.14)
        for col in range(-3, 4):
            if tier_i == 0 and col == 0:
                continue  # Royal doors open into sanctuary apse
            cx = col * 0.92
            yield 'logB', block(cx - 0.44, cx + 0.44, y0, y1 - 0.12, zi - 0.08, zi + 0.08)
            yield 'gold', block(cx - 0.36, cx + 0.36, y0 + 0.08, y1 - 0.20, zi - 0.12, zi - 0.07)
            yield ('wine' if (col + tier_i) % 2 == 0 else 'blue'), block(
                cx - 0.28, cx + 0.28, y0 + 0.16, y1 - 0.28, zi - 0.15, zi - 0.11
            )
    # Stone sanctuary altar inside the eastern apse
    yield 'stone', block(-0.85, 0.85, PLINTH_Y + 0.14, PLINTH_Y + 1.15, NAVE_Z1 + 1.0, NAVE_Z1 + 2.0)

    # Massive Internal Braced Oak Bell-Tower Frame rising from ground foundation up into the 54 m spire!
    # Centered over West bay at zc = -4.8 m, 4 colossal corner oak masts (x = +/- 1.85, z = zc +/- 1.85)
    zc = -4.8
    for sx in (-1.85, 1.85):
        for sz in (zc - 1.85, zc + 1.85):
            yield 'mast', block(sx - 0.22, sx + 0.22, PLINTH_Y, 27.6, sz - 0.22, sz + 0.22)
    # Multi-tier X-braced timber bents stiffening the soaring 27 m oak tower shaft!
    for level_y in np.linspace(4.0, 24.5, 7):
        yield 'trim', block(-2.0, 2.0, level_y, level_y + 0.24, zc - 2.0, zc - 1.70)
        yield 'trim', block(-2.0, 2.0, level_y, level_y + 0.24, zc + 1.70, zc + 2.0)
        yield 'trim', block(-2.0, -1.70, level_y, level_y + 0.24, zc - 2.0, zc + 2.0)
        yield 'trim', block(1.70, 2.0, level_y, level_y + 0.24, zc - 2.0, zc + 2.0)
        # Diagonal wind-bracing X-struts inside the tower shaft (visible in section!)
        for d in (-1, 1):
            xb = hex_solid(np.column_stack((
                -1.85 + 3.70 * _U,
                level_y + (2.9 * _U if d > 0 else 2.9 * (1.0 - _U)) + 0.18 * _V,
                zc + 1.75 + 0.18 * _W,
            )))
            yield 'mast', xb
    # Central axial timber king-mast running right up the 24 m needle spire!
    yield 'mast', cylinder_y(0.24, 24.5, 49.5, x=0.0, z=zc, sections=10)


def _double_eave_roof_and_54m_spire():
    """Steep double-eaved oak-shingle nave roof, cantilevered watch-gallery, 4 spirelets & 54 m needle spire!"""
    # 1. LOWER WIDE DOUBLE-EAVE SKIRT (Streashina Inferioara, y = 4.65 .. 6.85) wrapping nave & porch!
    # Authentic Surdesti double-eaved roof: lower wide drip-skirt projects 1.6 m past the walls,
    # leaving a narrow vertical timber clerestory slit (y = 6.7 .. 7.3) below the steep upper nave roof!
    for sx in (-1, 1):
        for j in range(8):
            t = (j + _U) / 8.0  # 0 at outer eave, 1 at wall
            x_v = sx * (NAVE_HW + 1.55 - 1.55 * t)
            y_v = 4.85 + 1.95 * t
            for k in range(30):
                z0 = (NAVE_Z0 - 2.9) + k * ((NAVE_Z1 + 0.4 - (NAVE_Z0 - 2.9)) / 30.0)
                z1 = z0 + ((NAVE_Z1 + 0.4 - (NAVE_Z0 - 2.9)) / 30.0)
                yield ('shingle' if (j + k) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                    x_v, y_v + 0.11 * _V, z0 + (z1 - z0) * _W
                )))
    # West porch front lower hipped skirt
    for j in range(4):
        t = (j + _W) / 4.0
        z_v = (NAVE_Z0 - 3.35) + 1.05 * t
        hw_s = (NAVE_HW + 1.55) - 1.15 * t
        y_v = 4.85 + 1.85 * t
        for i in range(10):
            u = 2.0 * (i + _U) / 10.0 - 1.0
            yield ('shingle' if (i + j) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                u * hw_s, y_v + 0.11 * _V, z_v
            )))

    # 2. STEEP UPPER OAK-SHINGLE NAVE & APSE ROOF (y = 7.15 .. 16.4 m — classic ~64-deg Carpathian pitch!)
    y_eave_hi = 7.15
    y_ridge_hi = 16.25
    hw_roof = NAVE_HW + 1.35
    for sx in (-1, 1):
        for j in range(18):
            t = (j + _U) / 18.0  # 0 at eave, 1 at ridge
            x_v = sx * hw_roof * (1.0 - t)
            y_v = y_eave_hi + (y_ridge_hi - y_eave_hi) * t + 0.30 * ((1.0 - t) ** 3)
            for k in range(36):
                z0 = (NAVE_Z0 - 2.65) + k * ((NAVE_Z1 + 0.35 - (NAVE_Z0 - 2.65)) / 36.0)
                z1 = z0 + ((NAVE_Z1 + 0.35 - (NAVE_Z0 - 2.65)) / 36.0)
                yield ('shingle' if (j + k) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                    x_v, y_v + 0.12 * _V, z0 + (z1 - z0) * _W
                )))
    # West steep gable hip & East polygonal sanctuary roof hip
    for z_end, z_in, hw_e, y_r in (
        (NAVE_Z0 - 3.2, NAVE_Z0 - 1.4, hw_roof, y_ridge_hi),
        (NAVE_Z1 + 3.6, NAVE_Z1 + 0.3, hw_roof * 0.86, y_ridge_hi - 2.8),
    ):
        for j in range(10):
            t = (j + _W) / 10.0
            z_v = z_end + (z_in - z_end) * t
            hw_s = hw_e * (1.0 - 0.96 * t)
            y_v = y_eave_hi + (y_r - y_eave_hi) * t
            for i in range(10):
                u = 2.0 * (i + _U) / 10.0 - 1.0
                yield ('shingle' if (i + j) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                    u * hw_s, y_v + 0.12 * _V, z_v
                )))
    yield 'ridge', block(-0.18, 0.18, y_ridge_hi + 0.06, y_ridge_hi + 0.42, NAVE_Z0 - 1.5, NAVE_Z1 + 0.4)
    # East gable wrought-iron cross
    yield 'iron', cylinder_y(0.05, y_ridge_hi + 0.3, y_ridge_hi + 2.1, x=0.0, z=NAVE_Z1 + 0.2, sections=8)
    yield 'iron', block(-0.42, 0.42, y_ridge_hi + 1.35, y_ridge_hi + 1.47, NAVE_Z1 + 0.16, NAVE_Z1 + 0.24)

    # 3. SOARING 54-METRE SQUARE OAK BELFRY TOWER (CLOPOTNITA, centered at x=0, zc=-4.8)!
    zc = -4.8
    # Tall shingled square tower shaft rising from nave roof (y = 14.0 .. 24.4 m, half-width 2.05 -> 1.85 m)
    for j in range(12):
        t0, t1 = j / 12.0, (j + 1) / 12.0
        y0 = 13.8 + 10.6 * t0
        y1 = 13.8 + 10.6 * t1
        hw0 = 2.08 - 0.22 * t0
        hw1 = 2.08 - 0.22 * t1
        hw_v = hw0 + (hw1 - hw0) * _V
        for s in (-1, 1):
            role = 'shingle' if j % 2 == 0 else 'shingleDark'
            # Front/Back walls
            yield role, hex_solid(np.column_stack((
                (2.0 * _U - 1.0) * hw_v, y0 + (y1 - y0) * _V, zc + s * (hw_v - 0.12 + 0.12 * _W)
            )))
            # Left/Right walls
            yield role, hex_solid(np.column_stack((
                s * (hw_v - 0.12 + 0.12 * _W), y0 + (y1 - y0) * _V, zc + (2.0 * _U - 1.0) * hw_v
            )))

    # Cantilevered Open Watch-Gallery (Foisor, y = 24.2 .. 27.6 m) — iconic flaring wooden bell-chamber!
    # Corbelled wooden bracket floor flaring outward from hw=1.86 to hw=2.65 m!
    for k in range(3):
        hw_c = 1.95 + k * 0.28
        yield 'trim', block(-hw_c, hw_c, 24.2 + k * 0.22, 24.42 + k * 0.22, zc - hw_c, zc + hw_c)
    # Gallery timber balustrade & 16 carved gallery arcade posts (4 per face!)
    hw_g = 2.62
    for s in (-1, 1):
        yield 'logA', block(-hw_g, hw_g, 24.86, 25.85, zc + s * hw_g - 0.08, zc + s * hw_g + 0.08)
        yield 'logA', block(s * hw_g - 0.08, s * hw_g + 0.08, 24.86, 25.85, zc - hw_g, zc + hw_g)
        for p_off in (-hw_g + 0.15, -0.9, 0.9, hw_g - 0.15):
            yield 'trim', block(p_off - 0.10, p_off + 0.10, 24.86, 27.55, zc + s * hw_g - 0.10, zc + s * hw_g + 0.10)
            yield 'trim', block(s * hw_g - 0.10, s * hw_g + 0.10, 24.86, 27.55, zc + p_off - 0.10, zc + p_off + 0.10)
    # Flared eaves roof collar crowning the watch-gallery (y = 27.4 .. 29.2 m)
    for s in (-1, 1):
        for j in range(4):
            t = (j + _W) / 4.0
            d_v = (hw_g + 0.55) - 1.25 * t
            y_v = 27.45 + 1.85 * t
            yield ('shingle' if j % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                (2.0 * _U - 1.0) * d_v, y_v + 0.12 * _V, zc + s * d_v
            )))
            yield ('shingle' if j % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                s * d_v, y_v + 0.12 * _V, zc + (2.0 * _U - 1.0) * d_v
            )))

    # 4. FOUR FLANKING CORNER TURRET SPIRELETS (TURNULETE — Maramures Village Council symbol!)
    for sx in (-1, 1):
        for sz in (-1, 1):
            tx, tz = sx * 2.25, zc + sz * 2.25
            # Slender hexagonal turret drum + needle mini-spire (y = 27.8 .. 36.2 m!)
            yield 'logB', cylinder_y(0.42, 27.8, 30.2, x=tx, z=tz, sections=8)
            for j in range(6):
                t0, t1 = j / 6.0, (j + 1) / 6.0
                r0 = 0.52 * (1.0 - t0) + 0.04 * t0
                r1 = 0.52 * (1.0 - t1) + 0.04 * t1
                y0 = 30.1 + 5.8 * t0
                y1 = 30.1 + 5.8 * t1
                for i in range(6):
                    ang = (i + _U) * tau / 6.0
                    rho = (r0 + (r1 - r0) * _V) * (0.88 + 0.12 * _W)
                    yield ('shingle' if (i + j) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                        tx + rho * np.cos(ang), y0 + (y1 - y0) * _V, tz + rho * np.sin(ang)
                    )))
            yield 'iron', cylinder_y(0.035, 35.8, 37.2, x=tx, z=tz, sections=6)

    # 5. ASTONISHING 22-METRE NEEDLE-SHARP OCTAGONAL GOTHIC OAK-SHINGLE SPIRE (COIF, y = 28.8 .. 51.0 m)!
    # + Wrought-iron Transylvanian spire cross reaching y = 54.0 m!!
    n_sp = 36
    for j in range(n_sp):
        t0, t1 = j / n_sp, (j + 1) / n_sp
        # Gentle concave needle taper from r = 2.05 m down to 0.08 m over 22.2 m height!
        r0 = 2.05 * ((1.0 - t0) ** 1.18) + 0.07 * t0
        r1 = 2.05 * ((1.0 - t1) ** 1.18) + 0.07 * t1
        y0 = 28.8 + 22.2 * t0
        y1 = 28.8 + 22.2 * t1
        for i in range(8):
            ang = (i + _U) * tau / 8.0
            rho = (r0 + (r1 - r0) * _V) * (0.92 + 0.08 * _W)
            yield ('shingle' if (i + j) % 2 == 0 else 'shingleDark'), hex_solid(np.column_stack((
                rho * np.cos(ang), y0 + (y1 - y0) * _V, zc + rho * np.sin(ang)
            )))

    # Wrought-iron crowning finial & double-barred Carpathian cross reaching y = 54.0 m!
    yield 'iron', cylinder_y(0.06, 50.8, 54.0, x=0.0, z=zc, sections=8)
    yield 'gold', cylinder_y(0.24, 50.8, 51.25, x=0.0, z=zc, sections=10)  # Gilded spire apple
    yield 'iron', block(-0.65, 0.65, 52.6, 52.76, zc - 0.05, zc + 0.05)
    yield 'iron', block(-0.38, 0.38, 53.3, 53.44, zc - 0.05, zc + 0.05)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Maramures Surdesti Church."""
    yield from _plinth_and_crib_walls()
    yield from _interior_vault_iconostasis_and_tower_frame()
    yield from _double_eave_roof_and_54m_spire()
