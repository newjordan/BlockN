"""Aizu Sazaedo Double-Helix Timber Spiral Tower (1796, Fukushima, Japan).

Extraordinary Edo-period hexagonal all-timber double-helix pilgrimage pagoda in Y-up metres:
- Hexagonal stone plinth (kidan) with twin entry/exit stairs beneath a curved karahafu porch
- Six towering continuous central cedar masts (shinbashira, r=1.85 m) & 12 outer wall columns
- True mathematical DNA-like double-helix spiral timber ramp (r in [1.9, 4.65] m, 1.5 full turns,
  180 deg out of phase -> 3.0 m clear headroom between intertwined ascending & descending corridors!)
- Ascending & descending helices unite cleanly at the summit via an arched Taiko-bashi drum
  bridge over the central hexagonal light-well, lined by 33 gilded Kannon pilgrimage niches
- Hexagonal clapboard & white-plaster walls with spiral-stepped lattice windows, intermediate
  mokoshi skirts, sweeping hexagonal kawara tile roof with upturned corners, and gilded hoju finial.
"""
from math import cos, pi, sin, tan, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

T6 = tan(pi / 6)  # tan(30 deg) for regular hexagon
PODIUM_Y = 0.85
R_CORE = 1.85
R_OUTER = 4.85
RAMP_BASE_Y = 0.90
RAMP_TOP_Y = 9.90     # 9.0 m rise over 1.5 turns -> 6.0 m pitch per turn -> 3.0 m clear headroom!
HELIX_TURNS = 1.5
EAVE_TOP_Y = 11.40


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def turn_hex(mesh, face_idx):
    return rot_y(mesh, face_idx * pi / 3.0)


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def helix_cantilever_joint():
    """Precision double-helix radial ramp cantilever + slotted core column + spiral stringer joint.

    Local frame centered on a central hexagonal cedar core mast (X=0, Z=0); radial ramp projects along +X:
    1. col_lo / col_cheeks / col_hi — slotted square core mast (0.36x0.36 m) with clean through-mortise
       at y in [0.0, 0.34], Z in [-0.09, 0.09]
    2. cantilever — tapered cantilevered radial oak bracket piercing the column (-0.28..+2.10 m) with
       stepped diagonal corbel underside and flat upper bearing seat at y=0.34
    3. stringer — slanted spiral ramp stringer (running along Z, sloped 15 deg) birdsmouth-notched
       directly onto the cantilever at x in [0.95, 1.25], y=0.26..0.54
    4. rampUp (x3) — three angled cedar ramp deck planks + raised oak anti-slip foot cleats (cleat)
    5. pin (x2) — twin vertical oak locking pegs securing the cantilever tenon inside the core column!
    """
    # 1. Slotted hexagonal core column segments forming mortise slot y=[0.0, 0.34], Z=[-0.09, 0.09]
    yield 'corePost', block(-0.18, 0.18, -0.85, 0.0, -0.18, 0.18)
    for sz in (-1, 1):
        lo_z, hi_z = sorted((sz * 0.09, sz * 0.18))
        yield 'corePost', block(-0.18, 0.18, 0.0, 0.34, lo_z, hi_z)
    yield 'corePost', block(-0.18, 0.18, 0.34, 1.25, -0.18, 0.18)

    # 2. Tapered cantilevered radial ramp bracket piercing the core mast along +X
    cant_prof = [
        (-0.28, 0.0), (0.35, 0.0), (0.55, 0.04), (2.10, 0.16),
        (2.10, 0.34), (1.25, 0.34), (1.25, 0.26), (0.95, 0.26),
        (0.95, 0.34), (-0.28, 0.34),
    ]
    yield 'cantilever', extrude_profile(cant_prof, 0.18)

    # 3. Slanted spiral ramp stringer running along Z (z in [-1.1, +1.1]) seated in cantilever notch x=[0.95, 1.25]
    slope = 0.24
    str_prof = [
        (-1.10, 0.26 - 1.10 * slope), (1.10, 0.26 + 1.10 * slope),
        (1.10, 0.54 + 1.10 * slope), (-1.10, 0.54 - 1.10 * slope),
    ]
    st = extrude_profile(str_prof, 0.30)
    # Rotate from XY plane to YZ plane centered at x = 1.10
    vx, vy, vz = st.vertices.T
    st.vertices = np.column_stack((1.10 - vz, vy, vx))
    yield 'stringer', st

    # 4. Three stepped cedar ramp planks & raised anti-slip oak cleats sitting flush atop stringer
    for k in (-1, 0, 1):
        zc = k * 0.52
        y_base = 0.54 + zc * slope
        plank = hex_solid(np.column_stack((
            0.22 + 1.80 * _U,
            y_base + slope * (-0.24 + 0.48 * _W) + 0.08 * _V,
            zc - 0.24 + 0.48 * _W,
        )))
        yield 'rampUp', plank
        cleat = hex_solid(np.column_stack((
            0.26 + 1.72 * _U,
            y_base + 0.08 + 0.055 * _V,
            zc - 0.04 + 0.08 * _W,
        )))
        yield 'cleat', cleat

    # 5. Twin oak draw-bore pegs locking the cantilever inside the core column (x = +/- 0.08, y = 0.17)
    for px in (-0.08, 0.08):
        yield 'pin', block(px - 0.03, px + 0.03, 0.14, 0.20, -0.24, 0.24)


def _plinth_and_porch():
    """Hexagonal stone plinth (kidan), ground apron, twin entry/exit stairs & karahafu porch."""
    yield 'gravel', cylinder_y(10.5, -0.45, 0.0, sections=24)
    # Hexagonal dressed stone podium (apothem 5.4 m, y = 0.0 .. PODIUM_Y)
    for face_idx in range(6):
        r_w = 0.08 + 5.45 * _W
        wedge = hex_solid(np.column_stack((
            (2.0 * _U - 1.0) * (T6 * r_w),
            PODIUM_Y * _V,
            r_w,
        )))
        yield 'stone', turn_hex(wedge, face_idx)
        hw = 5.55 * T6
        yield 'stoneCap', turn_hex(block(-hw, hw, PODIUM_Y - 0.16, PODIUM_Y, 5.15, 5.55), face_idx)

    # Front (-Z) covered Edo entrance porch with twin stone stairways (left=Entry, right=Exit!)
    for sx in (-1, 1):
        for step in range(4):
            z0 = -5.55 - 1.6 + step * 0.40
            y_st = (step + 1) * (PODIUM_Y / 4.0)
            lo_x, hi_x = sorted((sx * 0.25, sx * 2.15))
            yield 'stoneLight', block(lo_x, hi_x, 0.0, y_st, z0, z0 + 0.40)
        # Porch cedar columns supporting the curved karahafu entrance canopy
        yield 'outerPost', cylinder_y(0.16, PODIUM_Y, 4.15, x=sx * 2.15, z=-7.05, sections=12)
        yield 'beam', block(sx * 2.15 - 0.14, sx * 2.15 + 0.14, 3.85, 4.18, -7.25, -4.85)
    yield 'beam', block(-2.35, 2.35, 3.85, 4.20, -7.22, -6.92)
    # Iconic undulating Japanese karahafu entrance canopy roof (x in [-2.75, 2.75], z in [-7.5, -4.9])
    for j in range(16):
        u = 2.0 * (j + _U) / 16.0 - 1.0
        au = np.abs(u)
        # Authentic cusped karahafu cosine-bell undulation!
        y_k = 4.22 + 1.38 * (0.5 * (1.0 + np.cos(pi * au))) ** 1.45
        for k in range(6):
            z_k = -7.55 + (2.75) * (k + _W) / 6.0
            yield ('kawara' if (j + k) % 2 else 'kawaraDark'), hex_solid(np.column_stack((
                2.75 * u, y_k + 0.12 * _V, z_k
            )))


def _double_helix_ramps_and_core():
    """True DNA-like double-helix spiral timber ramps + 6 core masts + Taiko drum bridge + 33 Kannon niches."""
    # 1. Six towering continuous central cedar masts (shinbashira) at hexagonal core vertices (r = R_CORE)
    for i in range(6):
        ang = i * pi / 3.0 + pi / 6.0
        cx, cz = R_CORE * cos(ang), R_CORE * sin(ang)
        yield 'corePost', cylinder_y(0.20, PODIUM_Y, EAVE_TOP_Y + 2.6, x=cx, z=cz, sections=14)
        # Outer hexagonal perimeter corner & mid-face columns (12 total!)
        ox, oz = R_OUTER * cos(ang), R_OUTER * sin(ang)
        yield 'outerPost', cylinder_y(0.19, PODIUM_Y, EAVE_TOP_Y, x=ox, z=oz, sections=12)
        ang_mid = ang + pi / 6.0
        mx, mz = (R_OUTER * cos(pi / 6.0)) * cos(ang_mid), (R_OUTER * cos(pi / 6.0)) * sin(ang_mid)
        yield 'outerPost', cylinder_y(0.16, PODIUM_Y, EAVE_TOP_Y, x=mx, z=mz, sections=10)

    # 2. TWO INTERTWINED SPIRAL RAMP HELICES (phase 0 = Ascending, phase pi = Descending!)
    # 1.5 full turns (540 deg), subdivided into 90 crisp radial steps per helix -> 180 steps total!
    n_steps = 90
    total_ang = HELIX_TURNS * tau
    ap_inner = R_OUTER * cos(pi / 6.0)
    r_in = R_CORE + 0.14
    r_out = ap_inner - 0.22  # Strictly inside the inscribed hexagonal wall apothem (zero poke-through!)

    for helix_idx, (phase, deck_role, rail_role) in enumerate((
        (0.0, 'rampUp', 'railUp'),
        (pi,  'rampDown', 'railDown'),
    )):
        for k in range(n_steps):
            f0 = k / n_steps
            f1 = (k + 1) / n_steps
            a0 = phase - pi / 2.0 + total_ang * f0
            a1 = phase - pi / 2.0 + total_ang * f1
            y0 = RAMP_BASE_Y + (RAMP_TOP_Y - RAMP_BASE_Y) * f0
            y1 = RAMP_BASE_Y + (RAMP_TOP_Y - RAMP_BASE_Y) * f1

            # Sloped radial ramp deck plank wedge spanning r in [r_in, r_out]
            ang = a0 + (a1 - a0) * _W
            y_surf = y0 + (y1 - y0) * _W
            rho = r_in + (r_out - r_in) * _U
            plank = hex_solid(np.column_stack((
                rho * np.cos(ang),
                y_surf - 0.14 + 0.14 * _V,
                rho * np.sin(ang),
            )))
            yield deck_role, plank

            # Anti-slip raised oak foot-cleat every 2nd step
            if k % 2 == 0:
                ang_c = a0 + 0.35 * (a1 - a0) + 0.30 * (a1 - a0) * _W
                y_c = y0 + 0.50 * (y1 - y0)
                yield 'cleat', hex_solid(np.column_stack((
                    (r_in + 0.12 + (r_out - r_in - 0.24) * _U) * np.cos(ang_c),
                    y_c + 0.055 * _V,
                    (r_in + 0.12 + (r_out - r_in - 0.24) * _U) * np.sin(ang_c),
                )))

            # Radial cantilevered timber floor joist bracket underneath every 3rd step!
            if k % 3 == 0:
                ang_b = a0 + 0.5 * (a1 - a0)
                ym = 0.5 * (y0 + y1)
                ca, sa = cos(ang_b), sin(ang_b)
                joist = hex_solid(np.column_stack((
                    (R_CORE - 0.05 + (r_out - R_CORE + 0.05) * _U) * ca - (-0.07 + 0.14 * _W) * sa,
                    ym - 0.38 + 0.24 * _V,
                    (R_CORE - 0.05 + (r_out - R_CORE + 0.05) * _U) * sa + (-0.07 + 0.14 * _W) * ca,
                )))
                yield 'cantilever', joist

            # Inner spiral cedar balustrade rail & balusters along the open central light-well!
            r_rail = r_in + 0.08
            yield rail_role, hex_solid(np.column_stack((
                (r_rail - 0.04 + 0.08 * _U) * np.cos(ang),
                y_surf + 0.88 + 0.09 * _V,
                (r_rail - 0.04 + 0.08 * _U) * np.sin(ang),
            )))
            if k % 3 == 0:
                am = 0.5 * (a0 + a1)
                ym = 0.5 * (y0 + y1)
                yield rail_role, cylinder_y(0.045, ym, ym + 0.90, x=r_rail * cos(am), z=r_rail * sin(am), sections=8)

            # 33 Gilded Buddhist Kannon Pilgrimage Niche Shrines lining the ascending outer wall!
            if helix_idx == 0 and k % 3 == 1 and k // 3 < 33:
                am = 0.5 * (a0 + a1)
                ym = 0.5 * (y0 + y1) + 0.45
                rn = r_out - 0.08
                nx, nz = rn * cos(am), rn * sin(am)
                yield 'niche', rot_y(block(-0.10, 0.10, ym, ym + 0.92, -0.26, 0.26), -am).apply_translation([nx, 0.0, nz])
                yield 'gold', cylinder_y(0.09, ym + 0.12, ym + 0.72, x=(rn - 0.06) * cos(am), z=(rn - 0.06) * sin(am), sections=8)

    # 3. Summit Arched Taiko-Bashi Drum Bridge spanning over the central hexagonal core uniting both helices!
    # At f=1.0, ascending helix ends at angle -pi/2 + 3*pi = +pi/2 (z = +r_in),
    # descending helix ends at angle pi/2 + 3*pi = -pi/2 (z = -r_in) -> bridge runs cleanly along Z!
    for j in range(12):
        t0, t1 = j / 12.0, (j + 1) / 12.0
        t = t0 + (t1 - t0) * _W
        zb = -r_in - 0.25 + (2.0 * r_in + 0.50) * t
        # Graceful drum-bridge arch peaking +0.85 m over the center light-well!
        yb = RAMP_TOP_Y + 0.85 * (1.0 - (2.0 * t - 1.0) ** 2)
        yield 'bridge', hex_solid(np.column_stack((-0.92 + 1.84 * _U, yb - 0.16 + 0.16 * _V, zb)))
        for sx in (-0.88, 0.88):
            yield 'gold', hex_solid(np.column_stack((sx - 0.04 + 0.08 * _U, yb + 0.82 + 0.08 * _V, zb)))


def _hex_enclosure_and_roofs():
    """Hexagonal exterior walls with spiral-stepped windows, intermediate skirts & steep hexagonal roof."""
    ap = R_OUTER * cos(pi / 6.0)  # Inscribed apothem of outer hexagon (~4.20 m)
    hw = ap * T6                  # Half-width of each hexagonal wall face (~2.42 m)

    # 1. Six exterior hexagonal wall faces with timber clapboards, white plaster & spiral lattice windows!
    for face_idx in range(6):
        # Lower solid timber dado + white plaster bays + spiral-stepped window bands
        for story in range(3):
            y0 = PODIUM_Y + story * 3.50
            y1 = y0 + 3.50
            if story == 0 and face_idx == 3:
                # Front entrance face (-Z): twin portals for Entry & Exit!
                yield 'plaster', turn_hex(block(-hw, -1.85, y0, y1, ap - 0.10, ap + 0.10), face_idx)
                yield 'plaster', turn_hex(block(1.85, hw, y0, y1, ap - 0.10, ap + 0.10), face_idx)
                yield 'plaster', turn_hex(block(-0.22, 0.22, y0, y1, ap - 0.10, ap + 0.10), face_idx)
                yield 'plaster', turn_hex(block(-1.85, 1.85, y0 + 2.45, y1, ap - 0.10, ap + 0.10), face_idx)
            else:
                yield 'wall', turn_hex(block(-hw, hw, y0, y0 + 1.15, ap - 0.10, ap + 0.10), face_idx)
                yield 'plaster', turn_hex(block(-hw, hw, y0 + 1.15, y1 - 0.25, ap - 0.08, ap + 0.08), face_idx)
                # Spiral-rising distinctive Edo lattice window tracing the internal double-helix slope!
                wy_off = 0.22 * (face_idx % 3)
                yield 'window', turn_hex(block(-0.92, 0.92, y0 + 1.35 + wy_off, y0 + 2.45 + wy_off, ap + 0.04, ap + 0.14), face_idx)
                for mx in (-0.45, 0.0, 0.45):
                    yield 'beam', turn_hex(block(mx - 0.035, mx + 0.035, y0 + 1.35 + wy_off, y0 + 2.45 + wy_off, ap + 0.08, ap + 0.16), face_idx)
                yield 'beam', turn_hex(block(-hw - 0.06, hw + 0.06, y1 - 0.25, y1, ap - 0.15, ap + 0.15), face_idx)

        # Intermediate hexagonal mokoshi rain-skirt roofs at y = 4.35 m and y = 7.85 m!
        for y_sk, proj in ((4.35, 1.35), (7.85, 1.25)):
            for j in range(4):
                t = (j + _W) / 4.0
                z_d = (ap + proj) - proj * t
                hw_s = z_d * T6
                for i in range(10):
                    u = 2.0 * (i + _U) / 10.0 - 1.0
                    y_s = y_sk + 0.72 * (0.45 * t + 0.55 * t * t) + 0.24 * (u ** 4) * ((1.0 - t) ** 2)
                    yield ('kawara' if (i + j) % 2 else 'kawaraDark'), turn_hex(
                        hex_solid(np.column_stack((u * hw_s, y_s + 0.10 * _V, z_d))), face_idx
                    )
        # Carved eave bracket sets (masu & hijiki) under main crowning hexagonal roof at y = EAVE_TOP_Y - 0.4
        for bx in (-hw * 0.65, 0.0, hw * 0.65):
            yield 'beam', turn_hex(block(bx - 0.16, bx + 0.16, EAVE_TOP_Y - 0.55, EAVE_TOP_Y - 0.35, ap - 0.16, ap + 0.16), face_idx)
            yield 'beam', turn_hex(block(bx - 0.52, bx + 0.52, EAVE_TOP_Y - 0.35, EAVE_TOP_Y - 0.15, ap - 0.12, ap + 0.52), face_idx)

    # 2. Soaring Crowning Steep Hexagonal Kawara Tile Roof (y = 11.35 .. 16.65 m) + Gilded Hoju Finial!
    r_roof_out = ap + 2.35
    y_eave = EAVE_TOP_Y - 0.05
    rise = 5.25
    for face_idx in range(6):
        for j in range(10):
            t = (j + _W) / 10.0
            z_d = r_roof_out - (r_roof_out - 0.32) * t
            hw_r = z_d * T6
            for i in range(16):
                u = 2.0 * (i + _U) / 16.0 - 1.0
                y_r = y_eave + rise * (0.40 * t + 0.60 * t * t) + 0.72 * (u ** 6) * ((1.0 - t) ** 2)
                yield ('kawara' if (i + j) % 2 else 'kawaraDark'), turn_hex(
                    hex_solid(np.column_stack((u * hw_r, y_r + 0.13 * _V, z_d))), face_idx
                )
                if i % 2 == 0:
                    ur = 2.0 * (i + 0.30 + 0.40 * _U) / 16.0 - 1.0
                    yr = y_eave + rise * (0.40 * t + 0.60 * t * t) + 0.72 * (ur ** 6) * ((1.0 - t) ** 2)
                    yield 'roll', turn_hex(hex_solid(np.column_stack((ur * hw_r, yr + 0.13 + 0.08 * _V, z_d))), face_idx)
                    yield 'rafter', turn_hex(hex_solid(np.column_stack((ur * hw_r, yr - 0.16 + 0.16 * _V, z_d))), face_idx)
        # Sweeping hexagonal corner hip ridge
        for k in range(10):
            t = (k + _W) / 10.0
            z_d = r_roof_out - (r_roof_out - 0.32) * t
            xc = z_d * T6
            yc = y_eave + rise * (0.40 * t + 0.60 * t * t) + 0.72 * ((1.0 - t) ** 2)
            yield 'ridge', turn_hex(hex_solid(np.column_stack((
                xc - 0.14 + 0.28 * _U, yc + 0.13 + 0.26 * _V, z_d - 0.14 + 0.28 * _W
            ))), face_idx)

    # Gilded Bronze Lotus & Flame-Jewel Spire Finial (Hoju, y = 16.55 .. 18.45 m)
    y_apex = y_eave + rise
    for idx, (rad, h) in enumerate(((0.62, 0.28), (0.44, 0.26), (0.56, 0.32), (0.34, 0.30), (0.20, 0.32), (0.08, 0.44))):
        y0 = y_apex + sum(hh for _, hh in ((0.62, 0.28), (0.44, 0.26), (0.56, 0.32), (0.34, 0.30), (0.20, 0.32), (0.08, 0.44))[:idx])
        yield 'gold', cylinder_y(rad, y0, y0 + h, sections=12)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Aizu Sazaedo Double-Helix Tower."""
    yield from _plinth_and_porch()
    yield from _double_helix_ramps_and_core()
    yield from _hex_enclosure_and_roofs()
