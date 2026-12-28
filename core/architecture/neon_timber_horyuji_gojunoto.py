"""Nara Horyu-ji Five-Story Cypress Pagoda (Gojunoto, c. 670 AD — Oldest Wooden Building on Earth).

Monumental 32.8 m Asuka-period seismic-damped Japanese cypress pagoda in Y-up metres:
- Double-stepped tuff-stone ceremonial plinth (kidan) with 4 cardinal stairways
- Colossal 32 m unbroken heartwood cypress central pendulum column (shinbashira) standing
  independently on its underground heart-stone (shinso) as a seismic tuned mass damper
- Dramatic Asuka-period steep pyramidal taper across 5 square stories (5th story is half
  the width of the 1st story!) plus ground-floor wraparound mokoshi skirt veranda
- Authentic 7th-century Asuka-yo carpentry: crimson entasis columns (dobari), white shikkui
  plaster walls, swastika-fret (manji-kuzushi) balconies propped by inverted-V jinji struts,
  and sculpted cloud-shaped kumohijiki bracket arms
- Five deeply-overhanging concave dark clay kawara tile roofs crowned by a towering 10 m
  gilded bronze sorin 9-ring finial with openwork suien water-flame wings (y = 32.8 m).
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

PODIUM_Y = 1.60
# 5 steeply tapering Asuka-period square stories: (y_base, y_eave, wall_hw, roof_out_hw, roof_rise)
STORIES = (
    ( 1.60,  6.20, 4.20, 7.65, 2.25),  # Story 1 (plus mokoshi outer skirt at hw=5.85!)
    ( 8.20, 11.40, 3.60, 6.65, 1.95),  # Story 2
    (13.15, 15.85, 3.05, 5.75, 1.75),  # Story 3
    (17.40, 19.65, 2.55, 4.90, 1.55),  # Story 4
    (21.00, 22.80, 2.05, 4.20, 2.45),  # Story 5 (5th story is ~half the width of 1st!)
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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def asuka_kumohijiki_bracket():
    """Precision 670 AD Asuka-period cloud-shaped kumohijiki bracket assembly.

    Local frame centered on column head (0, 0, 0); cloud cantilever projects along +Z, wall along X:
    1. colCap     — crimson entasis column capital shaft (y in [-0.75, 0.0])
    2. daito      — large square Asuka capital bearing block (y in [0.0, 0.24]) with cross-rebate seat
    3. hijiki     — transverse bow-curved Asuka bracket arm along X seated in daito (y in [0.12, 0.36])
    4. kumohijiki — iconic sculpted cloud-scroll cantilevered lever arm projecting along +Z!
    5. kumoto     — sculpted cloud-lobed bearing block perched atop the kumohijiki nose (z=+0.86)
    6. makito (x2) — twin outer square bearing dishes on transverse hijiki tips
    7. keta       — horizontal eave purlin beam seated across the cloud bearing block at y=[0.74, 1.02]
    """
    # 1. Crimson entasis column head
    yield 'column', cylinder_y(0.24, -0.75, 0.0, sections=16)

    # 2. Daito (large square capital block with top cross-rebate at y=0.12)
    daito_prof = [
        (-0.24, 0.0), (0.24, 0.0), (0.28, 0.24), (0.11, 0.24),
        (0.11, 0.12), (-0.11, 0.12), (-0.11, 0.24), (-0.28, 0.24),
    ]
    yield 'daito', extrude_profile(daito_prof, 0.48)

    # 3. Transverse Asuka hijiki arm along X (notched on top at x=[-0.11, 0.11] to lock kumohijiki)
    hi_prof = [
        (-0.82, 0.26), (-0.64, 0.14), (-0.11, 0.14), (-0.11, 0.12),
        (0.11, 0.12), (0.11, 0.14), (0.64, 0.14), (0.82, 0.26),
        (0.82, 0.36), (0.11, 0.36), (0.11, 0.26), (-0.11, 0.26),
        (-0.11, 0.36), (-0.82, 0.36),
    ]
    yield 'hijiki', extrude_profile(hi_prof, 0.22)

    # 4. Iconic 670 AD Sculpted Cloud-Shaped Kumohijiki Cantilever Arm projecting along +Z!
    # Sweeping double-lobed Asuka cloud scroll curling gracefully forward to Z=+1.18!
    kumo_prof = [
        (-0.68, 0.26), (0.42, 0.26), (0.66, 0.16), (0.94, 0.22),
        (1.18, 0.38), (1.04, 0.54), (0.82, 0.48), (0.66, 0.60),
        (0.32, 0.56), (-0.68, 0.56),
    ]
    kumo = extrude_profile(kumo_prof, 0.22)
    vx, vy, vz = kumo.vertices.T
    kumo.vertices = np.column_stack((-vz, vy, vx))
    yield 'kumohijiki', kumo

    # 5. Sculpted cloud-lobed bearing block (kumoto) seated atop kumohijiki nose (z=[0.66, 1.06], y=[0.54, 0.74])
    yield 'kumoto', block(-0.16, 0.16, 0.54, 0.74, 0.66, 1.06)

    # 6. Twin outer makito bearing dishes on transverse hijiki tips (x = +/- 0.68, y = [0.36, 0.48])
    for sx in (-0.68, 0.68):
        yield 'makito', block(sx - 0.12, sx + 0.12, 0.36, 0.48, -0.12, 0.12)

    # 7. Horizontal overhanging eave purlin (keta) resting directly on kumoto (y=[0.74, 1.02], z=[0.72, 1.00])
    yield 'keta', block(-1.15, 1.15, 0.74, 1.02, 0.72, 1.00)


def _kidan_shinbashira_and_shumisen():
    """Double-tiered tuff-stone kidan podium, colossal 32m seismic shinbashira mast & Shumisen altar."""
    # Gravel temple precinct & double-stepped pale tuff-stone kidan podium (y = 0 .. PODIUM_Y)
    yield 'gravel', block(-16.0, 16.0, -0.45, 0.0, -16.0, 16.0)
    yield 'stone', block(-8.4, 8.4, 0.0, 0.65, -8.4, 8.4)
    yield 'stoneLight', block(-7.6, 7.6, 0.65, PODIUM_Y - 0.16, -7.6, 7.6)
    yield 'stoneCap', block(-7.8, 7.8, PODIUM_Y - 0.16, PODIUM_Y, -7.8, 7.8)
    # Four cardinal stone stairways ascending the kidan podium
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        for st in range(6):
            z0 = -7.8 - 2.1 + st * 0.35
            sy = (st + 1) * (PODIUM_Y / 6.0)
            yield 'stoneLight', rot_y(block(-1.55, 1.55, 0.0, sy, z0, z0 + 0.35), ang)
        for sx in (-1.75, 1.75):
            yield 'stone', rot_y(block(sx - 0.18, sx + 0.18, 0.0, PODIUM_Y, -9.95, -7.75), ang)

    # Underground Granite Heart-Stone (Shinso) + COLOSSAL 32-METRE SEISMIC SHINBASHIRA CENTRAL MAST!
    # Independently grounded at y=0.20, tapering gently from r=0.46 m to r=0.22 m straight up into the sorin spire!
    yield 'stoneDark', cylinder_y(1.15, 0.0, PODIUM_Y + 0.25, sections=16)
    # Build 6 tapered heartwood hinoki cypress drum sections forming one continuous unbroken central pendulum column!
    for seg in range(8):
        t0, t1 = seg / 8.0, (seg + 1) / 8.0
        y0 = PODIUM_Y + 0.20 + 29.8 * t0
        y1 = PODIUM_Y + 0.20 + 29.8 * t1
        rad = 0.46 - 0.24 * (0.5 * (t0 + t1))
        yield 'shinbashira', cylinder_y(rad, y0, y1, sections=16)

    # Ground-Floor Four-Sided Clay & Gilt Mount Sumeru Sanctuary Altar (Shumisen) encircling the shinbashira!
    yield 'stone', block(-2.35, 2.35, PODIUM_Y, PODIUM_Y + 0.85, -2.35, 2.35)
    yield 'plaster', block(-2.05, 2.05, PODIUM_Y + 0.85, PODIUM_Y + 2.35, -2.05, 2.05)
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        # Gilded seated Buddhist statues in each of the 4 cardinal Sumeru diorama tableaux!
        yield 'gold', rot_y(cylinder_y(0.32, PODIUM_Y + 0.88, PODIUM_Y + 1.85, x=0.0, z=-2.20, sections=10), ang)
        for sx in (-0.72, 0.72):
            yield 'gold', rot_y(cylinder_y(0.18, PODIUM_Y + 0.88, PODIUM_Y + 1.55, x=sx, z=-2.18, sections=8), ang)


def _pagoda_stories_mokoshi_and_roofs():
    """Ground mokoshi skirt + all 5 steeply tapering Asuka-period stories, kumohijiki brackets & roofs."""
    # 1. Ground-Floor Wraparound Mokoshi Skirt Veranda (hw = 5.85 m, y = PODIUM_Y .. 4.45 m)!
    m_hw = 5.85
    for face_idx in range(4):
        ang = face_idx * pi / 2.0
        for cx in (-m_hw, -3.5, -1.15, 1.15, 3.5):
            yield 'stone', rot_y(cylinder_y(0.28, PODIUM_Y, PODIUM_Y + 0.16, x=cx, z=-m_hw, sections=10), ang)
            yield 'column', rot_y(cylinder_y(0.15, PODIUM_Y + 0.16, 4.35, x=cx, z=-m_hw, sections=12), ang)
        yield 'keta', rot_y(block(-m_hw - 0.2, m_hw + 0.2, 4.25, 4.52, -m_hw - 0.16, -m_hw + 0.16), ang)
        # Mokoshi dark clay-tile skirt roof sweeping from hw=6.75 up to Story 1 wall hw=4.20!
        for j in range(5):
            t = (j + _W) / 5.0
            d_val = -(6.75 - (6.75 - 4.15) * t)
            hs = 6.75 - (6.75 - 4.15) * t
            for i in range(18):
                u = 2.0 * (i + _U) / 18.0 - 1.0
                y_r = 4.45 + 1.15 * (0.45 * t + 0.55 * t * t) + 0.26 * (u ** 6) * ((1.0 - t) ** 2)
                yield ('kawara' if (i + j) % 2 == 0 else 'kawaraDark'), rot_y(
                    hex_solid(np.column_stack((u * hs, y_r + 0.10 * _V, d_val))), ang
                )

    # 2. All 5 Steeply Tapering Asuka-Period Pagoda Stories!
    for s_idx, (y_base, y_eave, hw_w, hw_out, rise) in enumerate(STORIES):
        hw_next = STORIES[s_idx + 1][2] if s_idx < 4 else 0.36
        # Number of bays along each face (3 bays on stories 1-4, 2 bays on narrow 5th story -> classic Horyu-ji!)
        n_bays = 3 if s_idx < 4 else 2
        col_xs = np.linspace(-hw_w, hw_w, n_bays + 1)

        # Interior structural timber floor deck ring leaving a CLEAR SEISMIC AIR-GAP around shinbashira!
        if s_idx > 0:
            for face_idx in range(4):
                ang = face_idx * pi / 2.0
                # Ring floor deck spans from r_gap = 0.72 m (strictly clearing shinbashira r<=0.46 m!) out to hw_w
                yield 'board', rot_y(block(-hw_w, hw_w, y_base - 0.18, y_base, -hw_w, -0.78), ang)
                # Heavy radial & tangential structural tie-beams framing the seismic shaft around shinbashira
                yield 'keta', rot_y(block(-hw_w, hw_w, y_base - 0.52, y_base - 0.18, -0.95, -0.72), ang)
                yield 'keta', rot_y(block(-hw_w, hw_w, y_eave - 0.65, y_eave - 0.25, -hw_w + 0.15, -hw_w + 0.45), ang)

        for face_idx in range(4):
            ang = face_idx * pi / 2.0
            # Crimson entasis columns (dobari) + white shikkui plaster walls + central doorway on Story 1!
            for cx in col_xs[:-1]:
                yield 'column', rot_y(cylinder_y(0.22 - 0.015 * s_idx, y_base, y_eave - 0.45, x=cx, z=-hw_w, sections=12), ang)
                # Iconic 670 AD Asuka cloud-shaped kumohijiki bracket cluster crowning every perimeter column!
                sc = 0.78 - 0.05 * s_idx
                yield 'daito', rot_y(block(cx - 0.22 * sc, cx + 0.22 * sc, y_eave - 0.55, y_eave - 0.34,
                                           -hw_w - 0.22 * sc, -hw_w + 0.22 * sc), ang)
                yield 'kumohijiki', rot_y(block(cx - 0.11 * sc, cx + 0.11 * sc, y_eave - 0.34, y_eave - 0.08,
                                                -hw_w - 1.15 * sc, -hw_w + 0.45 * sc), ang)
                yield 'hijiki', rot_y(block(cx - 0.72 * sc, cx + 0.72 * sc, y_eave - 0.26, y_eave - 0.04,
                                            -hw_w - 0.85 * sc, -hw_w - 0.55 * sc), ang)

            # White shikkui plaster wall infill & crimson framing lintels
            if s_idx == 0:
                yield 'plaster', rot_y(block(-hw_w + 0.2, -0.95, y_base, y_eave - 0.55, -hw_w - 0.06, -hw_w + 0.08), ang)
                yield 'plaster', rot_y(block(0.95, hw_w - 0.2, y_base, y_eave - 0.55, -hw_w - 0.06, -hw_w + 0.08), ang)
                yield 'plaster', rot_y(block(-0.95, 0.95, y_base + 2.4, y_eave - 0.55, -hw_w - 0.06, -hw_w + 0.08), ang)
            else:
                yield 'plaster', rot_y(block(-hw_w + 0.18, hw_w - 0.18, y_base, y_eave - 0.55, -hw_w - 0.06, -hw_w + 0.08), ang)
                # Iconic Asuka-period swastika-fret (manji-kuzushi) crimson balcony & inverted-V jinji props!
                b_hw = hw_w + 0.78
                yield 'board', rot_y(block(-b_hw, b_hw, y_base - 0.10, y_base + 0.06, -b_hw, -hw_w), ang)
                yield 'column', rot_y(block(-b_hw, b_hw, y_base + 0.72, y_base + 0.84, -b_hw - 0.06, -b_hw + 0.06), ang)
                yield 'column', rot_y(block(-b_hw, b_hw, y_base + 0.26, y_base + 0.36, -b_hw - 0.05, -b_hw + 0.05), ang)
                for bx in np.linspace(-b_hw + 0.15, b_hw - 0.15, 6):
                    yield 'column', rot_y(block(bx - 0.05, bx + 0.05, y_base, y_base + 0.84, -b_hw - 0.05, -b_hw + 0.05), ang)
                # Signature inverted-V jinji struts propping the upper balconies!
                for jx in (-hw_w * 0.55, hw_w * 0.55):
                    for d in (-1, 1):
                        js = hex_solid(np.column_stack((
                            jx + d * (0.28 * _V) + (-0.05 + 0.10 * _U),
                            y_base - 0.65 + 0.65 * _V,
                            -b_hw + 0.18 + 0.10 * _W,
                        )))
                        yield 'hijiki', rot_y(js, ang)

            # Deeply-Overhanging Concave Dark Clay Kawara Tile Pagoda Roof Slope + Exposed Taruki Rafters!
            n_r = 7 if s_idx == 4 else 6
            n_u = max(12, 24 - 2 * s_idx)
            flare = 0.85 - 0.07 * s_idx
            for j in range(n_r):
                t = (j + _W) / n_r  # 0 at outer eave, 1 at inner upper wall
                d_val = -(hw_out - (hw_out - hw_next) * t)
                hs = hw_out - (hw_out - hw_next) * t
                for i in range(n_u):
                    u = 2.0 * (i + _U) / n_u - 1.0
                    y_r = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                    yield ('kawara' if (i + j) % 2 == 0 else 'kawaraDark'), rot_y(
                        hex_solid(np.column_stack((u * hs, y_r + 0.13 * _V, d_val))), ang
                    )
                    if i % 2 == 0:
                        ur = 2.0 * (i + 0.30 + 0.40 * _U) / n_u - 1.0
                        yr = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * (ur ** 6) * ((1.0 - t) ** 2)
                        yield 'roll', rot_y(hex_solid(np.column_stack((ur * hs, yr + 0.13 + 0.07 * _V, d_val))), ang)
                        if j < 3:
                            yield 'rafter', rot_y(hex_solid(np.column_stack((ur * hs, yr - 0.16 + 0.16 * _V, d_val))), ang)

            # Sweeping corner hip ridge (kudari-mune) & bronze corner wind-bell (futaku)
            for k in range(8):
                t = (k + _W) / 8.0
                d_c = hw_out - (hw_out - hw_next) * t
                y_c = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * ((1.0 - t) ** 2)
                yield 'ridge', rot_y(hex_solid(np.column_stack((
                    d_c - 0.14 + 0.28 * _U, y_c + 0.13 + 0.26 * _V, -d_c - 0.14 + 0.28 * _W
                ))), ang)
            yield 'gold', rot_y(cylinder_y(0.10, y_eave + flare - 0.45, y_eave + flare - 0.12,
                                           x=hw_out - 0.08, z=-(hw_out - 0.08), sections=8), ang)


def _ten_metre_gilded_sorin_spire():
    """Towering 9.5 m gilded bronze sorin finial (roban, fukubachi, 9 kurin rings, suien flames & hoju)."""
    y0 = STORIES[-1][1] + STORIES[-1][4] - 0.15  # ~25.10 m
    # Square dew-basin (roban) + inverted bowl (fukubachi) + lotus dish (ukebana)
    yield 'bronze', block(-1.05, 1.05, y0, y0 + 0.55, -1.05, 1.05)
    yield 'gold', cylinder_y(0.82, y0 + 0.55, y0 + 1.05, sections=14)
    yield 'bronze', cylinder_y(0.95, y0 + 1.05, y0 + 1.35, sections=14)
    # Central bronze mast shaft rising from y0+1.35 up to y = 33.0 m!
    yield 'bronze', cylinder_y(0.18, y0 + 1.35, y0 + 7.45, sections=12)
    # EXACT 9 SACRED RINGS (Kurin) stacked rhythmically up the spire!
    for k in range(9):
        yr = y0 + 1.65 + k * 0.44
        rr = 0.72 - 0.025 * k
        yield 'gold', cylinder_y(rr, yr, yr + 0.18, sections=16)
    # Iconic Openwork Water-Flame Wings (Suien) radiating in 4 cardinal directions near the top!
    y_su = y0 + 5.75
    for ang in (0.0, pi / 2.0):
        wing = block(-0.88, 0.88, y_su, y_su + 1.05, -0.05, 0.05)
        yield 'gold', rot_y(wing, ang)
    # Sacred Dragon-Carriage (Ryusha) & Crowning Flame Jewel (Hoju) reaching y = 33.1 m!
    yield 'gold', cylinder_y(0.32, y0 + 6.95, y0 + 7.42, sections=12)
    yield 'gold', cylinder_y(0.14, y0 + 7.42, y0 + 8.05, sections=10)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Nara Horyu-ji Five-Story Pagoda."""
    yield from _kidan_shinbashira_and_shumisen()
    yield from _pagoda_stories_mokoshi_and_roofs()
    yield from _ten_metre_gilded_sorin_spire()
