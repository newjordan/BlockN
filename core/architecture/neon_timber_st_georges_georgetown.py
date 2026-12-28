"""Guyana St. George's Cathedral (Georgetown, 1892) — World's Tallest Free-Standing Greenheart Gothic Cathedral.

Monumental 43.5-metre Tropical Gothic Latin-Cross timber cathedral built from Demerara Greenheart:
- Iconic ivory-white clapboard exterior with slate-blue roofs, crimson-and-cobalt Gothic lancet windows,
  external timber flying-buttress braces & triple-portal West facade with spoked Gothic rose window
- Towering 43.5-metre central crossing tower with four corner pinnacle spirelets, octagonal louvered
  lantern drum, razor-sharp slate-shingled needle spire & gilded Latin cross
- Soaring unpainted Demerara Greenheart & crabwood interior with bundled Gothic nave piers, pointed
  timber arcades, open arch-and-scissor-braced cathedral trusses, nave pews & carved wooden sanctuary altar!
"""
from math import cos, pi, sin

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=10):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.18, h=0.18):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    ax = d / length
    up = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(ax, up)
    s1 /= np.linalg.norm(s1)
    s2 = np.cross(s1, ax)
    s2 /= np.linalg.norm(s2)
    pts = (
        p0[None, :]
        + np.outer(_U * length, ax)
        + np.outer((_V - 0.5) * h, s2)
        + np.outer((_W - 0.5) * w, s1)
    )
    return hex_solid(pts)


def greenheart_hurricane_brace_joint():
    """Precision Demerara Greenheart bundled Gothic nave pier + molded capital + twin arcade arches + tie + king-post!

    Strictly disjoint interlocking solids:
    - Bundled octagonal Demerara Greenheart nave pier (pier, y=0.0..2.12) with top stepped tenon (y=1.84..2.12)
    - Molded Gothic hardwood capital (capital, y=1.68..2.18) notched cleanly around the top tenon!
    - Twin opposing curved Gothic greenheart arcade springer arches (arch_l & arch_r) rising symmetrically
      from the capital crown (y=2.18) outward along -X and +X!
    - Heavy longitudinal clerestory wall-plate tie-beam (tie, x=[-1.45, 1.45], y=[2.95, 3.28]) spanning above!
    - Central Gothic clerestory king-strut (king_post, y=[2.18, 2.95]) & hurricane iron tie-bolt (bolt)!
    """
    # 1. Bundled Demerara Greenheart nave pier (y=0.0..1.84) with central top tenon (y=1.84..2.12)!
    yield 'pier', cylinder_y(0.22, 0.00, 1.84, x=0.0, z=0.0, sections=8)
    yield 'pier', block(-0.08, 0.08, 1.84, 2.12, -0.08, 0.08)

    # 2. Molded Gothic greenheart capital housing pier tenon cleanly (y=1.84..2.18)!
    cap_prof = [
        (-0.22, 1.84), (-0.08, 1.84), (-0.08, 2.12), (0.08, 2.12),
        (0.08, 1.84), (0.22, 1.84), (0.32, 2.06), (0.32, 2.18),
        (-0.32, 2.18), (-0.32, 2.06),
    ]
    yield 'capital', extrude_profile(cap_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.28])
        yield 'capital', block(-0.28, 0.28, 1.84, 2.18, z0, z1)

    # 3. Twin opposing Gothic greenheart arcade springer arches rising cleanly from capital flanks (x outside [-0.14, 0.14])!
    al_prof = [
        (-0.14, 2.18), (-0.32, 2.18), (-0.68, 2.62), (-1.28, 2.95),
        (-1.12, 3.12), (-0.50, 2.76), (-0.14, 2.38),
    ]
    yield 'arch_l', extrude_profile(al_prof, 0.20)
    ar_prof = [
        (0.32, 2.18), (0.14, 2.18), (0.14, 2.38), (0.50, 2.76),
        (1.12, 3.12), (1.28, 2.95), (0.68, 2.62),
    ]
    yield 'arch_r', extrude_profile(ar_prof, 0.20)

    # 4. Central vertical Gothic clerestory king-strut rising squarely from capital (y=2.18..2.95) to tie-beam!
    yield 'king_post', block(-0.12, 0.12, 2.18, 2.95, -0.12, 0.12)

    # 5. Heavy longitudinal clerestory wall-plate tie-beam seated across king-strut & arches (y=2.95..3.28)!
    yield 'tie', block(-1.45, 1.45, 2.95, 3.28, -0.16, 0.16)

    # 6. Forged hurricane wrought-iron transverse locking bolt pinning the king-strut to capital (0.0, 2.55, 0.0)!
    bolt = trimesh.creation.cylinder(radius=0.036, height=0.42, sections=8)
    bolt.apply_translation([0.0, 2.55, 0.0])
    yield 'bolt', bolt


def _cathedral_nave_transepts_and_greenheart_frame():
    """Latin-Cross Tropical Gothic greenheart nave, side aisles, transepts, rose window facade & open scissor roof!"""
    # Georgetown tropical lawn & raised brick/concrete hurricane foundation plinth
    yield 'ground', block(-22.0, 22.0, -0.35, 0.0, -24.5, 22.5)
    y0 = 0.85
    z_front, z_back = -17.8, 15.8
    # Cruciform base plinth (nave 17.6m wide x 33.6m long + transepts 26.8m wide x 10.4m deep)
    yield 'plinth', block(-9.2, 9.2, 0.0, y0, z_front - 0.5, z_back + 0.5)
    yield 'plinth', block(-13.8, 13.8, 0.0, y0, -5.4, 5.4)
    # Grand West entrance stone steps
    for k in range(4):
        yield 'plinthLight', block(-5.2, 5.2, k * 0.21, (k + 1) * 0.21, z_front - 2.2 + k * 0.44, z_front - 0.4)
    # Polished tropical crabwood cathedral floor
    yield 'crabwood', block(-8.8, 8.8, y0, y0 + 0.18, z_front, z_back)
    yield 'crabwood', block(-13.4, 13.4, y0, y0 + 0.18, -5.0, 5.0)

    # 1. TWO COLONNADES OF BUNDLED GREENHEART NAVE PIERS, POINTED ARCADES & OPEN SCISSOR-TRUSSED ROOF!
    nx = 4.65        # 9.3m clear central Gothic nave!
    outer_x = 8.75   # 17.5m total basilica width!
    y_aisle = 6.55
    y_clere = 11.45
    y_ridge = 17.65

    bay_zs = np.linspace(-15.5, 13.5, 9)
    for sx in (-1, 1):
        cx = sx * nx
        # Continuous greenheart arcade & clerestory wall plates!
        yield 'tie', block(cx - 0.24, cx + 0.24, 7.65, 8.15, z_front, z_back)
        yield 'tie', block(cx - 0.26, cx + 0.26, y_clere - 0.25, y_clere + 0.20, z_front, z_back)
        for z in bay_zs:
            # Skip crossing center pairs only if inside wide transept? Keep the 4 giant crossing piers at z=+/-4.5!
            is_crossing = abs(z) < 5.5
            r_p = 0.42 if is_crossing else 0.28
            yield 'pier', cylinder_y(r_p, y0 + 0.18, 7.65, x=cx, z=z, sections=8)
            yield 'capital', cylinder_y(r_p + 0.10, 7.35, 7.72, x=cx, z=z, sections=8)
            yield 'pier', block(cx - 0.18, cx + 0.18, 8.15, y_clere, z - 0.18, z + 0.18)

        # Pointed Gothic greenheart nave arcade arches & triple lancet clerestory windows!
        for i in range(len(bay_zs) - 1):
            za, zb = bay_zs[i], bay_zs[i + 1]
            zm = 0.5 * (za + zb)
            hz = 0.5 * (zb - za) - 0.30
            if abs(zm) < 4.2:
                continue  # Open crossing transept arch!
            for s_side in (-1, 1):
                for j in range(4):
                    t0, t1 = j / 4.0, (j + 1) / 4.0
                    p0 = [cx, 5.45 + 2.25 * (1.0 - (1.0 - t0) ** 1.7), zm + s_side * hz * (1.0 - t0)]
                    p1 = [cx, 5.45 + 2.25 * (1.0 - (1.0 - t1) ** 1.7), zm + s_side * hz * (1.0 - t1)]
                    yield ('arch_l' if s_side < 0 else 'arch_r'), _beam_between(p0, p1, 0.28, 0.26)
            # Clerestory ivory exterior wall & Gothic stained-glass lancet windows!
            yield 'ivory', block(cx + sx * 0.14 - 0.10, cx + sx * 0.14 + 0.10, 8.15, y_clere, za, zm - 0.85)
            yield 'ivory', block(cx + sx * 0.14 - 0.10, cx + sx * 0.14 + 0.10, 8.15, y_clere, zm + 0.85, zb)
            yield 'ivory', block(cx + sx * 0.14 - 0.10, cx + sx * 0.14 + 0.10, 8.15, 8.95, zm - 0.85, zm + 0.85)
            yield 'glassBlue', block(cx + sx * 0.10 - 0.06, cx + sx * 0.10 + 0.06, 8.95, y_clere - 0.35, zm - 0.82, zm + 0.82)
            # External Tropical Gothic Timber Flying-Buttress Brace bracing clerestory down to outer aisle piers!
            yield 'ivoryDark', _beam_between([cx + sx * 0.25, 10.65, zm], [sx * outer_x, 6.85, zm], 0.22, 0.26)

    # Open-Timbered Demerara Greenheart Scissor-and-Arch-Braced Cathedral Nave Roof Trusses!
    for z in bay_zs:
        if abs(z) < 4.2:
            continue
        for sx in (-1, 1):
            yield 'tie', _beam_between([sx * nx, y_clere, z], [0.0, y_ridge - 0.20, z], 0.22, 0.26)
            # Soaring scissor-truss cross-rafters bracing the 9.3m open nave vault!
            yield 'arch_r', _beam_between([sx * nx, y_clere + 0.15, z], [-sx * 2.15, y_ridge - 2.45, z], 0.16, 0.20)
        yield 'king_post', block(-0.14, 0.14, y_clere + 2.85, y_ridge - 0.25, z - 0.14, z + 0.14)
        yield 'tie', block(-3.2, 3.2, y_clere + 2.75, y_clere + 3.08, z - 0.14, z + 0.14)

    # 2. IVORY-WHITE CLAPBOARD SIDE-AISLE WALLS, GOTHIC LANCETS & SLATE ROOFS!
    for sx in (-1, 1):
        wx = sx * outer_x
        for i in range(len(bay_zs) - 1):
            za, zb = bay_zs[i], bay_zs[i + 1]
            zm = 0.5 * (za + zb)
            if abs(zm) < 4.5:
                continue  # Transepts project cleanly here!
            yield 'ivory', block(wx - 0.20, wx + 0.20, y0, 2.25, za, zb)
            yield 'ivory', block(wx - 0.20, wx + 0.20, 5.45, y_aisle, za, zb)
            yield 'ivory', block(wx - 0.20, wx + 0.20, 2.25, 5.45, za, zm - 0.65)
            yield 'ivory', block(wx - 0.20, wx + 0.20, 2.25, 5.45, zm + 0.65, zb)
            yield ('glassRed' if i % 2 == 0 else 'glassBlue'), block(wx - 0.08, wx + 0.08, 2.25, 5.45, zm - 0.65, zm + 0.65)
            yield 'ivoryDark', block(wx - 0.28, wx + 0.28, y0, y_aisle + 0.25, za - 0.20, za + 0.20)
            # Side-aisle slate lean-to roof (split cleanly fore & aft of transepts!)
            for j in range(4):
                t = (j + _W) / 4.0
                xv = sx * (nx + 0.15 + (outer_x + 0.55 - nx - 0.15) * t)
                yv = 8.45 - 2.15 * t + 0.15 * _V
                zv = za + (zb - za) * _U
                yield ('slate' if (i + j) % 2 == 0 else 'slateDark'), hex_solid(np.column_stack((xv, yv, zv)))

        # Steep Slate-Blue Main Nave Roof (from z_front to z_back)!
        for j in range(10):
            t = (j + _W) / 10.0
            xv = sx * (0.10 + (nx + 0.75) * t)
            yv = y_ridge - (y_ridge - y_clere + 0.35) * t + 0.18 * _V
            for k in range(18):
                za = z_front - 0.35 + (z_back + 0.35 - z_front + 0.35) * (k / 18.0)
                zb = z_front - 0.35 + (z_back + 0.35 - z_front + 0.35) * ((k + 1) / 18.0)
                zv = za + (zb - za) * _U
                yield ('slate' if (j + k) % 2 == 0 else 'slateDark'), hex_solid(np.column_stack((xv, yv, zv)))
    yield 'slateDark', block(-0.22, 0.22, y_ridge - 0.05, y_ridge + 0.38, z_front - 0.4, z_back + 0.4)

    # 3. PROJECTING CRUCIFORM TRANSEPT ARMS (x = +/- 13.4 m, z = -4.65..+4.65 m) WITH GOTHIC GABLE ROSE WINDOWS!
    for sx in (-1, 1):
        tx_end = sx * 13.25
        tx0, tx1 = sorted([sx * nx, tx_end])
        # Transept side walls (z = +/- 4.65)
        for sz in (-1, 1):
            yield 'ivory', block(tx0, tx1, y0, y_clere, sz * 4.65 - 0.20, sz * 4.65 + 0.20)
            yield 'glassBlue', block(0.5 * (tx0 + tx1) - 1.4, 0.5 * (tx0 + tx1) + 1.4, 3.2, 8.8, sz * 4.65 - 0.24, sz * 4.65 + 0.24)
        # Transept gable end-wall with towering triple Gothic lancet window!
        yield 'ivory', block(tx_end - 0.22, tx_end + 0.22, y0, y_clere, -4.65, 4.65)
        for k in range(8):
            f0, f1 = k / 8.0, (k + 1) / 8.0
            ya, yb = y_clere + (y_ridge - y_clere) * f0, y_clere + (y_ridge - y_clere) * f1
            hz = max(0.28, 4.65 * (1.0 - f0))
            yield 'ivory', block(tx_end - 0.22, tx_end + 0.22, ya, yb, -hz, hz)
        for wz in (-2.0, 0.0, 2.0):
            yield ('glassRed' if abs(wz) < 0.1 else 'glassBlue'), block(tx_end - 0.28, tx_end + 0.28, 3.4, 10.2 if abs(wz) < 0.1 else 8.8, wz - 0.65, wz + 0.65)
        # Steep Slate-Blue Transept Roof meeting main nave roof cleanly at crossing!
        for sz in (-1, 1):
            for j in range(10):
                t = (j + _W) / 10.0
                zv = sz * (0.10 + 5.35 * t)
                yv = y_ridge - (y_ridge - y_clere + 0.35) * t + 0.18 * _V
                for k in range(6):
                    xa = tx0 + (tx1 + sx * 0.45 - tx0) * (k / 6.0)
                    xb = tx0 + (tx1 + sx * 0.45 - tx0) * ((k + 1) / 6.0)
                    xv = xa + (xb - xa) * _U
                    yield ('slate' if (j + k) % 2 == 0 else 'slateDark'), hex_solid(np.column_stack((xv, yv, zv)))
        yield 'slateDark', block(tx0, tx1 + sx * 0.45, y_ridge - 0.05, y_ridge + 0.38, -0.22, 0.22)

    # 4. GRAND WEST GOTHIC FACADE (z = z_front) WITH TRIPLE PORTALS, SPOKED ROSE WINDOW & CORNER PINNACLES!
    yield 'ivory', block(-outer_x, outer_x, y0, y_aisle, z_front - 0.24, z_front + 0.24)
    yield 'ivory', block(-nx - 0.2, nx + 0.2, y_aisle, y_clere, z_front - 0.24, z_front + 0.24)
    for k in range(8):
        f0, f1 = k / 8.0, (k + 1) / 8.0
        ya, yb = y_clere + (y_ridge - y_clere) * f0, y_clere + (y_ridge - y_clere) * f1
        hw = max(0.32, (nx + 0.2) * (1.0 - f0))
        yield 'ivory', block(-hw, hw, ya, yb, z_front - 0.24, z_front + 0.24)
    # Triple Gothic dark-greenheart arched portals + central spoked rose window!
    for px, pw, ph in ((-5.8, 1.0, 4.1), (0.0, 1.65, 5.4), (5.8, 1.0, 4.1)):
        yield 'pier', block(px - pw, px + pw, y0, y0 + ph, z_front - 0.32, z_front + 0.28)
    # Spoked West Rose Window at (0, 11.4, z_front - 0.30)!
    ry, rr = 11.2, 2.35
    yield 'glassRed', cylinder_y(0.10, ry - 0.1, ry + 0.1, x=0.0, z=z_front - 0.28, sections=8)
    for i in range(12):
        a0, a1 = 2.0 * pi * i / 12.0, 2.0 * pi * (i + 1) / 12.0
        p0 = [rr * cos(a0), ry + rr * sin(a0), z_front - 0.32]
        p1 = [rr * cos(a1), ry + rr * sin(a1), z_front - 0.32]
        yield 'ivoryDark', _beam_between(p0, p1, 0.24, 0.24)
        yield 'ivoryDark', _beam_between([0.0, ry, z_front - 0.30], p0, 0.11, 0.11)
    yield 'glassRed', block(-1.75, 1.75, ry - 1.75, ry + 1.75, z_front - 0.28, z_front - 0.18)
    # Twin slender West facade corner pinnacle turrets!
    for sx in (-1, 1):
        yield 'ivoryDark', block(sx * (nx + 0.35) - 0.42, sx * (nx + 0.35) + 0.42, y0, y_clere + 4.8, z_front - 0.48, z_front + 0.32)
        yield 'slate', cylinder_y(0.55, y_clere + 4.8, y_clere + 7.2, x=sx * (nx + 0.35), z=z_front - 0.08, sections=6)

    # Rear East Sanctuary Wall (z = z_back), Carved Wooden High Altar & Rows of Greenheart Nave Pews!
    yield 'ivory', block(-outer_x, outer_x, y0, y_aisle, z_back - 0.24, z_back + 0.24)
    yield 'ivory', block(-nx - 0.2, nx + 0.2, y_aisle, y_clere, z_back - 0.24, z_back + 0.24)
    for k in range(8):
        f0, f1 = k / 8.0, (k + 1) / 8.0
        ya, yb = y_clere + (y_ridge - y_clere) * f0, y_clere + (y_ridge - y_clere) * f1
        hw = max(0.32, (nx + 0.2) * (1.0 - f0))
        yield 'ivory', block(-hw, hw, ya, yb, z_back - 0.24, z_back + 0.24)
    yield 'glassRed', block(-1.85, 1.85, 4.2, 11.4, z_back - 0.30, z_back + 0.30)
    # Raised Sanctuary Altar & Carved Greenheart Reredos + Nave Pews!
    yield 'pier', block(-4.2, 4.2, y0 + 0.18, y0 + 0.85, 10.5, 15.2)
    yield 'crabwood', block(-2.2, 2.2, y0 + 0.85, y0 + 2.15, 13.4, 14.5)
    yield 'gold', block(-2.35, 2.35, y0 + 2.15, y0 + 2.38, 13.3, 14.6)
    for pz in np.linspace(-13.8, 7.2, 14):
        for sx in (-1, 1):
            x0, x1 = sorted([sx * 1.05, sx * 4.05])
            yield 'pier', block(x0, x1, y0 + 0.18, y0 + 0.65, pz - 0.20, pz + 0.20)
            yield 'crabwood', block(x0, x1, y0 + 0.65, y0 + 1.15, pz + 0.12, pz + 0.22)


def _central_43m_crossing_tower_and_spire():
    """Towering 43.5-metre ivory-and-slate Tropical Gothic crossing tower, 4 corner pinnacles & needle spire!"""
    # 1. Square Ivory-White Crossing Belfry Tower rising cleanly from the Latin Cross intersection (y = 14.8 .. 24.4 m)!
    tw = 4.25
    yield 'towerIvory', block(-tw, tw, 14.8, 24.2, -tw, tw)
    yield 'towerIvory', block(-tw - 0.32, tw + 0.32, 23.85, 24.45, -tw - 0.32, tw + 0.32)
    # Triple Gothic dark-timber belfry louver lancets on all 4 faces of the crossing tower!
    for f_dir in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        fx, fz = f_dir
        for off in (-2.05, 0.0, 2.05):
            wx = fx * (tw + 0.05) + fz * off
            wz = fz * (tw + 0.05) + fx * off
            if fz != 0:
                yield 'pier', block(wx - 0.52, wx + 0.52, 18.2, 23.0, wz - 0.12, wz + 0.12)
            else:
                yield 'pier', block(wx - 0.12, wx + 0.12, 18.2, 23.0, wz - 0.52, wz + 0.52)

    # Four Slender Corner Gothic Pinnacle Turrets framing the base of the octagonal spire (y = 23.8 .. 30.8 m)!
    for sx in (-1, 1):
        for sz in (-1, 1):
            px, pz = sx * (tw + 0.05), sz * (tw + 0.05)
            yield 'ivoryDark', block(px - 0.52, px + 0.52, 15.2, 26.8, pz - 0.52, pz + 0.52)
            for j in range(4):
                t0, t1 = j / 4.0, (j + 1) / 4.0
                r_p = max(0.10, 0.62 * (1.0 - 0.88 * t0))
                yield 'slate', cylinder_y(r_p, 26.8 + 3.8 * t0, 26.8 + 3.8 * t1, x=px, z=pz, sections=6)
            yield 'gold', cylinder_y(0.06, 30.5, 31.4, x=px, z=pz, sections=6)

    # 2. Octagonal Upper Lantern Drum (y = 24.4 .. 29.8 m) & Razor-Sharp 12-Metre Slate Needle Spire (y = 29.8 .. 41.6 m)!
    yield 'ivory', cylinder_y(3.35, 24.4, 29.6, x=0.0, z=0.0, sections=8)
    yield 'ivoryDark', cylinder_y(3.62, 29.4, 29.95, x=0.0, z=0.0, sections=8)
    for k in range(8):
        ang = 2.0 * pi * k / 8.0
        yield 'glassBlue', cylinder_y(0.45, 25.4, 28.8, x=3.25 * cos(ang), z=3.25 * sin(ang), sections=6)
    # 12-tier soaring octagonal slate-blue Gothic needle spire rising up to y = 41.5 m!
    n_sp = 12
    for j in range(n_sp):
        t0, t1 = j / n_sp, (j + 1) / n_sp
        ya, yb = 29.85 + 11.75 * t0, 29.85 + 11.75 * t1
        r0 = max(0.16, 3.55 * (1.0 - 0.94 * t0))
        r1 = max(0.12, 3.55 * (1.0 - 0.94 * t1))
        for k in range(8):
            a0, a1 = 2.0 * pi * k / 8.0, 2.0 * pi * (k + 1) / 8.0
            ang = a0 + (a1 - a0) * _U
            rv = (r0 + (r1 - r0) * _W) * (0.85 + 0.15 * _V)
            yv = ya + (yb - ya) * _W
            yield ('slate' if (j + k) % 2 == 0 else 'slateDark'), hex_solid(np.column_stack((rv * np.cos(ang), yv, rv * np.sin(ang))))

    # Crowning Gilded Cathedral Latin Cross Finial reaching 44.2 m!
    yield 'gold', cylinder_y(0.11, 41.45, 44.25, x=0.0, z=0.0, sections=8)
    yield 'gold', block(-0.85, 0.85, 42.95, 43.18, -0.09, 0.09)
    yield 'gold', block(-0.09, 0.09, 42.95, 43.18, -0.85, 0.85)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Guyana St. George's Cathedral."""
    yield from _cathedral_nave_transepts_and_greenheart_frame()
    yield from _central_43m_crossing_tower_and_spire()
