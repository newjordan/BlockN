"""Thailand Sanctuary of Truth (Prasat Sajjatham, Pattaya) — All-Teak Nail-Free Multi-Spire Cathedral of Wood.

Monumental Thai-Khmer carved all-teak temple cathedral (36 m x 36 m x 42 m high) in Y-up metres:
- Cruciform elevated stone-and-teak terrace with four sweeping cascading Ayutthaya multi-tier gable
  wings crowned by curved golden-teak chofah sky-finials and undulating naga bargeboards
- Colossal central 7-tier carved teak lotus Prang spire (42 m high) flanked by four soaring 28-metre
  corner Prang spires and stepped carved teak lotus-petal roof tiers
- Dramatic soaring all-teak cruciform sanctuary interior carried on monumental bundled teak piers,
  pointed teak arches, carved gallery balconies & central elevated sacred altar pavilion
- Precision Thai nail-free khao-duei mortise-tenon + sliding dovetail (hang-yiao) & teak wedge joinery!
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


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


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


def thai_teak_dovetail_tenon_joint():
    """Precision Thai nail-free Sanctuary-of-Truth carved teak column + sliding dovetail tie-beam + half-lap + wedges!

    Strictly disjoint interlocking solids:
    - Heavy carved golden-teak column (column, y=0.0..2.18) with open through-mortise slot along X (y=1.22..1.58)
      and top stepped tenon (x=[-0.09, 0.09], z=[-0.09, 0.09], y=[1.88, 2.18])
    - Longitudinal teak girder along X (beam_x, y=[1.22, 1.58], z=[-0.09, 0.09]) threading straight through the
      column through-mortise slot and terminating in a flared Thai dovetail end-lock (hang-yiao)!
    - Transverse teak cross-beam along Z (beam_z, y=[1.88, 2.26], z=[-1.35, 1.35]) mortised cleanly over the
      column top tenon!
    - Twin opposing tapered teak locking wedges (wedge) pinning beam_x tight against both column faces!
    - Sculpted teak spire-post seat (spire_post) seated squarely on top of beam_z (y=[2.26, 3.05])!
    """
    # 1. Heavy carved teak column (x=[-0.18, 0.18], z=[-0.18, 0.18], y=[0.0, 2.18])
    # Open through-mortise along X at y=[1.22, 1.58], z=[-0.09, 0.09]; top tenon at y=[1.88, 2.18]!
    yield 'column', block(-0.18, 0.18, 0.00, 1.22, -0.18, 0.18)
    yield 'column', block(-0.18, 0.18, 1.58, 1.88, -0.18, 0.18)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.09, sz * 0.18])
        yield 'column', block(-0.18, 0.18, 1.22, 1.58, z0, z1)
    yield 'column', block(-0.09, 0.09, 1.88, 2.18, -0.09, 0.09)

    # 2. Longitudinal teak beam with flared Thai dovetail lock (hang-yiao) threading cleanly through y=[1.22, 1.58]!
    bx_prof = [
        (-1.35, 1.22), (1.05, 1.22), (1.35, 1.14), (1.35, 1.66),
        (1.05, 1.58), (-1.35, 1.58),
    ]
    yield 'beam_x', extrude_profile(bx_prof, 0.18)

    # 3. Transverse teak cross-beam along Z (x=[-0.20, 0.20], y=[1.88, 2.26], z=[-1.35, 1.35]) notched over top tenon!
    bz_prof = [
        (-1.35, 1.88), (-0.09, 1.88), (-0.09, 2.18), (0.09, 2.18),
        (0.09, 1.88), (1.35, 1.88), (1.35, 2.26), (-1.35, 2.26),
    ]
    bz = extrude_profile(bz_prof, 0.18)
    vx, vy, vz = bz.vertices.T
    bz.vertices = np.column_stack((-vz, vy, vx))
    yield 'beam_z', bz
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.09, sx * 0.20])
        yield 'beam_z', block(x0, x1, 1.88, 2.26, -1.35, 1.35)

    # 4. Twin opposing teak wedges pinning beam_x tight against column cheeks at x = +/- 0.23!
    for sx in (-1, 1):
        wx0, wx1 = sorted([sx * 0.18, sx * 0.28])
        yield 'wedge', block(wx0, wx1, 1.06, 1.74, -0.05, 0.05)

    # 5. Sculpted lotus-finial teak spire-post seated cleanly on top of beam_z (y=[2.26, 3.05])!
    yield 'spire_post', cylinder_y(0.14, 2.26, 2.75, x=0.0, z=0.0, sections=10)
    yield 'spire_post', cylinder_y(0.08, 2.75, 3.08, x=0.0, z=0.0, sections=10)


def _carved_prang_spire(cx, cz, y_base, base_r, total_h, n_tiers=7):
    """Build a soaring stepped redented Khmer-Ayutthaya carved teak lotus Prang spire with needle finial!"""
    # Cruciform-redented tiered teak lotus drums tapering upward into a dramatic pointed corncob-lotus silhouette!
    for j in range(n_tiers):
        t0, t1 = j / n_tiers, (j + 1) / n_tiers
        ya = y_base + total_h * 0.78 * t0
        yb = y_base + total_h * 0.78 * t1
        # Classic Thai prang parabolic taper: broad lotus shoulder curving sharply into spire neck!
        r_tier = max(0.32, base_r * ((1.0 - 0.82 * t0) ** 0.78))
        role = 'teak' if j % 2 == 0 else 'teakWarm'
        # Redented 12-corner Thai cruciform tier (square core + twin projecting stepped cross-ribs!)
        yield role, block(cx - r_tier, cx + r_tier, ya, yb, cz - r_tier, cz + r_tier)
        yield 'teakDark', block(cx - r_tier * 1.18, cx + r_tier * 1.18, ya + 0.08, yb - 0.12, cz - r_tier * 0.62, cz + r_tier * 0.62)
        yield 'teakDark', block(cx - r_tier * 0.62, cx + r_tier * 0.62, ya + 0.08, yb - 0.12, cz - r_tier * 1.18, cz + r_tier * 1.18)
        # Flared upturned Thai lotus-petal cornice corners (antefix / banchala) at the 4 diagonal corners!
        for sx in (-1, 1):
            for sz in (-1, 1):
                px, pz = cx + sx * r_tier * 1.02, cz + sz * r_tier * 1.02
                yield 'teakLight', block(px - 0.16, px + 0.16, ya + 0.10, yb + 0.35, pz - 0.16, pz + 0.16)
    # Crowning tapering carved teak lotus-bud pinnacle & slender sky-needle (top 22% of spire height!)
    y_neck = y_base + total_h * 0.78
    h_pin = total_h * 0.22
    yield 'teakLight', cylinder_y(base_r * 0.26, y_neck, y_neck + h_pin * 0.35, x=cx, z=cz, sections=10)
    yield 'teak', cylinder_y(base_r * 0.16, y_neck + h_pin * 0.35, y_neck + h_pin * 0.68, x=cx, z=cz, sections=10)
    yield 'teakLight', cylinder_y(0.10, y_neck + h_pin * 0.68, y_base + total_h, x=cx, z=cz, sections=8)


def _ayutthaya_gable_wing(rot_angle):
    """Build one sweeping 3-tier cascading Ayutthaya carved teak gable wing with upturned chofah horns!"""
    # Local wing extends along -Z from crossing (z = -5.5) outward to portal steps (z = -16.2)!
    y0 = 1.65
    # 3 cascading telescoping teak roof tiers stepping downward as they sweep outward!
    tiers = (
        (-5.5,  -10.2, 5.45,  8.65, 16.45),  # Inner tall main nave gable tier
        (-9.6,  -13.6, 4.45,  7.45, 13.85),  # Middle cascading porch gable tier
        (-13.0, -16.2, 3.35,  6.25, 11.15),  # Outer ceremonial portico gable tier!
    )
    for t_i, (z_in, z_out, hw, y_eave, y_ridge) in enumerate(tiers):
        # Twin colonnade rows of carved teak pillars carrying this tier!
        for sx in (-1, 1):
            for zc in np.linspace(z_out + 0.6, z_in - 0.4, 3):
                m = cylinder_y(0.28, y0, y_eave + 0.25, x=sx * (hw - 0.65), z=zc, sections=10)
                yield 'column', rot_y(m, rot_angle)
                # Carved teak diagonal lotus-scroll eave bracket (kantuay) under overhanging eave!
                br = _beam_between([sx * (hw - 0.65), y_eave - 1.45, zc], [sx * (hw + 0.55), y_eave + 0.15, zc], 0.16, 0.22)
                yield 'teakLight', rot_y(br, rot_angle)
            # Longitudinal carved teak eave fascia beam
            fb = block(sx * (hw - 0.75) - 0.18, sx * (hw - 0.75) + 0.18, y_eave - 0.25, y_eave + 0.22, z_out, z_in)
            yield 'beam_x', rot_y(fb, rot_angle)

        # Steeply pitched sweeping Ayutthaya shingled teak roof slopes (8 courses x 6 bays x 2 sides!)
        hw_r = hw + 0.85
        for sx in (-1, 1):
            for j in range(8):
                t = (j + _W) / 8.0
                xv = sx * (hw_r * (1.0 - t) + 0.10 * t)
                yv = (y_eave - 0.35) + (y_ridge - y_eave + 0.35) * (0.48 * t + 0.52 * t * t) + 0.16 * _V
                for i in range(6):
                    za = z_out - 0.35 + (z_in - z_out + 0.55) * (i / 6.0)
                    zb = z_out - 0.35 + (z_in - z_out + 0.55) * ((i + 1) / 6.0)
                    zv = za + (zb - za) * _U
                    m = hex_solid(np.column_stack((xv, yv, zv)))
                    yield ('roof' if (i + j) % 2 == 0 else 'roofDark'), rot_y(m, rot_angle)

        # Carved wooden tympanum gable infill + sweeping upturned Naga bargeboards & soaring Chofah sky-horn!
        for k in range(6):
            f0, f1 = k / 6.0, (k + 1) / 6.0
            ya = y_eave + (y_ridge - y_eave) * f0
            yb = y_eave + (y_ridge - y_eave) * f1
            ghw = max(0.24, hw * (1.0 - f0))
            gb = block(-ghw, ghw, ya, yb, z_out - 0.14, z_out + 0.14)
            yield ('teakLight' if k % 2 == 0 else 'teakWarm'), rot_y(gb, rot_angle)
        for sx in (-1, 1):
            # Sculpted undulating Naga bargeboard (bai raka) with upturned serpent tail at the lower eave!
            nb = _beam_between([sx * (hw_r + 0.10), y_eave - 0.35, z_out - 0.20], [0.0, y_ridge + 0.35, z_out - 0.20], 0.24, 0.36)
            yield 'teakLight', rot_y(nb, rot_angle)
            # Upturned Naga serpent finial tip curling gracefully skyward at the lower eave corner!
            nt = _beam_between([sx * (hw_r + 0.05), y_eave - 0.35, z_out - 0.20], [sx * (hw_r + 0.72), y_eave + 0.85, z_out - 0.20], 0.20, 0.24)
            yield 'teakLight', rot_y(nt, rot_angle)
        # Signature Soaring Thai Chofah Sky-Finial shooting upward & outward from the gable apex!
        cf = _beam_between([0.0, y_ridge + 0.15, z_out - 0.15], [0.0, y_ridge + 2.45, z_out - 0.85], 0.22, 0.30)
        yield 'teakLight', rot_y(cf, rot_angle)
        # Ridge crest beam along this wing tier!
        rg = block(-0.20, 0.20, y_ridge + 0.10, y_ridge + 0.48, z_out - 0.25, z_in + 0.25)
        yield 'teakDark', rot_y(rg, rot_angle)

    # Grand ceremonial entrance stone-and-teak steps descending from the outer portico!
    for k in range(6):
        yk0, yk1 = k * (y0 / 6.0), (k + 1) * (y0 / 6.0)
        zk = -18.8 + k * 0.44
        st = block(-2.65, 2.65, yk0, yk1, zk, -16.0)
        yield ('stoneLight' if k % 2 == 0 else 'stone'), rot_y(st, rot_angle)
    for sx in (-1, 1):
        bal = _beam_between([sx * 2.80, 0.25, -18.8], [sx * 2.80, y0 + 0.85, -16.0], 0.32, 0.45)
        yield 'teakDark', rot_y(bal, rot_angle)


def _sanctuary_terrace_interior_and_five_spires():
    """Elevated cruciform base terrace, towering all-teak central sanctuary hall & 5 soaring Prang spires!"""
    # Coastal courtyard ground & stepped cruciform foundation terrace (34 m x 34 m)
    yield 'ground', block(-24.0, 24.0, -0.35, 0.0, -24.0, 24.0)
    y0 = 1.65
    # Stepped cruciform base platform
    yield 'stone', block(-16.5, 16.5, 0.0, 0.85, -6.4, 6.4)
    yield 'stone', block(-6.4, 6.4, 0.0, 0.85, -16.5, 16.5)
    yield 'stone', block(-11.4, 11.4, 0.0, 0.85, -11.4, 11.4)
    yield 'teakDark', block(-16.0, 16.0, 0.85, y0, -5.8, 5.8)
    yield 'teakDark', block(-5.8, 5.8, 0.85, y0, -16.0, 16.0)
    yield 'teakDark', block(-10.8, 10.8, 0.85, y0, -10.8, 10.8)

    # 1. FOUR CASCADING AYUTTHAYA CRUCIFORM GABLE WINGS (N, S, E, W at 0, 90, 180, 270 deg!)
    for k in range(4):
        yield from _ayutthaya_gable_wing(k * pi / 2.0)

    # 2. SOARING ALL-TEAK INTERIOR CROSSING CATHEDRAL (4 MASSIVE BUNDLED PIERS, ARCHES & SACRED PAVILION)!
    # 4 colossal central bundled teak crossing piers at (+/- 4.65, +/- 4.65) rising to y = 17.5 m!
    pc = 4.65
    for sx in (-pc, pc):
        for sz in (-pc, pc):
            yield 'teakDark', block(sx - 0.72, sx + 0.72, y0, y0 + 1.45, sz - 0.72, sz + 0.72)
            yield 'column', cylinder_y(0.54, y0 + 1.45, 17.20, x=sx, z=sz, sections=12)
            # 4 satellite carved teak shafts bundling every giant crossing pier!
            for ox, oz in ((-0.52, 0.0), (0.52, 0.0), (0.0, -0.52), (0.0, 0.52)):
                yield 'teakWarm', cylinder_y(0.20, y0 + 1.45, 15.65, x=sx + ox, z=sz + oz, sections=8)
            yield 'teakLight', cylinder_y(0.75, 13.8, 14.3, x=sx, z=sz, sections=12)

    # Sweeping pointed wooden crossing arches & carved gallery balustrades spanning between the 4 central piers!
    for s_side in (-1, 1):
        for axis_x in (True, False):
            # Pointed Gothic-Thai carved teak crossing arch at y = 10.2 .. 15.8 m!
            for s_half in (-1, 1):
                for j in range(5):
                    t0, t1 = j / 5.0, (j + 1) / 5.0
                    c0 = s_half * (pc - 0.45) * (1.0 - t0)
                    c1 = s_half * (pc - 0.45) * (1.0 - t1)
                    y_a = 10.2 + 5.4 * (1.0 - (1.0 - t0) ** 1.7)
                    y_b = 10.2 + 5.4 * (1.0 - (1.0 - t1) ** 1.7)
                    p0 = [c0, y_a, s_side * pc] if axis_x else [s_side * pc, y_a, c0]
                    p1 = [c1, y_b, s_side * pc] if axis_x else [s_side * pc, y_b, c1]
                    yield 'beam_z', _beam_between(p0, p1, 0.48, 0.52)
        # Upper crossing gallery tie-beam & balustrade rail
        yield 'beam_x', block(-pc - 0.5, pc + 0.5, 16.5, 17.2, s_side * pc - 0.42, s_side * pc + 0.42)
        yield 'beam_x', block(s_side * pc - 0.42, s_side * pc + 0.42, 16.5, 17.2, -pc - 0.5, pc + 0.5)

    # Central Elevated Sacred Carved Teak Lotus Sanctuary Pavilion (Busabok) right in the heart of the crossing!
    yield 'teakDark', block(-2.6, 2.6, y0, y0 + 1.15, -2.6, 2.6)
    yield 'teakLight', block(-2.1, 2.1, y0 + 1.15, y0 + 1.65, -2.1, 2.1)
    for sx in (-1.65, 1.65):
        for sz in (-1.65, 1.65):
            yield 'teakLight', cylinder_y(0.16, y0 + 1.65, y0 + 5.45, x=sx, z=sz, sections=8)
    # Miniature gilded-teak interior spire crowning the sacred Busabok altar!
    yield from _carved_prang_spire(0.0, 0.0, y0 + 5.45, base_r=1.85, total_h=4.65, n_tiers=4)

    # 3. COLOSSAL CENTRAL 42-METRE CARVED TEAK PRANG SPIRE + 4 SOARING 28-METRE CORNER PRANG SPIRES!
    # Central towering square teak crossing drum (y = 16.6 .. 19.8 m) carrying the monumental 42 m Prang spire!
    yield 'teakDark', block(-5.35, 5.35, 16.6, 19.8, -5.35, 5.35)
    yield 'teakLight', block(-5.65, 5.65, 19.4, 20.1, -5.65, 5.65)
    yield from _carved_prang_spire(0.0, 0.0, 20.0, base_r=4.95, total_h=22.5, n_tiers=7)

    # 4 Soaring Corner Carved Teak Pavilions & 28-Metre Satellite Prang Spires at (+/- 7.8, +/- 7.8)!
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * 7.85, sz * 7.85
            # Corner teak colonnade pavilion base (y = 1.65 .. 11.4 m)
            for ox in (-2.25, 2.25):
                for oz in (-2.25, 2.25):
                    yield 'column', cylinder_y(0.28, y0, 11.2, x=cx + ox, z=cz + oz, sections=8)
            yield 'teakDark', block(cx - 2.65, cx + 2.65, 10.6, 12.2, cz - 2.65, cz + 2.65)
            yield 'teakLight', block(cx - 2.95, cx + 2.95, 12.0, 12.6, cz - 2.95, cz + 2.95)
            yield from _carved_prang_spire(cx, cz, 12.5, base_r=2.65, total_h=15.5, n_tiers=6)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Thailand Sanctuary of Truth."""
    yield from _sanctuary_terrace_interior_and_five_spires()
