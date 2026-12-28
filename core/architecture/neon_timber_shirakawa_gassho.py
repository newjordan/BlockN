"""Shirakawa-go Wada-ke 4-Story Gassho-zukuri Farmhouse Mansion (UNESCO, Gifu Alps, c. 1800).

Iconic Japanese Alpine nail-free heavy carpentry built to endure 3-metre mountain snowloads:
- Colossal 60-degree "praying-hands" (gassho) thick miscanthus reed thatch roof (15.5 m high, 22 m long)
- Heavy river-cobble stone foundation (ishiba-date), dark-cedar engawa veranda & warm shoji screens
- Iconic multi-story timber-grid gable walls (z = +/- 10.2 m) with 2nd/3rd-story silkworm koshi-mado windows
- Four full interior stories: ground tatami hall with glowing sunken irori hearth & hanging jizaikagi,
  curved snow-bent chonabari knee-beams, and three slatted attic silkworm decks (ama) connected by ladders
- Precision nail-free gassho half-lap scissor ridge, munagi ridgepole, collar tie & neso lashing collar!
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


def gassho_neso_scissor_joint():
    """Precision Shirakawa-go nail-free gassho scissor-ridge, munagi ridgepole, collar tie & neso collar!

    Strictly disjoint interlocking solids:
    - Left & right 60-deg gassho rafters crossing cleanly at a center half-lap notch (x=0, y=1.80)
      with rafter_l in z=[-0.10, 0.0] and rafter_r in z=[0.0, 0.10]
    - Longitudinal munagi ridgepole seated squarely in the upper V-cradle above the crossing (x=0, y=2.12..2.42)
    - Horizontal hari collar tie-beam spanning cleanly between the two rafters at y=0.92..1.14
    - Woven witch-hazel neso collar-bands clamping the scissor neck front & back (z=-0.16..-0.10 & z=0.10..0.16)
    - Hardwood wedge-pin (kusabi) locking the half-lap scissor axis squarely through (0.0, 1.80, 0.0)!
    """
    # 1. Left gassho rafter rising from (-1.20, 0.20) through crossing (0.0, 1.80) to upper horn (0.36, 2.28)
    # In z = [-0.10, 0.0] across the central half-lap plane!
    rl_prof = [
        (-1.32, 0.28), (-1.12, 0.14), (0.46, 2.24), (0.26, 2.38),
    ]
    rl = extrude_profile(rl_prof, 0.10)
    rl.apply_translation([0.0, 0.0, -0.05])
    yield 'rafter_l', rl

    # 2. Right gassho rafter mirror-symmetric in z = [0.0, 0.10] meeting rafter_l cleanly on z=0.0!
    rr_prof = [
        (1.12, 0.14), (1.32, 0.28), (-0.26, 2.38), (-0.46, 2.24),
    ]
    rr = extrude_profile(rr_prof, 0.10)
    rr.apply_translation([0.0, 0.0, 0.05])
    yield 'rafter_r', rr

    # 3. Longitudinal munagi ridgepole resting squarely inside the upper V-cradle (y=2.16..2.46, z=-1.25..1.25)!
    yield 'munagi', block(-0.15, 0.15, 2.16, 2.46, -1.25, 1.25)

    # 4. Horizontal hari collar tie-beam bracing the twin gassho rafters at y=0.86..1.12 (z=-0.22..-0.10 & 0.10..0.22)
    yield 'hari', block(-1.05, 1.05, 0.86, 1.12, -0.22, -0.10)
    yield 'hari', block(-1.05, 1.05, 0.86, 1.12, 0.10, 0.22)

    # 5. Twisted witch-hazel neso lashing collar clamping the scissor junction (z=-0.16..-0.10 and +0.10..+0.16)
    yield 'neso', block(-0.24, 0.24, 1.66, 1.94, -0.16, -0.10)
    yield 'neso', block(-0.24, 0.24, 1.66, 1.94, 0.10, 0.16)

    # 6. Central oak kusabi dowel locking the half-lap scissor crossing squarely along Z!
    pin = trimesh.creation.cylinder(radius=0.045, height=0.44, sections=10)
    pin.apply_translation([0.0, 1.80, 0.0])
    yield 'kusabi', pin


def _foundation_and_ground_machiya():
    """River-cobble stone foundation, dark-cedar ground story, shoji screens, engawa & sunken irori hearth."""
    # Alpine valley gravel & garden ground
    yield 'ground', block(-16.0, 16.0, -0.35, 0.0, -18.0, 18.0)
    # Elevated river-cobble stone plinth (ishiba-date, 13.4m wide x 20.6m long)
    yield 'stone', block(-6.75, 6.75, 0.0, 0.65, -10.35, 10.35)
    # Stone perimeter curb blocks along front and sides
    for x in np.linspace(-6.4, 6.4, 13):
        yield 'stoneLight', block(x - 0.42, x + 0.42, 0.0, 0.72, -10.45, -10.10)
        yield 'stoneLight', block(x - 0.42, x + 0.42, 0.0, 0.72, 10.10, 10.45)

    y0 = 0.65
    y1 = 3.55
    hw, hd = 6.20, 9.80
    # Dark-cedar timber ground deck & warm golden tatami mats inside living rooms!
    yield 'cedar', block(-hw, hw, y0, y0 + 0.16, -hd, hd)
    for tx in (-3.2, 0.0, 3.2):
        for tz in (-6.2, -2.0, 2.2, 6.2):
            if abs(tx) < 1.0 and abs(tz + 2.0) < 1.0:
                continue  # Leave sunken irori hearth open!
            yield 'tatami', block(tx - 1.45, tx + 1.45, y0 + 0.16, y0 + 0.24, tz - 1.85, tz + 1.85)

    # Sunken Irori Hearth (charcoal pit, stone rim, glowing red embers & hanging iron jizaikagi kettle hook!)
    hz = -2.0
    yield 'stone', block(-1.25, 1.25, y0 + 0.16, y0 + 0.36, hz - 1.25, hz + 1.25)
    yield 'ember', block(-0.85, 0.85, y0 + 0.24, y0 + 0.42, hz - 0.85, hz + 0.85)
    # Hanging bamboo-and-iron jizaikagi hook dropping from ceiling beam to kettle over hearth!
    yield 'cedarDark', cylinder_y(0.05, y0 + 1.05, y1, x=0.0, z=hz, sections=8)
    yield 'stone', cylinder_y(0.32, y0 + 0.62, y0 + 1.08, x=0.0, z=hz, sections=10)

    # Structural ground-floor cedar post grid (4 rows in X x 7 bays in Z = 28 massive timber posts!)
    post_xs = (-6.0, -2.4, 2.4, 6.0)
    post_zs = np.linspace(-9.6, 9.6, 7)
    for px in post_xs:
        for pz in post_zs:
            yield 'cedarDark', block(px - 0.16, px + 0.16, y0 + 0.16, y1, pz - 0.16, pz + 0.16)
    # Heavy longitudinal & transverse ground-story tie-beams (hari & keta)
    for px in post_xs:
        yield 'cedarDark', block(px - 0.18, px + 0.18, y1 - 0.28, y1 + 0.12, -hd - 0.25, hd + 0.25)
    for pz in post_zs:
        yield 'hari', block(-hw - 0.30, hw + 0.30, y1 - 0.22, y1 + 0.14, pz - 0.18, pz + 0.18)

    # Exterior Ground-Story Shoji Screens, Dark-Cedar Cladding & Side Engawa Veranda!
    for sx in (-1, 1):
        wx = sx * hw
        # Deep outer engawa wooden veranda deck along both flanks (x = +/- 6.2..7.1)
        ex0, ex1 = sorted([wx, sx * 7.10])
        yield 'cedar', block(ex0, ex1, y0 + 0.12, y0 + 0.26, -hd + 0.6, hd - 0.6)
        # Side wall panels alternating shoji paper screens with dark cedar rain-boards
        for i in range(len(post_zs) - 1):
            za, zb = post_zs[i], post_zs[i + 1]
            # Lower cedar wainscoting + upper translucent shoji sliding doors + wooden mullions
            yield 'cedar', block(wx - 0.10, wx + 0.10, y0 + 0.16, y0 + 0.95, za + 0.16, zb - 0.16)
            yield 'shoji', block(wx - 0.06, wx + 0.06, y0 + 0.95, y1 - 0.30, za + 0.18, zb - 0.18)
            for mz in np.linspace(za + 0.65, zb - 0.65, 4):
                yield 'cedarDark', block(wx - 0.09, wx + 0.09, y0 + 0.95, y1 - 0.30, mz - 0.04, mz + 0.04)
            for my in (y0 + 1.55, y0 + 2.15):
                yield 'cedarDark', block(wx - 0.09, wx + 0.09, my - 0.04, my + 0.04, za + 0.16, zb - 0.16)
        # Low overhanging cedar rain-visor eave (hisashi) along ground veranda flanks
        for j in range(3):
            t = (j + _W) / 3.0
            xv = sx * (6.15 + 1.35 * t)
            yv = y1 + 0.15 - 0.55 * t + 0.10 * _V
            zv = -hd - 0.35 + (2.0 * hd + 0.70) * _U
            yield 'cedar', hex_solid(np.column_stack((xv, yv, zv)))


def _gable_walls_attics_and_gassho_roof():
    """60-deg gassho A-frame roof, curved chonabari beams, 3 silkworm attic floors, timber-grid gables & thick thatch!"""
    y_eave = 3.25
    y_ridge = 15.10
    hw_eave = 7.25   # Sweeping overhanging eave half-width
    hw_wall = 6.10   # Gable wall half-width at y = 3.55
    hd_gable = 9.80  # Front & back gable wall Z-planes (+/- 9.80)
    hd_roof = 11.15  # Deep projecting front & rear thatch gable overhangs (+/- 11.15)

    def _roof_x(y):
        # Linear 60-deg praying-hands A-frame profile from (hw_eave, y_eave) to (0.0, y_ridge)
        t = np.clip((y - y_eave) / (y_ridge - y_eave), 0.0, 1.0)
        return hw_eave * (1.0 - t)

    # 1. THREE STACKED INTERIOR SILKWORM ATTIC FLOORS (AMA: y = 3.65, 6.75, 9.75 m) & LADDERS!
    attic_ys = (3.65, 6.75, 9.75)
    for lvl, ay in enumerate(attic_ys):
        ax_max = max(1.2, _roof_x(ay) - 0.72)
        # Longitudinal slatted wooden attic floor planks (leaving ladder stairwell open at z=-5.5..-3.5!)
        n_slats = max(6, int(ax_max * 2.2))
        xs_slat = np.linspace(-ax_max + 0.15, ax_max - 0.15, n_slats)
        for sx_p in xs_slat:
            yield 'cedar', block(sx_p - 0.16, sx_p + 0.16, ay, ay + 0.10, -hd_gable + 0.25, hd_gable - 0.25)
        # Steep wooden attic ladder climbing from floor below!
        if lvl > 0:
            y_bot = attic_ys[lvl - 1] + 0.10
            lx0, lx1 = 1.15, 1.85
            yield 'cedarDark', _beam_between([lx0, y_bot, -4.8], [lx0, ay + 0.25, -3.5], 0.09, 0.11)
            yield 'cedarDark', _beam_between([lx1, y_bot, -4.8], [lx1, ay + 0.25, -3.5], 0.09, 0.11)
            for k in range(7):
                fr = (k + 0.5) / 7.0
                yield 'hari', block(lx0, lx1, y_bot + (ay - y_bot) * fr - 0.04, y_bot + (ay - y_bot) * fr + 0.04, -4.8 + 1.3 * fr - 0.05, -4.8 + 1.3 * fr + 0.05)

    # 2. COLOSSAL GASSHO A-FRAME SCISSOR TRUSSES, CURVED CHONABARI KNEES & LONGITUDINAL PURLINS!
    truss_zs = np.linspace(-9.6, 9.6, 9)
    # Heavy longitudinal munagi ridgepole & 4 tiers of horizontal purlins (yanaka) inside the roof!
    yield 'munagi', block(-0.22, 0.22, y_ridge - 0.45, y_ridge - 0.05, -hd_roof + 0.25, hd_roof - 0.25)
    for py in (5.4, 7.8, 10.2, 12.6):
        px = _roof_x(py) - 0.42
        for sx in (-1, 1):
            yield 'hari', block(sx * px - 0.13, sx * px + 0.13, py - 0.13, py + 0.13, -hd_roof + 0.35, hd_roof - 0.35)

    for tz in truss_zs:
        # Twin steep 60-deg gassho rafters crossing at the ridge!
        for sx in (-1, 1):
            x_bot = sx * (hw_eave - 0.42)
            x_top = -sx * 0.28
            yield ('rafter_l' if sx < 0 else 'rafter_r'), _beam_between([x_bot, y_eave + 0.20, tz], [x_top, y_ridge + 0.22, tz], 0.20, 0.24)
            # Signature Curved Snow-Bent Beech Knee-Beams (Chonabari) sweeping from wall post into lower attic!
            p_a = [sx * 5.85, 3.55, tz]
            p_b = [sx * 5.20, 5.15, tz]
            p_c = [sx * 3.75, 6.65, tz]
            yield 'chonabari', _beam_between(p_a, p_b, 0.24, 0.28)
            yield 'chonabari', _beam_between(p_b, p_c, 0.22, 0.26)
        # Horizontal collar tie-beams across all 3 attic levels locking the gassho truss!
        for cy in (6.65, 9.65, 12.45):
            cx_span = max(0.8, _roof_x(cy) - 0.55)
            yield 'hari', block(-cx_span, cx_span, cy - 0.14, cy + 0.14, tz - 0.12, tz + 0.12)
        # Diagonal snow-bracing struts (sujikai) in longitudinal bays
        if tz < 9.5:
            yield 'cedar', _beam_between([-4.4, 6.65, tz], [-2.8, 9.65, tz + 2.4], 0.12, 0.12)
            yield 'cedar', _beam_between([ 4.4, 6.65, tz], [ 2.8, 9.65, tz + 2.4], 0.12, 0.12)

    # 3. ICONIC FRONT & REAR TIMBER-GRID GABLE WALLS (z = -9.80 & +9.80) WITH SILKWORM KOSHI-MADO WINDOWS!
    for sz in (-1, 1):
        gz = sz * hd_gable
        # Ground-floor front/rear wall with main cedar entrance & wide shoji sliding screens
        for x0, x1 in ((-hw_wall, -1.65), (1.65, hw_wall)):
            yield 'cedar', block(x0, x1, 0.80, 1.55, gz - 0.14, gz + 0.14)
            yield 'shoji', block(x0 + 0.15, x1 - 0.15, 1.55, 3.40, gz - 0.08, gz + 0.08)
            for mx in np.linspace(x0 + 0.6, x1 - 0.6, 5):
                yield 'cedarDark', block(mx - 0.05, mx + 0.05, 1.55, 3.40, gz - 0.12, gz + 0.12)
        # Grand recessed central wooden entrance doors (x = -1.65..1.65)
        yield 'cedarDark', block(-1.65, 1.65, 0.80, 3.45, gz - 0.16, gz + 0.16)
        yield 'shoji', block(-1.15, 1.15, 1.35, 3.15, gz - 0.19, gz + 0.19)
        yield 'cedarDark', block(-0.08, 0.08, 0.80, 3.45, gz - 0.21, gz + 0.21)

        # Upper triangular gable story walls (2nd, 3rd, 4th stories) filled in warm cedar boards & shoji windows!
        gable_bands = (
            (3.65, 6.65, 3.45),  # 2nd story wide silkworm window band
            (6.75, 9.65, 2.30),  # 3rd story silkworm koshi-mado window band
            (9.75, 12.40, 1.15), # 4th story upper triangular smoke-vent louver
            (12.40, 14.55, 0.0), # Top gable peak board
        )
        for ya, yb, win_hw in gable_bands:
            # Stepped horizontal timber courses strictly inside the A-frame slope
            for k in range(4):
                yk0 = ya + (yb - ya) * (k / 4.0)
                yk1 = ya + (yb - ya) * ((k + 1) / 4.0)
                hw_k = max(0.32, _roof_x(yk1) - 0.35)
                if win_hw > 0.1 and k in (1, 2):
                    w_clamped = min(win_hw, hw_k - 0.35)
                    # Left & right cedar wall piers flanking the recessed shoji window!
                    if hw_k > w_clamped + 0.10:
                        yield 'cedar', block(-hw_k, -w_clamped, yk0, yk1, gz - 0.13, gz + 0.13)
                        yield 'cedar', block(w_clamped, hw_k, yk0, yk1, gz - 0.13, gz + 0.13)
                    yield 'shoji', block(-w_clamped, w_clamped, yk0, yk1, gz - 0.07, gz + 0.07)
                    # Vertical slatted wooden koshi-mado bars across the window!
                    n_bars = max(3, int(w_clamped * 3.5))
                    for bx in np.linspace(-w_clamped + 0.2, w_clamped - 0.2, n_bars):
                        yield 'cedarDark', block(bx - 0.04, bx + 0.04, yk0, yk1, gz - 0.13, gz + 0.13)
                else:
                    yield ('cedar' if k % 2 == 0 else 'cedarDark'), block(-hw_k, hw_k, yk0, yk1, gz - 0.13, gz + 0.13)
            # Bold horizontal dark-cedar story transom beam & projecting window-visor eave (hisashi)!
            hw_beam = max(0.45, _roof_x(ya) - 0.22)
            yield 'cedarDark', block(-hw_beam, hw_beam, ya - 0.14, ya + 0.14, gz - 0.22, gz + 0.22)
            if win_hw > 0.5:
                zv_out = gz + sz * 0.72
                z0, z1 = sorted([gz, zv_out])
                yield 'cedar', block(-win_hw - 0.45, win_hw + 0.45, yb - 0.12, yb + 0.08, z0, z1)

    # 4. COLOSSAL 60 cm-THICK MULTI-LAYERED MISCANTHUS REED THATCH ROOF (KAYA, 24 COURSES x 28 BAYS x 2 SIDES!)
    # Plus inner horizontal bamboo purlin laths (take-komai) lashed beneath the thatch!
    for sx in (-1, 1):
        for ky in np.linspace(y_eave + 0.55, y_ridge - 0.55, 16):
            kx = sx * (_roof_x(ky) - 0.14)
            yield 'neso', block(kx - 0.05, kx + 0.05, ky - 0.05, ky + 0.05, -hd_roof + 0.20, hd_roof - 0.20)
    n_slope = 24
    n_len = 28
    for sx in (-1, 1):
        for j in range(n_slope):
            t0 = j / n_slope
            t1 = (j + 1) / n_slope
            t_v = t0 + (t1 - t0) * _W
            # Plump 0.58m-thick reed thatch courses with subtle horizontal stepped bundle texture!
            x_in = sx * (hw_eave * (1.0 - t_v))
            y_in = y_eave + (y_ridge - y_eave) * t_v
            # Outward normal of the 60-deg slope points (+sx * 0.85, +0.52)
            thick = 0.58 + 0.08 * (1.0 - _W)
            xv = x_in + sx * (0.85 * thick * _V)
            yv = y_in + (0.52 * thick * _V)
            role = 'thatch' if j % 2 == 0 else 'thatchDark'
            for i in range(n_len):
                za = -hd_roof + (2.0 * hd_roof) * (i / n_len)
                zb = -hd_roof + (2.0 * hd_roof) * ((i + 1) / n_len)
                zv = za + (zb - za) * _U
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

        # Crisp dark-cedar thatched gable verge fascia trim framing the 60 cm thick thatch end-cut!
        for sz in (-1, 1):
            gz_end = sz * hd_roof
            z0, z1 = sorted([gz_end - sz * 0.18, gz_end + sz * 0.06])
            yield 'cedarDark', _beam_between([sx * (hw_eave + 0.25), y_eave + 0.15, 0.5 * (z0 + z1)], [0.0, y_ridge + 0.35, 0.5 * (z0 + z1)], 0.26, 0.45)

    # 5. ICONIC WOVEN RIDGE CAP (GUSHI) & CROSS-LASHED BAMBOO SNOW-SADDLES ALONG THE 22 m SUMMIT RIDGE!
    yield 'thatchDark', block(-0.62, 0.62, y_ridge + 0.10, y_ridge + 0.72, -hd_roof - 0.12, hd_roof + 0.12)
    yield 'cedarDark', block(-0.48, 0.48, y_ridge + 0.70, y_ridge + 0.92, -hd_roof - 0.25, hd_roof + 0.25)
    # Crossed X-shaped bamboo/cedar ridge-saddle pins (umanori) straddling the thick thatch ridge!
    for rz in np.linspace(-hd_roof + 0.8, hd_roof - 0.8, 11):
        yield 'neso', _beam_between([-0.82, y_ridge - 0.10, rz], [0.42, y_ridge + 1.15, rz], 0.11, 0.11)
        yield 'neso', _beam_between([ 0.82, y_ridge - 0.10, rz], [-0.42, y_ridge + 1.15, rz], 0.11, 0.11)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Shirakawa-go Wada-ke Gassho Farmhouse."""
    yield from _foundation_and_ground_machiya()
    yield from _gable_walls_attics_and_gassho_roof()
