"""Aotearoa New Zealand Maori Carved Totara Meeting House (Wharenui) — Oceanic Timber Masterwork.

Monumental 21-metre ancestral carved totara Wharenui (Te Hau ki Turanga / Rotorua Marae lineage):
- Anthropomorphic architectural body: sweeping red-ochre carved maihi bargeboards (outstretched arms)
  with slotted raparapa fingers, carved amo corner slabs, koruru gable mask & standing tekoteko figure
- Deep ceremonial front mahau porch with carved paepae threshold, poutahu front ridge-post, sculpted
  pare doorway lintel, korupe window surround & iridescent turquoise paua-shell eye inlays
- Colossal 20-metre single-trunk carved tahuhu ridgepole (spine) borne on 3 towering carved interior
  poutokomanawa heart-posts, with 13 pairs of kowhaiwhai-banded heke rafters (ribs) & kaho purlins
- 26 interior carved red-ochre poupou ancestral wall figures alternating with woven geometric
  poutama tukutuku reed-and-flax latticework panels!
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


def maori_tahuhu_heke_joint():
    """Precision Maori poutokomanawa heart-post + notched tahuhu ridgepole + twin heke rafters + kaho batten!

    Strictly disjoint interlocking solids:
    - Carved red-ochre poutokomanawa heart-post (y=0.0..2.14) with central top rectangular tenon
      (x=[-0.09, 0.09], z=[-0.09, 0.09], y=[1.84, 2.14])
    - Colossal heart-totara tahuhu ridgepole along Z (x=[-0.18, 0.18], y=[1.84, 2.38], z=[-1.35, 1.35])
      notched underneath over the heart-post tenon and housing twin opposing heke rafter shoulders!
    - Left & right steeply sloped heke rafters (heke_l in x<=-0.18, heke_r in x>=0.18) with precision
      vertical butt-shoulders bearing squarely against the ridgepole flanks (z=[-0.10, 0.10])
    - Longitudinal kaho purlin batten crossing cleanly over the upper back of heke_r!
    - Transverse totara locking dowel (pin) pinning the ridgepole & heart-post tenon at (0.0, 2.00, 0.0)!
    """
    # 1. Carved poutokomanawa heart-post with stepped shoulder & top tenon (y=1.84..2.14)
    post_prof = [
        (-0.18, 0.00), (0.18, 0.00), (0.18, 1.84), (0.09, 1.84),
        (0.09, 2.14), (-0.09, 2.14), (-0.09, 1.84), (-0.18, 1.84),
    ]
    yield 'poutokomanawa', extrude_profile(post_prof, 0.18)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.09, sz * 0.16])
        yield 'poutokomanawa', block(-0.18, 0.18, 0.00, 1.84, z0, z1)

    # 2. Colossal notched tahuhu ridgepole along Z (x=[-0.18, 0.18], y=[1.84, 2.38], z=[-1.35, 1.35])
    # Central X plane [-0.09, 0.09] bridges cleanly over the post tenon (y=2.14..2.38)!
    tah_prof = [
        (-1.35, 1.84), (-0.09, 1.84), (-0.09, 2.14), (0.09, 2.14),
        (0.09, 1.84), (1.35, 1.84), (1.35, 2.38), (-1.35, 2.38),
    ]
    tah = extrude_profile(tah_prof, 0.18)
    vx, vy, vz = tah.vertices.T
    tah.vertices = np.column_stack((-vz, vy, vx))
    yield 'tahuhu', tah
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.09, sx * 0.18])
        yield 'tahuhu', block(x0, x1, 1.84, 2.38, -1.35, 1.35)

    # 3. Left & right sloped heke rafters with plumb ridge-shoulders bearing flush on tahuhu flanks (x = +/- 0.18)!
    hl_prof = [
        (-0.18, 2.34), (-0.18, 1.98), (-1.42, 1.24), (-1.54, 1.44),
    ]
    yield 'heke_l', extrude_profile(hl_prof, 0.20)
    hr_prof = [
        (0.18, 1.98), (0.18, 2.34), (1.54, 1.44), (1.42, 1.24),
    ]
    yield 'heke_r', extrude_profile(hr_prof, 0.20)

    # 4. Longitudinal kaho purlin batten resting squarely on top of heke_r at (x=0.86, y=1.98, z=-1.15..1.15)!
    yield 'kaho', block(0.76, 0.96, 1.92, 2.08, -1.15, 1.15)

    # 5. Transverse totara locking dowel pinning the heart-post tenon into the tahuhu ridgepole at y=2.00!
    pin = trimesh.creation.cylinder(radius=0.04, height=0.48, sections=10)
    pin.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
    pin.apply_translation([0.0, 2.00, 0.0])
    yield 'pin', pin


def _carved_ancestral_figure(cx, cz, y0, y1, facing_dir=(0.0, -1.0), width=0.58):
    """Sculpted red-ochre Maori ancestral carving (poupou / amo / poutokomanawa) with iridescent paua eyes!"""
    nx, nz = facing_dir
    tx, tz = -nz, nx
    # Stepped carved totara slab backing + sculpted shoulders, belly spiral & crowned head!
    h = y1 - y0
    # Lower carved legs & torso
    for frac0, frac1, wf, role in (
        (0.00, 0.34, 0.88, 'ochreRed'),
        (0.34, 0.64, 1.00, 'ochreRedDark'),
        (0.64, 0.86, 0.92, 'ochreRed'),
        (0.86, 1.00, 0.64, 'ochreRedDark'),
    ):
        ya, yb = y0 + h * frac0, y0 + h * frac1
        hw = 0.5 * width * wf
        pts = np.column_stack((
            cx + tx * (hw * (2.0 * _U - 1.0)) + nx * (-0.09 + 0.18 * _W),
            ya + (yb - ya) * _V,
            cz + tz * (hw * (2.0 * _U - 1.0)) + nz * (-0.09 + 0.18 * _W),
        ))
        yield role, hex_solid(pts)
    # Pair of gleaming iridescent teal paua-shell eyes set proudly on the carved ancestral face!
    eye_y = y0 + h * 0.77
    for s in (-1, 1):
        ex = cx + tx * (s * width * 0.20) + nx * 0.11
        ez = cz + tz * (s * width * 0.20) + nz * 0.11
        yield 'paua', block(ex - 0.06, ex + 0.06, eye_y - 0.05, eye_y + 0.05, ez - 0.06, ez + 0.06)


def _tukutuku_woven_panel(x_plane, z0, z1, y0, y1, inward_x):
    """Iconic Maori geometric poutama (stairway-to-heaven) woven reed & flax tukutuku lattice wall panel!"""
    # Dark flax reed backing
    yield 'flaxDark', block(x_plane - 0.04, x_plane + 0.04, y0, y1, z0, z1)
    # Stepped golden-cream & crimson-ochre geometric poutama woven stair bars!
    n_steps = 7
    dz = (z1 - z0) / n_steps
    dy = (y1 - y0) / n_steps
    ox = x_plane + inward_x * 0.06
    for k in range(n_steps):
        yk = y0 + k * dy
        zk = z0 + k * dz
        # Ascending cream reed chevron step + horizontal weave accent!
        yield 'reedCream', block(ox - 0.03, ox + 0.03, yk + 0.04, yk + dy - 0.04, zk, z1 - 0.04)
        yield 'ochreRed', block(ox - 0.035, ox + 0.035, yk + 0.08, yk + 0.18, z0 + 0.04, zk + dz * 0.85)


def _marae_platform_and_carved_facade():
    """Grassy Marae Atea courtyard, carved mahau porch, sweeping maihi bargeboards, koruru mask & tekoteko!"""
    # Marae Atea ceremonial lawn & low dressed-stone / totara perimeter plinth (12.4 m wide x 21.8 m long)
    yield 'ground', block(-15.5, 15.5, -0.35, 0.0, -18.5, 16.5)
    yield 'stone', block(-6.25, 6.25, 0.0, 0.55, -11.0, 10.6)
    # Dark-totara porch & meeting-house deck floor (y = 0.55..0.75)
    yield 'totaraDark', block(-5.85, 5.85, 0.55, 0.75, -10.65, 10.25)
    # Carved front porch threshold beam (paepae) with geometric crimson/black notches along z = -10.55!
    yield 'ochreRed', block(-5.95, 5.95, 0.55, 0.96, -10.80, -10.35)
    for px in np.linspace(-5.4, 5.4, 13):
        yield 'paua', block(px - 0.06, px + 0.06, 0.70, 0.82, -10.84, -10.76)

    # 1. RECESSED FRONT FACADE WALL (Roro / Front Wall at z = -6.85) WITH CARVED DOORWAY (PARE) & WINDOW (KORUPE)!
    y0 = 0.75
    y_wall = 3.65
    y_ridge = 7.95
    hw = 5.65
    zf = -6.85
    # Clerestory & side wall infill in warm cream-and-totara panels flanking the door & ceremonial window
    yield 'totara', block(-hw, hw, y0, y_wall, zf - 0.14, zf + 0.14)
    # Triangular gable infill above front wall up to the ridgepole (z = -6.85)
    for k in range(8):
        t0, t1 = k / 8.0, (k + 1) / 8.0
        ya = y_wall + (y_ridge - y_wall) * t0
        yb = y_wall + (y_ridge - y_wall) * t1
        g_hw = max(0.32, hw * (1.0 - t0))
        yield ('totara' if k % 2 == 0 else 'totaraDark'), block(-g_hw, g_hw, ya, yb, zf - 0.12, zf + 0.12)

    # Ceremonial Doorway (Tatau, left of center x = -2.2..-0.75) with Sculpted Pare Lintel & Whakawae Jambs!
    yield 'flaxDark', block(-2.15, -0.75, y0, y0 + 2.35, zf - 0.18, zf + 0.18)
    for jx in (-2.28, -0.62):
        yield from _carved_ancestral_figure(jx, zf - 0.16, y0, y0 + 2.45, facing_dir=(0.0, -1.0), width=0.34)
    # Iconic Sculpted Pare Doorway Lintel (carved red-ochre crest with 3 ancestral figures & paua eyes!)
    yield 'ochreRed', block(-2.55, -0.35, y0 + 2.42, y0 + 2.98, zf - 0.30, zf - 0.12)
    yield 'ochreRedDark', block(-2.65, -0.25, y0 + 2.94, y0 + 3.12, zf - 0.32, zf - 0.12)
    for ex in (-2.05, -1.45, -0.85):
        yield 'paua', block(ex - 0.08, ex + 0.08, y0 + 2.66, y0 + 2.78, zf - 0.34, zf - 0.28)

    # Ceremonial Front Window (Matapihi, right of center x = 1.05..3.35) with Carved Korupe Lintel & Slats!
    yield 'flaxDark', block(1.15, 3.25, y0 + 0.85, y0 + 2.35, zf - 0.18, zf + 0.18)
    yield 'totaraDark', block(1.10, 3.30, y0 + 0.65, y0 + 0.88, zf - 0.28, zf - 0.12)
    yield 'ochreRed', block(0.95, 3.45, y0 + 2.35, y0 + 2.86, zf - 0.30, zf - 0.12)
    for wx in np.linspace(1.45, 2.95, 4):
        yield 'ochreRedDark', block(wx - 0.05, wx + 0.05, y0 + 0.88, y0 + 2.35, zf - 0.22, zf - 0.14)
    for ex in (1.55, 2.20, 2.85):
        yield 'paua', block(ex - 0.07, ex + 0.07, y0 + 2.55, y0 + 2.67, zf - 0.34, zf - 0.28)

    # 2. ICONIC CARVED PORCH FRONT FACADE: AMO CORNER POSTS, POUTAHU RIDGE-POST, MAIHI BARGEBOARDS & TEKOTEKO!
    zp = -10.50
    # Left & right wide carved amo corner slabs supporting the maihi bargeboards!
    for sx in (-1, 1):
        yield from _carved_ancestral_figure(sx * 5.60, zp, y0, y_wall + 0.25, facing_dir=(0.0, -1.0), width=0.82)
    # Central carved front porch ridge-post (poutahu) standing at z = -6.95 (flush with front wall center!)
    yield from _carved_ancestral_figure(0.0, zf - 0.25, y0, y_ridge - 0.20, facing_dir=(0.0, -1.0), width=0.68)

    # Sweeping Carved Red-Ochre Maihi Bargeboards (outstretched ancestral arms descending from ridge to amo + raparapa fingers!)
    for sx in (-1, 1):
        # Main broad red-ochre carved bargeboard blade
        yield 'ochreRed', _beam_between([0.0, y_ridge + 0.22, zp], [sx * 6.85, y_wall - 0.82, zp], 0.26, 0.72)
        yield 'ochreRedDark', _beam_between([0.0, y_ridge + 0.42, zp - 0.04], [sx * 6.95, y_wall - 0.62, zp - 0.04], 0.18, 0.22)
        # Carved white-and-black kowhaiwhai scroll bosses studding the front face of the maihi!
        for k in range(6):
            fr = (k + 0.8) / 6.8
            bx = sx * 6.5 * fr
            by = (y_ridge + 0.18) + (y_wall - 0.82 - y_ridge - 0.18) * fr
            yield ('reedCream' if k % 2 == 0 else 'paua'), block(bx - 0.12, bx + 0.12, by - 0.10, by + 0.10, zp - 0.18, zp - 0.10)
        # Slotted Raparapa ancestral fingers extending boldly off the lower tips of the maihi arms!
        for f_i in range(4):
            fy = y_wall - 0.72 - f_i * 0.19
            fx0, fx1 = sorted([sx * 6.55, sx * (7.38 - f_i * 0.08)])
            yield 'ochreRed', block(fx0, fx1, fy - 0.07, fy + 0.07, zp - 0.12, zp + 0.12)

    # Carved Koruru Gable Mask + Standing Carved Tekoteko Ancestral Finial crowning the apex (y = 7.7 .. 10.2 m)!
    yield 'ochreRed', block(-0.48, 0.48, y_ridge - 0.35, y_ridge + 0.68, zp - 0.28, zp + 0.18)
    for ex in (-0.22, 0.22):
        yield 'paua', block(ex - 0.09, ex + 0.09, y_ridge + 0.18, y_ridge + 0.34, zp - 0.34, zp - 0.24)
    # Standing carved Tekoteko ancestor above the koruru mask!
    yield from _carved_ancestral_figure(0.0, zp - 0.04, y_ridge + 0.65, y_ridge + 2.35, facing_dir=(0.0, -1.0), width=0.52)


def _sanctuary_walls_spine_and_roof():
    """Interior carved poupou figures, woven tukutuku lattice, tahuhu spine, 3 heart-posts, heke rafters & roof!"""
    y0 = 0.75
    y_wall = 3.65
    y_ridge = 7.95
    hw = 5.65
    z_front = -10.50
    z_wall_f = -6.85
    z_back = 10.10

    # 1. COLOSSAL 21-METRE SINGLE-TRUNK CARVED HEART-TOTARA RIDGEPOLE (TAHUHU) & 3 POUTOKOMANAWA HEART-POSTS!
    yield 'tahuhu', block(-0.26, 0.26, y_ridge - 0.34, y_ridge + 0.34, z_front - 0.25, z_back + 0.35)
    yield 'ochreRed', block(-0.29, 0.29, y_ridge - 0.40, y_ridge - 0.24, z_front - 0.25, z_back + 0.35)
    # 3 towering carved interior central heart-posts (poutokomanawa) along the sanctuary centerline!
    for pz in (-2.4, 3.2, 8.8):
        yield 'poutokomanawa', cylinder_y(0.24, y0, y_ridge - 0.32, x=0.0, z=pz, sections=12)
        # Carved ancestral plinth figure clasping the base of each central heart-post!
        yield from _carved_ancestral_figure(0.0, pz - 0.26, y0, y0 + 2.35, facing_dir=(0.0, -1.0), width=0.56)
        yield 'ochreRed', cylinder_y(0.30, y_ridge - 0.85, y_ridge - 0.34, x=0.0, z=pz, sections=12)

    # 2. SIDE WALLS: 26 CARVED RED-OCHRE POUPOU ANCESTRAL SLABS ALTERNATING WITH WOVEN TUKUTUKU PANELS!
    bay_zs = np.linspace(z_wall_f, z_back, 11)
    for sx in (-1, 1):
        wx = sx * hw
        # Heavy longitudinal totara wall-plate (papa-pounamu) & exterior dark totara board cladding
        yield 'totaraDark', block(wx - 0.22, wx + 0.22, y_wall - 0.22, y_wall + 0.16, z_front, z_back + 0.2)
        yield 'totara', block(wx + sx * 0.10, wx + sx * 0.24, y0, y_wall, z_wall_f, z_back) if sx > 0 else block(wx - 0.24, wx - 0.10, y0, y_wall, z_wall_f, z_back)
        # Exterior side porch sidewalls (extending cleanly from z_wall_f to z_front)
        yield 'totaraDark', block(wx - 0.14, wx + 0.14, y0, y_wall, z_front, z_wall_f)
        # Interior carved red-ochre ancestral poupou figures at every structural bay!
        for z in bay_zs:
            yield from _carved_ancestral_figure(wx - sx * 0.14, z, y0, y_wall - 0.15, facing_dir=(-sx, 0.0), width=0.54)
        # Woven geometric poutama tukutuku latticework panels filling every bay between poupou figures!
        for i in range(len(bay_zs) - 1):
            za, zb = bay_zs[i] + 0.30, bay_zs[i + 1] - 0.30
            yield from _tukutuku_woven_panel(wx - sx * 0.06, za, zb, y0 + 0.10, y_wall - 0.22, inward_x=-sx)

    # Rear sanctuary back wall (z = z_back) with central carved ancestral poupou & woven tukutuku panels!
    yield 'totara', block(-hw, hw, y0, y_wall, z_back - 0.14, z_back + 0.18)
    for k in range(8):
        t0, t1 = k / 8.0, (k + 1) / 8.0
        ya = y_wall + (y_ridge - y_wall) * t0
        yb = y_wall + (y_ridge - y_wall) * t1
        g_hw = max(0.32, hw * (1.0 - t0))
        yield 'totara', block(-g_hw, g_hw, ya, yb, z_back - 0.14, z_back + 0.18)
    for bx in (-3.8, -1.9, 1.9, 3.8):
        yield from _carved_ancestral_figure(bx, z_back - 0.16, y0, y_wall - 0.15, facing_dir=(0.0, -1.0), width=0.54)

    # 3. 13 PAIRS OF POLYCHROME KOWHAIWHAI-BANDED HEKE RAFTERS (RIBS) & LONGITUDINAL KAHO PURLIN BATTENS!
    rafter_zs = np.linspace(z_front + 0.35, z_back - 0.25, 13)
    for rz in rafter_zs:
        for sx in (-1, 1):
            # Sweeping main heke rafter from top of poupou wall-plate up to the tahuhu spine!
            yield ('heke_l' if sx < 0 else 'heke_r'), _beam_between([sx * (hw + 0.15), y_wall - 0.05, rz], [sx * 0.24, y_ridge - 0.05, rz], 0.18, 0.28)
            # Decorative cream-and-crimson kowhaiwhai underside rib band along each heke rafter!
            yield 'reedCream', _beam_between([sx * (hw - 0.35), y_wall + 0.10, rz], [sx * 0.55, y_ridge - 0.38, rz], 0.10, 0.08)

    # 6 rows of longitudinal kaho roof battens per slope spanning cleanly across all 13 heke rafters!
    for sx in (-1, 1):
        for fr in np.linspace(0.12, 0.88, 6):
            kx = sx * (hw * (1.0 - fr) + 0.25 * fr)
            ky = y_wall + (y_ridge - y_wall) * fr + 0.16
            yield 'kaho', block(kx - 0.08, kx + 0.08, ky - 0.08, ky + 0.08, z_front - 0.15, z_back + 0.25)

    # 4. STEEP DARK TOTARA SHINGLE & BARK ROOF WITH DEEP PROTECTIVE EAVES (32 BAYS x 16 COURSES x 2 SIDES!)
    n_slope = 16
    n_len = 32
    hw_roof = hw + 1.15
    y_eave_out = y_wall - 0.72
    for sx in (-1, 1):
        for j in range(n_slope):
            t = (j + _W) / n_slope
            xv = sx * (hw_roof * (1.0 - t) + 0.14 * t)
            yv = y_eave_out + (y_ridge + 0.38 - y_eave_out) * t + 0.18 * _V
            role = 'roof' if j % 2 == 0 else 'roofDark'
            for i in range(n_len):
                za = z_front - 0.45 + (z_back + 0.55 - z_front + 0.45) * (i / n_len)
                zb = z_front - 0.45 + (z_back + 0.55 - z_front + 0.45) * ((i + 1) / n_len)
                zv = za + (zb - za) * _U
                yield role, hex_solid(np.column_stack((xv, yv, zv)))
    # Heavy carved red-ochre exterior ridge cap running the full roof length!
    yield 'ochreRedDark', block(-0.28, 0.28, y_ridge + 0.35, y_ridge + 0.72, z_front - 0.40, z_back + 0.55)

    # Woven flax whariki ceremonial floor mats laid cleanly down the interior meeting house floor!
    for mz in np.linspace(-5.4, 8.2, 6):
        for sx in (-1, 1):
            x0, x1 = sorted([sx * 0.95, sx * 4.85])
            yield 'reedCream', block(x0, x1, y0, y0 + 0.08, mz - 0.95, mz + 0.95)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Maori Carved Totara Wharenui."""
    yield from _marae_platform_and_carved_facade()
    yield from _sanctuary_walls_spine_and_roof()
