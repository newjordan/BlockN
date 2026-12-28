"""Cressing Temple Knights Templar Wheat Barn (Essex, England, c. 1260) — Cathedral of Medieval English Oak.

World's oldest monumental aisled timber-framed barn (39 m long x 14 m wide x 13.5 m high) in Y-up metres:
- Seven cathedral-scale aisled oak bays standing on medieval red-brick & flint plinth walls with tarred
  horizontal oak weatherboarding and colossal double-height gabled wagon porches (midstreys) on both flanks
- Signature 13th-century Knights Templar passing-brace & crown-post carpentry: massive jowled oak arcade
  posts, curved arcade braces, cambered tie-beams, continuous diagonal passing-braces (passing-shores)
  sweeping from aisle posts right up to the upper collars, and central crown-posts with 4-way struts
- Vast sweeping 48-degree hipped handmade Essex terracotta peg-tile roof cascading down over both aisles!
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


def templar_passing_brace_joint():
    """Precision 13th-c. Cressing Temple jowled arcade post, arcade plate, tie-beam, passing-brace & oak pegs!

    Strictly disjoint interlocking solids:
    - Massive oak arcade post with flared jowled gunstock head (post, y=0.0..2.38, tenon y=2.10..2.38)
    - Longitudinal oak arcade plate along Z (arcade_plate, z=[-1.35, 1.35], y=[2.10, 2.46]) notched over post tenon
      and slotted along top at z=[-0.14, 0.14] for the cogged transverse tie-beam!
    - Heavy transverse oak tie-beam along X (tie_beam, x=[-1.35, 1.35], y=[2.40, 2.78], z=[-0.14, 0.14])
    - Signature continuous diagonal passing-brace (passing_brace) spanning cleanly along the front face
      (z=[-0.30, -0.16]) from (-1.25, 0.95) across both post & tie-beam up to (+1.10, 3.25)!
    - Twin hand-riven oak drawbore pegs (peg) pinning the passing-brace into the post & tie-beam!
    """
    # 1. Massive oak arcade post with flared jowled gunstock shoulder & central top tenon (y=2.10..2.38)
    post_prof = [
        (-0.18, 0.00), (0.18, 0.00), (0.18, 1.45), (0.28, 1.85), (0.28, 2.10),
        (0.09, 2.10), (0.09, 2.38), (-0.09, 2.38), (-0.09, 2.10), (-0.28, 2.10),
        (-0.28, 1.85), (-0.18, 1.45),
    ]
    yield 'post', extrude_profile(post_prof, 0.18)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.09, sz * 0.16])
        yield 'post', block(-0.18, 0.18, 0.00, 2.10, z0, z1)

    # 2. Longitudinal oak arcade plate along Z (x=[-0.22, 0.22], y=[2.10, 2.46], z=[-1.35, 1.35])
    # Bridges over post tenon (y=2.38..2.40) and cog-notches cleanly for tie-beam (z=[-0.14, 0.14], y=2.40..2.46)!
    ap_prof = [
        (-1.35, 2.10), (-0.09, 2.10), (-0.09, 2.38), (0.09, 2.38),
        (0.09, 2.10), (1.35, 2.10), (1.35, 2.46), (0.14, 2.46),
        (0.14, 2.40), (-0.14, 2.40), (-0.14, 2.46), (-1.35, 2.46),
    ]
    ap = extrude_profile(ap_prof, 0.18)
    vx, vy, vz = ap.vertices.T
    ap.vertices = np.column_stack((-vz, vy, vx))
    yield 'arcade_plate', ap
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.09, sx * 0.22])
        yield 'arcade_plate', block(x0, x1, 2.10, 2.46, -1.35, -0.14)
        yield 'arcade_plate', block(x0, x1, 2.10, 2.46, 0.14, 1.35)
        yield 'arcade_plate', block(x0, x1, 2.10, 2.40, -0.14, 0.14)

    # 3. Transverse heavy oak tie-beam cogged squarely across the arcade plate (y=[2.40, 2.78], z=[-0.14, 0.14])!
    yield 'tie_beam', block(-1.35, 1.35, 2.40, 2.78, -0.14, 0.14)

    # 4. Signature 13th-century diagonal passing-brace (z=[-0.30, -0.16]) sweeping across post & tie-beam!
    pb_prof = [
        (-1.28, 1.05), (-1.12, 0.90), (1.16, 3.18), (1.00, 3.33),
    ]
    pb = extrude_profile(pb_prof, 0.14)
    pb.apply_translation([0.0, 0.0, -0.23])
    yield 'passing_brace', pb

    # 5. Twin oak drawbore locking pegs pinning the passing-brace cleanly to post (0.0, 2.18) & tie-beam (0.42, 2.60)!
    for px, py in ((0.0, 2.18), (0.42, 2.60)):
        pin = trimesh.creation.cylinder(radius=0.036, height=0.44, sections=8)
        pin.apply_translation([px, py, -0.12])
        yield 'peg', pin


def _plinth_aisle_walls_and_wagon_porches():
    """Medieval brick-and-flint plinth, dark tarred oak weatherboarding & twin gabled wagon porches (midstreys)."""
    # Essex farmyard grass & gravel lane
    yield 'ground', block(-18.5, 18.5, -0.35, 0.0, -25.5, 25.5)
    hw_outer = 7.05   # 14.1m wide aisled barn
    hd_outer = 18.60  # 37.2m long (7 monumental 5.3m bays!)
    y_plinth = 1.25
    y_eave = 3.75

    # Medieval timber threshing-floor slab & brick-and-flint low perimeter plinth walls!
    yield 'floor', block(-hw_outer + 0.15, hw_outer - 0.15, 0.0, 0.25, -hd_outer + 0.15, hd_outer - 0.15)
    # Central stone-flagged threshing bay straight through the wagon porches (z in [-2.8, 2.8])!
    yield 'flint', block(-10.2, 10.2, 0.0, 0.28, -2.75, 2.75)

    # Low medieval red-brick plinth walls on ends & flanking the twin central wagon porches (z = -2.65..2.65)
    for sz in (-1, 1):
        yield 'brick', block(-hw_outer - 0.22, hw_outer + 0.22, 0.0, y_plinth, sz * hd_outer - 0.22, sz * hd_outer + 0.22)
    for sx in (-1, 1):
        wx = sx * hw_outer
        yield 'brick', block(wx - 0.22, wx + 0.22, 0.0, y_plinth, -hd_outer, -2.65)
        yield 'brick', block(wx - 0.22, wx + 0.22, 0.0, y_plinth,  2.65,  hd_outer)

    # Dark tarred horizontal overlapping oak weatherboarding clad on aisle walls & end walls!
    n_boards = 7
    for k in range(n_boards):
        ya = y_plinth + (y_eave - y_plinth) * (k / n_boards)
        yb = y_plinth + (y_eave - y_plinth) * ((k + 1) / n_boards)
        role = 'weatherboard' if k % 2 == 0 else 'weatherboardDark'
        for sz in (-1, 1):
            yield role, block(-hw_outer - 0.08, hw_outer + 0.08, ya, yb, sz * hd_outer - 0.10, sz * hd_outer + 0.10)
        for sx in (-1, 1):
            wx = sx * hw_outer
            yield role, block(wx - 0.10, wx + 0.10, ya, yb, -hd_outer, -2.65)
            yield role, block(wx - 0.10, wx + 0.10, ya, yb,  2.65,  hd_outer)

    # Outer aisle timber wall-posts & continuous aisle wall-plate beams
    bay_zs = np.linspace(-hd_outer, hd_outer, 8)
    for sx in (-1, 1):
        wx = sx * hw_outer
        yield 'arcade_plate', block(wx - 0.18, wx + 0.18, y_eave - 0.14, y_eave + 0.16, -hd_outer - 0.2, hd_outer + 0.2)
        for bz in bay_zs:
            yield 'post', block(wx - 0.15, wx + 0.15, y_plinth, y_eave, bz - 0.15, bz + 0.15)

    # TWIN COLOSSAL GABLED WAGON-CART TRANSEPT PORCHES (MIDSTREYS, x = +/- 7.05 .. +/- 10.25, z = -2.65 .. +2.65)!
    for sx in (-1, 1):
        px_in, px_out = sx * hw_outer, sx * 10.15
        x0, x1 = sorted([px_in, px_out])
        y_peave = 5.45
        y_pridge = 9.05
        # Brick plinths, corner oak posts & tarred side walls of each wagon porch!
        for sz_p in (-2.65, 2.65):
            yield 'brick', block(x0, x1, 0.0, y_plinth, sz_p - 0.22, sz_p + 0.22)
            yield 'weatherboard', block(x0, x1, y_plinth, y_peave, sz_p - 0.12, sz_p + 0.12)
            yield 'post', block(px_out - 0.18, px_out + 0.18, y_plinth, y_peave, sz_p - 0.18, sz_p + 0.18)
        # Tall double-leaf medieval oak barn wagon doors slightly ajar/framed on outer porch face!
        yield 'tie_beam', block(px_out - 0.20, px_out + 0.20, y_peave - 0.24, y_peave + 0.14, -2.80, 2.80)
        yield 'oakLight', block(px_out - 0.10, px_out + 0.10, 0.28, y_peave - 0.24, -2.45, -0.06)
        yield 'oakLight', block(px_out - 0.10, px_out + 0.10, 0.28, y_peave - 0.24,  0.06,  2.45)
        # Triangular weatherboard porch gable infill above wagon door!
        for k in range(6):
            t0, t1 = k / 6.0, (k + 1) / 6.0
            ya, yb = y_peave + (y_pridge - y_peave) * t0, y_peave + (y_pridge - y_peave) * t1
            hz = max(0.25, 2.65 * (1.0 - t0))
            yield ('weatherboard' if k % 2 == 0 else 'weatherboardDark'), block(px_out - 0.10, px_out + 0.10, ya, yb, -hz, hz)
        # Pitched handmade terracotta peg-tile porch roof running back seamlessly into main roof slope!
        px_back = sx * 2.85
        xb0, xb1 = sorted([px_back, sx * 10.65])
        for sz in (-1, 1):
            for j in range(6):
                t = (j + _W) / 6.0
                zv = sz * (3.15 * (1.0 - t) + 0.10 * t)
                yv = (y_peave - 0.35) + (y_pridge + 0.15 - y_peave + 0.35) * t + 0.15 * _V
                for i in range(6):
                    xa = xb0 + (xb1 - xb0) * (i / 6.0)
                    xb = xb0 + (xb1 - xb0) * ((i + 1) / 6.0)
                    xv = xa + (xb - xa) * _U
                    yield ('tile' if (i + j) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((xv, yv, zv)))
        yield 'ridge', block(xb0, xb1, y_pridge + 0.10, y_pridge + 0.42, -0.18, 0.18)


def _cathedral_oak_aisled_frame_and_hipped_roof():
    """8 monumental Knights Templar passing-brace & crown-post oak trusses + vast 48-deg hipped peg-tile roof!"""
    hw_outer = 7.05
    hw_nave = 3.85   # 7.7m clear central nave flanked by 3.2m side aisles!
    hd_outer = 18.60
    y_eave = 3.75
    y_plate = 6.75   # Top of massive oak arcade posts!
    y_collar = 9.95
    y_ridge = 13.45

    bay_zs = np.linspace(-hd_outer, hd_outer, 8)

    # 1. MASSIVE LONGITUDINAL ARCADE PLATES, COLLAR PURLIN & CENTRAL RIDGE BEAM (tucked cleanly under hipped ends!)
    for sx in (-1, 1):
        yield 'arcade_plate', block(sx * hw_nave - 0.22, sx * hw_nave + 0.22, y_plate - 0.16, y_plate + 0.22, bay_zs[1] - 0.25, bay_zs[-2] + 0.25)
    yield 'arcade_plate', block(-0.16, 0.16, y_collar - 0.32, y_collar - 0.04, bay_zs[1], bay_zs[-2])
    yield 'tie_beam', block(-0.14, 0.14, y_ridge - 0.35, y_ridge - 0.08, -hd_outer + 6.8, hd_outer - 6.8)

    # 2. MONUMENTAL KNIGHTS TEMPLAR AISLED OAK TRUSSES WITH CONTINUOUS PASSING-BRACES & CROWN-POSTS!
    for i, bz in enumerate(bay_zs):
        is_end = (i == 0 or i == len(bay_zs) - 1)
        if is_end:
            # Low hipped end-wall intermediate oak studs rising cleanly only to y_eave = 3.75!
            for ex in (-hw_nave, 0.0, hw_nave):
                yield 'post', block(ex - 0.16, ex + 0.16, 0.25, y_eave, bz - 0.16, bz + 0.16)
            yield 'tie_beam', block(-hw_outer, hw_outer, y_eave - 0.14, y_eave + 0.16, bz - 0.16, bz + 0.16)
            continue
        for sx in (-1, 1):
            ax = sx * hw_nave
            # Stone/brick staddle pad + massive 6.5m squared oak arcade post with flared jowl head!
            yield 'brick', block(ax - 0.32, ax + 0.32, 0.25, 0.72, bz - 0.32, bz + 0.32)
            yield 'post', block(ax - 0.20, ax + 0.20, 0.72, y_plate, bz - 0.20, bz + 0.20)
            # Aisle tie-beam connecting outer aisle wall-post to main arcade post!
            ax0, ax1 = sorted([ax, sx * hw_outer])
            if abs(bz) > 2.8:
                yield 'tie_beam', block(ax0, ax1, y_eave - 0.08, y_eave + 0.22, bz - 0.14, bz + 0.14)
            # Sweeping curved knee-brace from arcade post up to main tie-beam!
            yield 'oakLight', _beam_between([ax, y_plate - 1.65, bz], [sx * (hw_nave - 1.55), y_plate + 0.20, bz], 0.18, 0.22)
            # Longitudinal curved arcade braces stiffening the bay along Z!
            if i < len(bay_zs) - 2:
                yield 'oakLight', _beam_between([ax, y_plate - 1.55, bz], [ax, y_plate - 0.05, bz + 1.45], 0.16, 0.20)
            if i > 1:
                yield 'oakLight', _beam_between([ax, y_plate - 1.55, bz], [ax, y_plate - 0.05, bz - 1.45], 0.16, 0.20)

            # SIGNATURE 13TH-CENTURY CONTINUOUS DIAGONAL PASSING-BRACE (PASSING-SHORE)!
            # Sweeps unbroken from aisle wall-post foot right across main arcade post up to the upper collar!
            if not is_end:
                yield 'passing_brace', _beam_between([sx * (hw_outer - 0.25), y_eave + 0.10, bz - 0.24], [sx * 1.15, y_collar, bz - 0.24], 0.14, 0.18)
                yield 'passing_brace', _beam_between([sx * (hw_outer - 0.25), y_eave + 0.10, bz + 0.24], [sx * 1.15, y_collar, bz + 0.24], 0.14, 0.18)

        # Massive Cambered Main Oak Tie-Beam spanning the 7.7m central nave!
        yield 'tie_beam', block(-hw_nave - 0.28, hw_nave + 0.28, y_plate + 0.14, y_plate + 0.52, bz - 0.18, bz + 0.18)

        if not is_end:
            # Upper collar beam + central carved oak Crown-Post with 4-way diagonal struts!
            yield 'tie_beam', block(-2.65, 2.65, y_collar - 0.14, y_collar + 0.16, bz - 0.15, bz + 0.15)
            yield 'post', block(-0.15, 0.15, y_plate + 0.52, y_collar - 0.12, bz - 0.15, bz + 0.15)
            # Twin transverse crown-post braces + twin longitudinal braces to collar purlin!
            for sx in (-1, 1):
                yield 'oakLight', _beam_between([0.0, y_plate + 1.45, bz], [sx * 1.45, y_collar - 0.05, bz], 0.13, 0.15)
            for sz_b in (-1, 1):
                yield 'oakLight', _beam_between([0.0, y_plate + 1.55, bz], [0.0, y_collar - 0.20, bz + sz_b * 1.35], 0.13, 0.15)
            # Principal rafters rising from outer aisle eaves up to the 13.45m ridge!
            for sx in (-1, 1):
                yield 'oakLight', _beam_between([sx * hw_outer, y_eave + 0.12, bz], [0.0, y_ridge - 0.12, bz], 0.16, 0.20)

    # Intermediate common rafters spaced briskly between the main trusses!
    for rz in np.linspace(-hd_outer + 6.8, hd_outer - 6.8, 25):
        for sx in (-1, 1):
            yield 'oakLight', _beam_between([sx * hw_outer, y_eave + 0.10, rz], [0.0, y_ridge - 0.16, rz], 0.11, 0.14)

    # 3. VAST SWEEPING 48-DEGREE HIPPED HANDMADE ESSEX TERRACOTTA PEG-TILE ROOF!
    # Main roof eaves at (+/- 7.65, y=3.30), hipped cleanly at both ends from z=+/-19.20 inward to ridge z=+/-11.80!
    hw_roof = hw_outer + 0.65
    hd_roof = hd_outer + 0.65
    hd_ridge = 11.85
    y_reave = 3.30
    y_rtop = 13.65

    # East (-X) and West (+X) trapezoidal hipped side roof slopes (14 courses x 28 longitudinal tiles x 2 sides!)
    n_s = 14
    n_l = 28
    for sx in (-1, 1):
        for j in range(n_s):
            t = (j + _W) / n_s
            xv = sx * (hw_roof * (1.0 - t) + 0.12 * t)
            yv = y_reave + (y_rtop - y_reave) * t + 0.16 * _V
            hz_at_t = hd_roof * (1.0 - t) + hd_ridge * t
            for i in range(n_l):
                u = 2.0 * (i + _U) / n_l - 1.0
                zv = u * hz_at_t
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

    # North (-Z) and South (+Z) triangular hipped end-roof slopes (never collapsing to 0 width at apex!)
    for sz in (-1, 1):
        for j in range(n_s):
            t = (j + _W) / n_s
            zv = sz * (hd_roof * (1.0 - t) + hd_ridge * t)
            yv = y_reave + (y_rtop - y_reave) * t + 0.16 * _V
            hx_at_t = hw_roof * (1.0 - 0.96 * t)
            for i in range(10):
                u = 2.0 * (i + _U) / 10.0 - 1.0
                xv = u * hx_at_t
                role = 'tile' if (i + j) % 2 == 0 else 'tileDark'
                yield role, hex_solid(np.column_stack((xv, yv, zv)))

    # Continuous terracotta ridge crest tiles running cleanly between the two hip peaks!
    yield 'ridge', block(-0.24, 0.24, y_rtop + 0.05, y_rtop + 0.42, -hd_ridge - 0.15, hd_ridge + 0.15)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Cressing Temple Wheat Barn."""
    yield from _plinth_aisle_walls_and_wagon_porches()
    yield from _cathedral_oak_aisled_frame_and_hipped_roof()
