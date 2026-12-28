"""Switzerland Lucerne Kapellbruecke Covered Truss Footbridge & Octagonal Wasserturm (1333, Reuss River).

Europe's oldest covered wooden truss footbridge & medieval fortified water tower in Y-up metres:
- Iconic 31-metre octagonal medieval limestone Wasserturm rising directly out of the turquoise Reuss River
  with arrow-slit windows, overhanging timber wall-walk cornice, and soaring steep terracotta tent-spire
- 52-metre covered wooden footbridge carried on 11 driven oak river pile-trestle bents (Joche) with
  sloped parapet railings blooming with scarlet Alpine geranium flower boxes (Blumenkaesten)
- Covered pitched clay-tile gallery roof framed with medieval oak king-post trusses housing iconic
  painted triangular wooden gable panels (Giebelbilder) & a covered link-spur into the Wasserturm!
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


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=12):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [1.0, 0.0, 0.0]))
    m.apply_translation([x, 0.5 * (y0 + y1), z])
    return m


def _beam_between(p0, p1, w=0.16, h=0.16):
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


def alpine_trestle_kingpost_joint():
    """Precision medieval Swiss Kapellbruecke oak river pile, trestle cap-beam (Joch), brace, stringer & post!

    Strictly disjoint interlocking solids:
    - Driven round oak river pile (pile, y=0.0..1.74) with central top rectangular tenon (y=1.44..1.74)
    - Transverse oak trestle cap-beam along Z (joch, z=[-1.35, 1.35], y=[1.44, 1.84]) mortised cleanly
      over pile tenon and top-notched at z=[-0.14, 0.14] for the longitudinal deck stringer!
    - Diagonal oak sway-brace (brace) stiffening the river pile against Alpine river current!
    - Longitudinal heavy oak bridge stringer along X (stringer, x=[-1.35, 1.35], y=[1.78, 2.16], z=[-0.14, 0.14])
    - Covered gallery corner post (post, y=[2.16, 3.35]) & eaves purlin (purlin, y=[3.35, 3.62])!
    """
    # 1. Driven round oak river pile with central top tenon (y=1.44..1.74)
    yield 'pile', cylinder_y(0.20, 0.00, 1.44, x=0.0, z=0.0, sections=14)
    yield 'pile', block(-0.08, 0.08, 1.44, 1.74, -0.08, 0.08)

    # 2. Transverse oak trestle cap-beam (Joch) along Z (x=[-0.18, 0.18], y=[1.44, 1.84], z=[-1.35, 1.35])
    joch_prof = [
        (-1.35, 1.44), (-0.08, 1.44), (-0.08, 1.74), (0.08, 1.74),
        (0.08, 1.44), (1.35, 1.44), (1.35, 1.84), (0.14, 1.84),
        (0.14, 1.78), (-0.14, 1.78), (-0.14, 1.84), (-1.35, 1.84),
    ]
    jc = extrude_profile(joch_prof, 0.16)
    vx, vy, vz = jc.vertices.T
    jc.vertices = np.column_stack((-vz, vy, vx))
    yield 'joch', jc
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.08, sx * 0.18])
        yield 'joch', block(x0, x1, 1.44, 1.84, -1.35, -0.14)
        yield 'joch', block(x0, x1, 1.44, 1.84, 0.14, 1.35)
        yield 'joch', block(x0, x1, 1.44, 1.78, -0.14, 0.14)

    # 3. Diagonal oak current-sway brace running cleanly from pile cheek to trestle overhang (z=0.22..1.08)!
    yield 'brace', _beam_between([0.0, 0.56, 0.22], [0.0, 1.42, 1.08], 0.14, 0.14)

    # 4. Longitudinal heavy oak bridge deck stringer cogged squarely across joch (y=[1.78, 2.16])!
    yield 'stringer', block(-1.35, 1.35, 1.78, 2.16, -0.14, 0.14)

    # 5. Covered bridge gallery post (y=[2.16, 3.35]) carrying longitudinal eaves purlin (y=[3.35, 3.62])!
    yield 'post', block(-0.12, 0.12, 2.16, 3.35, -0.12, 0.12)
    yield 'purlin', block(-1.35, 1.35, 3.35, 3.62, -0.14, 0.14)


def _reuss_river_and_wasserturm():
    """Turquoise Reuss River, granite embankments & iconic 31-metre octagonal medieval Lucerne Wasserturm!"""
    # Shimmering Alpine turquoise Reuss River & opposing cobblestone Lucerne quay embankments!
    yield 'river', block(-28.0, 28.0, -0.45, 0.0, -14.5, 16.5)
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 21.5, sx * 28.0])
        yield 'quay', block(x0, x1, -0.45, 3.45, -14.5, 16.5)
        # Dressed granite riverfront quay wall & wrought-timber riverside steps
        qx0, qx1 = sorted([sx * 20.8, sx * 21.6])
        yield 'stoneDark', block(qx0, qx1, -0.25, 3.65, -14.5, 16.5)

    # ICONIC 31-METRE MEDIEVAL OCTAGONAL LUCERNE WASSERTURM (centered at tx = 1.5, tz = +7.4 m in the Reuss River!)
    tx, tz = 1.50, 7.45
    # 1. Stepped submerged stone cutwater apron & battered octagonal limestone tower shaft (y = 0.0 .. 16.6 m)!
    yield 'stoneDark', cylinder_y(5.45, -0.35, 1.35, x=tx, z=tz, sections=8)
    n_courses = 12
    for j in range(n_courses):
        t0, t1 = j / n_courses, (j + 1) / n_courses
        ya, yb = 1.35 + 15.25 * t0, 1.35 + 15.25 * t1
        r_oct = 4.95 - 0.38 * t0
        yield ('stone' if j % 2 == 0 else 'stoneLight'), cylinder_y(r_oct, ya, yb, x=tx, z=tz, sections=8)

    # Narrow medieval dark stone arrow-slit windows & upper watch-chamber shutters around all 8 octagonal faces!
    for k in range(8):
        ang = 2.0 * pi * k / 8.0 + pi / 8.0
        for wy, wh in ((6.5, 1.4), (11.5, 1.5), (15.0, 1.2)):
            r_w = 4.68 - 0.35 * ((wy - 1.35) / 15.25)
            wx, wz = tx + r_w * cos(ang), tz + r_w * sin(ang)
            yield 'oakDark', cylinder_y(0.28, wy, wy + wh, x=wx, z=wz, sections=6)

    # 2. Overhanging Medieval Timber Machicolation Cornice & Wall-Walk Corbels (y = 16.4 .. 17.5 m)!
    for k in range(16):
        ang = 2.0 * pi * k / 16.0
        p0 = [tx + 4.35 * cos(ang), 15.95, tz + 4.35 * sin(ang)]
        p1 = [tx + 5.25 * cos(ang), 17.05, tz + 5.25 * sin(ang)]
        yield 'oakDark', _beam_between(p0, p1, 0.22, 0.28)
    yield 'stringer', cylinder_y(5.15, 16.85, 17.45, x=tx, z=tz, sections=8)

    # 3. SOARING 14-METRE STEEP OCTAGONAL TERRACOTTA CLAY-TILE TENT-SPIRE ROOF (y = 17.3 .. 30.8 m!)
    # Concave flared lower eave skirt rising into a crisp razor-sharp Swiss medieval octagonal spire!
    n_sp = 16
    for j in range(n_sp):
        t0, t1 = j / n_sp, (j + 1) / n_sp
        ya = 17.30 + 13.40 * (0.72 * t0 + 0.28 * t0 * t0)
        yb = 17.30 + 13.40 * (0.72 * t1 + 0.28 * t1 * t1)
        r0 = max(0.18, 5.85 * ((1.0 - 0.94 * t0) ** 1.12))
        r1 = max(0.14, 5.85 * ((1.0 - 0.94 * t1) ** 1.12))
        for k in range(8):
            a0 = 2.0 * pi * k / 8.0
            a1 = 2.0 * pi * (k + 1) / 8.0
            ang = a0 + (a1 - a0) * _U
            rv = (r0 + (r1 - r0) * _W) * (0.85 + 0.15 * _V)
            yv = ya + (yb - ya) * _W
            yield ('tile' if (j + k) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((tx + rv * np.cos(ang), yv, tz + rv * np.sin(ang))))
    # Sculpted Gilded Alpine Weathervane Finial & Spire Ball crowning the Wasserturm (y = 30.6 .. 32.8 m!)
    yield 'gold', cylinder_y(0.32, 30.55, 31.15, x=tx, z=tz, sections=10)
    yield 'gold', cylinder_y(0.09, 31.15, 32.85, x=tx, z=tz, sections=8)
    yield 'gold', block(tx - 0.04, tx + 0.68, 32.05, 32.55, tz - 0.05, tz + 0.05)


def _kapellbruecke_bridge_and_gable_paintings():
    """52-metre covered oak truss footbridge (Kapellbruecke), river trestle bents, geranium boxes & painted gables!"""
    y_deck = 3.55
    y_eave = 6.35
    y_ridge = 9.45
    bz_center = -2.20   # Main bridge centerline running along X from x = -22.5 to x = +22.5!
    bhw = 2.15          # 4.3m wide timber footbridge deck!

    # 1. ELEVEN DRIVEN OAK RIVER PILE-TRESTLE BENTS (JOCHE) WITH DIAGONAL CURRENT BRACES!
    bent_xs = np.linspace(-20.0, 20.0, 11)
    for bx in bent_xs:
        # 4 heavy driven oak river piles per bent + transverse Joch cap-beam & X sway-bracing!
        for pz in (bz_center - 1.95, bz_center - 0.65, bz_center + 0.65, bz_center + 1.95):
            yield 'pile', cylinder_y(0.20, -0.35, y_deck - 0.35, x=bx, z=pz, sections=10)
        yield 'joch', block(bx - 0.18, bx + 0.18, y_deck - 0.45, y_deck - 0.12, bz_center - 2.45, bz_center + 2.45)
        yield 'brace', _beam_between([bx, 0.35, bz_center - 1.95], [bx, y_deck - 0.40, bz_center + 1.95], 0.14, 0.14)
        yield 'brace', _beam_between([bx, 0.35, bz_center + 1.95], [bx, y_deck - 0.40, bz_center - 1.95], 0.14, 0.14)
        # Upstream triangular timber ice-breaker cutwater nose protecting every river bent!
        yield 'oakDark', _beam_between([bx, -0.25, bz_center - 3.05], [bx, y_deck - 0.40, bz_center - 2.05], 0.24, 0.28)

    # 2. LONGITUDINAL BRIDGE STRINGERS, PLANKED OAK WALKWAY & GERANIUM-DRAPED PARAPET RAILINGS!
    for sz_s in (-1.85, -0.62, 0.62, 1.85):
        yield 'stringer', block(-22.4, 22.4, y_deck - 0.18, y_deck + 0.08, bz_center + sz_s - 0.13, bz_center + sz_s + 0.13)
    # 72 transverse heavy oak promenade deck planks across the full 45m bridge span!
    deck_xs = np.linspace(-22.2, 22.2, 73)
    for i in range(len(deck_xs) - 1):
        yield ('oakLight' if i % 2 == 0 else 'stringer'), block(deck_xs[i] + 0.03, deck_xs[i + 1] - 0.03, y_deck + 0.08, y_deck + 0.22, bz_center - bhw, bz_center + bhw)

    # Side gallery parapet timber wainscoting, eaves purlins & iconic scarlet Alpine geranium flower boxes!
    for sz in (-1, 1):
        rz = bz_center + sz * bhw
        # Solid oak parapet skirt wall (leaving the junction doorway to Wasserturm open at x = 0.0..3.0 on +Z!)
        if sz > 0:
            yield 'oakLight', block(-22.0, -0.2, y_deck + 0.22, y_deck + 1.25, rz - 0.12, rz + 0.12)
            yield 'oakLight', block( 3.2, 22.0, y_deck + 0.22, y_deck + 1.25, rz - 0.12, rz + 0.12)
        else:
            yield 'oakLight', block(-22.0, 22.0, y_deck + 0.22, y_deck + 1.25, rz - 0.12, rz + 0.12)
        yield 'purlin', block(-22.2, 22.2, y_eave - 0.14, y_eave + 0.18, rz - 0.16, rz + 0.16)
        # Gallery vertical posts + vibrant blooming scarlet-and-green Alpine geranium flower boxes!
        for i, bx in enumerate(bent_xs):
            yield 'post', block(bx - 0.13, bx + 0.13, y_deck + 0.22, y_eave, rz - 0.13, rz + 0.13)
            if i < len(bent_xs) - 1:
                xm = 0.5 * (bx + bent_xs[i + 1])
                if sz > 0 and -0.4 < xm < 3.4:
                    continue
                fz = rz + sz * 0.28
                yield 'oakDark', block(xm - 1.45, xm + 1.45, y_deck + 0.92, y_deck + 1.24, fz - 0.18, fz + 0.18)
                yield 'foliage', block(xm - 1.40, xm + 1.40, y_deck + 1.24, y_deck + 1.44, fz - 0.20, fz + 0.20)
                for fx in np.linspace(xm - 1.2, xm + 1.2, 5):
                    yield 'geranium', block(fx - 0.18, fx + 0.18, y_deck + 1.38, y_deck + 1.62, fz - 0.22, fz + 0.22)

    # 3. MEDIEVAL OAK KING-POST ROOF TRUSSES & ICONIC PAINTED TRIANGULAR GABLE PANELS (GIEBELBILDER)!
    for bx in bent_xs:
        # Transverse tie-beam, twin rafters & central king-post
        yield 'stringer', block(bx - 0.13, bx + 0.13, y_eave - 0.08, y_eave + 0.18, bz_center - bhw - 0.15, bz_center + bhw + 0.15)
        yield 'post', block(bx - 0.10, bx + 0.10, y_eave + 0.18, y_ridge - 0.15, bz_center - 0.10, bz_center + 0.10)
        yield 'brace', _beam_between([bx, y_eave + 0.10, bz_center - bhw - 0.25], [bx, y_ridge - 0.08, bz_center], 0.14, 0.16)
        yield 'brace', _beam_between([bx, y_eave + 0.10, bz_center + bhw + 0.25], [bx, y_ridge - 0.08, bz_center], 0.14, 0.16)
        # Signature 17th-century Triangular Painted Wooden Gable Panel (Giebelbild) inset cleanly inside every truss!
        for k in range(4):
            f0, f1 = k / 4.0, (k + 1) / 4.0
            ya = y_eave + 0.20 + (y_ridge - y_eave - 0.45) * f0
            yb = y_eave + 0.20 + (y_ridge - y_eave - 0.45) * f1
            hz = max(0.22, (bhw - 0.25) * (1.0 - f0))
            role = 'paintingCream' if k % 2 == 0 else ('paintingRed' if int(bx) % 2 == 0 else 'paintingGold')
            yield role, block(bx - 0.05, bx + 0.05, ya, yb, bz_center - hz, bz_center + hz)

    # 4. SWEEPING PITCHED TERRACOTTA CLAY-TILE COVERED BRIDGE ROOF (28 BAYS x 8 COURSES x 2 SIDES!)
    n_s = 8
    n_x = 28
    r_hw = bhw + 0.85
    for sz in (-1, 1):
        for j in range(n_s):
            t = (j + _W) / n_s
            zv = bz_center + sz * (r_hw * (1.0 - t) + 0.08 * t)
            yv = (y_eave - 0.35) + (y_ridge + 0.15 - y_eave + 0.35) * t + 0.15 * _V
            for i in range(n_x):
                xa = -22.8 + 45.6 * (i / n_x)
                xb = -22.8 + 45.6 * ((i + 1) / n_x)
                xv = xa + (xb - xa) * _U
                yield ('tile' if (i + j) % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((xv, yv, zv)))
    yield 'tileDark', block(-22.9, 22.9, y_ridge + 0.05, y_ridge + 0.38, bz_center - 0.20, bz_center + 0.20)

    # 5. COVERED JUNCTION LINK-SPUR BRIDGE CONNECTING KAPELLBRUECKE DIRECTLY INTO THE WASSERTURM (x = 0.0..3.0, z = 0..4.2)!
    sx0, sx1 = 0.05, 2.95
    yield 'stringer', block(sx0, sx1, y_deck - 0.10, y_deck + 0.22, bz_center + bhw, 4.25)
    for px in (sx0 + 0.12, sx1 - 0.12):
        yield 'pile', cylinder_y(0.18, -0.35, y_deck, x=px, z=2.15, sections=8)
        yield 'post', block(px - 0.12, px + 0.12, y_deck + 0.22, y_eave, 2.05, 2.25)
        yield 'oakLight', block(px - 0.10, px + 0.10, y_deck + 0.22, y_deck + 1.25, bz_center + bhw, 3.85)
    for sx_r in (-1, 1):
        for j in range(5):
            t = (j + _W) / 5.0
            xv = 1.50 + sx_r * (1.95 * (1.0 - t) + 0.06 * t)
            yv = (y_eave - 0.20) + (y_ridge - 0.45 - y_eave + 0.20) * t + 0.14 * _V
            zv = bz_center + 0.2 + (4.25 - bz_center) * _U
            yield ('tile' if j % 2 == 0 else 'tileDark'), hex_solid(np.column_stack((xv, yv, zv)))


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Lucerne Kapellbruecke & Wasserturm."""
    yield from _reuss_river_and_wasserturm()
    yield from _kapellbruecke_bridge_and_gable_paintings()
