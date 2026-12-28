"""Strasbourg Maison Kammerzell 5-Story Jettying Renaissance Half-Timbered Guildhouse (Alsace, 1427-1589).

Celebrated European Renaissance timber-framing (colombage) masterwork in Y-up metres:
- Pink Vosges sandstone ground-story merchant arcade (1427) with round arches & recessed bays
- Three progressively overhanging jettying oak stories (encorbellements, +0.35 m per floor) borne on
  carved oak corbel brackets with wrap-around leaded bullseye ribbon windows & Alsatian X/diamond bracing
- Projecting 3-story corner octagonal bay oriel (Erker) crowned by a steep patinated copper spire
- Towering 3-tier steep terracotta Biberschwanz clay-tile gable roof (24.5 m high) with shuttered attic
  loading hatches, side dormers & projecting rooftop wine-cask hoist-pulley beam (poutre de levage)
- Full interior beam-and-joist guild-hall decks, oak columns & 3-level queen-post medieval attic loft!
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


def alsatian_jetty_dragon_beam_joint():
    """Precision Alsatian Renaissance overhanging jetty (encorbellement), carved corbel, joist & bressummer!

    Strictly disjoint interlocking solids:
    - Lower oak wall post (post, y=0.0..1.98) with central top tenon (y=1.70..1.98)
    - Lower longitudinal oak wall-plate beam along X (plate, y=1.70..2.06) mortised over post tenon
    - Curved carved oak jetty corbel bracket (corbel) supporting the overhanging floor joist along -Z!
    - Cantilevered oak floor joist (joist) along Z (z=-1.15..1.05, y=2.06..2.36) cogged cleanly across the wall-plate
      and projecting +0.85m outward toward -Z!
    - Overhanging upper-story oak bressummer sill beam along X (bressummer, z=[-0.98, -0.66], y=[2.36, 2.66])
      carrying the jettied upper oak story post (upper_post, y=[2.66, 3.65]) & Alsatian diagonal brace!
    """
    # 1. Lower oak wall post (x=[-0.16, 0.16], z=[-0.16, 0.16], y=[0.0, 1.98]) with tenon y=[1.70, 1.98]
    post_prof = [
        (-0.16, 0.00), (0.16, 0.00), (0.16, 1.70), (0.08, 1.70),
        (0.08, 1.98), (-0.08, 1.98), (-0.08, 1.70), (-0.16, 1.70),
    ]
    yield 'post', extrude_profile(post_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.16])
        yield 'post', block(-0.16, 0.16, 0.00, 1.70, z0, z1)

    # 2. Lower longitudinal wall-plate beam along X (y=[1.70, 2.06], z=[-0.16, 0.16]) notched over post tenon!
    pl_prof = [
        (-1.25, 1.70), (-0.08, 1.70), (-0.08, 1.98), (0.08, 1.98),
        (0.08, 1.70), (1.25, 1.70), (1.25, 2.06), (-1.25, 2.06),
    ]
    yield 'plate', extrude_profile(pl_prof, 0.16)
    for sz in (-1, 1):
        z0, z1 = sorted([sz * 0.08, sz * 0.16])
        yield 'plate', block(-1.25, 1.25, 1.70, 2.06, z0, z1)

    # 3. Sculpted Renaissance oak jetty corbel bracket under the overhanging joist (z=[-0.92, -0.16], y=[1.15, 2.06])
    cor_prof = [
        (-0.16, 1.15), (-0.16, 2.06), (-0.92, 2.06), (-0.92, 1.88),
        (-0.66, 1.74), (-0.42, 1.48), (-0.30, 1.15),
    ]
    cor = extrude_profile(cor_prof, 0.18)
    vx, vy, vz = cor.vertices.T
    cor.vertices = np.column_stack((-vz, vy, vx))
    yield 'corbel', cor

    # 4. Cantilevered oak floor joist projecting outward along -Z (z=[-1.06, 1.05], y=[2.06, 2.36])!
    # Notched on top at z=[-0.98, -0.66] for the overhanging bressummer sill!
    joist_prof = [
        (-1.06, 2.06), (1.05, 2.06), (1.05, 2.36), (-0.66, 2.36),
        (-0.66, 2.30), (-0.98, 2.30), (-0.98, 2.36), (-1.06, 2.36),
    ]
    jt = extrude_profile(joist_prof, 0.20)
    vx, vy, vz = jt.vertices.T
    jt.vertices = np.column_stack((-vz, vy, vx))
    yield 'joist', jt

    # 5. Overhanging upper-story oak bressummer sill beam along X seated cleanly at z=[-0.98, -0.66], y=[2.30, 2.66]!
    yield 'bressummer', block(-1.25, 1.25, 2.30, 2.66, -0.98, -0.66)

    # 6. Jettied upper-story oak corner post rising from bressummer (y=[2.66, 3.65]) & Alsatian diagonal brace!
    yield 'upper_post', block(-0.14, 0.14, 2.66, 3.65, -0.96, -0.68)
    yield 'brace', _beam_between([0.14, 2.72, -0.82], [0.95, 3.55, -0.82], 0.14, 0.14)


def _sandstone_ground_arcade():
    """Pink Vosges sandstone ground-story arcade (1427) with round arches, tavern interior & cobblestone plaza."""
    # Strasbourg Cathedral cobblestone plaza
    yield 'ground', block(-12.5, 12.5, -0.35, 0.0, -14.5, 14.5)
    hw, hd = 4.85, 6.65
    y0, y1 = 0.0, 4.15
    # Sandstone plinth & dark slate tavern interior floor
    yield 'sandstoneDark', block(-hw - 0.15, hw + 0.15, 0.0, 0.35, -hd - 0.15, hd + 0.15)
    yield 'oakDark', block(-hw + 0.35, hw - 0.35, 0.35, 0.45, -hd + 0.35, hd - 0.35)

    # Front (-Z) 3-bay pink sandstone merchant arcade + Rear (+Z) solid sandstone wall!
    front_xs = np.linspace(-hw, hw, 4)
    for x in front_xs:
        yield 'sandstone', block(x - 0.42, x + 0.42, 0.35, y1, -hd - 0.15, -hd + 0.45)
    for i in range(3):
        xm = 0.5 * (front_xs[i] + front_xs[i + 1])
        ahw = 0.5 * (front_xs[i + 1] - front_xs[i]) - 0.38
        # Semicircular Vosges sandstone arcade arch ring!
        for j in range(6):
            a0 = pi * j / 6.0
            a1 = pi * (j + 1) / 6.0
            p0 = [xm + ahw * cos(a0), 2.55 + 1.05 * sin(a0), -hd + 0.15]
            p1 = [xm + ahw * cos(a1), 2.55 + 1.05 * sin(a1), -hd + 0.15]
            yield 'sandstoneDark', _beam_between(p0, p1, 0.58, 0.32)
        # Sandstone spandrel lintel above arches & recessed leaded tavern window/door behind arcade!
        yield 'sandstone', block(xm - ahw - 0.40, xm + ahw + 0.40, 3.55, y1, -hd - 0.15, -hd + 0.45)
        yield 'glass', block(xm - ahw + 0.10, xm + ahw - 0.10, 1.15 if i != 1 else 0.45, 3.15, -hd + 0.32, -hd + 0.44)
        if i != 1:
            yield 'sandstoneDark', block(xm - ahw - 0.05, xm + ahw + 0.05, 0.35, 1.15, -hd + 0.25, -hd + 0.48)

    # Left (-X) & Right (+X) 4-bay pink sandstone ground arcades!
    side_zs = np.linspace(-hd, hd, 5)
    for sx in (-1, 1):
        wx = sx * hw
        for z in side_zs:
            yield 'sandstone', block(wx - 0.38, wx + 0.38, 0.35, y1, z - 0.40, z + 0.40)
        for i in range(4):
            zm = 0.5 * (side_zs[i] + side_zs[i + 1])
            ahz = 0.5 * (side_zs[i + 1] - side_zs[i]) - 0.38
            for j in range(6):
                a0 = pi * j / 6.0
                a1 = pi * (j + 1) / 6.0
                p0 = [wx, 2.55 + 1.05 * sin(a0), zm + ahz * cos(a0)]
                p1 = [wx, 2.55 + 1.05 * sin(a1), zm + ahz * cos(a1)]
                yield 'sandstoneDark', _beam_between(p0, p1, 0.56, 0.30)
            yield 'sandstone', block(wx - 0.38, wx + 0.38, 3.55, y1, zm - ahz - 0.40, zm + ahz + 0.40)
            yield 'sandstoneDark', block(wx - 0.25, wx + 0.25, 0.35, 1.20, zm - ahz, zm + ahz)
            yield 'glass', block(wx - 0.10, wx + 0.10, 1.20, 3.10, zm - ahz + 0.08, zm + ahz - 0.08)

    # Solid pink sandstone rear wall (+Z) + molded sandstone string-course cornice!
    yield 'sandstone', block(-hw, hw, 0.35, y1, hd - 0.40, hd + 0.15)
    yield 'sandstoneDark', block(-hw - 0.25, hw + 0.25, y1 - 0.20, y1 + 0.08, -hd - 0.25, hd + 0.25)

    # Interior ground-story carved oak guild-hall columns & heavy ceiling joists!
    for cx in (-1.65, 1.65):
        for cz in (-2.4, 2.4):
            yield 'post', block(cx - 0.20, cx + 0.20, 0.45, y1, cz - 0.20, cz + 0.20)
            yield 'corbel', block(cx - 0.42, cx + 0.42, y1 - 0.42, y1, cz - 0.22, cz + 0.22)
    for cz in side_zs:
        yield 'joist', block(-hw - 0.25, hw + 0.25, y1 - 0.18, y1 + 0.14, cz - 0.14, cz + 0.14)


def _jettied_colombage_stories_and_oriel():
    """Three progressively overhanging Renaissance oak colombage stories (y=4.15..13.9m) + corner copper Erker!"""
    # Story definitions: (y0, y1, hw, hd) — EACH story jetties boldly +0.36m outward on ALL 4 sides!
    stories = (
        (4.15,  7.40, 5.20, 7.00),   # Story 2 (1st jetty!)
        (7.40, 10.65, 5.56, 7.36),   # Story 3 (2nd jetty!)
        (10.65, 13.85, 5.92, 7.72),  # Story 4 (3rd jetty!)
    )
    for s_i, (y0, y1, hw, hd) in enumerate(stories):
        prev_hw = hw - 0.36
        prev_hd = hd - 0.36
        # 1. Floor deck, interior heavy oak beam grid & carved overhanging jetty corbels around all 4 sides!
        yield 'joist', block(-hw + 0.15, hw - 0.15, y0, y0 + 0.22, -hd + 0.15, hd - 0.15)
        for jz in np.linspace(-hd + 0.4, hd - 0.4, 9):
            yield 'joist', block(-hw - 0.08, hw + 0.08, y0 - 0.16, y0 + 0.12, jz - 0.11, jz + 0.11)
        # Carved dark-oak jetty corbel brackets under every floor overhang!
        for cx in np.linspace(-prev_hw + 0.2, prev_hw - 0.2, 6):
            for sz in (-1, 1):
                z0, z1 = sorted([sz * prev_hd, sz * (hd + 0.05)])
                yield 'corbel', block(cx - 0.11, cx + 0.11, y0 - 0.52, y0 + 0.04, z0, z1)
        for cz in np.linspace(-prev_hd + 0.2, prev_hd - 0.2, 8):
            for sx in (-1, 1):
                x0, x1 = sorted([sx * prev_hw, sx * (hw + 0.05)])
                yield 'corbel', block(x0, x1, y0 - 0.52, y0 + 0.04, cz - 0.11, cz + 0.11)

        # Interior oak guild-hall columns supporting the upper floor beams!
        for cx in (-1.65, 1.65):
            for cz in (-2.4, 2.4):
                yield 'post', block(cx - 0.18, cx + 0.18, y0 + 0.22, y1, cz - 0.18, cz + 0.18)

        # Continuous carved dark-oak bressummer sill & top wall-plate beams wrapping around all 4 facades!
        for sz in (-1, 1):
            yield 'bressummer', block(-hw - 0.14, hw + 0.14, y0 + 0.04, y0 + 0.38, sz * hd - 0.18, sz * hd + 0.18)
            yield 'plate', block(-hw - 0.14, hw + 0.14, y1 - 0.30, y1 + 0.04, sz * hd - 0.18, sz * hd + 0.18)
        for sx in (-1, 1):
            yield 'bressummer', block(sx * hw - 0.18, sx * hw + 0.18, y0 + 0.04, y0 + 0.38, -hd - 0.14, hd + 0.14)
            yield 'plate', block(sx * hw - 0.18, sx * hw + 0.18, y1 - 0.30, y1 + 0.04, -hd - 0.14, hd + 0.14)

        # 2. ICONIC DENSE ALSATIAN HALF-TIMBERED (COLOMBAGE) WALLS WITH CONTINUOUS RIBBON WINDOWS & X-BRACES!
        y_sill = y0 + 1.28
        y_head = y1 - 0.30
        # Front (-Z) & Back (+Z) facades (6 bays wide!)
        f_xs = np.linspace(-hw, hw, 7)
        for sz in (-1, 1):
            wz = sz * hd
            yield 'bressummer', block(-hw, hw, y_sill - 0.10, y_sill + 0.10, wz - 0.16, wz + 0.16)
            for i in range(6):
                xa, xb = f_xs[i], f_xs[i + 1]
                # Lower warm ochre-cream plaster apron + Alsatian St. Andrew's X-brace & diamond framing!
                yield 'plaster', block(xa + 0.10, xb - 0.10, y0 + 0.38, y_sill - 0.10, wz - 0.08, wz + 0.08)
                yield 'brace', _beam_between([xa + 0.12, y0 + 0.40, wz + sz * 0.06], [xb - 0.12, y_sill - 0.12, wz + sz * 0.06], 0.11, 0.11)
                yield 'brace', _beam_between([xb - 0.12, y0 + 0.40, wz + sz * 0.06], [xa + 0.12, y_sill - 0.12, wz + sz * 0.06], 0.11, 0.11)
                # Continuous signature Kammerzell leaded bullseye casement ribbon window!
                yield 'glass', block(xa + 0.12, xb - 0.12, y_sill + 0.10, y_head, wz - 0.06, wz + 0.06)
                xm = 0.5 * (xa + xb)
                yield 'upper_post', block(xm - 0.06, xm + 0.06, y_sill + 0.10, y_head, wz - 0.11, wz + 0.11)
                ym = 0.5 * (y_sill + 0.10 + y_head)
                yield 'upper_post', block(xa + 0.10, xb - 0.10, ym - 0.05, ym + 0.05, wz - 0.10, wz + 0.10)
            for x in f_xs:
                yield 'upper_post', block(x - 0.13, x + 0.13, y0 + 0.38, y_head, wz - 0.16, wz + 0.16)

        # Left (-X) & Right (+X) facades (8 bays long!)
        s_zs = np.linspace(-hd, hd, 9)
        for sx in (-1, 1):
            wx = sx * hw
            yield 'bressummer', block(wx - 0.16, wx + 0.16, y_sill - 0.10, y_sill + 0.10, -hd, hd)
            for i in range(8):
                za, zb = s_zs[i], s_zs[i + 1]
                yield 'plaster', block(wx - 0.08, wx + 0.08, y0 + 0.38, y_sill - 0.10, za + 0.10, zb - 0.10)
                yield 'brace', _beam_between([wx + sx * 0.06, y0 + 0.40, za + 0.12], [wx + sx * 0.06, y_sill - 0.12, zb - 0.12], 0.11, 0.11)
                yield 'brace', _beam_between([wx + sx * 0.06, y0 + 0.40, zb - 0.12], [wx + sx * 0.06, y_sill - 0.12, za + 0.12], 0.11, 0.11)
                yield 'glass', block(wx - 0.06, wx + 0.06, y_sill + 0.10, y_head, za + 0.12, zb - 0.12)
                zm = 0.5 * (za + zb)
                yield 'upper_post', block(wx - 0.11, wx + 0.11, y_sill + 0.10, y_head, zm - 0.06, zm + 0.06)
            for z in s_zs:
                yield 'upper_post', block(wx - 0.16, wx + 0.16, y0 + 0.38, y_head, z - 0.13, z + 0.13)

    # 3. SIGNATURE CORNER OCTAGONAL ORIEL TURRET (ERKER) AT FRONT-LEFT CORNER (-5.85, -7.65) WITH COPPER SPIRE!
    ox, oz = -5.75, -7.55
    # Stepped carved stone-and-oak corbel base supporting the cantilevered corner turret (y = 3.8..13.8 m)
    yield 'sandstoneDark', cylinder_y(0.75, 3.65, 4.35, x=ox, z=oz, sections=8)
    for y_st in (4.35, 7.45, 10.65):
        yield 'bressummer', cylinder_y(1.22, y_st, y_st + 0.32, x=ox, z=oz, sections=8)
        yield 'plaster', cylinder_y(1.12, y_st + 0.32, y_st + 1.25, x=ox, z=oz, sections=8)
        yield 'glass', cylinder_y(1.08, y_st + 1.25, y_st + 2.85, x=ox, z=oz, sections=8)
        for k in range(8):
            ang = 2.0 * pi * k / 8.0
            yield 'upper_post', cylinder_y(0.11, y_st + 0.30, y_st + 3.12, x=ox + 1.12 * cos(ang), z=oz + 1.12 * sin(ang), sections=6)
    # Steep patinated verdigris-copper octagonal turret spire (y = 13.8 .. 17.8 m)!
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        ya, yb = 13.75 + 3.85 * t0, 13.75 + 3.85 * t1
        r0 = max(0.12, 1.38 * (1.0 - 0.90 * t0))
        r1 = max(0.10, 1.38 * (1.0 - 0.90 * t1))
        for k in range(8):
            a0, a1 = 2.0 * pi * k / 8.0, 2.0 * pi * (k + 1) / 8.0
            ang = a0 + (a1 - a0) * _U
            rv = (r0 + (r1 - r0) * _W) * (0.85 + 0.15 * _V)
            yv = ya + (yb - ya) * _W
            yield ('copper' if j % 2 == 0 else 'copperDark'), hex_solid(np.column_stack((ox + rv * np.cos(ang), yv, oz + rv * np.sin(ang))))
    yield 'gold', cylinder_y(0.08, 17.55, 18.65, x=ox, z=oz, sections=8)


def _steep_attic_gable_hoist_and_roof():
    """Towering 3-tier steep terracotta Biberschwanz clay-tile gable roof (y=13.8..24.4m), dormers & hoist beam!"""
    y_eave = 13.85
    y_ridge = 24.35
    hw_base = 6.05
    hd_base = 7.75

    def _gable_hw(y):
        t = np.clip((y - y_eave) / (y_ridge - y_eave), 0.0, 1.0)
        return max(0.32, hw_base * (1.0 - t))

    # 1. THREE STACKED MEDIEVAL ATTIC TIMBER FLOORS & QUEEN-POST ROOF TRUSSES (y = 13.85, 17.05, 20.15 m)!
    attic_ys = (13.85, 17.05, 20.15)
    for ay in attic_ys:
        aw = max(1.1, _gable_hw(ay) - 0.35)
        yield 'joist', block(-aw, aw, ay, ay + 0.20, -hd_base + 0.15, hd_base - 0.15)
    truss_zs = np.linspace(-7.4, 7.4, 8)
    for tz in truss_zs:
        for sx in (-1, 1):
            yield 'joist', _beam_between([sx * (hw_base - 0.15), y_eave + 0.10, tz], [0.0, y_ridge - 0.15, tz], 0.18, 0.22)
        # Queen-posts & collar beams across 1st and 2nd attic lofts!
        for qx in (-2.45, 2.45):
            yield 'post', block(qx - 0.12, qx + 0.12, 14.05, 17.15, tz - 0.12, tz + 0.12)
        for qx in (-1.25, 1.25):
            yield 'post', block(qx - 0.11, qx + 0.11, 17.25, 20.25, tz - 0.11, tz + 0.11)
        yield 'brace', _beam_between([-2.45, 14.2, tz], [-1.25, 17.05, tz], 0.12, 0.12)
        yield 'brace', _beam_between([ 2.45, 14.2, tz], [ 1.25, 17.05, tz], 0.12, 0.12)
    # Longitudinal purlins & summit ridge beam
    yield 'plate', block(-0.18, 0.18, y_ridge - 0.35, y_ridge - 0.05, -hd_base - 0.45, hd_base + 0.45)

    # 2. ICONIC 3-TIER JETTYING HALF-TIMBERED FRONT & REAR ATTIC GABLES + SHUTTERED HOIST HATCHES!
    for sz in (-1, 1):
        for lvl, (ya, yb, z_off) in enumerate(((13.85, 17.05, 0.25), (17.05, 20.15, 0.50), (20.15, 24.05, 0.72))):
            gz = sz * (hd_base + z_off)
            hw_a = _gable_hw(ya)
            # Horizontal jettied bressummer cornice beam at each attic gable tier!
            yield 'bressummer', block(-hw_a - 0.15, hw_a + 0.15, ya - 0.16, ya + 0.16, gz - 0.18, gz + 0.18)
            for k in range(5):
                yk0 = ya + (yb - ya) * (k / 5.0)
                yk1 = ya + (yb - ya) * ((k + 1) / 5.0)
                hw_k = max(0.32, _gable_hw(yk1))
                yield 'plaster', block(-hw_k, hw_k, yk0, yk1, gz - 0.10, gz + 0.10)
            # Bold vertical oak half-timber studs & central shuttered merchant loading hatch on front gable!
            n_st = max(2, 6 - lvl * 2)
            for sx_p in np.linspace(-hw_a + 0.35, hw_a - 0.35, n_st):
                y_top_s = min(yb, y_eave + (y_ridge - y_eave) * (1.0 - abs(sx_p) / hw_base))
                if y_top_s > ya + 0.45:
                    yield 'upper_post', block(sx_p - 0.11, sx_p + 0.11, ya + 0.14, y_top_s, gz - 0.15, gz + 0.15)
            # Shuttered red-painted attic goods-loading hatch on Front (-Z) tiers 0 & 1!
            if sz < 0 and lvl < 2:
                yield 'oakDark', block(-0.85, 0.85, ya + 0.30, yb - 0.35, gz - 0.18, gz + 0.14)
                yield 'tile', block(-0.75, -0.05, ya + 0.38, yb - 0.42, gz - 0.22, gz - 0.14)
                yield 'tile', block( 0.05,  0.75, ya + 0.38, yb - 0.42, gz - 0.22, gz - 0.14)

    # 3. PROJECTING ROOFTOP HOIST-PULLEY CRANE BEAM (POUTRE DE LEVAGE) & WHEEL AT FRONT GABLE APEX!
    # Juts 2.15m proudly out from front gable peak (z = -7.8 .. -10.45, y = 23.45 m) with iron/wood hoist wheel!
    yield 'bressummer', block(-0.16, 0.16, 23.25, 23.62, -10.55, -7.20)
    yield 'brace', _beam_between([0.0, 21.85, -8.45], [0.0, 23.35, -9.85], 0.16, 0.18)
    # Hoist pulley wheel & hanging rope block underneath the cantilevered beam tip!
    wh = trimesh.creation.cylinder(radius=0.38, height=0.14, sections=12)
    wh.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
    wh.apply_translation([0.0, 22.85, -10.05])
    yield 'gold', wh
    yield 'oakDark', block(-0.04, 0.04, 19.65, 22.65, -10.09, -10.01)

    # 4. STEEP 62-DEGREE TERRACOTTA ALSATIAN BEAVER-TAIL CLAY-TILE ROOF (BIBERSCHWANZ, 16 x 24 x 2 SIDES!)
    n_s = 16
    n_l = 24
    hw_roof = hw_base + 0.72
    hd_roof = hd_base + 0.92
    for sx in (-1, 1):
        for j in range(n_s):
            t = (j + _W) / n_s
            xv = sx * (hw_roof * (1.0 - t) + 0.12 * t)
            yv = (y_eave - 0.45) + (y_ridge + 0.45 - y_eave + 0.45) * t + 0.16 * _V
            role = 'tile' if j % 2 == 0 else 'tileDark'
            for i in range(n_l):
                za = -hd_roof + (2.0 * hd_roof) * (i / n_l)
                zb = -hd_roof + (2.0 * hd_roof) * ((i + 1) / n_l)
                zv = za + (zb - za) * _U
                yield role, hex_solid(np.column_stack((xv, yv, zv)))
        # Two crisp Alsatian half-timbered roof dormers per roof flank!
        for dz in (-3.2, 3.2):
            dx_front = sx * 4.45
            dx_back = sx * 2.10
            x0, x1 = sorted([dx_front, dx_back])
            yield 'plaster', block(x0, x1, 16.5, 18.6, dz - 0.95, dz + 0.95)
            yield 'glass', block(dx_front - 0.08, dx_front + 0.08, 16.9, 18.3, dz - 0.65, dz + 0.65)
            yield 'tileDark', block(x0 - 0.15, x1 + 0.15, 18.55, 19.15, dz - 1.15, dz + 1.15)
    # Terracotta ridge cap & decorative gilded finial crest!
    yield 'tileDark', block(-0.26, 0.26, y_ridge + 0.25, y_ridge + 0.68, -hd_roof - 0.10, hd_roof + 0.10)
    yield 'gold', cylinder_y(0.10, y_ridge + 0.65, y_ridge + 1.85, x=0.0, z=-hd_roof + 0.2, sections=8)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Strasbourg Maison Kammerzell."""
    yield from _sandstone_ground_arcade()
    yield from _jettied_colombage_stories_and_oriel()
    yield from _steep_attic_gable_hoist_and_roof()
