"""Pacific Northwest Haida Ninstints Monumental Red-Cedar Plank Longhouse & Totems (Haida Gwaii).

Iconic Indigenous North American heavy western red-cedar architecture in Y-up metres:
- Coastal pebble beach & tidal inlet backed by cedar-forest earth, with a hauled-up carved
  red-cedar Haida canoe and two flanking mortuary poles along the shorefront
- Excavated two-tier sunken house-pit (dax'a, y = -1.5 .. 0.0 m) lined with split-cedar
  retaining benches around a stone-rimmed central communal hearth
- Colossal 0.9 m-diameter monolithic red-cedar house-posts carrying six 19 m unbroken cedar
  ridge & purlin beams spanning 17 m clear, plus slotted vertical split-cedar plank walls
- Low-pitched broad split-cedar roof weighted by transverse storm-poles, with an elevated
  sliding cedar smoke-hole hatch centered above the hearth
- Monumental 15.6 m carved frontal portal totem pole (gyaa'aang) pierced at its base by an
  oval ceremonial doorway and adorned in Northwest Coast Formline polychromy (black, red, teal),
  outstretched Eagle wings, Killer Whale dorsal fin, and Three Watchmen crowning the summit!
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

HALF_W = 7.60     # 15.2 m wide monumental Haida chief's longhouse!
HALF_L = 8.60     # 17.2 m deep longhouse
EAVE_Y = 3.85
RIDGE_Y = 6.95
PIT_Y = -1.40


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def cylinder_z(radius, z0, z1, x=0.0, y=0.0, sections=16):
    """Horizontal Z-axis solid cylinder (for colossal monolithic red-cedar ridge & purlin beams)."""
    m = trimesh.creation.cylinder(radius=radius, height=z1 - z0, sections=sections)
    m.apply_translation([x, y, 0.5 * (z0 + z1)])
    return m


def haida_beam_cradle_joint():
    """Precision Haida red-cedar house-post concave beam saddle + colossal beam + slotted plank sill.

    Local frame centered on a carved interior house-post (X=0, Z=0); monolithic purlin runs along Z:
    1. housePost  — heavy carved red-cedar post (0.88x0.88 m) with deep octagonal concave U-cradle
                    on top (y=1.10..1.55) receiving the colossal cylindrical beam!
    2. ridgeBeam  — colossal 0.80 m-diameter octagonal red-cedar beam resting flush inside the U-cradle
                    (center y=1.50, z in [-1.8, +1.8])!
    3. plate      — grooved horizontal cedar wall-plate beam running along X (x in [-1.6, 1.6], y=[0.20, 0.52])
                    with continuous bottom dado groove (z=[-0.07, 0.07]) receiving vertical wall planks!
    4. wallPlank (x4) — four vertical split-cedar wall planks tenoned upward into the plate groove!
    5. wedge (x2) — twin cedar locking keys wedging the grooved wall-plate to the house-post cheeks!
    """
    # 1. Carved house-post with deep concave U-saddle beam cradle on top (profile in XY, depth along Z)
    # Saddle inner floor at y=1.10, curved cheeks rising to y=1.50 at x=+/-0.40, outer post width +/-0.52
    post_prof = [
        (-0.52, -0.85), (0.52, -0.85), (0.52, 1.50), (0.40, 1.50),
        (0.35, 1.24), (0.18, 1.10), (-0.18, 1.10), (-0.35, 1.24),
        (-0.40, 1.50), (-0.52, 1.50),
    ]
    yield 'housePost', extrude_profile(post_prof, 0.72)

    # 2. Colossal 0.80m-diameter monolithic octagonal red-cedar purlin beam seated flush at y=1.10..1.90!
    # Octagonal prism profile matching the exact cradle vertices!
    r = 0.40
    ang = np.linspace(pi / 8.0, tau + pi / 8.0, 9)[:-1]
    beam_prof = [(r * cos(a), 1.50 + r * sin(a)) for a in ang]
    yield 'ridgeBeam', extrude_profile(beam_prof, 3.60)

    # 3. Grooved horizontal cedar wall-plate beam along X (seated in front of house-post at z=-0.62)
    # Profile in YZ plane: width z in [-0.18, 0.18], height y in [0.20, 0.54], bottom dado slot z in [-0.06, 0.06], y=[0.20, 0.34]
    plate_prof = [
        (-0.18, 0.20), (-0.06, 0.20), (-0.06, 0.34), (0.06, 0.34),
        (0.06, 0.20), (0.18, 0.20), (0.18, 0.54), (-0.18, 0.54),
    ]
    pl = extrude_profile(plate_prof, 3.20)
    vx, vy, vz = pl.vertices.T
    pl.vertices = np.column_stack((vz, vy, vx - 0.62))
    if pl.volume < 0.0:
        pl.invert()
    yield 'plate', pl

    # 4. Four vertical split-cedar wall planks tenoned cleanly up into the plate dado groove (y=-0.85..0.34)!
    for k, px in enumerate((-1.26, -0.42, 0.42, 1.26)):
        yield ('wallPlank' if k % 2 == 0 else 'wallPlankAlt'), block(
            px - 0.38, px + 0.38, -0.85, 0.34, -0.68, -0.56
        )

    # 5. Twin cedar tie-keys bridging from house-post cheeks into wall-plate (x = +/- 0.46, y = [0.30, 0.46])
    for sx in (-0.46, 0.46):
        yield 'formRed', block(sx - 0.06, sx + 0.06, 0.30, 0.46, -0.64, -0.20)


def _roof_y(abs_x):
    return RIDGE_Y - (RIDGE_Y - EAVE_Y) * (abs_x / HALF_W)


def _coastal_site_pit_and_canoe():
    """Haida Gwaii coastal inlet, pebble beach, stepped sunken dax'a house-pit, hearth & red-cedar canoe."""
    # Coastal Pacific inlet water (-Z shorefront), pebble beach terrace, and mossy cedar forest floor
    yield 'water', block(-24.0, 24.0, -1.65, -1.15, -24.0, -13.2)
    yield 'shore', block(-24.0, 24.0, -1.25, -0.35, -16.5, -9.8)
    # Surrounding ground perimeter leaving the rectangular sunken dax'a house-pit excavated open inside!
    yield 'ground', block(-24.0, -HALF_W + 0.2, -1.65, 0.0, -11.5, 16.0)
    yield 'ground', block(HALF_W - 0.2, 24.0, -1.65, 0.0, -11.5, 16.0)
    yield 'ground', block(-HALF_W, HALF_W, -1.65, 0.0, HALF_L - 0.2, 16.0)
    yield 'ground', block(-HALF_W, HALF_W, -1.65, 0.0, -11.5, -HALF_L + 0.2)

    # Two-tier excavated sunken house-pit (dax'a, upper bench y = -0.70, central pit floor y = -1.40)
    # Upper sleeping-platform bench perimeter (x in [-7.4, 7.4], z in [-8.4, 8.4], cut open at inner [-4.6, 4.6] x [-5.4, 5.4])
    yield 'board', block(-7.4, -4.6, -0.82, -0.66, -8.4, 8.4)
    yield 'board', block( 4.6,  7.4, -0.82, -0.66, -8.4, 8.4)
    yield 'board', block(-4.6,  4.6, -0.82, -0.66,  5.4, 8.4)
    yield 'board', block(-4.6,  4.6, -0.82, -0.66, -8.4, -5.4)
    # Vertical cedar pit retaining planks & inner stepped stairs descending to central floor y = PIT_Y (-1.40)
    yield 'pitPlank', block(-4.72, -4.56, PIT_Y, -0.66, -5.5, 5.5)
    yield 'pitPlank', block( 4.56,  4.72, PIT_Y, -0.66, -5.5, 5.5)
    yield 'pitPlank', block(-4.65,  4.65, PIT_Y, -0.66,  5.36, 5.52)
    yield 'pitPlank', block(-4.65,  4.65, PIT_Y, -0.66, -5.52, -5.36)
    yield 'boardAlt', block(-4.6, 4.6, PIT_Y - 0.16, PIT_Y, -5.4, 5.4)
    # Stone-rimmed central communal hearth (y = PIT_Y .. PIT_Y + 0.36) + glowing cedar-log fire embers!
    yield 'shore', block(-1.45, 1.45, PIT_Y, PIT_Y + 0.34, -1.45, 1.45)
    yield 'ember', block(-1.05, 1.05, PIT_Y + 0.26, PIT_Y + 0.44, -1.05, 1.05)

    # Hauled-up Carved Haida Red-Cedar War Canoe resting on the pebble beach (x = -11.5 .. -2.5, z = -14.2)!
    for k in range(12):
        t0 = -1.0 + 2.0 * k / 12.0
        t1 = -1.0 + 2.0 * (k + 1) / 12.0
        t = t0 + (t1 - t0) * _U
        cx = -9.5 + 4.4 * t
        # Graceful sweeping canoe sheer line rising high at bow & stern!
        w_c = 0.82 * np.sqrt(np.maximum(0.06, 1.0 - 0.94 * (t * t)))
        y_top = -0.05 + 0.95 * (t ** 4)
        yield ('formBlack' if k in (0, 11) else 'canoe'), hex_solid(np.column_stack((
            cx,
            -0.38 + (y_top + 0.38) * _V,
            -14.2 + (2.0 * _W - 1.0) * w_c,
        )))


def _colossal_cedar_frame_and_planks():
    """Colossal 0.9 m red-cedar house-posts, 6 unbroken 19 m beams, split-cedar walls & storm-pole roof."""
    # 1. Six Colossal Carved Interior Main House-Posts (3 front at z=-7.2, 3 rear at z=+7.2)
    # plus 4 monumental outer corner posts!
    beam_xs = (-5.8, -3.2, -0.95, 0.95, 3.2, 5.8)  # 6 colossal longitudinal red-cedar beams!
    for bx in beam_xs:
        by = _roof_y(abs(bx)) - 0.52
        # Massive unbroken 19.6 m cylindrical red-cedar purlin / twin ridge beam!
        rad = 0.44 if abs(bx) < 1.5 else (0.38 if abs(bx) < 4.0 else 0.34)
        yield 'ridgeBeam', cylinder_z(rad, -(HALF_L + 1.25), HALF_L + 1.25, x=bx, y=by, sections=14)
        # Carved interior red-cedar house-posts supporting each colossal beam at front & rear!
        for sz in (-7.2, 7.2):
            yield 'housePost', cylinder_y(rad * 1.12, PIT_Y if abs(bx) < 4.5 else -0.8, by - rad * 0.65,
                                          x=bx, z=sz, sections=14)
            # Formline red-and-black carved collar ring on interior house-posts
            yield 'formRed', cylinder_y(rad * 1.16, by - rad - 0.75, by - rad - 0.35, x=bx, z=sz, sections=14)

    # Heavy Transverse Front & Rear Gable Cross-Tie Beams & Grooved Wall Plates (z = +/- HALF_L)
    for sz in (-HALF_L, HALF_L):
        yield 'plate', block(-HALF_W - 0.4, HALF_W + 0.4, -0.05, 0.32, sz - 0.22, sz + 0.22)
        yield 'plate', block(-HALF_W - 0.4, HALF_W + 0.4, EAVE_Y - 0.38, EAVE_Y, sz - 0.22, sz + 0.22)
    for sx in (-HALF_W, HALF_W):
        yield 'plate', block(sx - 0.22, sx + 0.22, -0.05, 0.32, -HALF_L - 0.3, HALF_L + 0.3)
        yield 'plate', block(sx - 0.22, sx + 0.22, EAVE_Y - 0.38, EAVE_Y, -HALF_L - 0.3, HALF_L + 0.3)

    # 2. Vertical Hand-Split Western Red-Cedar Wall Planks slotted into the ground & eave plates!
    # Side walls (+/- X): 34 broad split-cedar planks per side
    n_side = 34
    for sx in (-1, 1):
        xw = sx * HALF_W
        for k in range(n_side):
            z0 = -HALF_L + k * (2.0 * HALF_L / n_side)
            z1 = z0 + (2.0 * HALF_L / n_side) - 0.025
            yield ('wallPlank' if k % 2 == 0 else 'wallPlankAlt'), block(xw - 0.08, xw + 0.08, 0.20, EAVE_Y - 0.15, z0, z1)

    # Front (-Z) and Rear (+Z) Gable End Split-Cedar Plank Walls (leaving oval doorway open behind frontal totem!)
    n_end = 30
    for sz in (-1, 1):
        zw = sz * HALF_L
        for k in range(n_end):
            x0 = -HALF_W + k * (2.0 * HALF_W / n_end)
            x1 = x0 + (2.0 * HALF_W / n_end) - 0.025
            xm = 0.5 * (x0 + x1)
            y_hi = _roof_y(abs(xm)) - 0.10
            y_lo = 2.35 if (sz < 0 and abs(xm) < 0.85) else 0.20  # Portal doorway opening behind totem!
            yield ('wallPlank' if k % 2 == 0 else 'wallPlankAlt'), block(x0, x1, y_lo, y_hi, zw - 0.08, zw + 0.08)

    # Bold Painted Haida Formline Gable Housefront Crest Mural across Front Facade (-Z, y = 2.6 .. 5.2)!
    for sx in (-1, 1):
        # Twin sweeping stylized Formline Raven/Orca ovoids & U-forms flanking the frontal totem!
        lo_x, hi_x = sorted((sx * 1.45, sx * 6.2))
        yield 'formBlack', block(lo_x, hi_x, 2.75, 4.15, -HALF_L - 0.14, -HALF_L - 0.07)
        lo_r, hi_r = sorted((sx * 1.85, sx * 5.8))
        yield 'formRed', block(lo_r, hi_r, 3.00, 3.90, -HALF_L - 0.17, -HALF_L - 0.13)
        lo_t, hi_t = sorted((sx * 2.55, sx * 5.1))
        yield 'formTeal', block(lo_t, hi_t, 3.22, 3.68, -HALF_L - 0.20, -HALF_L - 0.16)

    # 3. Broad Split-Cedar Overlapping Roof Planks + Heavy Storm-Poles + Elevated Sliding Smoke-Hole Hatch!
    n_x_r = 28
    n_z_r = 54
    hw_roof = HALF_W + 1.15
    for sx in (-1, 1):
        for j in range(n_x_r):
            x0 = j * (hw_roof / n_x_r)
            x1 = (j + 1) * (hw_roof / n_x_r)
            x_v = sx * (x0 + (x1 - x0) * _U)
            y_v = _roof_y(x0 + (x1 - x0) * _U)
            for k in range(n_z_r):
                z0 = -(HALF_L + 1.35) + k * ((2.0 * HALF_L + 2.70) / n_z_r)
                z1 = z0 + (2.0 * HALF_L + 2.70) / n_z_r
                # Leave central smoke-hole opening clear directly above the sunken hearth!
                if x0 < 1.35 and -1.85 < 0.5 * (z0 + z1) < 1.85:
                    continue
                yield ('roofPlank' if (j + k) % 2 == 0 else 'roofDark'), hex_solid(np.column_stack((
                    x_v, y_v + 0.12 * _V, z0 + (z1 - z0) * _W
                )))
        # Heavy longitudinal cedar storm-poles weighting down the split-cedar roof planks against gales!
        for px in (2.2, 4.8, 7.4):
            py = _roof_y(px) + 0.24
            yield 'stormPole', cylinder_z(0.11, -(HALF_L + 1.4), HALF_L + 1.4, x=sx * px, y=py, sections=8)

    # Elevated Sliding Cedar Smoke-Hole Wind-Screen Hatch above the central hearth (y = RIDGE_Y + 0.55)!
    for sx in (-1.45, 1.45):
        for sz in (-1.85, 1.85):
            yield 'housePost', block(sx - 0.09, sx + 0.09, RIDGE_Y - 0.75, RIDGE_Y + 0.85, sz - 0.09, sz + 0.09)
    for sx in (-1, 1):
        yield 'roofPlank', hex_solid(np.column_stack((
            sx * (1.85 * _U),
            RIDGE_Y + 0.92 - 0.55 * _U + 0.12 * _V,
            -2.15 + 4.30 * _W,
        )))


def _carved_totem_and_mortuary_poles():
    """15.6 m Haida frontal portal totem pole (gyaa'aang) with oval doorway + 2 shorefront mortuary poles!"""
    # 1. MONUMENTAL 15.6-METRE CARVED FRONTAL PORTAL TOTEM POLE centered at (x=0, z=-9.35)!
    zt = -(HALF_L + 0.75)
    # Lower portal section (y = 0.0 .. 2.45): twin thick carved cedar jambs framing the iconic OVAL DOORWAY!
    for sx in (-1, 1):
        yield 'totem', block(sx * 0.72 - 0.24, sx * 0.72 + 0.24, 0.0, 2.55, zt - 0.34, zt + 0.34)
        yield 'formBlack', block(sx * 0.72 - 0.26, sx * 0.72 + 0.26, 0.65, 1.85, zt - 0.38, zt - 0.30)
    # Solid carved upper totem shaft rising from y = 2.45 up to y = 14.4 m!
    yield 'totem', cylinder_y(0.64, 2.45, 14.2, x=0.0, z=zt, sections=16)

    # Stacked Carved Mythic Crest Figures in Bold Haida Formline Polychromy!
    crests = (
        (3.2,  'formBlack', 'formRed',  'formTeal'),   # Bear crest above portal
        (5.4,  'formRed',   'formBlack','formTeal'),   # Beaver holding stick
        (7.8,  'formBlack', 'formTeal', 'formRed'),    # Killer Whale (Orca) with tall dorsal fin!
        (10.4, 'formRed',   'formBlack','formTeal'),   # Thunderbird / Eagle with outstretched wings!
        (12.6, 'formTeal',  'formRed',  'formBlack'),  # Raven crest
    )
    for cy, c_main, c_eye, c_acc in crests:
        # Carved projecting brow & ovoid cheeks
        yield c_main, block(-0.74, 0.74, cy - 0.45, cy + 0.72, zt - 0.72, zt + 0.15)
        # Sculpted Formline eyes & beak/snout projecting boldly forward (-Z)
        for sx in (-0.34, 0.34):
            yield c_eye, block(sx - 0.18, sx + 0.18, cy + 0.12, cy + 0.48, zt - 0.80, zt - 0.66)
            yield c_acc, block(sx - 0.09, sx + 0.09, cy + 0.20, cy + 0.40, zt - 0.84, zt - 0.78)
        yield c_acc, block(-0.24, 0.24, cy - 0.32, cy + 0.08, zt - 0.96, zt - 0.66)  # Sculpted beak/snout!

    # Killer Whale projecting carved dorsal fin at y = 8.4 (thrusting forward -Z)
    yield 'formBlack', block(-0.12, 0.12, 7.9, 9.2, zt - 1.35, zt - 0.55)

    # Thunderbird / Eagle Colossal Outstretched Carved Cedar Wings spanning X in [-3.4, +3.4] at y = 10.6!
    for sx in (-1, 1):
        wing = hex_solid(np.column_stack((
            sx * (0.58 + 2.85 * _U),
            10.55 - 0.55 * _U + (0.95 - 0.45 * _U) * _V,
            zt - 0.32 + 0.28 * _W,
        )))
        yield 'formBlack', wing
        # Formline red & teal feather panels along wings
        feather = hex_solid(np.column_stack((
            sx * (0.95 + 2.15 * _U),
            10.70 - 0.45 * _U + (0.45 - 0.20 * _U) * _V,
            zt - 0.37 + 0.08 * _W,
        )))
        yield 'formRed', feather

    # Three Iconic Haida Watchmen (Skil) wearing Tall Woven Potlatch Rings crowning the Totem Summit (y=14.2..15.7)!
    for wx in (-0.42, 0.0, 0.42):
        yield 'totem', cylinder_y(0.18, 14.2, 14.95, x=wx, z=zt, sections=10)
        yield 'formRed', cylinder_y(0.22, 14.95, 15.22, x=wx, z=zt, sections=10)
        yield 'formTeal', cylinder_y(0.15, 15.22, 15.68, x=wx, z=zt, sections=10)

    # 2. Two Flanking Weathered Haida Mortuary Poles along the Shorefront (x = +10.2 & x = -11.2, z = -10.8)!
    for mx, mh in ((10.4, 9.8), (-11.2, 8.6)):
        yield 'totem', cylinder_y(0.46, 0.0, mh, x=mx, z=-10.8, sections=14)
        # Carved horizontal mortuary grave-box coping & overhanging cedar lid capping each pole!
        yield 'formBlack', block(mx - 1.15, mx + 1.15, mh - 1.15, mh, -11.45, -10.15)
        yield 'formRed', block(mx - 0.95, mx + 0.95, mh - 0.95, mh - 0.20, -11.50, -11.42)
        yield 'roofPlank', block(mx - 1.38, mx + 1.38, mh, mh + 0.24, -11.65, -9.95)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Haida Red-Cedar Longhouse."""
    yield from _coastal_site_pit_and_canoe()
    yield from _colossal_cedar_frame_and_planks()
    yield from _carved_totem_and_mortuary_poles()
