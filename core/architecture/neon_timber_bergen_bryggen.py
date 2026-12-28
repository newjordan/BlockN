"""Norway Bergen Bryggen Hanseatic Wharf Timber Warehouse Row (UNESCO, 14th-18th c.) — Nordic Maritime Masterwork.

Iconic UNESCO polychrome Nordic pine merchant wharf complex (36 m harbourfront x 24 m x 17 m) in Y-up metres:
- Five tightly packed, rhythmically stepped 3-story Hanseatic gable warehouses painted in signature
  Bergen ochre, Venetian crimson, mustard-gold, ivory-cream & weathered pine-tar over a piled fjord quay
- Narrow timber-planked medieval merchant alleyways (passasjer) with overhead wooden connecting galleries
- Cantilevered cargo hoist crane beams (heisbjelker) & wooden pulley wheels jutting from every gable apex
- Interior heavy-timber post-and-log storage halls, multi-story loading hatches & medieval truss lofts!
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


def hanseatic_hoist_gable_joint():
    """Precision Hanseatic Bryggen pine warehouse corner post, wall-plate, tie-beam, cantilevered hoist beam & pulley!

    Strictly disjoint interlocking solids:
    - Heavy squared Nordic pine gable corner post (post, y=0.0..2.12) with top stepped tenon (y=1.84..2.12)
    - Longitudinal eaves wall-plate along Z (plate, z=[-1.35, 1.35], y=[1.84, 2.20]) mortised over post tenon!
    - Transverse loft tie-beam along X (tie_beam, x=[-1.25, 1.25], y=[2.14, 2.48], z=[-0.12, 0.12]) cogged onto plate!
    - Cantilevered Hanseatic cargo hoist-crane beam (hoist_beam) projecting boldly outward along -Z (z=[-1.35, 0.95], y=[2.48, 2.78])!
    - Angled hoist knee-brace (brace) & grooved wooden cargo pulley wheel (pulley) suspended cleanly at z=-1.10!
    """
    # 1. Heavy pine gable post with top rectangular tenon (y=1.84..2.12)!
    yield 'post', block(-0.16, 0.16, 0.00, 1.84, -0.16, 0.16)
    yield 'post', block(-0.08, 0.08, 1.84, 2.12, -0.08, 0.08)

    # 2. Longitudinal eaves wall-plate along Z notched over post tenon & top-cogged for tie-beam!
    pl_prof = [
        (-1.35, 1.84), (-0.08, 1.84), (-0.08, 2.12), (0.08, 2.12),
        (0.08, 1.84), (1.35, 1.84), (1.35, 2.20), (0.12, 2.20),
        (0.12, 2.14), (-0.12, 2.14), (-0.12, 2.20), (-1.35, 2.20),
    ]
    pl = extrude_profile(pl_prof, 0.16)
    vx, vy, vz = pl.vertices.T
    pl.vertices = np.column_stack((-vz, vy, vx))
    yield 'plate', pl
    for sx in (-1, 1):
        x0, x1 = sorted([sx * 0.08, sx * 0.18])
        yield 'plate', block(x0, x1, 1.84, 2.20, -1.35, -0.12)
        yield 'plate', block(x0, x1, 1.84, 2.20, 0.12, 1.35)
        yield 'plate', block(x0, x1, 1.84, 2.14, -0.12, 0.12)

    # 3. Transverse loft tie-beam cogged cleanly into wall-plate (y=[2.14, 2.48], z=[-0.12, 0.12])!
    yield 'tie_beam', block(-1.25, 1.25, 2.14, 2.48, -0.12, 0.12)

    # 4. Cantilevered Hanseatic cargo hoist-crane beam projecting outward along -Z (y=[2.48, 2.78])!
    yield 'hoist_beam', block(-0.12, 0.12, 2.48, 2.78, -1.35, 0.95)

    # 5. Diagonal hoist support knee-brace & grooved wooden pulley wheel hanging at (0.0, 2.24, -1.08)!
    yield 'brace', _beam_between([0.0, 1.65, -0.18], [0.0, 2.46, -0.82], 0.14, 0.14)
    wh = trimesh.creation.cylinder(radius=0.22, height=0.14, sections=12)
    wh.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
    wh.apply_translation([0.0, 2.24, -1.08])
    yield 'pulley', wh


def _hanseatic_warehouse(cx, half_w, z_front, z_back, y_eave, y_ridge, wall_role, roof_role):
    """Build one complete 3-story Hanseatic Bryggen wooden merchant warehouse with cargo hoist & interior decks!"""
    y0 = 1.65
    # 1. INTERIOR MULTI-STORY HEAVY-TIMBER POST-AND-BEAM STORAGE FLOORS & TRUSS LOFT!
    story_ys = (y0, y0 + 2.95, y0 + 5.90, y_eave)
    bay_zs = np.linspace(z_front + 0.35, z_back - 0.35, 6)
    for lvl, sy in enumerate(story_ys):
        if lvl > 0:
            yield 'timberFloor', block(cx - half_w + 0.15, cx + half_w - 0.15, sy - 0.18, sy, z_front + 0.2, z_back - 0.2)
    for bz in bay_zs:
        for sx in (-1, 1):
            px = cx + sx * (half_w - 0.20)
            yield 'post', block(px - 0.14, px + 0.14, y0, y_eave, bz - 0.14, bz + 0.14)
        # Central interior heavy pine warehouse stanchion + transverse floor girders!
        yield 'post', block(cx - 0.14, cx + 0.14, y0, y_eave, bz - 0.14, bz + 0.14)
        yield 'tie_beam', block(cx - half_w, cx + half_w, y_eave - 0.22, y_eave + 0.08, bz - 0.14, bz + 0.14)
        # Steep medieval loft rafters & collar tie-beam!
        yield 'plate', _beam_between([cx - half_w, y_eave, bz], [cx, y_ridge - 0.12, bz], 0.14, 0.18)
        yield 'plate', _beam_between([cx + half_w, y_eave, bz], [cx, y_ridge - 0.12, bz], 0.14, 0.18)
        yield 'tie_beam', block(cx - half_w * 0.52, cx + half_w * 0.52, y_eave + 2.15, y_eave + 2.38, bz - 0.11, bz + 0.11)

    # 2. PAINTED VERTICAL BOARD-AND-BATTEN FACADES, MULTI-PANE WINDOWS & SHUTTERED LOADING HATCHES!
    # Left & Right side walls (forming narrow dramatic Bergen alleys between adjacent warehouses!)
    for sx in (-1, 1):
        wx = cx + sx * half_w
        yield wall_role, block(wx - 0.12, wx + 0.12, y0, y_eave, z_front, z_back)
    # Rear wall (+Z)
    yield wall_role, block(cx - half_w, cx + half_w, y0, y_eave, z_back - 0.12, z_back + 0.12)
    # Iconic Front Harbourfront Gable Facade (-Z = z_front) with crisp white window trims & cargo hatches!
    yield wall_role, block(cx - half_w, cx + half_w, y0, y_eave, z_front - 0.14, z_front + 0.12)
    for lvl, wy in enumerate((y0 + 1.15, y0 + 4.10, y0 + 7.05)):
        if wy + 1.25 > y_eave:
            continue
        for ox in (-half_w * 0.52, 0.0, half_w * 0.52):
            if lvl == 0 and abs(ox) < 0.1:
                # Wide double-leaf ground merchant warehouse door!
                yield 'timberDark', block(cx - 0.78, cx + 0.78, y0, y0 + 2.45, z_front - 0.22, z_front + 0.06)
                yield 'trimWhite', block(cx - 0.88, cx + 0.88, y0 + 2.40, y0 + 2.58, z_front - 0.26, z_front - 0.12)
            elif lvl >= 1 and abs(ox) < 0.1:
                # Shuttered vertical wooden cargo-loading hatch aligned directly below the roof hoist!
                yield 'timberDark', block(cx - 0.58, cx + 0.58, wy - 0.25, wy + 1.35, z_front - 0.20, z_front + 0.04)
                yield 'trimWhite', block(cx - 0.66, cx + 0.66, wy - 0.32, wy - 0.22, z_front - 0.24, z_front - 0.10)
            else:
                # Crisp white-framed Nordic multi-pane merchant office window!
                yield 'glass', block(cx + ox - 0.45, cx + ox + 0.45, wy, wy + 1.15, z_front - 0.18, z_front + 0.02)
                yield 'trimWhite', block(cx + ox - 0.54, cx + ox + 0.54, wy - 0.08, wy + 0.04, z_front - 0.22, z_front - 0.10)
                yield 'trimWhite', block(cx + ox - 0.54, cx + ox + 0.54, wy + 1.12, wy + 1.24, z_front - 0.22, z_front - 0.10)

    # Triangular Front & Rear Painted Wood Gables + Projecting Hanseatic Cargo Hoist-Crane Beam (Heisbjelke)!
    for sz_g, gz in ((-1, z_front), (1, z_back)):
        for k in range(7):
            f0, f1 = k / 7.0, (k + 1) / 7.0
            ya, yb = y_eave + (y_ridge - y_eave) * f0, y_eave + (y_ridge - y_eave) * f1
            ghw = max(0.28, half_w * (1.0 - f0))
            yield wall_role, block(cx - ghw, cx + ghw, ya, yb, gz - 0.14, gz + 0.14)
        # Crisp white painted bargeboard verge trim framing the tall pointed Nordic gable!
        for sx in (-1, 1):
            yield 'trimWhite', _beam_between([cx + sx * (half_w + 0.25), y_eave - 0.25, gz + sz_g * 0.22], [cx, y_ridge + 0.28, gz + sz_g * 0.22], 0.22, 0.26)
    # Upper attic cargo hatch + projecting cantilevered hoist beam & pulley wheel at front gable peak!
    yield 'timberDark', block(cx - 0.52, cx + 0.52, y_eave + 0.65, y_eave + 2.35, z_front - 0.22, z_front + 0.04)
    yield 'hoist_beam', block(cx - 0.12, cx + 0.12, y_ridge - 0.72, y_ridge - 0.44, z_front - 1.95, z_front + 0.65)
    yield 'brace', _beam_between([cx, y_ridge - 1.65, z_front - 0.12], [cx, y_ridge - 0.68, z_front - 1.35], 0.12, 0.14)
    wh = trimesh.creation.cylinder(radius=0.26, height=0.14, sections=10)
    wh.apply_transform(trimesh.transformations.rotation_matrix(pi / 2.0, [0.0, 1.0, 0.0]))
    wh.apply_translation([cx, y_ridge - 1.05, z_front - 1.65])
    yield 'pulley', wh

    # 3. STEEP PITCHED NORWEGIAN CLAY-PANTILE / SLATE WAREHOUSE ROOF (8 COURSES x 10 BAYS x 2 SIDES!)
    hw_r = half_w + 0.35
    for sx in (-1, 1):
        for j in range(8):
            t = (j + _W) / 8.0
            xv = cx + sx * (hw_r * (1.0 - t) + 0.08 * t)
            yv = (y_eave - 0.28) + (y_ridge + 0.18 - y_eave + 0.28) * t + 0.15 * _V
            for i in range(10):
                za = z_front - 0.38 + (z_back + 0.38 - z_front + 0.38) * (i / 10.0)
                zb = z_front - 0.38 + (z_back + 0.38 - z_front + 0.38) * ((i + 1) / 10.0)
                zv = za + (zb - za) * _U
                r_dark = roof_role + 'Dark'
                yield (roof_role if (i + j) % 2 == 0 else r_dark), hex_solid(np.column_stack((xv, yv, zv)))
    yield 'timberDark', block(cx - 0.18, cx + 0.18, y_ridge + 0.10, y_ridge + 0.42, z_front - 0.42, z_back + 0.42)


def _fjord_quay_and_five_hanseatic_gables():
    """Bergen Vagen fjord harbor, piled timber quay wharf, 5 vibrant polychrome Hanseatic warehouses & alley bridges!"""
    # Deep North Sea Bergen Vagen Fjord Harbor & Piled Heavy-Timber Merchant Wharf Quay (y = 0.0 .. 1.65 m!)
    yield 'fjord', block(-22.0, 22.0, -0.45, 0.0, -16.5, 16.5)
    # Stone-and-timber wharf cribbing & rows of submerged marine-pine harbor pilings!
    yield 'stoneDark', block(-18.8, 18.8, -0.35, 1.35, -7.8, 14.5)
    for px in np.linspace(-18.2, 18.2, 19):
        for pz in (-10.8, -9.2, -7.8):
            yield 'post', cylinder_y(0.18, -0.40, 1.48, x=px, z=pz, sections=8)
        yield 'plate', block(px - 0.12, px + 0.12, 1.25, 1.50, -11.0, -7.6)
    # Planked heavy Nordic pine harbourfront quay boardwalk (z = -11.2 .. +14.2)!
    for k in range(28):
        za = -11.2 + 25.4 * (k / 28.0)
        zb = -11.2 + 25.4 * ((k + 1) / 28.0)
        yield ('timberFloor' if k % 2 == 0 else 'plate'), block(-18.6, 18.6, 1.48, 1.65, za + 0.02, zb - 0.02)
    # Harbor mooring bollards along the fjord edge (z = -10.85)
    for bx in np.linspace(-16.5, 16.5, 9):
        yield 'timberDark', cylinder_y(0.22, 1.65, 2.35, x=bx, z=-10.85, sections=8)

    # FIVE ICONIC STEPPED POLYCHROME HANSEATIC GABLE WAREHOUSES LINING BERGEN BRYGGEN!
    # Rhythmically varied heights, widths & historic Hanseatic colors (crimson, ochre, mustard, cream, red-brown)
    # separated by narrow dramatic timber-planked Bergen alley passages (passasjer)!
    houses = (
        (-14.2, 2.75, -7.2, 11.2, 10.65, 15.25, 'crimson',  'tileRed'),
        ( -7.4, 2.95, -7.6, 11.8, 11.45, 16.55, 'ochre',    'tileSlate'),
        ( -0.2, 3.05, -7.4, 12.2, 11.85, 17.25, 'mustard',  'tileRed'),
        (  6.9, 2.85, -7.5, 11.6, 11.15, 16.15, 'cream',    'tileSlate'),
        ( 13.8, 2.85, -7.2, 11.0, 10.45, 15.05, 'rustRed',  'tileRed'),
    )
    for cx, hw, zf, zb, ye, yr, wrole, rrole in houses:
        yield from _hanseatic_warehouse(cx, hw, zf, zb, ye, yr, wrole, rrole)

    # Iconic Overhead Timber Alley Bridges (Passasjer Galleries) spanning between adjacent Hanseatic warehouses!
    for ax in (-10.9, -3.85, 3.45, 10.35):
        yield 'timberFloor', block(ax - 0.85, ax + 0.85, 5.25, 5.48, -3.5, 6.5)
        yield 'plate', block(ax - 0.85, ax + 0.85, 8.25, 8.55, -3.5, 6.5)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Bergen Bryggen Hanseatic Wharf."""
    yield from _fjord_quay_and_five_hanseatic_gables()
