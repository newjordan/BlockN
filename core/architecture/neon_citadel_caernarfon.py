"""Caernarfon Castle — Edward I's Banded-Masonry Polygonal Eagle-Tower Fortress.

Architectural layout (Y-up metres, centered at origin):
- River Seiont waterfront stone quay & blue harbour channel along south edge (z < -15)
  and northern town moat ditch across the north approach (z > 16)
- Eight banded-masonry POLYGONAL towers (Constantinople-inspired alternating pale
  limestone & dark sandstone courses) linked by thick galleried curtain walls:
  - Western decagonal Eagle Tower (r = 7.2m, y = 22.8m) crowned by its iconic
    TRIPLE octagonal watch turrets (y = 30.2m) & royal finials
  - Seven octagonal flanker towers (Queen's, Chamberlain, Black, Queen's Gate,
    NE, Granary, Well Towers) with polygonal watch turrets
- Twin-towered King's Gate on the north curtain (x = 4.5, z = 13.5) with stone
  bridge and FIVE sequential iron portcullises beneath vaulted murder-hole bays
- Southern River-Front curtain wall housing TWO-TIER vaulted mural firing galleries
  with recessed splayed arrow-loop embrasures below the crenellated wall-walk
- Great Hall Gothic ruins in the western ward: pointed window arcades, carved
  stone hearth & chimney breast, cellar piers, and vaulted chapel/kitchen remains
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    box,
    crenellated_parapet,
    cylinder_y,
    floor_disk,
    pointed_arch_ring,
    portcullis_grate,
    prism_quad,
    rib_vault_bay,
    spiral_stair,
    tapered_quad_prism,
    transform_parts,
    wall_walk_paving,
)

# Signature structural coordinates (verified by pytest)
EAGLE_CENTER = (-28.5, 0.0)
EAGLE_R = 7.1
EAGLE_Y_TOP = 22.4
EAGLE_TURRET_Y_TOP = 29.8
EAGLE_TURRET_ANGLES = (0.0, tau / 3.0, 2.0 * tau / 3.0)

KINGS_GATE_X = 5.0
KINGS_GATE_Z_OUT = 15.8
KINGS_GATE_Z_IN = 8.4
KINGS_GATE_PORTCULLIS_ZS = (15.4, 13.7, 12.0, 10.3, 8.6)  # FIVE sequential portcullises!
KINGS_GATE_HALF_W = 2.15

# Hourglass curtain perimeter vertices (CCW so outward normal points out!)
# Order: Eagle(W) -> Queen's(SW) -> Chamberlain(S-mid) -> Black(SE) -> Queen's Gate(E) -> NE -> King's Gate(N) -> Granary(NW) -> Well(NW) -> Eagle
CURTAIN_TOWERS = [
    # (name, cx, cz, r, sides, y_top, n_turrets)
    ('eagle', -28.5, 0.0, EAGLE_R, 10, EAGLE_Y_TOP, 3),
    ('queens', -18.0, -13.2, 4.9, 8, 17.6, 1),
    ('chamberlain', -1.5, -11.6, 4.7, 8, 17.2, 1),  # Hourglass pinch!
    ('black', 15.5, -13.0, 4.8, 8, 17.4, 1),
    ('queens_gate', 27.5, -1.5, 5.4, 8, 19.0, 2),
    ('ne_tower', 21.5, 11.8, 4.8, 8, 17.6, 1),
    ('kings_east', KINGS_GATE_X + 4.4, 13.4, 4.0, 8, 19.6, 1),
    ('kings_west', KINGS_GATE_X - 4.4, 13.4, 4.0, 8, 19.6, 1),
    ('granary', -10.5, 12.6, 4.7, 8, 17.6, 1),
    ('well', -20.5, 11.2, 4.8, 8, 17.8, 1),
]


def _polygonal_tower(
    cx: float,
    cz: float,
    r_bot: float,
    r_top: float,
    y0: float,
    y1: float,
    wall_t: float,
    *,
    sides: int = 8,
    angle0: float = pi / 8.0,
    course_h: float = 0.66,
    slit_levels=(5.2, 10.6, 15.2),
    band_every: int = 4,
    slit_faces=None,
    door_face: int | None = None,
):
    """Banded-masonry hollow polygonal tower with chamfered faces, crisp arrow slits & polygonal crown."""
    # Vertices of outer polygon at bottom and top (CCW)
    n_courses = max(1, round((y1 - y0) / course_h))
    dy = (y1 - y0) / n_courses
    if slit_faces is None:
        slit_faces = set(range(sides))

    for s in range(sides):
        a0 = angle0 + s * tau / sides
        a1 = angle0 + (s + 1) * tau / sides
        # Face segment at top radius for openings & wall length
        p0_bot = (cx + r_bot * cos(a0), cz + r_bot * sin(a0))
        p1_bot = (cx + r_bot * cos(a1), cz + r_bot * sin(a1))
        p0_top = (cx + r_top * cos(a0), cz + r_top * sin(a0))
        p1_top = (cx + r_top * cos(a1), cz + r_top * sin(a1))
        # Inner polygon vertices
        ri = max(0.5, r_top - wall_t)
        i0 = (cx + ri * cos(a0), cz + ri * sin(a0))
        i1 = (cx + ri * cos(a1), cz + ri * sin(a1))

        L_top = hypot(p1_top[0] - p0_top[0], p1_top[1] - p0_top[1])
        # Build coursed stones along this polygonal face with Constantinople polychrome banding
        for c in range(n_courses):
            cy0 = y0 + c * dy
            cy1 = y0 + (c + 1) * dy
            t0 = (cy0 - y0) / (y1 - y0)
            t1 = (cy1 - y0) / (y1 - y0)

            # Determine horizontal stone role (pale limestone alternating with warm sandstone & darkstone bands!)
            if band_every > 0 and c % band_every == 0:
                role = 'darkstone' if (c // band_every) % 2 == 0 else 'sandstone'
            else:
                role = 'limestone'

            # Compute linear endpoints along the face at cy0 and cy1
            o0_a = (p0_bot[0] + (p0_top[0] - p0_bot[0]) * t0, p0_bot[1] + (p0_top[1] - p0_bot[1]) * t0)
            o1_a = (p1_bot[0] + (p1_top[0] - p1_bot[0]) * t0, p1_bot[1] + (p1_top[1] - p1_bot[1]) * t0)
            o0_b = (p0_bot[0] + (p0_top[0] - p0_bot[0]) * t1, p0_bot[1] + (p0_top[1] - p0_bot[1]) * t1)
            o1_b = (p1_bot[0] + (p1_top[0] - p1_bot[0]) * t1, p1_bot[1] + (p1_top[1] - p1_bot[1]) * t1)

            # Check if this course intersects an arrow slit or courtyard doorway on this face
            has_slit = (s in slit_faces) and any(ly <= cy0 + 0.1 and cy1 <= ly + 2.15 for ly in slit_levels)
            has_door = (door_face == s) and (y0 <= cy0 < y0 + 3.2)

            if has_door:
                # Wide doorway span [0.24, 0.76]
                spans = [(0.0, 0.24), (0.76, 1.0)]
            elif has_slit:
                # Narrow central arrow-slit [0.44, 0.56]
                spans = [(0.0, 0.44), (0.56, 1.0)]
            else:
                # Running-bond subdivided masonry across face (2 or 3 blocks)
                n_blk = 3 if L_top > 3.2 else 2
                if c % 2 == 1:
                    spans = [(0.0, 0.35), (0.35, 0.72), (0.72, 1.0)] if n_blk == 3 else [(0.0, 0.38), (0.38, 1.0)]
                else:
                    spans = [(k / n_blk, (k + 1) / n_blk) for k in range(n_blk)]

            def lerp(u, p_a, p_b):
                return (p_a[0] + (p_b[0] - p_a[0]) * u, p_a[1] + (p_b[1] - p_a[1]) * u)

            for u0, u1 in spans:
                yield role, tapered_quad_prism(
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, o0_a, o1_a), lerp(u0, o0_a, o1_a),
                    lerp(u0, i0, i1), lerp(u1, i0, i1), lerp(u1, o0_b, o1_b), lerp(u0, o0_b, o1_b),
                    cy0, cy1,
                )

        # Stringcourse moulding band beneath parapet
        yield 'trim', prism_quad(
            (p0_top[0] * 0.98 + cx * 0.02, p0_top[1] * 0.98 + cz * 0.02),
            (p1_top[0] * 0.98 + cx * 0.02, p1_top[1] * 0.98 + cz * 0.02),
            (cx + (r_top + 0.16) * cos(a1), cz + (r_top + 0.16) * sin(a1)),
            (cx + (r_top + 0.16) * cos(a0), cz + (r_top + 0.16) * sin(a0)),
            y1 - 0.32, y1 - 0.04,
        )

        # Polygonal crenellated parapet (breast wall + 2 merlons + chamfered coping per face!)
        r_p_in = r_top - 0.58
        pi0 = (cx + r_p_in * cos(a0), cz + r_p_in * sin(a0))
        pi1 = (cx + r_p_in * cos(a1), cz + r_p_in * sin(a1))
        yield 'limestone', prism_quad(pi0, pi1, p1_top, p0_top, y1, y1 + 0.85)
        n_m = 2 if L_top > 2.4 else 1
        for k in range(n_m):
            u0 = (k + 0.12) / n_m
            u1 = (k + 0.88) / n_m
            m_i0 = (pi0[0] + (pi1[0] - pi0[0]) * u0, pi0[1] + (pi1[1] - pi0[1]) * u0)
            m_i1 = (pi0[0] + (pi1[0] - pi0[0]) * u1, pi0[1] + (pi1[1] - pi0[1]) * u1)
            m_o0 = (p0_top[0] + (p1_top[0] - p0_top[0]) * u0, p0_top[1] + (p1_top[1] - p0_top[1]) * u0)
            m_o1 = (p0_top[0] + (p1_top[0] - p0_top[0]) * u1, p0_top[1] + (p1_top[1] - p0_top[1]) * u1)
            yield 'limestone', prism_quad(m_i0, m_i1, m_o1, m_o0, y1 + 0.85, y1 + 2.05)
            yield 'coping', prism_quad(m_i0, m_i1, m_o1, m_o0, y1 + 2.05, y1 + 2.22)

    # Interior polygonal floor slabs & roof fighting deck
    for fy in (5.6, 11.2, 16.8, y1):
        if fy <= y1 + 0.05 and fy > y0 + 2.0:
            r_fl = r_top - wall_t + 0.15 if fy < y1 - 0.5 else r_top - 0.45
            for s in range(sides):
                a0 = angle0 + s * tau / sides
                a1 = angle0 + (s + 1) * tau / sides
                yield 'flagstone', prism_quad(
                    (cx + 0.45 * cos(a0), cz + 0.45 * sin(a0)),
                    (cx + 0.45 * cos(a1), cz + 0.45 * sin(a1)),
                    (cx + r_fl * cos(a1), cz + r_fl * sin(a1)),
                    (cx + r_fl * cos(a0), cz + r_fl * sin(a0)),
                    fy - 0.30, fy,
                )


def _watch_turret(cx: float, cz: float, y0: float, y1: float, r: float = 1.65, *, has_eagle: bool = False):
    """Slender octagonal Caernarfon watch turret rising above a polygonal tower roof."""
    yield from _polygonal_tower(
        cx, cz, r, r, y0, y1, wall_t=0.45, sides=8, course_h=0.58,
        slit_levels=(y0 + 1.8, y0 + 4.4), band_every=4,
    )
    if has_eagle:
        # Carved imperial stone eagle pedestal & crest perched atop the Eagle Tower turret merlons!
        yield 'trim', cylinder_y(0.45, y1, y1 + 0.85, cx, cz, sections=8)
        yield 'keystone', box(cx - 0.25, cx + 0.25, y1 + 0.85, y1 + 1.65, cz - 0.22, cz + 0.22)
        yield 'keystone', box(cx - 0.72, cx + 0.72, y1 + 1.05, y1 + 1.48, cz - 0.12, cz + 0.12)


def _quay_and_ward_terrain():
    """River Seiont stone harbour quay along the south, ward plateau, and northern town moat."""
    # River Seiont harbour water along south & west faces (z in [-28, -16], x in [-42, 38])
    yield 'water', box(-42.0, 38.0, -4.6, -2.8, -28.0, -15.5)
    yield 'water', box(-42.0, -33.5, -4.6, -2.8, -15.5, 22.0)
    # Stepped harbour quay stone wall & masonry promenade along River Seiont
    yield from ashlar_wall((-33.5, -16.2), (35.5, -16.2), -4.6, -0.4, 2.2, 1.6, course_h=0.68, block_len=1.9, role='darkstone')
    yield 'flagstone', box(-33.5, 35.5, -0.4, 0.0, -16.2, 16.0)
    yield 'bedrock', box(-34.0, 36.0, -4.8, -0.4, -16.2, 16.5)

    # Northern town moat trench (z in [16.5, 25.5]) bridged by the King's Gate stone viaduct
    yield 'bedrock', box(-34.0, 36.0, -4.8, -3.5, 16.5, 25.5)
    yield 'moat', box(-33.5, 35.5, -3.5, -2.6, 16.8, 25.2)
    yield 'earth', box(-34.0, 36.0, -4.8, -0.2, 25.2, 30.5)
    yield from ashlar_wall((-33.5, 25.2), (35.5, 25.2), -3.8, 0.1, 1.1, role='darkstone', course_h=0.68, block_len=1.8)


def _galleried_south_curtain(p0, p1, y_top: float = 13.0):
    """Thick banded-masonry southern curtain wall with TWO-TIER vaulted internal mural firing galleries."""
    x0, z0 = p0
    x1, z1 = p1
    L = hypot(x1 - x0, z1 - z0)
    ux, uz = (x1 - x0) / L, (z1 - z0) / L
    nx, nz = uz, -ux  # Outward toward south (-Z)

    def pt(s, z_off):
        return (x0 + ux * s + nx * z_off, z0 + uz * s + nz * z_off)

    # Outer thick banded wall shell (z_local in [+0.65, +2.05]) pierced with two tiers of narrow archer loopholes
    n_bays = max(2, round(L / 3.4))
    bay_w = L / n_bays
    outer_openings = []
    inner_openings = []
    for k in range(n_bays):
        sc = (k + 0.5) * bay_w
        # Narrow exterior arrow-slit loopholes on both firing gallery tiers!
        outer_openings.append((sc - 0.14, sc + 0.14, 4.4, 6.5))
        outer_openings.append((sc - 0.14, sc + 0.14, 8.8, 10.9))
        # Wide arched interior gallery arcade openings looking into the courtyard!
        inner_openings.append((sc - 0.95, sc + 0.95, 4.0, 7.1))
        inner_openings.append((sc - 0.95, sc + 0.95, 8.4, 11.4))

    # Solid battered base below lower firing gallery (y = 0..4.0, full 4.1m thickness!)
    yield from ashlar_wall(
        p0, p1, 0.0, 4.0, thick_bot=4.6, thick_top=4.0,
        course_h=0.66, block_len=1.8, role='limestone', band_role='darkstone', band_every=3,
    )
    # Outer fortified skin (shifted outward by +1.25m, thickness 1.5m, y = 4.0..y_top)
    p0_out = pt(0.0, 1.25)
    p1_out = pt(L, 1.25)
    yield from ashlar_wall(
        p0_out, p1_out, 4.0, y_top, thick_bot=1.50, thick_top=1.40,
        course_h=0.66, block_len=1.7, role='limestone', band_role='sandstone', band_every=3,
        openings=outer_openings, stringcourse_ys=(y_top - 0.4,),
    )
    # Inner courtyard arcade wall skin (shifted inward by -1.45m, thickness 0.95m, y = 4.0..y_top)
    p0_in = pt(0.0, -1.45)
    p1_in = pt(L, -1.45)
    yield from ashlar_wall(
        p0_in, p1_in, 4.0, y_top, thick_bot=0.95, thick_top=0.95,
        course_h=0.66, block_len=1.6, role='limestone', band_role='darkstone', band_every=4,
        openings=inner_openings,
    )
    # Two-tier gallery floor slabs & transverse stone vault ribs spanning the internal mural corridor!
    for gy in (4.0, 8.3, y_top):
        for k in range(n_bays):
            sa, sb = k * bay_w, (k + 1) * bay_w
            yield 'flagstone', prism_quad(
                pt(sa, -1.5), pt(sb, -1.5), pt(sb, 1.5), pt(sa, 1.5),
                gy - 0.32, gy,
            )
            if gy < y_top:
                # Pointed gallery vault rib inside the corridor
                sc = (k + 0.5) * bay_w
                yield 'rib', prism_quad(
                    pt(sc - 0.18, -1.0), pt(sc + 0.18, -1.0), pt(sc + 0.18, 0.55), pt(sc - 0.18, 0.55),
                    gy + 3.45, gy + 3.85,
                )
    # Crenellated wall-walk parapet crowning the outer edge + rear inner parapet
    yield from crenellated_parapet(
        p0, p1, y_top, 3.9, breast_h=0.85, merlon_w=1.25, embrasure_w=0.68,
        merlon_h=1.25, inner_parapet=True, loopholes=True,
    )


def _curtain_walls_and_towers():
    """All 10 banded polygonal towers, Eagle Tower triple turrets, and galleried curtain perimeter."""
    # 1. Build all 10 polygonal towers
    for name, cx, cz, r, sides, yt, n_turr in CURTAIN_TOWERS:
        # Doorway faces inward toward courtyard center (0, 0)
        ang_in = atan2(-cz, -cx) % tau
        angle0 = pi / sides
        door_face = round(((ang_in - angle0) % tau) / (tau / sides)) % sides
        slit_faces = {s for s in range(sides) if s != door_face}
        yield from _polygonal_tower(
            cx, cz, r + 0.65, r, -0.2, yt, wall_t=1.35 if name == 'eagle' else 1.05,
            sides=sides, angle0=angle0, course_h=0.66,
            slit_levels=(4.2, 9.6, 14.8, 19.2) if name == 'eagle' else (4.4, 9.8, 14.4),
            band_every=4, slit_faces=slit_faces, door_face=door_face,
        )
        # Spiral staircase inside Eagle Tower & Queen's Gate
        if name == 'eagle':
            yield from spiral_stair(
                cx + 3.6, cz, 0.34, 1.55, 0.0, yt - 0.2,
                n_steps=56, turns=3.0, role='stair', newel_role='limestone',
            )
            # ICONIC TRIPLE OCTAGONAL TURRETS crowning the Eagle Tower!
            r_ring = r - 1.95
            for t_ang in EAGLE_TURRET_ANGLES:
                tx = cx + r_ring * cos(t_ang)
                tz = cz + r_ring * sin(t_ang)
                yield from _watch_turret(tx, tz, yt, EAGLE_TURRET_Y_TOP, r=1.72, has_eagle=True)
        elif n_turr == 2:
            for sgn in (-1, 1):
                yield from _watch_turret(cx, cz + sgn * 2.4, yt, yt + 5.6, r=1.35)
        elif n_turr == 1:
            # Single polygonal stair turret perched on the tower deck
            ang_out = atan2(cz, cx)
            yield from _watch_turret(cx + (r - 1.7) * cos(ang_out), cz + (r - 1.7) * sin(ang_out), yt, yt + 5.4, r=1.35)

    # 2. Build curtain walls linking consecutive towers around the perimeter
    # Remember: skip segment between kings_east (6) and kings_west (7) because King's Gatehouse fills it!
    n = len(CURTAIN_TOWERS)
    for i in range(n):
        if i == 6:  # King's Gate opening
            continue
        name0, x0, z0, r0, *_ = CURTAIN_TOWERS[i]
        name1, x1, z1, r1, *_ = CURTAIN_TOWERS[(i + 1) % n]
        dx, dz = x1 - x0, z1 - z0
        L = hypot(dx, dz)
        ux, uz = dx / L, dz / L
        # Trim endpoints neatly into tower masonry
        p0 = (x0 + ux * (r0 - 0.9), z0 + uz * (r0 - 0.9))
        p1 = (x1 - ux * (r1 - 0.9), z1 - uz * (r1 - 0.9))
        # Southern riverfront segments (indices 0, 1, 2) get the iconic TWO-TIER mural firing galleries!
        if i in (0, 1, 2):
            yield from _galleried_south_curtain(p0, p1, y_top=13.2)
        else:
            yield from ashlar_wall(
                p0, p1, 0.0, 2.4, thick_bot=3.4, thick_top=2.6,
                course_h=0.66, block_len=1.8, role='limestone', band_role='darkstone', band_every=3,
            )
            yield from ashlar_wall(
                p0, p1, 2.4, 12.6, thick_bot=2.6, thick_top=2.4,
                course_h=0.66, block_len=1.75, role='limestone', band_role='sandstone', band_every=4,
                stringcourse_ys=(12.2,),
            )
            yield from wall_walk_paving(p0, p1, 12.6, 2.4)
            yield from crenellated_parapet(p0, p1, 12.6, 2.4, breast_h=0.85, merlon_h=1.20, inner_parapet=True)


def _kings_gatehouse():
    """Twin-towered King's Gate (North Curtain) with FIVE sequential portcullises & stone bridge."""
    gx = KINGS_GATE_X
    hw = KINGS_GATE_HALF_W
    z_out = KINGS_GATE_Z_OUT
    z_in = KINGS_GATE_Z_IN

    # Thick flanking gate passage walls between kings_west and kings_east towers
    for sgn in (-1, 1):
        wx = gx + sgn * (hw + 0.85)
        yield 'limestone', box(wx - 0.85, wx + 0.85, 0.0, 16.8, z_in, z_out)
    # Pointed exterior & interior Gothic gate arches
    for pz in (z_out - 0.25, z_in + 0.25):
        arch = list(pointed_arch_ring(2 * hw, 2.35, 0.95, 0.42, n_voussoirs=11, role='voussoir', key_role='keystone'))
        yield from transform_parts(arch, tx=gx, ty=3.1, tz=pz)
    # Vaulted gatehouse carriageway with 4 rib-vaulted murder-hole bays between the 5 portcullises!
    for k in range(4):
        zc = 0.5 * (KINGS_GATE_PORTCULLIS_ZS[k] + KINGS_GATE_PORTCULLIS_ZS[k + 1])
        yield from transform_parts(
            rib_vault_bay(2 * hw - 0.08, 1.55, 3.1, 2.25, rib_t=0.20, web_t=0.18),
            tz=zc, tx=gx,
        )
    # FIVE sequential heavy iron portcullises suspended along the gate passage!
    for idx, pz in enumerate(KINGS_GATE_PORTCULLIS_ZS):
        y_lift = 1.65 if idx in (0, 4) else (0.95 if idx % 2 == 1 else 2.2)
        yield from transform_parts(
            portcullis_grate(2 * hw - 0.16, 4.3, n_bars=6, n_rails=5),
            tx=gx, ty=y_lift, tz=pz,
        )
        # Overhead windlass timber beam in the gatehouse chapel/portcullis hall (y = 6.2..11.2)
        yield 'timber', box(gx - hw - 0.1, gx + hw + 0.1, 7.6, 7.95, pz - 0.16, pz + 0.16)
        for sx in (-1.5, 1.5):
            yield 'iron', box(gx + sx - 0.04, gx + sx + 0.04, y_lift + 4.2, 7.75, pz - 0.04, pz + 0.04)

    # Upper banded gatehouse curtain facade over the King's Gate (y = 5.6..16.8) with royal statue niche!
    yield from ashlar_wall(
        (gx + hw + 0.6, z_out), (gx - hw - 0.6, z_out), 5.6, 16.8, 1.1,
        course_h=0.66, block_len=1.4, role='limestone', band_role='darkstone', band_every=4,
        openings=[(2.1, 3.4, 8.6, 12.2)],  # Royal statue niche of Edward II above the gate arch!
        stringcourse_ys=(16.4,),
    )
    yield from ashlar_wall(
        (gx - hw - 0.6, z_in), (gx + hw + 0.6, z_in), 5.6, 16.8, 1.1,
        course_h=0.66, block_len=1.4, role='limestone', band_role='sandstone', band_every=4,
        openings=[(1.9, 3.6, 7.6, 11.4)],
    )
    # Gatehouse upper hall floor & roof deck + crenellated parapet
    yield 'flagstone', box(gx - hw - 0.2, gx + hw + 0.2, 6.0, 6.32, z_in + 0.4, z_out - 0.4)
    yield 'flagstone', box(gx - hw - 0.2, gx + hw + 0.2, 16.5, 16.8, z_in + 0.4, z_out - 0.4)
    yield from crenellated_parapet(
        (gx + hw + 0.5, z_out), (gx - hw - 0.5, z_out), 16.8, 1.1,
        machicolation=True, corbel_proj=0.45, merlon_w=1.05, embrasure_w=0.62,
    )

    # Multi-arch stone bridge approaching the King's Gate across the northern moat (z = 15.8..25.6)
    z0_b, z1_b = z_out, 25.6
    n_b = 3
    dz_b = (z1_b - z0_b) / n_b
    bw = 2.45
    for k in range(n_b + 1):
        pz = z0_b + k * dz_b
        yield 'ashlar', box(gx - bw, gx + bw, -4.4, -0.35, pz - 0.42, pz + 0.42)
        if k < n_b:
            zc = pz + 0.5 * dz_b
            arch = list(pointed_arch_ring(dz_b - 0.84, 1.45, 2 * bw - 0.2, 0.34, n_voussoirs=9, pointed=False))
            yield from transform_parts(arch, angle=pi * 0.5, tx=gx, ty=-2.0, tz=zc)
            yield 'flagstone', box(gx - bw, gx + bw, -0.35, 0.05, pz, pz + dz_b)
            for sgn in (-1, 1):
                yield 'limestone', box(gx + sgn * (bw - 0.36), gx + sgn * bw, 0.05, 1.08, pz, pz + dz_b)
                yield 'coping', box(gx + sgn * (bw - 0.42), gx + sgn * (bw + 0.04), 1.08, 1.24, pz, pz + dz_b)


def _royal_hall_ruins():
    """Evocative Gothic Great Hall ruins in the western Lower Ward (standing arcaded walls, hearth & cellar piers)."""
    hx0, hx1 = -20.5, -4.5
    hz0, hz1 = -9.6, -2.6
    # Standing coursed limestone lower walls & stepped ruined upper courses (west, north, east)
    yield from ashlar_wall(
        (hx0, hz1), (hx1, hz1), 0.0, 6.2, 0.95, course_h=0.65, block_len=1.5, role='limestone',
        openings=[
            (2.2, 4.2, 1.5, 5.2), (6.2, 8.2, 1.5, 5.2), (10.2, 12.2, 1.5, 5.2), (13.4, 15.0, 0.0, 3.4),
        ],
    )
    # Three pointed Gothic window arches & mullions standing in the ruined Great Hall north wall
    for wx in (hx0 + 3.2, hx0 + 7.2, hx0 + 11.2):
        arch = list(pointed_arch_ring(2.0, 1.15, 0.98, 0.28, n_voussoirs=9, role='voussoir'))
        yield from transform_parts(arch, tx=wx, ty=4.35, tz=hz1)
        yield 'trim', cylinder_y(0.08, 1.5, 4.5, wx, hz1, sections=8)
    # West gable wall with monumental carved Royal Hearth & tall ruined chimney breast!
    yield from ashlar_wall((hx0, hz0), (hx0, hz1), 0.0, 7.6, 1.05, course_h=0.65, block_len=1.5, role='limestone',
                           openings=[(2.3, 4.7, 0.0, 2.8)])
    yield 'trim', box(hx0 - 0.55, hx0 + 0.65, 2.75, 3.25, 0.5 * (hz0 + hz1) - 1.45, 0.5 * (hz0 + hz1) + 1.45)
    yield 'limestone', box(hx0 - 0.75, hx0 + 0.45, 3.25, 9.6, 0.5 * (hz0 + hz1) - 1.1, 0.5 * (hz0 + hz1) + 1.1)
    # Standing ruined Gothic diaphragm transverse stone arches spanning the Great Hall nave
    for ax in (-16.5, -12.5, -8.5):
        for sgn in (-1, 1):
            pz = hz0 + 0.5 if sgn < 0 else hz1 - 0.5
            yield 'trim', box(ax - 0.42, ax + 0.42, 0.0, 4.4, pz - 0.42, pz + 0.42)
        d_arch = list(pointed_arch_ring((hz1 - hz0) - 1.0, 2.9, 0.56, 0.34, n_voussoirs=11, role='rib', key_role='keystone'))
        yield from transform_parts(d_arch, angle=pi * 0.5, tx=ax, ty=4.35, tz=0.5 * (hz0 + hz1))
    # Paved ruined hall floor & central octagonal castle wellhead in the Upper Ward
    yield 'flagstone', box(hx0, hx1, 0.0, 0.22, hz0, hz1)
    # Castle wellhead in Upper Ward at (11.5, 1.5)
    yield from _polygonal_tower(11.5, 1.5, 1.45, 1.45, 0.0, 1.25, 0.38, sides=8, course_h=0.42, slit_levels=(), band_every=0)


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Caernarfon Castle."""
    yield from _quay_and_ward_terrain()
    yield from _curtain_walls_and_towers()
    yield from _kings_gatehouse()
    yield from _royal_hall_ruins()
