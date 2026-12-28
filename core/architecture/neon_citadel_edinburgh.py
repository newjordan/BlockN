"""Edinburgh Castle — Volcanic Basalt Castle Rock, Half-Moon Battery & Crown Square Citadel.

Architectural layout (Y-up metres, oriented West summit -> East Esplanade approach):
- Sheer dark volcanic basalt plug (Castle Rock, y = -14.0..11.5m) rising steeply on
  North, West & South above Edinburgh, with sloped Esplanade approach on East (x = 24..40)
- Iconic sweeping semicircular Half-Moon Artillery Battery (east summit prow, r = 11.6m,
  y = -4.0..14.8m) armed with 7 heavy iron cannons in deep cut-stone embrasures, burying
  the vaulted medieval David's Tower chambers inside its masonry belly
- Portcullis Gate (Argyle Tower) & ramped Middle Ward road ascending past the Forewall
  Battery to the summit pinnacle
- St. Margaret's Romanesque Chapel (1130 AD, x = 4.5, z = 10.5, y = 11.5) with round apse
- Crown Square Royal Summit Quadrangle (y = 11.5):
  - South Great Hall with Scottish crow-stepped gables & exposed oak hammerbeam trusses
  - East Royal Palace with vaulted Crown Jewel Chamber (golden crown pedestal) & watch-turret
  - North buttressed Gothic War Memorial hall & West Queen Anne range
"""
from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, tau
import numpy as np

from .neon_citadel_masonry import (
    ashlar_wall,
    barrel_vault,
    bartizan_turret,
    box,
    conical_spire,
    crenellated_parapet,
    cylinder_y,
    place_on_segment,
    pointed_arch_ring,
    portcullis_grate,
    prism_quad,
    rib_vault_bay,
    round_tower,
    round_tower_crown,
    tapered_quad_prism,
    transform_parts,
)

# Signature structural coordinates (verified by pytest)
SUMMIT_Y = 11.5
HALF_MOON_CENTER = (9.5, 0.0)
HALF_MOON_R = 11.8
HALF_MOON_Y_TOP = 15.2
N_HALF_MOON_CANNONS = 7

GREAT_HALL_X0 = -16.5
GREAT_HALL_X1 = 4.5
GREAT_HALL_Z0 = -12.5
GREAT_HALL_Z1 = -5.5
N_HAMMERBEAMS = 6

ST_MARGARET_CENTER = (3.8, 10.2)


def _castle_rock_basalt_crag():
    """Sheer jagged black volcanic basalt plug (Castle Rock) & eastern Esplanade approach ramp."""
    # Surrounding ground base (y = -14.5..-13.5)
    yield 'earth', box(-36.0, 44.0, -14.8, -13.6, -32.0, 32.0)

    # Four stacked sheer dark volcanic basalt rock tiers climbing from y = -13.6 up to Crown Square (y = 11.5)!
    hull = [
        (-22.0, -14.5),
        (10.0, -15.5),
        (21.5, -8.5),
        (23.5, 0.0),
        (21.5, 9.5),
        (10.0, 16.0),
        (-21.5, 14.5),
        (-25.5, 0.0),
    ]
    tiers = [
        (SUMMIT_Y, 5.5, 1.00, 1.08),
        (5.5, -1.0, 1.08, 1.18),
        (-1.0, -7.5, 1.18, 1.30),
        (-7.5, -13.6, 1.30, 1.44),
    ]
    for yt, yb, st, sb in tiers:
        n = len(hull)
        for i in range(n):
            p0, p1 = hull[i], hull[(i + 1) % n]
            # Keep upper basalt tier (yb >= 4.5) recessed at x <= 9.0 so the buried vaulted David's Tower chamber inside the Half-Moon Battery stays hollow!
            def cap_x(p, s):
                px, pz = p[0] * s, p[1] * s
                if yb >= 4.5 and px > 9.0:
                    px = 9.0
                return (px, pz)
            yield 'basalt', tapered_quad_prism(
                (-2.0, 0.0), (-1.9, 0.02), cap_x(p1, sb), cap_x(p0, sb),
                (-2.0, 0.0), (-1.9, 0.02), cap_x(p1, st), cap_x(p0, st),
                yb, yt,
            )

    # Sloped Eastern Esplanade Parade Ground & Approach Ramp ascending from x = 42 (y = -6.0) to Gatehouse at x = 24 (y = 3.6)!
    n_es = 6
    for k in range(n_es):
        xa = 24.0 + k * 3.0
        xb = xa + 3.0
        yt = 3.6 - k * 1.4
        yield 'darkstone', box(xa, xb, -13.6, yt - 0.3, -7.5, 7.5)
        yield 'flagstone', box(xa, xb, yt - 0.3, yt + 0.05, -7.2, 7.2)
        for sgn in (-1, 1):
            yield 'ashlar', box(xa, xb, yt, yt + 1.15, sgn * 6.8, sgn * 7.5)

    # Crown Square Summit Cobbled Courtyard Paving Grid (y = SUMMIT_Y - 0.25 .. SUMMIT_Y + 0.08)
    for ix in range(8):
        for iz in range(8):
            xa = -18.5 + ix * 3.8
            za = -13.0 + iz * 3.25
            yield 'flagstone', box(xa + 0.02, xa + 3.78, SUMMIT_Y - 0.25, SUMMIT_Y + 0.08, za + 0.02, za + 3.23)

    # Eastern Esplanade Gatehouse & Flanking Crenellated Forewall Battery Ramparts!
    yield from ashlar_wall((24.2, -7.2), (24.2, 7.2), 3.6, 10.6, 1.4, course_h=0.58, block_len=1.35, role='ashlar',
                           openings=[(5.4, 9.0, 3.6, 7.6)], stringcourse_ys=(10.2,))
    yield from crenellated_parapet((24.2, -7.2), (24.2, 7.2), 10.6, 1.4, role='ashlar', cap_role='coping', machicolation=True, corbel_proj=0.45)
    g_arc = list(pointed_arch_ring(3.6, 1.8, 1.55, 0.34, n_voussoirs=9, pointed=False, role='sandstone', key_role='keystone'))
    yield from transform_parts(g_arc, angle=pi * 0.5, tx=24.2, ty=5.8, tz=0.0)
    yield from ashlar_wall((24.2, 7.2), (14.5, 16.5), 4.2, 11.4, 1.45, course_h=0.60, block_len=1.4, role='darkstone')
    yield from crenellated_parapet((24.2, 7.2), (14.5, 16.5), 11.4, 1.45, role='ashlar', cap_role='coping')
    yield from ashlar_wall((12.0, -15.5), (24.2, -7.2), 3.6, 11.0, 1.45, course_h=0.60, block_len=1.4, role='darkstone')
    yield from crenellated_parapet((12.0, -15.5), (24.2, -7.2), 11.0, 1.45, role='ashlar', cap_role='coping')
    # Western, Northern & Southern Castle Rock Summit Curtain Ramparts framing Crown Square!
    yield from ashlar_wall((-21.5, -14.2), (10.0, -15.2), 6.0, SUMMIT_Y + 3.4, 1.55, course_h=0.62, block_len=1.45, role='darkstone')
    yield from crenellated_parapet((-21.5, -14.2), (10.0, -15.2), SUMMIT_Y + 3.4, 1.55, role='ashlar', cap_role='coping')
    yield from ashlar_wall((10.0, 15.5), (-21.0, 14.2), 6.0, SUMMIT_Y + 3.4, 1.55, course_h=0.62, block_len=1.45, role='darkstone')
    yield from crenellated_parapet((10.0, 15.5), (-21.0, 14.2), SUMMIT_Y + 3.4, 1.55, role='ashlar', cap_role='coping')
    yield from ashlar_wall((-21.0, 14.2), (-21.5, -14.2), 6.0, SUMMIT_Y + 3.4, 1.55, course_h=0.62, block_len=1.45, role='darkstone')
    yield from crenellated_parapet((-21.0, 14.2), (-21.5, -14.2), SUMMIT_Y + 3.4, 1.55, role='ashlar', cap_role='coping')


def _cannon_unit():
    """Cast-iron Scottish fortress cannon on heavy oak garrison carriage aiming along +X."""
    for sz in (-0.32, 0.32):
        yield 'timber', box(-0.85, 0.55, 0.12, 0.65, sz - 0.08, sz + 0.08)
    yield 'timber', box(-0.65, -0.35, 0.0, 0.30, -0.45, 0.45)
    yield 'timber', box(0.20, 0.48, 0.0, 0.30, -0.45, 0.45)
    yield 'iron', tapered_quad_prism(
        (-0.90, -0.17), (1.45, -0.12), (1.45, 0.12), (-0.90, 0.17),
        (-0.90, -0.17), (1.45, -0.12), (1.45, 0.12), (-0.90, 0.17),
        0.55, 0.85,
    )


def _half_moon_battery_and_davids_tower():
    """Iconic curving Semicircular Half-Moon Artillery Battery with 7 cannons & buried David's Tower vaults!"""
    cx, cz = HALF_MOON_CENTER  # (9.5, 0.0)
    r = HALF_MOON_R            # 11.8m
    y0 = -2.0
    y_deck = HALF_MOON_Y_TOP   # 15.2m
    segs = 28                  # Sweep East semicircle from -0.54*pi -> +0.54*pi!
    a_start, a_end = -0.54 * pi, 0.54 * pi
    n_c = round((y_deck - y0) / 0.58)
    dy = (y_deck - y0) / n_c

    # 1. Massive Battered Semicircular Ashlar Curtain Wall sweeping around the eastern summit crag!
    for c in range(n_c):
        cy0 = y0 + c * dy
        cy1 = y0 + (c + 1) * dy
        t0 = (cy0 - y0) / (y_deck - y0)
        t1 = (cy1 - y0) / (y_deck - y0)
        ro0 = r + 1.35 * (1.0 - t0)
        ro1 = r + 1.35 * (1.0 - t1)
        ri = r - 2.35
        for i in range(segs):
            a0 = a_start + (a_end - a_start) * i / segs
            a1 = a_start + (a_end - a_start) * (i + 1) / segs
            ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
            # Small dark casemate gun-loop slits at David's Tower level (y = 5.5..7.4)
            if (5.2 <= cy0 < 7.2) and (i in (5, 10, 11, 16)):
                continue
            role = 'darkstone' if cy0 < 4.5 else ('trim' if c == n_c - 1 else 'ashlar')
            yield role, tapered_quad_prism(
                (cx + ri * ca0, cz + ri * sa0), (cx + ri * ca1, cz + ri * sa1),
                (cx + ro0 * ca1, cz + ro0 * sa1), (cx + ro0 * ca0, cz + ro0 * sa0),
                (cx + ri * ca0, cz + ri * sa0), (cx + ri * ca1, cz + ri * sa1),
                (cx + ro1 * ca1, cz + ro1 * sa1), (cx + ro1 * ca0, cz + ro1 * sa0),
                cy0, cy1,
            )

    # Heavy Artillery Parapet with SEVEN Deep Cut-Stone Gun Embrasures & 7 Iron Cannons aiming over Edinburgh!
    # 7 embrasure angles distributed evenly across [-0.46*pi, +0.46*pi]
    em_angs = [(-0.44 + 0.88 * k / (N_HALF_MOON_CANNONS - 1)) * pi for k in range(N_HALF_MOON_CANNONS)]
    for i in range(segs):
        a0 = a_start + (a_end - a_start) * i / segs
        a1 = a_start + (a_end - a_start) * (i + 1) / segs
        am = 0.5 * (a0 + a1)
        ca0, sa0, ca1, sa1 = cos(a0), sin(a0), cos(a1), sin(a1)
        r_in, r_out = r - 1.9, r + 0.08
        # Lower breast wall continuous across embrasure sills
        yield 'ashlar', prism_quad(
            (cx + r_in * ca0, cz + r_in * sa0), (cx + r_in * ca1, cz + r_in * sa1),
            (cx + r_out * ca1, cz + r_out * sa1), (cx + r_out * ca0, cz + r_out * sa0),
            y_deck, y_deck + 0.65,
        )
        # Upper thick artillery merlons skipped at the 7 cannon embrasure angles!
        in_em = any(abs(am - ea) < 0.072 for ea in em_angs)
        if not in_em:
            yield 'ashlar', prism_quad(
                (cx + r_in * ca0, cz + r_in * sa0), (cx + r_in * ca1, cz + r_in * sa1),
                (cx + r_out * ca1, cz + r_out * sa1), (cx + r_out * ca0, cz + r_out * sa0),
                y_deck + 0.65, y_deck + 1.85,
            )
            yield 'coping', prism_quad(
                (cx + (r_in - 0.05) * ca0, cz + (r_in - 0.05) * sa0), (cx + (r_in - 0.05) * ca1, cz + (r_in - 0.05) * sa1),
                (cx + (r_out + 0.06) * ca1, cz + (r_out + 0.06) * sa1), (cx + (r_out + 0.06) * ca0, cz + (r_out + 0.06) * sa0),
                y_deck + 1.85, y_deck + 2.02,
            )
        # Semicircular Flagstone Artillery Gun-Deck inside the Half-Moon Battery (y = y_deck - 0.35 .. y_deck)
        yield 'flagstone', prism_quad(
            (cx + 0.4 * ca0, cz + 0.4 * sa0), (cx + 0.4 * ca1, cz + 0.4 * sa1),
            (cx + (r - 1.8) * ca1, cz + (r - 1.8) * sa1), (cx + (r - 1.8) * ca0, cz + (r - 1.8) * sa0),
            y_deck - 0.38, y_deck,
        )

    # Mount ALL SEVEN Heavy Cast-Iron Cannons on Oak Carriages right in the 7 Half-Moon Embrasures!
    for ea in em_angs:
        gx, gz = cx + (r - 2.35) * cos(ea), cz + (r - 2.35) * sin(ea)
        yield from transform_parts(_cannon_unit(), angle=-ea, tx=gx, ty=y_deck, tz=gz)

    # Iconic Stone Sentry Bartizan perched on the NE shoulder of the Half-Moon Battery!
    yield from bartizan_turret(cx + r * cos(0.42 * pi), cz + r * sin(0.42 * pi), y_corbel=y_deck - 0.4, body_h=2.6, radius=0.92, spire_h=2.4, segs=10, role='ashlar', roof_role='blueslate', trim_role='copper')

    # 2. BURIED VAULTED MEDIEVAL DAVID'S TOWER CHAMBERS inside the belly of the Half-Moon Battery (y = 3.8..11.2)!
    # Exposed dramatically in our East-West architectural Section!
    yield from transform_parts(
        barrel_vault(8.2, span=5.8, rise=2.6, thick=0.45, bays=3, n_voussoirs=9, pointed=True, role='vault', rib_role='trim'),
        angle=-pi * 0.5, tx=cx - 0.8, ty=7.6, tz=0.0,
    )
    yield 'flagstone', box(cx - 1.0, cx + 7.5, 4.4, 4.8, -3.2, 3.2)


def _portcullis_gate_and_st_margarets_chapel():
    """Portcullis Gate (Argyle Tower) on the northern ramp & St. Margaret's Romanesque Chapel (1130 AD)."""
    # 1. PORTCULLIS GATE (Argyle Tower) spanning the northern ascending road at (x = 12.0, z = 13.5, y = 4.5..18.2)!
    px, pz = 12.0, 13.4
    yb = 4.5
    yt = 17.8
    # Twin side gatehouse walls framing the vaulted ramp road + iron portcullis + upper Argyle Tower chamber!
    for sgn in (-1, 1):
        yield 'ashlar', box(px - 2.8, px + 2.8, yb, yt, pz + sgn * 2.4 - 0.6, pz + sgn * 2.4 + 0.6)
    arc = list(pointed_arch_ring(3.6, 1.8, 1.6, 0.36, n_voussoirs=9, pointed=False, role='sandstone', key_role='keystone'))
    yield from transform_parts(arc, angle=pi * 0.5, tx=px + 2.2, ty=yb + 2.2, tz=pz)
    yield from transform_parts(portcullis_grate(3.4, 3.6, n_bars=6, n_rails=4), angle=pi * 0.5, tx=px + 1.8, ty=yb + 1.2, tz=pz)
    yield 'ashlar', box(px - 2.8, px + 2.8, yb + 4.2, yt, pz - 2.8, pz + 2.8)
    # Pitched blue-slate Scottish roof & crow-stepped gable topping Argyle Tower!
    for j in range(5):
        t0, t1 = j / 5.0, (j + 1) / 5.0
        w0, w1 = 3.1 * (1.0 - 0.90 * t0), 3.1 * (1.0 - 0.90 * t1)
        ry0, ry1 = yt + 3.2 * t0, yt + 3.2 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (px - 2.9, pz - w0), (px + 2.9, pz - w0), (px + 2.9, pz + w0), (px - 2.9, pz + w0),
            (px - 2.9, pz - w1), (px + 2.9, pz - w1), (px + 2.9, pz + w1), (px - 2.9, pz + w1),
            ry0, ry1,
        )

    # 2. ST. MARGARET'S ROMANESQUE CHAPEL (1130 AD — oldest stone chapel in Edinburgh, perched at (3.8, 10.2, y = 11.5))!
    mx, mz = ST_MARGARET_CENTER
    cy0 = SUMMIT_Y
    # Miniature Romanesque nave (6.4m x 4.2m) + semicircular eastern apse + pitched slate roof!
    yield from ashlar_wall((mx - 3.2, mz - 2.1), (mx + 2.2, mz - 2.1), cy0, cy0 + 4.2, 0.65, course_h=0.52, block_len=1.1, role='sandstone',
                           openings=[(1.4, 2.4, cy0 + 1.4, cy0 + 3.1), (3.4, 4.4, cy0 + 1.4, cy0 + 3.1)])
    yield from ashlar_wall((mx + 2.2, mz + 2.1), (mx - 3.2, mz + 2.1), cy0, cy0 + 4.2, 0.65, course_h=0.52, block_len=1.1, role='sandstone',
                           openings=[(2.0, 3.2, cy0, cy0 + 2.6)])
    yield from ashlar_wall((mx - 3.2, mz + 2.1), (mx - 3.2, mz - 2.1), cy0, cy0 + 4.2, 0.65, course_h=0.52, block_len=1.1, role='sandstone')
    # Mons Meg (1449 colossal Scottish siege bombard) mounted on the Forewall terrace outside St. Margaret's Chapel!
    yield from transform_parts(_cannon_unit(), angle=pi * 0.4, tx=mx - 4.8, ty=cy0 + 0.08, tz=mz + 2.2)
    # Semicircular East Romanesque Apse!
    yield from round_tower(mx + 2.2, mz, 2.05, 2.05, cy0, cy0 + 3.8, 0.55, segs=12, course_h=0.52, role='sandstone')
    yield from conical_spire(mx + 2.2, mz, 2.2, cy0 + 3.8, height=2.2, segs=12, tiers=4, role='blueslate', finial_h=0.45)
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = 2.35 * (1.0 - 0.90 * t0), 2.35 * (1.0 - 0.90 * t1)
        ry0, ry1 = cy0 + 4.2 + 2.3 * t0, cy0 + 4.2 + 2.3 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (mx - 3.3, mz - w0), (mx + 2.4, mz - w0), (mx + 2.4, mz + w0), (mx - 3.3, mz + w0),
            (mx - 3.3, mz - w1), (mx + 2.4, mz - w1), (mx + 2.4, mz + w1), (mx - 3.3, mz + w1),
            ry0, ry1,
        )


def _scottish_crow_gable(width: float, height: float, thick: float, steps: int = 6):
    hw = 0.5 * width
    dh = height / steps
    for s in range(steps):
        w = hw * (1.0 - s / (steps + 0.5))
        y0, y1 = s * dh, (s + 1) * dh
        yield 'ashlar', box(-w, w, y0, y1, -0.5 * thick, 0.5 * thick)
        yield 'coping', box(-w - 0.06, w + 0.06, y1, y1 + 0.14, -0.5 * thick - 0.05, 0.5 * thick + 0.05)


def _crown_square_royal_citadel():
    """Crown Square Summit Quadrangle: Great Hall (hammerbeam roof), Royal Palace (Crown Room) & War Memorial!"""
    ys = SUMMIT_Y  # 11.5

    # 1. SOUTH WING — GREAT HALL OF KING JAMES IV (x in [-16.5, 4.5], z in [-12.5, -5.5], y = 11.5..24.5)!
    hx0, hx1 = GREAT_HALL_X0, GREAT_HALL_X1
    hz0, hz1 = GREAT_HALL_Z0, GREAT_HALL_Z1
    y_eave = ys + 8.6  # 20.1
    L_h = hx1 - hx0    # 21.0m
    hall_openings = [(2.2 + k * 4.2, 3.8 + k * 4.2, ys + 2.2, ys + 6.8) for k in range(4)]
    yield from ashlar_wall((hx0, hz0), (hx1, hz0), ys, y_eave, 1.15, course_h=0.68, block_len=1.55, role='ashlar',
                           openings=hall_openings, stringcourse_ys=(y_eave - 0.3,), quoin_ends=True)
    yield from ashlar_wall((hx1, hz1), (hx0, hz1), ys, y_eave, 1.15, course_h=0.68, block_len=1.55, role='ashlar',
                           openings=hall_openings + [(9.2, 11.8, ys, ys + 4.0)], stringcourse_ys=(y_eave - 0.3,), quoin_ends=True)
    yield from ashlar_wall((hx0, hz1), (hx0, hz0), ys, y_eave, 1.15, course_h=0.68, block_len=1.5, role='ashlar')
    yield from ashlar_wall((hx1, hz0), (hx1, hz1), ys, y_eave, 1.15, course_h=0.68, block_len=1.5, role='ashlar')

    # CELEBRATED SCOTTISH OAK HAMMERBEAM ROOF TRUSSES spanning the interior of the Great Hall (6 carved oak trusses)!
    zc_h = 0.5 * (hz0 + hz1)
    hw_h = 0.5 * (hz1 - hz0) - 0.75
    bay_x = L_h / (N_HAMMERBEAMS + 1)
    for k in range(1, N_HAMMERBEAMS + 1):
        tx = hx0 + k * bay_x
        # Twin wall posts, horizontal projecting oak hammerbeams, curved brace struts, hammerposts & collar tie!
        for sgn in (-1, 1):
            z_wall = zc_h + sgn * hw_h
            z_tip = zc_h + sgn * (hw_h - 1.35)
            yield 'timber', box(tx - 0.14, tx + 0.14, ys + 5.2, y_eave - 0.4, min(z_wall, z_wall - sgn * 0.25), max(z_wall, z_wall - sgn * 0.25))
            # Horizontal projecting oak hammerbeam!
            yield 'oak', box(tx - 0.16, tx + 0.16, y_eave - 0.55, y_eave - 0.15, min(z_wall, z_tip), max(z_wall, z_tip))
            # Vertical hammerpost rising from hammerbeam tip up to principal rafter!
            yield 'oak', box(tx - 0.14, tx + 0.14, y_eave - 0.15, y_eave + 2.35, z_tip - 0.14, z_tip + 0.14)
            # Principal sloped oak rafter climbing to ridge apex (y_eave + 4.4)!
            yield 'timber', tapered_quad_prism(
                (tx - 0.14, z_wall - 0.14), (tx + 0.14, z_wall - 0.14), (tx + 0.14, z_wall + 0.14), (tx - 0.14, z_wall + 0.14),
                (tx - 0.14, zc_h - 0.14), (tx + 0.14, zc_h - 0.14), (tx + 0.14, zc_h + 0.14), (tx - 0.14, zc_h + 0.14),
                y_eave - 0.2, y_eave + 4.2,
            )
        # High oak collar tie beam linking both hammerposts!
        yield 'oak', box(tx - 0.14, tx + 0.14, y_eave + 2.1, y_eave + 2.45, zc_h - (hw_h - 1.35), zc_h + (hw_h - 1.35))

    # Steep Blue-Slate Great Hall Roof & Crow-Stepped Scottish Gables on West & East ends!
    for j in range(6):
        t0, t1 = j / 6.0, (j + 1) / 6.0
        w0, w1 = (0.5 * (hz1 - hz0) + 0.4) * (1.0 - 0.92 * t0), (0.5 * (hz1 - hz0) + 0.4) * (1.0 - 0.92 * t1)
        ry0, ry1 = y_eave + 4.8 * t0, y_eave + 4.8 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (hx0 - 0.2, zc_h - w0), (hx1 + 0.2, zc_h - w0), (hx1 + 0.2, zc_h + w0), (hx0 - 0.2, zc_h + w0),
            (hx0 - 0.2, zc_h - w1), (hx1 + 0.2, zc_h - w1), (hx1 + 0.2, zc_h + w1), (hx0 - 0.2, zc_h + w1),
            ry0, ry1,
        )
    for gx in (hx0 + 0.45, hx1 - 0.45):
        yield from transform_parts(_scottish_crow_gable(hz1 - hz0, 5.2, 0.95, steps=6), angle=pi * 0.5, tx=gx, ty=y_eave, tz=zc_h)

    # 2. EAST WING — ROYAL PALACE BLOCK (x in [4.5, 11.2], z in [-11.5, 6.5]) housing the Vaulted Crown Room & Octagonal Turret!
    px0, px1 = 4.5, 11.2
    pz0, pz1 = -11.5, 6.5
    yp_top = ys + 10.2  # 21.7
    p_op = [(2.4 + k * 4.2, 3.8 + k * 4.2, yw, yw + 2.6) for k in range(4) for yw in (ys + 1.6, ys + 6.2)]
    yield from ashlar_wall((px0, pz1), (px0, pz0), ys, yp_top, 1.05, course_h=0.68, block_len=1.5, role='sandstone', openings=p_op, stringcourse_ys=(ys + 5.2, yp_top - 0.3))
    yield from ashlar_wall((px1, pz0), (px1, pz1), ys, yp_top, 1.05, course_h=0.68, block_len=1.5, role='sandstone', openings=p_op, stringcourse_ys=(ys + 5.2, yp_top - 0.3))
    yield from ashlar_wall((px0, pz0), (px1, pz0), ys, yp_top, 1.05, course_h=0.68, block_len=1.5, role='sandstone')
    yield from ashlar_wall((px1, pz1), (px0, pz1), ys, yp_top, 1.05, course_h=0.68, block_len=1.5, role='sandstone')
    # Vaulted Scottish Crown Jewel Chamber (Honours of Scotland golden Crown & Pedestal inside the Palace!)
    yield from transform_parts(
        barrel_vault(8.0, span=4.8, rise=1.9, thick=0.35, bays=3, n_voussoirs=9, pointed=False, role='vault', rib_role='trim'),
        tx=0.5 * (px0 + px1), ty=ys + 3.0, tz=-6.5,
    )
    yield 'marble', box(6.8, 8.8, ys + 0.08, ys + 1.35, -3.5, -1.5)
    yield 'gold', cylinder_y(0.45, ys + 1.35, ys + 2.05, 7.8, -2.5, sections=10)  # Crown of Scotland!
    # Pitched blue-slate Royal Palace Roof + Iconic Octagonal Scottish Renaissance Watch-Turret (Clock Tower)!
    xc_p = 0.5 * (px0 + px1)
    for j in range(5):
        t0, t1 = j / 5.0, (j + 1) / 5.0
        w0, w1 = 3.6 * (1.0 - 0.88 * t0), 3.6 * (1.0 - 0.88 * t1)
        ry0, ry1 = yp_top + 4.2 * t0, yp_top + 4.2 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (xc_p - w0, pz0 - 0.2), (xc_p + w0, pz0 - 0.2), (xc_p + w0, pz1 + 0.2), (xc_p - w0, pz1 + 0.2),
            (xc_p - w1, pz0 - 0.2), (xc_p + w1, pz0 - 0.2), (xc_p + w1, pz1 + 0.2), (xc_p - w1, pz1 + 0.2),
            ry0, ry1,
        )
    # Octagonal Scottish Clock-Turret rising proudly on the Palace Courtyard corner (4.8, -2.5)!
    yield from round_tower(4.8, -2.5, 1.95, 1.95, ys, yp_top + 3.6, 0.45, segs=8, course_h=0.66, role='sandstone')
    yield from conical_spire(4.8, -2.5, 2.2, yp_top + 3.6, height=4.8, segs=8, tiers=6, role='blueslate', trim_role='gold', finial_h=1.6, bell_flare=0.22)

    # 3. NORTH WING — SCOTTISH NATIONAL WAR MEMORIAL & WEST QUEEN ANNE BUILDING closing Crown Square!
    # North Wing (x in [-16.5, 2.0], z in [5.5, 12.0])
    yield from ashlar_wall((-16.5, 5.5), (2.0, 5.5), ys, ys + 8.4, 1.0, course_h=0.68, block_len=1.5, role='ashlar',
                           openings=[(2.5 + k * 3.8, 3.8 + k * 3.8, ys + 2.0, ys + 6.4) for k in range(4)])
    yield from ashlar_wall((2.0, 12.0), (-16.5, 12.0), ys, ys + 8.4, 1.0, course_h=0.68, block_len=1.5, role='ashlar')
    yield from crenellated_parapet((-16.5, 5.5), (2.0, 5.5), ys + 8.4, 1.0, role='ashlar', cap_role='coping')
    yield from crenellated_parapet((2.0, 12.0), (-16.5, 12.0), ys + 8.4, 1.0, role='ashlar', cap_role='coping')
    yield 'flagstone', box(-16.2, 1.8, ys + 8.0, ys + 8.4, 5.7, 11.8)

    # West Wing — Queen Anne Building (x in [-20.5, -15.0], z in [-6.5, 6.5])
    yield from ashlar_wall((-15.0, -6.0), (-15.0, 6.0), ys, ys + 8.6, 0.95, course_h=0.68, block_len=1.5, role='ashlar',
                           openings=[(1.8 + k * 3.2, 3.0 + k * 3.2, yw, yw + 2.4) for k in range(3) for yw in (ys + 1.4, ys + 5.2)])
    yield from ashlar_wall((-20.2, 6.0), (-20.2, -6.0), ys, ys + 8.6, 1.15, course_h=0.68, block_len=1.5, role='ashlar')
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        w0, w1 = 2.8 * (1.0 - 0.88 * t0), 2.8 * (1.0 - 0.88 * t1)
        ry0, ry1 = ys + 8.6 + 3.4 * t0, ys + 8.6 + 3.4 * t1 + 0.04
        yield 'blueslate', tapered_quad_prism(
            (-17.6 - w0, -6.2), (-17.6 + w0, -6.2), (-17.6 + w0, 6.2), (-17.6 - w0, 6.2),
            (-17.6 - w1, -6.2), (-17.6 + w1, -6.2), (-17.6 + w1, 6.2), (-17.6 - w1, 6.2),
            ry0, ry1,
        )


def members():
    """Yield `(role, trimesh.Trimesh)` watertight solid members of Edinburgh Castle."""
    yield from _castle_rock_basalt_crag()
    yield from _half_moon_battery_and_davids_tower()
    yield from _portcullis_gate_and_st_margarets_chapel()
    yield from _crown_square_royal_citadel()
