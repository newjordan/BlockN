"""Mandalay Shwenandaw Golden Teak Royal Monastery (1857, Myanmar).

Monumental Burmese Konbaung Dynasty carved teak & gilded palace-monastery in Y-up metres:
- Elevated 32 m x 18 m teak deck platform supported on a dense hypostyle forest of 135
  monolithic cylindrical teak stilts resting on brick plinth pads, approached by four
  white-plastered masonry ceremonial staircases with stepped Naga balustrades
- Wraparound carved teak veranda balustrade (singyan), dark-teak exterior pavilions,
  and gilded interior teak colonnade with coffered ceilings
- Soaring 7-tier royal Pyatthat stepped spire (y = 9.0 .. 28.6 m) crowning the eastern
  sanctuary above a gilded Lion Throne (Sihasana) & seated Buddha
- Signature Burmese sculpted flame-like corner gable finials (duyin / shwe-kyein) leaping
  from every roof corner across all multi-tiered cascading teak shingle roofs.
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

DECK_Y = 3.20
HALL_EAVE_Y = 8.40
PYATTHAT_TIERS = 7


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=14):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def burmese_teak_stilt_joint():
    """Precision Burmese teak stilt + orthogonal double floor girders + tenoned sanctuary column + duyin.

    Local frame centered on teak stilt axis (X=0, Z=0), floor deck level at y=0.60:
    1. stilt segments (7 solids) — slotted 0.44x0.44 m teak stilt forming orthogonal through-mortises
       at y=[0.0, 0.28] (X-girder) and y=[0.32, 0.60] (Z-bearer), topped by a central square tenon!
    2. girderX — primary longitudinal teak floor girder along X (x in [-1.6, 1.6], y in [0.0, 0.28])
    3. girderZ — transverse teak floor bearer along Z (z in [-1.6, 1.6], y in [0.32, 0.60])
    4. colCap  — gilded interior sanctuary column base notched on its underside to receive the stilt tenon
    5. duyin   — carved Burmese flame-scroll corner bracket tenoned cleanly into the column side!
    6. peg (x2) — twin hardwood cross-locking pegs pinning girderX & girderZ!
    """
    # 1. Slotted teak stilt (y in [-0.95, 0.84])
    yield 'teakStilt', block(-0.22, 0.22, -0.95, 0.0, -0.22, 0.22)
    for sz in (-1, 1):
        lo_z, hi_z = sorted((sz * 0.09, sz * 0.22))
        yield 'teakStilt', block(-0.22, 0.22, 0.0, 0.28, lo_z, hi_z)
    yield 'teakStilt', block(-0.22, 0.22, 0.28, 0.32, -0.22, 0.22)
    for sx in (-1, 1):
        lo_x, hi_x = sorted((sx * 0.09, sx * 0.22))
        yield 'teakStilt', block(lo_x, hi_x, 0.32, 0.60, -0.22, 0.22)
    # Central square tenon rising above stilt top (y in [0.60, 0.84])
    yield 'teakStilt', block(-0.10, 0.10, 0.60, 0.84, -0.10, 0.10)

    # 2. Longitudinal primary teak floor girder (girderX)
    yield 'girderX', block(-1.65, 1.65, 0.0, 0.28, -0.09, 0.09)

    # 3. Transverse teak floor bearer (girderZ)
    yield 'girderZ', block(-0.09, 0.09, 0.32, 0.60, -1.65, 1.65)

    # 4. Upper gilded sanctuary column base with recessed underside tenon mortise (y in [0.60, 1.85])
    col_prof = [
        (-0.22, 0.60), (-0.10, 0.60), (-0.10, 0.84), (0.10, 0.84),
        (0.10, 0.60), (0.22, 0.60), (0.22, 1.85), (-0.22, 1.85),
    ]
    yield 'goldCol', extrude_profile(col_prof, 0.44)

    # 5. Carved Burmese flame-scroll bracket (duyin) sweeping upward from column face x=0.22 out to x=1.25
    duyin_prof = [
        (0.22, 0.92), (0.72, 0.92), (1.12, 1.24), (1.28, 1.68),
        (1.04, 1.46), (0.94, 1.78), (0.70, 1.44), (0.48, 1.56), (0.22, 1.24),
    ]
    yield 'duyin', extrude_profile(duyin_prof, 0.14)

    # 6. Twin hardwood locking pegs outside stilt cheeks
    yield 'gold', block(0.26, 0.36, -0.08, 0.36, -0.045, 0.045)
    yield 'gold', block(-0.045, 0.045, 0.24, 0.68, 0.26, 0.36)


def _flame_finial(x, y, z, angle, scale=1.0, role='duyin'):
    """Sculpted Burmese teak/gilded flickering flame corner finial (duyin) leaping off a roof corner."""
    s = scale
    prof = [
        (0.0, 0.0), (0.46 * s, 0.0), (0.86 * s, 0.42 * s), (1.05 * s, 1.15 * s),
        (0.76 * s, 0.82 * s), (0.64 * s, 1.45 * s), (0.36 * s, 0.98 * s),
        (0.24 * s, 1.28 * s), (0.0, 0.56 * s),
    ]
    m = extrude_profile(prof, 0.12 * s)
    m = rot_y(m, angle).apply_translation([x, y, z])
    yield role, m


def _teak_hip_tier(cx, cz, hw_out, hd_out, hw_in, hd_in, y_eave, rise, flare=0.45, n_r=5, n_u=14, flame_scale=0.95):
    """Four-sided Burmese stepped teak roof tier with upturned corners & sculpted duyin flame finials."""
    sides = (
        (True,  -hd_out, -hd_in, hw_out, hw_in),
        (True,   hd_out,  hd_in, hw_out, hw_in),
        (False, -hw_out, -hw_in, hd_out, hd_in),
        (False,  hw_out,  hw_in, hd_out, hd_in),
    )
    for along_x, d_out, d_in, span_out, span_in in sides:
        for j in range(n_r):
            t = (j + _W) / n_r
            d_val = d_out + (d_in - d_out) * t
            half_s = span_out + (span_in - span_out) * t
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                along = u * half_s
                y = y_eave + rise * (0.48 * t + 0.52 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                role = 'roofTeak' if (i + j) % 2 == 0 else 'roofDark'
                if along_x:
                    yield role, hex_solid(np.column_stack((cx + along, y + 0.11 * _V, cz + d_val)))
                else:
                    yield role, hex_solid(np.column_stack((cx + d_val, y + 0.11 * _V, cz + along)))
        # Ornate carved filigree teak eave bargeboard (paung-kyein) along outer eave edge!
        eave_role = 'duyin' if flame_scale >= 0.8 else 'gold'
        if along_x:
            yield eave_role, block(cx - span_out, cx + span_out, y_eave - 0.22, y_eave + 0.08,
                                   cz + d_out - 0.06, cz + d_out + 0.06)
        else:
            yield eave_role, block(cx + d_out - 0.06, cx + d_out + 0.06, y_eave - 0.22, y_eave + 0.08,
                                   cz - span_out, cz + span_out)

    # Four sculpted Burmese flame finials (duyin) leaping dramatically off all 4 corners!
    for sx in (-1, 1):
        for sz in (-1, 1):
            ang = float(np.arctan2(-sz, sx))
            yield from _flame_finial(
                cx + sx * (hw_out - 0.1), y_eave + flare + 0.05, cz + sz * (hd_out - 0.1),
                angle=ang, scale=flame_scale, role='gold' if flame_scale < 0.85 else 'duyin',
            )


def _stilt_forest_and_deck():
    """Monastery ground court, 135 cylindrical teak stilts, elevated deck, veranda & 4 Naga staircases."""
    # Compound courtyard earth apron
    yield 'ground', block(-24.0, 24.0, -0.45, 0.0, -16.0, 16.0)

    # Hypostyle forest of 15 x 9 = 135 monolithic Burmese teak stilts (x in [-15.4, 15.4], z in [-8.4, 8.4])!
    stilt_xs = np.linspace(-15.4, 15.4, 15)
    stilt_zs = np.linspace(-8.4, 8.4, 9)
    for sx in stilt_xs:
        for sz in stilt_zs:
            yield 'brick', block(sx - 0.26, sx + 0.26, 0.0, 0.28, sz - 0.26, sz + 0.26)
            yield 'teakStilt', cylinder_y(0.18, 0.28, DECK_Y - 0.20, x=sx, z=sz, sections=10)

    # Heavy orthogonal teak floor girders & bearers tying all 135 stilts together
    for sz in stilt_zs:
        yield 'girderX', block(-15.9, 15.9, DECK_Y - 0.56, DECK_Y - 0.26, sz - 0.11, sz + 0.11)
    for sx in stilt_xs:
        yield 'girderZ', block(sx - 0.11, sx + 0.11, DECK_Y - 0.28, DECK_Y - 0.06, -8.9, 8.9)

    # Elevated heavy teak plank monastery deck platform (32.4 m x 18.4 m, y = DECK_Y)
    for k in range(48):
        z0 = -9.1 + k * (18.2 / 48.0)
        yield ('board' if k % 2 == 0 else 'boardAlt'), block(-16.1, 16.1, DECK_Y - 0.06, DECK_Y + 0.08, z0, z0 + 0.36)

    # Wraparound Carved Teak Veranda Balustrade (Singyan) with miniature gilded lotus posts!
    for sz in (-9.0, 9.0):
        for lo, hi in ((-16.0, -2.0), (2.0, 16.0)):
            yield 'teakWall', block(lo, hi, DECK_Y + 0.08, DECK_Y + 0.92, sz - 0.08, sz + 0.08)
            yield 'duyin', block(lo, hi, DECK_Y + 0.92, DECK_Y + 1.06, sz - 0.12, sz + 0.12)
        for bx in np.linspace(-16.0, 16.0, 17):
            if abs(bx) < 1.8:
                continue
            yield 'teakStilt', block(bx - 0.11, bx + 0.11, DECK_Y + 0.08, DECK_Y + 1.24, sz - 0.11, sz + 0.11)
            yield 'gold', cylinder_y(0.08, DECK_Y + 1.24, DECK_Y + 1.48, x=bx, z=sz, sections=8)
    for sx in (-16.0, 16.0):
        for lo, hi in ((-9.0, -2.0), (2.0, 9.0)):
            yield 'teakWall', block(sx - 0.08, sx + 0.08, DECK_Y + 0.08, DECK_Y + 0.92, lo, hi)
            yield 'duyin', block(sx - 0.12, sx + 0.12, DECK_Y + 0.92, DECK_Y + 1.06, lo, hi)

    # Four White-Plastered Masonry Ceremonial Staircases with Sweeping Naga Serpent Balustrades!
    # South (-Z) & North (+Z) staircases
    for sz in (-1, 1):
        for step in range(10):
            z0 = sz * (9.1 + step * 0.36)
            z1 = sz * (9.1 + (step + 1) * 0.36)
            lo_z, hi_z = sorted((z0, z1))
            sy = DECK_Y * (1.0 - (step + 1) / 10.0)
            yield 'plaster', block(-1.85, 1.85, 0.0, max(0.28, sy + 0.28), lo_z, hi_z)
        for sx in (-2.05, 2.05):
            naga = hex_solid(np.column_stack((
                sx - 0.18 + 0.36 * _U,
                (DECK_Y + 0.3) * (1.0 - _W) + 0.85 * _V,
                sz * (9.0 + 3.8 * _W),
            )))
            yield 'plaster', naga
            yield 'gold', cylinder_y(0.24, 0.75, 1.35, x=sx, z=sz * 12.85, sections=10)
    # West (-X) & East (+X) staircases
    for sx in (-1, 1):
        for step in range(10):
            x0 = sx * (16.1 + step * 0.36)
            x1 = sx * (16.1 + (step + 1) * 0.36)
            lo_x, hi_x = sorted((x0, x1))
            sy = DECK_Y * (1.0 - (step + 1) / 10.0)
            yield 'plaster', block(lo_x, hi_x, 0.0, max(0.28, sy + 0.28), -1.85, 1.85)
        for sz in (-2.05, 2.05):
            naga = hex_solid(np.column_stack((
                sx * (16.0 + 3.8 * _W),
                (DECK_Y + 0.3) * (1.0 - _W) + 0.85 * _V,
                sz - 0.18 + 0.36 * _U,
            )))
            yield 'plaster', naga


def _monastery_halls_and_golden_interior():
    """Carved teak outer sanctuary halls, gilded interior colonnade & Sihasana Royal Lion Throne."""
    # Main monastery hall footprint: x in [-13.0, +13.0], z in [-5.8, +5.8]
    # Eastern Pyatthat Shrine Room centered at x = +7.2; Main Prayer Hall (Zetawun) across x in [-13.0, +2.0]
    hall_xs = (-13.0, -9.0, -5.0, -1.0, 3.0, 7.2, 11.4)
    hall_zs = (-5.8, -2.2, 2.2, 5.8)

    # Towering interior gilded teak colonnade + outer carved dark-teak perimeter columns
    for x in hall_xs:
        for z in hall_zs:
            is_inner = abs(z) < 4.0 and -11.0 < x < 10.0
            is_pyatthat = x >= 2.8
            col_top = (HALL_EAVE_Y + 3.6) if (is_pyatthat and abs(z) < 4.0) else (HALL_EAVE_Y + (1.8 if is_inner else 0.0))
            yield ('goldCol' if is_inner else 'teakStilt'), cylinder_y(
                0.26 if is_inner else 0.22, DECK_Y + 0.08, col_top, x=x, z=z, sections=14
            )
            if is_inner:
                yield 'gold', cylinder_y(0.30, col_top - 0.55, col_top - 0.25, x=x, z=z, sections=14)

    # Interior gilded teak tie-beams & coffered shrine ceiling
    for x in hall_xs:
        yield 'goldCol', block(x - 0.18, x + 0.18, HALL_EAVE_Y - 0.35, HALL_EAVE_Y + 0.10, -5.9, 5.9)
    for z in hall_zs:
        yield 'goldCol', block(-13.2, 11.6, HALL_EAVE_Y - 0.45, HALL_EAVE_Y, z - 0.18, z + 0.18)

    # Carved dark-teak exterior monastery walls with gilt doorway frames & carved relief friezes
    for sz in (-5.8, 5.8):
        for i in range(len(hall_xs) - 1):
            x0, x1 = hall_xs[i] + 0.22, hall_xs[i + 1] - 0.22
            if sz < 0 and i in (1, 4):
                # Open gilded royal entrance doorways!
                yield 'teakWall', block(x0, x1, HALL_EAVE_Y - 1.5, HALL_EAVE_Y - 0.3, sz - 0.10, sz + 0.10)
                yield 'gold', block(x0 + 0.3, x1 - 0.3, HALL_EAVE_Y - 1.7, HALL_EAVE_Y - 1.2, sz - 0.18, sz + 0.18)
                continue
            yield 'teakWall', block(x0, x1, DECK_Y + 0.08, HALL_EAVE_Y - 0.35, sz - 0.10, sz + 0.10)
            yield 'duyin', block(x0 + 0.15, x1 - 0.15, DECK_Y + 1.2, DECK_Y + 3.8, sz - 0.15, sz + 0.15)
    for sx in (-13.0, 11.4):
        yield 'teakWall', block(sx - 0.10, sx + 0.10, DECK_Y + 0.08, HALL_EAVE_Y - 0.35, -5.6, 5.6)

    # GOLDEN SANCTUARY INTERIOR: Royal Lion Throne (Sihasana / Palin) & Seated Gilded Buddha under Pyatthat!
    tx = 7.2
    # Hourglass waisted Burmese lotus throne pedestal (palin, y = DECK_Y .. DECK_Y + 2.35)
    palin_steps = ((2.4, 0.40), (1.85, 0.36), (1.45, 0.42), (1.95, 0.38), (2.25, 0.35), (1.75, 0.36))
    yp = DECK_Y + 0.08
    for idx, (hw, hh) in enumerate(palin_steps):
        yield ('gold' if idx % 2 == 0 else 'crimson'), block(tx - hw, tx + hw, yp, yp + hh, -hw * 0.72, hw * 0.72)
        yp += hh
    # Seated Gilded Burmese Buddha atop the Sihasana Lion Throne
    yield 'gold', cylinder_y(1.15, yp, yp + 0.65, x=tx, z=0.0, sections=14)
    yield 'gold', cylinder_y(0.68, yp + 0.65, yp + 2.15, x=tx, z=0.0, sections=14)
    yield 'gold', cylinder_y(0.40, yp + 2.15, yp + 2.95, x=tx, z=0.0, sections=12)
    yield 'gold', cylinder_y(0.14, yp + 2.95, yp + 3.45, x=tx, z=0.0, sections=10)
    # Towering Carved Gilded Flame-Arch Throne Backing (Kyein) behind Buddha!
    yield 'crimson', block(tx + 1.15, tx + 1.45, DECK_Y + 0.08, DECK_Y + 6.4, -2.0, 2.0)
    yield 'gold', block(tx + 1.05, tx + 1.20, DECK_Y + 0.6, DECK_Y + 6.1, -1.75, 1.75)

    # Secondary gilded meditation dais in the Western Zetawun Main Prayer Hall (x = -5.5)
    yield 'crimson', block(-7.6, -3.4, DECK_Y + 0.08, DECK_Y + 0.78, -2.4, 2.4)
    yield 'gold', block(-7.2, -3.8, DECK_Y + 0.78, DECK_Y + 1.02, -2.1, 2.1)


def _cascading_teak_roofs_and_pyatthat():
    """Multi-tiered cascading Burmese teak roofs + soaring 7-tier royal Pyatthat spire & Hti crown."""
    # 1. Main Western & Central Zetawun Hall 3-Tier Cascading Burmese Teak Roofs (centered at x=-5.2, z=0)
    # Tier 1 (lowest wide veranda skirt covering the full hall)
    yield from _teak_hip_tier(cx=-1.0, cz=0.0, hw_out=15.6, hd_out=8.4, hw_in=11.6, hd_in=5.0,
                              y_eave=HALL_EAVE_Y - 0.15, rise=2.15, flare=0.52, n_r=7, n_u=22, flame_scale=1.05)
    # Tier 2 (middle tiered hall roof over western & central halls)
    yield from _teak_hip_tier(cx=-5.0, cz=0.0, hw_out=9.4, hd_out=5.6, hw_in=6.8, hd_in=3.2,
                              y_eave=10.35, rise=2.10, flare=0.48, n_r=7, n_u=18, flame_scale=0.92)
    # Tier 3 (upper steep gable pavilion roof crowning the Zetawun Prayer Hall)
    yield from _teak_hip_tier(cx=-5.0, cz=0.0, hw_out=6.8, hd_out=3.6, hw_in=3.8, hd_in=0.25,
                              y_eave=12.40, rise=2.85, flare=0.55, n_r=8, n_u=14, flame_scale=0.88)
    # Gilded ridge cresting & flame finials along the Zetawun prayer hall ridge
    yield 'gold', block(-8.9, -1.1, 15.25, 15.68, -0.18, 0.18)
    for rx in np.linspace(-8.4, -1.6, 7):
        yield 'gold', cylinder_y(0.10, 15.68, 16.32, x=rx, z=0.0, sections=8)

    # 2. SOARING 7-TIER ROYAL PYATTHAT STEPPED SPIRE (centered at x = +7.2, z = 0.0, y = 10.4 .. 28.6 m)!
    px = 7.2
    for t_i in range(PYATTHAT_TIERS):
        frac = t_i / (PYATTHAT_TIERS - 1)
        y_base = 10.35 + t_i * 2.15
        hw_out = 6.20 - 4.45 * (0.72 * frac + 0.28 * frac * frac)
        hw_in = max(0.32, hw_out * 0.56)
        rise = 1.65 - 0.15 * frac
        # Recessed gilded & carved teak clerestory neck drum (bhumi) beneath each Pyatthat roof tier!
        neck_w = hw_out * 0.68
        yield 'teakWall', block(px - neck_w, px + neck_w, y_base - 0.55, y_base + 0.20, -neck_w, neck_w)
        yield 'gold', block(px - neck_w - 0.08, px + neck_w + 0.08, y_base - 0.22, y_base + 0.04, -neck_w - 0.08, neck_w + 0.08)
        # Sweeping square Burmese Pyatthat roof tier with leaping flame finials (duyin) at all 4 corners!
        yield from _teak_hip_tier(
            cx=px, cz=0.0, hw_out=hw_out, hd_out=hw_out, hw_in=hw_in, hd_in=hw_in,
            y_eave=y_base, rise=rise, flare=0.44 - 0.04 * t_i, n_r=5, n_u=12,
            flame_scale=0.92 - 0.07 * t_i,
        )

    # 3. Crowning Sculpted Gilded Hti Sacred Umbrella Spire atop Tier 7 (y = 24.8 .. 28.8 m)!
    y_hti = 10.35 + (PYATTHAT_TIERS - 1) * 2.15 + 1.50
    for rad, h in ((1.05, 0.45), (0.78, 0.48), (0.92, 0.32), (0.64, 0.52), (0.45, 0.58), (0.28, 0.62), (0.12, 0.85)):
        yield 'gold', cylinder_y(rad, y_hti, y_hti + h, x=px, z=0.0, sections=14)
        y_hti += h


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Mandalay Shwenandaw Monastery."""
    yield from _stilt_forest_and_deck()
    yield from _monastery_halls_and_golden_interior()
    yield from _cascading_teak_roofs_and_pyatthat()
