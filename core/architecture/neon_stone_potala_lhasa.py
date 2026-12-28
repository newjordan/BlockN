"""Potala Palace of Lhasa (Potrang Karpo & Potrang Marpo atop Marpo Ri, Tibet, 1645-1694 CE).

Y-up, metres. Oriented with the monumental battered southern cliff facade & twin zig-zag
ceremonial staircases facing +Z (South). Features the terraced Himalayan granite crag
(Marpo Ri), the sprawling battered whitewashed White Palace (Potrang Karpo) pierced by
hundreds of black-hooded Tibetan trapezoidal windows and crowned by deep-crimson penbe
parapet friezes, the soaring central Red Palace (Potrang Marpo) topped by five gleaming
gilded-bronze upturned Tibetan roofs, and inside the cutaway, the columned Tsokchen
Assembly Hall enshrining the gilded funerary Chorten Stupa of the Fifth Dalai Lama.
"""
from math import cos, pi, sin, tau

import numpy as np

from .kigumi import _U, _V, _W
from .neon_stone_monuments import (
    block,
    cylinder_y,
    hex_solid,
)


def _battered_tibetan_block(cx, cz, y0, y1, wx0, wz0, wx1, wz1):
    """Watertight inward-battered Tibetan granite/stone masonry volume."""
    hx = 0.5 * (wx0 + (wx1 - wx0) * _V)
    hz = 0.5 * (wz0 + (wz1 - wz0) * _V)
    x = cx + (-hx + 2.0 * hx * _U)
    y = y0 + (y1 - y0) * _V
    z = cz + (-hz + 2.0 * hz * _W)
    return hex_solid(np.column_stack((x, y, z)))


def _battered_facade_with_windows(cx, cz, y0, y1, wx0, wz0, batter, n_cols, n_rows,
                                  wall_a, wall_b, *, hollow=False, front_z_sign=1):
    """Yield watertight coursed battered Tibetan palace block studded with authentic black-hooded Tibetan windows!"""
    dh = (y1 - y0) / n_rows
    wx1 = wx0 - 2.0 * batter
    wz1 = wz0 - 2.0 * batter
    if not hollow:
        # Solid coursed battered core broken into vertical courses & horizontal stone masonry bays!
        n_bays = max(4, n_cols)
        for r in range(n_rows):
            f0, f1 = r / n_rows, (r + 1) / n_rows
            ya = y0 + f0 * (y1 - y0)
            yb = y0 + f1 * (y1 - y0)
            wxa = wx0 + (wx1 - wx0) * f0
            wxb = wx0 + (wx1 - wx0) * f1
            wza = wz0 + (wz1 - wz0) * f0
            wzb = wz0 + (wz1 - wz0) * f1
            for ib in range(n_bays):
                u0, u1 = -0.5 + ib / n_bays, -0.5 + (ib + 1) / n_bays
                cx_b0 = cx + 0.5 * (u0 + u1) * wxa
                role = wall_a if (r + ib) % 2 == 0 else wall_b
                yield role, _battered_tibetan_block(cx_b0, cz, ya, yb, wxa / n_bays + 0.04, wza, wxb / n_bays + 0.04, wzb)
    else:
        # Hollow 4-wall palace block subdivided into coursed Tibetan masonry bays!
        th = 1.65
        n_bays = max(4, n_cols)
        for r in range(n_rows):
            f0, f1 = r / n_rows, (r + 1) / n_rows
            ya = y0 + f0 * (y1 - y0)
            yb = y0 + f1 * (y1 - y0)
            wxa = wx0 + (wx1 - wx0) * f0
            wza = wz0 + (wz1 - wz0) * f0
            for ib in range(n_bays):
                xa = cx - 0.5 * wxa + ib * (wxa / n_bays)
                xb = xa + (wxa / n_bays)
                role = wall_a if (r + ib) % 2 == 0 else wall_b
                yield role, block(xa, xb, ya, yb, cz - 0.5 * wza, cz - 0.5 * wza + th)
                yield role, block(xa, xb, ya, yb, cz + 0.5 * wza - th, cz + 0.5 * wza)
            for ib in range(4):
                za = cz - 0.5 * wza + th + ib * ((wza - 2.0 * th) / 4.0)
                zb = za + ((wza - 2.0 * th) / 4.0)
                role = wall_a if (r + ib) % 2 == 0 else wall_b
                yield role, block(cx - 0.5 * wxa, cx - 0.5 * wxa + th, ya, yb, za, zb)
                yield role, block(cx + 0.5 * wxa - th, cx + 0.5 * wxa, ya, yb, za, zb)

    # Signature Black-Framed Trapezoidal Tibetan Windows + white stone sills studding South & North facades!
    for r in range(1, n_rows):
        fm = (r + 0.45) / n_rows
        wy = y0 + fm * (y1 - y0)
        wxa = wx0 + (wx1 - wx0) * fm
        wza = wz0 + (wz1 - wz0) * fm
        xs = np.linspace(cx - 0.43 * wxa, cx + 0.43 * wxa, n_cols)
        for wx_p in xs:
            for sz in (-1, 1):
                if sz != front_z_sign and hollow:
                    continue
                z_face = cz + sz * (0.5 * wza)
                za, zb = min(z_face - sz * 0.15, z_face + sz * 0.22), max(z_face - sz * 0.15, z_face + sz * 0.22)
                zh0, zh1 = min(z_face - sz * 0.05, z_face + sz * 0.34), max(z_face - sz * 0.05, z_face + sz * 0.34)
                # Dark obsidian-black trapezoidal window surround + projecting lintel hood + sill!
                yield 'window_black', block(float(wx_p) - 0.42, float(wx_p) + 0.42, wy - 0.58, wy + 0.58, za, zb)
                yield 'window_hood', block(float(wx_p) - 0.56, float(wx_p) + 0.56, wy + 0.45, wy + 0.72, zh0, zh1)
                yield 'white_warm', block(float(wx_p) - 0.50, float(wx_p) + 0.50, wy - 0.74, wy - 0.56, zh0, zh1)
        # Side-wall Tibetan windows on East & West flanks!
        n_side = max(3, int(round(wza / 4.2)))
        zs_s = np.linspace(cz - 0.36 * wza, cz + 0.36 * wza, n_side)
        for wz_p in zs_s:
            for sx in (-1, 1):
                x_face = cx + sx * (0.5 * wxa)
                xa, xb = min(x_face - sx * 0.15, x_face + sx * 0.22), max(x_face - sx * 0.15, x_face + sx * 0.22)
                xh0, xh1 = min(x_face - sx * 0.05, x_face + sx * 0.34), max(x_face - sx * 0.05, x_face + sx * 0.34)
                yield 'window_black', block(xa, xb, wy - 0.56, wy + 0.56, float(wz_p) - 0.40, float(wz_p) + 0.40)
                yield 'window_hood', block(xh0, xh1, wy + 0.44, wy + 0.70, float(wz_p) - 0.52, float(wz_p) + 0.52)

    # Signature Tibetan Deep-Crimson Tamarisk-Twig `Penbe` Parapet Frieze + White Cornice Band crowning the block!
    yield 'penbe_crimson', block(cx - 0.5 * wx1 - 0.12, cx + 0.5 * wx1 + 0.12, y1, y1 + 1.15,
                                 cz - 0.5 * wz1 - 0.12, cz + 0.5 * wz1 + 0.12)
    yield 'gold_trim', block(cx - 0.5 * wx1 - 0.20, cx + 0.5 * wx1 + 0.20, y1 + 0.45, y1 + 0.72,
                             cz - 0.5 * wz1 - 0.20, cz + 0.5 * wz1 + 0.20)
    yield 'white_wall', block(cx - 0.5 * wx1 - 0.18, cx + 0.5 * wx1 + 0.18, y1 + 1.15, y1 + 1.55,
                              cz - 0.5 * wz1 - 0.18, cz + 0.5 * wz1 + 0.18)


def _golden_tibetan_roof(cx, cz, y0, wx, wz, h_roof):
    """Yield watertight gleaming gilded-bronze upturned Tibetan-Chinese pagoda roof with ridge ornaments (`Gyanak`)."""
    n_s = 6
    for s in range(n_s):
        f0, f1 = s / n_s, (s + 1) / n_s
        ya = y0 + h_roof * (f0 ** 0.85)
        yb = y0 + h_roof * (f1 ** 0.85)
        # Concave upturned Tibetan eave curve
        sc = 1.0 - 0.82 * (f0 ** 1.15)
        role = 'gold_roof' if s % 2 == 0 else 'gold_bright'
        yield role, block(cx - 0.5 * wx * sc, cx + 0.5 * wx * sc, ya, yb, cz - 0.5 * wz * sc, cz + 0.5 * wz * sc)
    # Ornate Golden Roof Ridge Crest + Flanking Gold Sertok Finials & Dhvaja Victory Cylinders!
    yield 'gold_bright', block(cx - 0.25 * wx, cx + 0.25 * wx, y0 + h_roof, y0 + h_roof + 0.65, cz - 0.28, cz + 0.28)
    for sx in (-0.22 * wx, 0.0, 0.22 * wx):
        yield 'gold_bright', cylinder_y(0.32, y0 + h_roof + 0.65, y0 + h_roof + 2.05, cx + sx, cz, sections=8, r_top=0.08)


def marpo_ri_and_white_palace():
    """Terraced Himalayan Marpo Ri granite crag, massive battered White Palace (Potrang Karpo) & zig-zag stairs!"""
    # Lhasa valley plinth
    yield 'valley', block(-62.0, 62.0, -1.6, 0.0, -40.0, 42.0)

    # Multi-tiered Sculpted Himalayan Granite Crag (`Marpo Ri`, rising 18 m beneath the Palace complex!)
    crag_tiers = [
        (0.0, 4.5, 112.0, 58.0, 'crag_dark'),
        (4.5, 9.5, 98.0, 48.0, 'crag'),
        (9.5, 14.5, 84.0, 39.0, 'crag_light'),
        (14.5, 19.0, 68.0, 31.0, 'crag'),
    ]
    for y0, y1, wx, wz, role in crag_tiers:
        # Subdivide each crag terrace into faceted rocky buttress ledges
        for k in range(10):
            xa = -0.5 * wx + k * (wx / 10.0)
            xb = xa + (wx / 10.0)
            jit = 1.6 * sin(k * 1.4 + y0)
            yield role if k % 2 == 0 else 'crag_dark', _battered_tibetan_block(
                0.5 * (xa + xb), 0.0, y0, y1, (wx / 10.0) + 0.2, wz + jit, (wx / 10.0) * 0.96, wz * 0.84 + jit
            )

    # 1. MASSIVE LOWER BATTERED WHITE FORTIFIED BASE WALL (`Shol` Retaining Bastion, y = 4.0..20.5 m)
    yield from _battered_facade_with_windows(0.0, 6.5, 4.5, 20.5, 76.0, 26.0, 2.8, 16, 6, 'white_wall', 'white_warm')

    # 2. ICONIC TWIN ZIG-ZAG CEREMONIAL STONE STAIRCASES climbing straight up the dramatic South Cliff Face!
    # Left (West) climbing stair ramp ascending Eastward from (-34, y=0) -> (+4, y=19.5) along z = +20.8!
    n_st = 28
    for s in range(n_st):
        f = s / n_st
        sy = (s + 1) * (19.5 / n_st)
        xa = -34.0 + s * (38.0 / n_st)
        xb = xa + (38.0 / n_st) + 0.08
        yield 'stair_stone' if s % 2 == 0 else 'white_warm', block(xa, xb, 0.0, sy, 18.8, 22.0)
        yield 'white_wall', block(xa, xb, sy, sy + 1.35, 21.3, 22.1)  # battered white outer stair parapet!
    # Right (East) climbing stair ramp ascending Westward from (+38, y=0) -> (+4, y=19.5) along z = +23.2!
    for s in range(n_st):
        sy = (s + 1) * (19.5 / n_st)
        xa = 38.0 - (s + 1) * (34.0 / n_st)
        xb = 38.0 - s * (34.0 / n_st) + 0.08
        yield 'stair_stone' if s % 2 == 0 else 'white_warm', block(xa, xb, 0.0, sy, 22.2, 25.0)
        yield 'white_wall', block(xa, xb, sy, sy + 1.35, 24.3, 25.1)
    # Central Ceremonial Stair Landing Bastion (`Deyang Shar` Gatehouse, x = 0..10, z = 19..25, y = 0..21)
    yield 'white_wall', _battered_tibetan_block(5.0, 21.8, 0.0, 20.2, 10.5, 7.2, 8.8, 6.0)
    yield 'penbe_crimson', block(0.5, 9.5, 20.2, 21.2, 18.7, 24.9)

    # 3. EAST & WEST WING TERRACED `WHITE PALACE` (`POTRANG KARPO`) BLOCKS (y = 18.0..34.5 m)!
    # East White Palace Wing (Dalai Lama's living quarters & Deyang Shar sunny courtyard, x = +24.0)
    yield from _battered_facade_with_windows(24.5, 1.5, 18.0, 33.8, 30.0, 22.0, 2.2, 10, 6, 'white_wall', 'white_warm')
    # East corner watchtower bastion (`Sharchen Chok`, x = +42.0)
    yield from _battered_facade_with_windows(41.5, 4.5, 8.0, 26.5, 11.5, 11.5, 1.4, 4, 5, 'white_warm', 'white_wall')

    # West White Palace Wing (Namgyal Monastery quarters, x = -24.5)
    yield from _battered_facade_with_windows(-24.5, 1.5, 18.0, 32.8, 29.0, 21.0, 2.1, 10, 6, 'white_wall', 'white_warm')
    # West corner watchtower bastion (`Nupchen Chok`, x = -42.0)
    yield from _battered_facade_with_windows(-41.5, 4.5, 8.0, 26.5, 11.5, 11.5, 1.4, 4, 5, 'white_warm', 'white_wall')

    # Flanking Warm-Ochre Yellow Administrative Wing (`Yabshi`) tucked right beside the Red Palace (x = -12.5)!
    yield from _battered_facade_with_windows(-12.5, 6.0, 20.0, 35.5, 12.5, 13.5, 1.2, 5, 5, 'ochre_yellow', 'ochre_warm')


def red_palace_and_golden_stupa():
    """Soaring Central Crimson Red Palace (Potrang Marpo), 5 Gilded Roofs, Tsokchen Hall & Fifth Dalai Lama Stupa!"""
    # 1. TOWERING CENTRAL CRIMSON `RED PALACE` (`POTRANG MARPO`, x in [-13.5..+14.5], z in [-11.5..+10.5], y = 20.0..41.5 m)!
    # Hollow interior housing the 48-pillar Tibetan Tsokchen Great Assembly Hall & towering Golden Funerary Stupa!
    yield from _battered_facade_with_windows(0.5, -0.5, 20.0, 40.5, 28.5, 21.5, 2.1, 10, 8,
                                             'red_palace', 'red_dark', hollow=True, front_z_sign=1)
    # Upper stepped Red Palace Sanctuary Pavilion (`Sasum Namgyal`, y = 40.5..46.0 m)!
    yield from _battered_facade_with_windows(0.5, -2.5, 40.5, 46.2, 16.5, 13.5, 0.9, 6, 3,
                                             'red_palace', 'red_dark', hollow=False, front_z_sign=1)

    # 2. FIVE GLEAMING GILDED-BRONZE UPTURNED TIBETAN PAGODA ROOFS (`GYANAK`) CROWNING THE RED PALACE SKYLINE!
    yield from _golden_tibetan_roof(0.5, -2.5, 47.7, 15.8, 12.6, 4.2)      # Central High Sovereign Golden Roof!
    yield from _golden_tibetan_roof(-9.8, -0.5, 42.0, 8.8, 8.2, 3.0)       # West Stupa Golden Roof
    yield from _golden_tibetan_roof(10.8, -0.5, 42.0, 8.8, 8.2, 3.0)       # East Stupa Golden Roof
    yield from _golden_tibetan_roof(-5.5, 5.5, 42.0, 7.6, 6.8, 2.7)        # South-West Pavilion Golden Roof
    yield from _golden_tibetan_roof(6.5, 5.5, 42.0, 7.6, 6.8, 2.7)         # South-East Pavilion Golden Roof

    # 3. INTERIOR `TSOKCHEN` GREAT ASSEMBLY HALL & 14-METRE GOLDEN FUNERARY CHORTEN STUPA OF THE 5TH DALAI LAMA!
    # Interior stone floor deck inside the hollow Red Palace at y = 21.0 m
    yield 'hall_floor', block(-12.5, 13.5, 20.0, 21.0, -10.5, 9.5)
    # 16 Vermilion-and-Gold Tibetan Assembly Hall Pillars supporting carved wooden roof brackets!
    for px in (-9.5, -4.5, 5.5, 10.5):
        for pz in (-7.2, -2.4, 2.4, 6.4):
            yield 'red_dark', cylinder_y(0.36, 21.0, 32.5, px, pz, sections=10)
            yield 'gold_bright', block(px - 0.65, px + 0.65, 32.5, 33.2, pz - 0.65, pz + 0.65)
    # Towering 14.5-metre Gilded-Gold Funerary CHORTEN STUPA enshrined at the heart of the Red Palace (x=0.5, z=-1.5)!
    sx, sz = 0.5, -1.5
    # Stepped Lion-Throne Square Base -> Bulbous Golden Bumpa Dome -> 13 Stepped Enlightenment Rings -> Sun-Moon Finial!
    for st, (hw, y_a, y_b) in enumerate(((3.4, 21.0, 22.8), (2.9, 22.8, 24.4), (2.4, 24.4, 25.8))):
        yield 'gold_roof' if st % 2 == 0 else 'gold_bright', block(sx - hw, sx + hw, y_a, y_b, sz - hw, sz + hw)
    yield 'gold_bright', cylinder_y(2.15, 25.8, 28.2, sx, sz, sections=16, r_top=2.45)  # Bumpa swelling belly
    yield 'gold_roof', cylinder_y(2.45, 28.2, 30.8, sx, sz, sections=16, r_top=1.55)    # Bumpa crown
    yield 'gold_bright', block(sx - 1.35, sx + 1.35, 30.8, 32.0, sz - 1.35, sz + 1.35)  # Harmika
    for r_i in range(7):
        ry = 32.0 + r_i * 0.48
        rr = 1.15 * (1.0 - 0.11 * r_i)
        yield 'gold_bright' if r_i % 2 == 0 else 'gold_roof', cylinder_y(rr, ry, ry + 0.44, sx, sz, sections=12, r_top=rr * 0.90)
    yield 'gold_bright', cylinder_y(0.32, 35.36, 37.2, sx, sz, sections=10, r_top=0.06)  # Crown spire!


def members():
    """Yield watertight (role, Trimesh) Himalayan granite, whitewashed masonry, crimson & gold members of Potala Palace."""
    yield from marpo_ri_and_white_palace()
    yield from red_palace_and_golden_stupa()
