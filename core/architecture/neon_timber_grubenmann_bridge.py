"""Swiss Grubenmann Covered Timber Arch Viaduct (18th-century Wettingen / Limmat type).

Monumental 54 m clear single-span polygonal-arch laminated hanging-truss covered bridge
spanning an Alpine river gorge in Y-up metres:
- Deep rocky Alpine river gorge with turquoise water and cut-stone masonry bastion abutments
  with granite skewback arch seats (Kaempfer) and arched timber-hooded bridge portals
- Colossal 5-layer laminated oak/larch composite arch ribs (total depth 1.30 m) rising 9.8 m
  from abutment skewbacks (x=+/-27 m, y=-3.2 m) to crown (x=0, y=+6.6 m)
- Integrated polygonal straining-beam & diagonal strut truss (Sprengwerk + Haengewerk)
  clamped by 17 pairs of vertical hanger-posts (Haengesaeulen), wrought-iron stirrups & bolts
- Authentic Grubenmann sawtooth-indented laminated scarf joint (Verzahnung) with conjugate
  interlocking teeth, oak shear wedges, clamping hangers & iron straps
- Heavy timber deck transoms, planked carriageway, horizontal overhead wind-bracing,
  protective slatted gallery walls with rhythmic lookout openings, and overhanging
  Swiss larch-shingle half-hipped (Krueppelwalm) roof.
"""
from math import cos, pi, sin, sqrt
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

HALF_SPAN = 27.0     # 54 m clear single-arch span!
TRUSS_Z = 4.25       # Half-width between the two colossal side arch-truss walls
N_BAYS = 18          # 18 bays * 3.0 m = 54.0 m
BAY_W = 3.0
DECK_Y = 0.0
EAVE_Y = 7.15
RIDGE_Y = 10.75


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def arch_y(x):
    """Parabolic centerline soffit height of the 5-layer laminated Grubenmann arch."""
    # Passes through (-27, -3.2), (0, 5.4), (+27, -3.2) -> rise = 8.6 m, crown top = 6.60 m (clears eave 7.15 m!)
    t = x / HALF_SPAN
    return 5.40 - 8.60 * (t * t)


def verzahnung_arch_joint():
    """Precision Grubenmann sawtooth-indented laminated arch joint (Verzahnung) + clamping hanger.

    Centered at origin (0, 0, 0), arch tangent along X, depth along Y, width along Z:
    1. heel    — lower oak arch lamina (y in [-0.40, +0.06]) with 3 crisp sawtooth shear teeth on top
    2. toe     — upper oak arch lamina (y in [-0.06, +0.40]) with exact conjugate sawtooth underside
    3. hanger_f / hanger_b — twin vertical clamping hanger-posts straddling Z in [-0.52, -0.28] and [0.28, 0.52]
    4. strap_t / strap_b   — forged wrought-iron stirrup straps clamping top & bottom of the laminated rib
    5. bolt (x3)           — three wrought-iron transverse through-bolts tying hangers & laminations
    6. key (x2)            — twin opposed tapered hardwood wedges tightening the stirrup pack
    """
    # Exact 3-tooth sawtooth seam running from x = -2.1 to x = +2.1
    # Each tooth ramps gently upward from -0.06 to +0.06 over 1.2 m, then drops vertically back to -0.06
    teeth = [
        (-2.10, -0.06), (-1.50, 0.06), (-1.50, -0.06),
        (-0.30,  0.06), (-0.30, -0.06),
        ( 0.90,  0.06), ( 0.90, -0.06),
        ( 2.10,  0.06),
    ]
    # 1. Lower lamina (heel): bottom flat at y = -0.42, top follows sawtooth profile
    heel_prof = [(-2.10, -0.42), (2.10, -0.42), *reversed(teeth)]
    yield 'heel', extrude_profile(heel_prof, 0.56)

    # 2. Upper lamina (toe): bottom follows exact conjugate sawtooth profile, top flat at y = +0.42
    toe_prof = [*teeth, (2.10, 0.42), (-2.10, 0.42)]
    yield 'toe', extrude_profile(toe_prof, 0.56)

    # 3. Twin vertical clamping hanger-posts (Haengesaeulen) straddling the rib at z = +/- 0.40
    yield 'hanger', block(-0.20, 0.20, -1.65, 1.45, -0.52, -0.28)
    yield 'hanger', block(-0.20, 0.20, -1.65, 1.45,  0.28,  0.52)

    # 4. Forged wrought-iron clamping stirrup straps across top (y=+0.42..0.52) & bottom (y=-0.52..-0.42)
    yield 'iron', block(-0.22, 0.22, 0.42, 0.52, -0.58, 0.58)
    yield 'iron', block(-0.22, 0.22, -0.52, -0.42, -0.58, 0.58)

    # 5. Three transverse wrought-iron through-bolts tying the clamping hangers and arch rib
    for by in (-0.95, 0.0, 0.95):
        yield 'bolt', block(-0.055, 0.055, by - 0.055, by + 0.055, -0.64, 0.64)

    # 6. Twin opposed tapered hardwood tightening wedges (Keile) seated between strap_t and upper lamina
    for upper in (False, True):
        w = block(-0.18, 0.18, 0.52, 0.66, -0.34, 0.34)
        mask = (w.vertices[:, 1] < 0.58) if upper else (w.vertices[:, 1] > 0.58)
        w.vertices[mask, 1] = 0.59 + 0.05 * w.vertices[mask, 2]
        yield 'key', w


def _gorge_and_abutments():
    """Deep Alpine rocky river gorge, turquoise river, and rusticated cut-stone bridge abutments."""
    # Turquoise Alpine river rushing at y = -10.4 .. -9.8
    yield 'river', block(-40.0, 40.0, -10.8, -9.8, -18.0, 18.0)

    # Stepped rocky gorge cliffs descending into the river on both banks (|x| >= 26.5)
    for s in (-1, 1):
        for tier in range(6):
            x_in = 25.4 + tier * 0.45
            x_out = 40.0
            y0 = -10.8 + tier * 1.45
            y1 = y0 + 1.55
            lo, hi = sorted((s * x_in, s * x_out))
            yield ('rock' if tier % 2 else 'rockDark'), block(lo, hi, y0, y1, -18.0, 18.0)

        # Massive rusticated cut-stone masonry abutment pier (|x| in [26.8, 35.5], y in [-9.8, 0.0])
        for c_i in range(10):
            y0 = -9.8 + c_i * 0.98
            y1 = y0 + 0.98
            batter = 0.12 * (9 - c_i)
            lo, hi = sorted((s * (26.8 - batter), s * 35.8))
            yield ('ashlar' if c_i % 2 else 'ashlarDark'), block(
                lo, hi, y0, y1, -(TRUSS_Z + 1.45 + batter), TRUSS_Z + 1.45 + batter
            )

        # Granite arch skewback springer block (Kaempfer) seated cleanly at (s*26.8, y=-3.6..-1.8)
        lo_sk, hi_sk = sorted((s * 26.1, s * 27.6))
        for sz in (-TRUSS_Z, TRUSS_Z):
            yield 'granite', block(lo_sk, hi_sk, -3.75, -1.75, sz - 0.65, sz + 0.65)

        # Approach roadway deck & stone parapet walls atop both abutments (|x| in [27.0, 39.5])
        lo_r, hi_r = sorted((s * 27.0, s * 39.5))
        yield 'paving', block(lo_r, hi_r, -0.35, 0.0, -TRUSS_Z - 1.2, TRUSS_Z + 1.2)
        for sz in (-1, 1):
            yield 'ashlar', block(lo_r, hi_r, 0.0, 1.25, sz * (TRUSS_Z + 0.75) - 0.35, sz * (TRUSS_Z + 0.75) + 0.35)
            yield 'granite', block(lo_r, hi_r, 1.25, 1.45, sz * (TRUSS_Z + 0.75) - 0.42, sz * (TRUSS_Z + 0.75) + 0.42)

        # Stone masonry portal piers flanking the timber bridge entrance at x = s * 27.2
        lo_p, hi_p = sorted((s * 26.7, s * 28.0))
        for sz in (-1, 1):
            yield 'ashlar', block(lo_p, hi_p, 0.0, EAVE_Y + 0.3, sz * (TRUSS_Z + 0.4) - 0.65, sz * (TRUSS_Z + 0.4) + 0.65)
            yield 'granite', block(lo_p - 0.08, hi_p + 0.08, EAVE_Y + 0.25, EAVE_Y + 0.55,
                                   sz * (TRUSS_Z + 0.4) - 0.75, sz * (TRUSS_Z + 0.4) + 0.75)


def _laminated_arch_truss(z_wall):
    """One colossal Grubenmann side wall: 5-layer laminated arch + polygonal straining truss + hangers."""
    # 1. Colossal 5-Layer Laminated Oak Arch Rib (x in [-27.0, +27.0], 18 segments * 5 layers = 90 beams!)
    layer_h = 0.24
    for i in range(N_BAYS):
        x0 = -HALF_SPAN + i * BAY_W
        x1 = x0 + BAY_W
        y0 = arch_y(x0)
        y1 = arch_y(x1)
        for layer in range(5):
            ly = layer * layer_h
            # Subtle sawtooth step indentation cue between adjacent laminations
            rib = hex_solid(np.column_stack((
                x0 + BAY_W * _U,
                y0 + (y1 - y0) * _U + ly + (layer_h - 0.015) * _V,
                z_wall - 0.28 + 0.56 * _W,
            )))
            yield ('archrib' if (layer + i) % 2 == 0 else 'archribAlt'), rib

        # Heavy lower horizontal deck tension chord (y = -0.68 .. 0.0)
        yield 'chord', block(x0, x1, -0.68, -0.04, z_wall - 0.28, z_wall + 0.28)
        # Upper gallery eaves plate (y = 5.10 .. 5.50)
        yield 'plate', block(x0, x1, EAVE_Y - 0.35, EAVE_Y + 0.05, z_wall - 0.24, z_wall + 0.24)

        # Diagonal Sprengwerk struts inside the polygonal hanging truss bays
        # Outer bays slope upward toward crown; inner bays carry counter-bracing X-struts
        if i < N_BAYS // 2:
            ya, yb = 0.0, min(EAVE_Y - 0.35, max(2.8, arch_y(x1) + 0.65))
        else:
            ya, yb = min(EAVE_Y - 0.35, max(2.8, arch_y(x0) + 0.65)), 0.0
        strut = hex_solid(np.column_stack((
            x0 + BAY_W * _U,
            ya + (yb - ya) * _U + 0.32 * _V,
            z_wall - 0.14 + 0.28 * _W,
        )))
        yield 'strut', strut

    # Polygonal upper straining beams (Spannriegel) spanning across the central 10 bays
    for x0, x1, y_lo, y_hi in (
        (-27.0, -15.0, -1.6, 5.65),
        (-15.0,  15.0,  5.65, 5.65),
        ( 15.0,  27.0,  5.65, -1.6),
    ):
        sb = hex_solid(np.column_stack((
            x0 + (x1 - x0) * _U,
            y_lo + (y_hi - y_lo) * _U + 0.34 * _V,
            z_wall - 0.20 + 0.40 * _W,
        )))
        yield 'strut', sb

    # 2. 17 Pairs of Vertical Clamping Hanger-Posts (Haengesaeulen) + Forged Iron Straps & Bolts!
    for i in range(1, N_BAYS):
        x = -HALF_SPAN + i * BAY_W
        ay = arch_y(x)
        y_bot = min(-1.32, ay - 0.35)
        y_top = max(EAVE_Y + 0.15, ay + 5 * layer_h + 0.25)
        # Twin clamping posts on inner & outer faces of the laminated arch rib
        for side_z in (-1, 1):
            hz = z_wall + side_z * 0.40
            yield 'hanger', block(x - 0.17, x + 0.17, y_bot, y_top, hz - 0.11, hz + 0.11)
        # Forged wrought-iron stirrup straps clamping the 5-layer laminated arch + lower transom strap
        yield 'iron', block(x - 0.20, x + 0.20, ay - 0.14, ay - 0.02, z_wall - 0.56, z_wall + 0.56)
        yield 'iron', block(x - 0.20, x + 0.20, ay + 5 * layer_h, ay + 5 * layer_h + 0.12, z_wall - 0.56, z_wall + 0.56)
        yield 'iron', block(x - 0.20, x + 0.20, -1.36, -1.24, z_wall - 0.56, z_wall + 0.56)
        # Transverse iron through-bolts tying the clamping hangers
        for by in (ay + 0.65, -0.35, EAVE_Y - 0.15):
            yield 'bolt', block(x - 0.06, x + 0.06, by - 0.06, by + 0.06, z_wall - 0.60, z_wall + 0.60)
        # Oak tightening key wedge atop the arch stirrup
        yield 'key', block(x - 0.14, x + 0.14, ay + 5 * layer_h + 0.12, ay + 5 * layer_h + 0.22, z_wall - 0.34, z_wall + 0.34)


def _deck_gallery_and_roof():
    """Transverse deck transoms, oak carriageway, slatted gallery walls, wind-bracing & Swiss shingle roof."""
    # 1. Heavy Transverse Deck Transoms suspended beneath the clamping hanger-posts (x = -27 .. +27, every 3 m)
    for i in range(N_BAYS + 1):
        x = -HALF_SPAN + i * BAY_W
        yield 'transom', block(x - 0.22, x + 0.22, -1.24, -0.68, -TRUSS_Z - 0.95, TRUSS_Z + 0.95)
        # Diagonal knee-braces stabilizing the overhead tie-beam against lateral wind sway
        yield 'tie', block(x - 0.16, x + 0.16, EAVE_Y + 0.05, EAVE_Y + 0.42, -TRUSS_Z - 0.45, TRUSS_Z + 0.45)
        yield 'king', block(x - 0.15, x + 0.15, EAVE_Y + 0.42, RIDGE_Y - 0.15, -0.15, 0.15)
        for sz in (-1, 1):
            kb = hex_solid(np.column_stack((
                x - 0.10 + 0.20 * _U,
                EAVE_Y - 1.25 + 1.35 * _W + 0.18 * _V,
                sz * (TRUSS_Z - 0.24 - 1.15 * _W),
            )))
            yield 'strut', kb
            # Diagonal king-post roof struts
            ks = hex_solid(np.column_stack((
                x - 0.10 + 0.20 * _U,
                EAVE_Y + 0.45 + 1.85 * _W + 0.18 * _V,
                sz * (0.14 + 2.45 * _W),
            )))
            yield 'strut', ks

    # 2. Longitudinal Deck Stringer Joists & Transverse Oak Carriageway Plank Deck
    for j in range(-5, 6):
        jz = j * 0.72
        yield 'joist', block(-HALF_SPAN, HALF_SPAN, -0.68, -0.22, jz - 0.12, jz + 0.12)
    # Transverse heavy oak roadway planks (180 planks across 54 m!)
    for k in range(180):
        px = -HALF_SPAN + k * (2 * HALF_SPAN / 180.0)
        yield ('board' if k % 2 else 'boardAlt'), block(px, px + 0.285, -0.22, 0.0, -TRUSS_Z + 0.45, TRUSS_Z - 0.45)
    # Raised timber wheel-guard curbs along both sides of carriageway
    for sz in (-1, 1):
        yield 'chord', block(-HALF_SPAN, HALF_SPAN, 0.0, 0.26, sz * (TRUSS_Z - 0.65) - 0.16, sz * (TRUSS_Z - 0.65) + 0.16)

    # 3. Overhead Horizontal Wind-Bracing (X-bracing in the tie-beam plane y = 5.45) & Ridge Purlin
    yield 'plate', block(-HALF_SPAN - 1.2, HALF_SPAN + 1.2, RIDGE_Y - 0.18, RIDGE_Y + 0.18, -0.16, 0.16)
    for i in range(N_BAYS):
        x0 = -HALF_SPAN + i * BAY_W
        for d in (-1, 1):
            wb = hex_solid(np.column_stack((
                x0 + BAY_W * _U,
                EAVE_Y + 0.12 + 0.18 * _V,
                d * (-TRUSS_Z + 0.5 + (2 * TRUSS_Z - 1.0) * _U) + 0.16 * _W,
            )))
            yield 'windbrace', wb

    # 4. Protective Slatted Gallery Side Cladding (lower wainscot + open scenic arch-viewing gallery windows!)
    for sz in (-1, 1):
        gz = sz * (TRUSS_Z + 0.56)
        # Protective vertical timber board-and-batten wainscot (y = 0.0 .. 1.45)
        for k in range(108):
            cx = -HALF_SPAN + k * (54.0 / 108.0)
            yield ('cladding' if k % 3 else 'claddingDark'), block(cx, cx + 0.46, -0.10, 1.42, gz - 0.05, gz + 0.05)
        # Continuous windowsill rail & upper cornice fascia board leaving tall arched viewing gallery open!
        yield 'plate', block(-HALF_SPAN, HALF_SPAN, 1.42, 1.58, gz - 0.09, gz + 0.09)
        yield 'claddingDark', block(-HALF_SPAN - 0.8, HALF_SPAN + 0.8, EAVE_Y - 0.55, EAVE_Y + 0.15, gz - 0.06, gz + 0.06)

    # 5. Steep Overhanging Swiss Larch-Shingle Roof (Krueppelwalm half-hipped gables at both ends!)
    roof_half_z = TRUSS_Z + 1.85  # Deep 1.6 m eaves overhang protecting the laminated arch from alpine rain
    roof_eave_y = EAVE_Y - 0.50
    # Common rafters spaced every 0.75 m (74 pairs)
    for k in range(75):
        rx = -HALF_SPAN - 0.75 + k * ((55.5) / 74.0)
        for sz in (-1, 1):
            raf = hex_solid(np.column_stack((
                rx - 0.08 + 0.16 * _U,
                RIDGE_Y - (RIDGE_Y - roof_eave_y) * _W + 0.22 * _V,
                sz * roof_half_z * _W,
            )))
            yield 'rafter', raf

    # Overlapping larch shingle roof courses (12 courses per slope * 84 bays * 2 slopes = 2,016 shingles!)
    n_x_sh = 84
    n_z_sh = 12
    for sz in (-1, 1):
        for j in range(n_z_sh):
            t0, t1 = j / n_z_sh, (j + 1) / n_z_sh
            t = t0 + (t1 - t0) * _W  # 0 at ridge, 1 at eave
            z_pos = sz * roof_half_z * t
            y_pos = RIDGE_Y + 0.22 - (RIDGE_Y - roof_eave_y) * t
            for k in range(n_x_sh):
                x0 = -HALF_SPAN - 1.35 + k * (56.7 / n_x_sh)
                x1 = x0 + (56.7 / n_x_sh)
                role = ('shake', 'larch', 'shakeDark')[(k * 5 + j * 3) % 3]
                yield role, hex_solid(np.column_stack((
                    x0 + (x1 - x0) * _U,
                    y_pos + 0.10 * _V,
                    z_pos,
                )))

    # Ridge cap & half-hipped timber gable tympanums at both bridge portals (x = +/- 28.0)
    yield 'ridge', block(-HALF_SPAN - 1.45, HALF_SPAN + 1.45, RIDGE_Y + 0.28, RIDGE_Y + 0.56, -0.20, 0.20)
    for sx in (-1, 1):
        px = sx * (HALF_SPAN + 0.85)
        for k in range(-10, 10):
            z0 = k * (TRUSS_Z / 10.0)
            z1 = z0 + (TRUSS_Z / 10.0) - 0.03
            y_top = RIDGE_Y + 0.15 - abs(0.5 * (z0 + z1)) * ((RIDGE_Y - roof_eave_y) / roof_half_z)
            if y_top > EAVE_Y:
                yield 'cladding', block(px - 0.10, px + 0.10, EAVE_Y, y_top, z0, z1)
        # Carved wooden heraldic portal arch lintel at entry
        yield 'archrib', block(px - 0.18, px + 0.18, EAVE_Y - 0.45, EAVE_Y + 0.15, -TRUSS_Z - 0.4, TRUSS_Z + 0.4)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Swiss Grubenmann Covered Viaduct."""
    yield from _gorge_and_abutments()
    for sz in (-TRUSS_Z, TRUSS_Z):
        yield from _laminated_arch_truss(sz)
    yield from _deck_gallery_and_roof()
