"""Korean Changdeokgung Injeongjeon Imperial Throne Hall (Seoul, Joseon Dynasty, NT #225).

Monumental 5x4 bay double-eaved Joseon royal timber throne hall in Y-up metres:
- Double-tiered dressed granite woldae ceremonial terrace with carved balustrades,
  triple royal staircase with central phoenix dapdo ramp, stone courtyard rank markers
  (pumgyeseok), and bronze courtyard water cauldrons (deumeu)
- Crimson entasis columns (baeheullim) on granite plinths, dancheong green-red-blue
  polychrome architraves, and dense multi-tier dapo intercolumnar bracket clusters
  featuring curved soeseo (ox-tongue) salmi levers, cheomcha arms, judo & soro blocks
- Double sweeping Korean paljak (hip-and-gable) dark charcoal giwa tile roofs with
  upturned cheoma corners, exposed fan-laid seokkarae rafters, white-plastered yangseong
  ridges, sculpted japsang ridge guardian figures, and gilded royal ihwa (plum-blossom) crests
- Open double-height interior throne chamber with exposed daedeulbo main tie-beams,
  raised crimson-and-gold eojwa royal throne, towering coffered datjib baldachin canopy,
  and iconic Irworobongdo (Sun, Moon & Five Peaks) folding screen.
"""
from math import cos, pi, sin, tau
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import _U, _V, _W, block, solid

WOLDAE_TOP = 3.2
LOWER_EAVE_Y = 8.8
UPPER_EAVE_Y = 14.4


def hex_solid(vertices):
    m = solid(vertices)
    if m.volume < 0.0:
        m.invert()
    return m


def rot_y(mesh, angle):
    c, s = cos(angle), sin(angle)
    mesh.vertices = mesh.vertices @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return mesh


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, sections=16):
    m = trimesh.creation.cylinder(radius=radius, height=y1 - y0, sections=sections)
    m.apply_transform([
        [1.0, 0.0, 0.0, x],
        [0.0, 0.0, 1.0, 0.5 * (y0 + y1)],
        [0.0, -1.0, 0.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return m


def dapo_bracket(scale=1.0):
    """Authentic Joseon multi-tier dapo bracket set with curved soeseo (ox-tongue) salmi levers.

    Local frame: +Z projects outward toward eave, X runs along wall face, Y is up.
    Precision interlocking pieces:
    1. judo     — main square capital block with top cross-rebate seat
    2. cheomcha — lower transverse curved bracket arm along X, center-notched on top
    3. salmi1   — lower projecting ox-tongue (soeseo) lever arm along +Z, notched onto cheomcha
    4. cheomcha2 — wider upper transverse bracket arm along X, seated in salmi1 top notch
    5. salmi2   — upper longer ox-tongue (soeseo) cantilever lever arm sweeping past salmi1
    6. soro (x5) — five square bearing blocks capping the transverse & cantilever tips
    """
    s = scale
    # 1. Judo (capital block, base y=0, top y=0.22, inner notch floor y=0.12)
    judo_prof = [
        (-0.22 * s, 0.0), (0.22 * s, 0.0), (0.26 * s, 0.22 * s),
        (0.10 * s, 0.22 * s), (0.10 * s, 0.12 * s), (-0.10 * s, 0.12 * s),
        (-0.10 * s, 0.22 * s), (-0.26 * s, 0.22 * s),
    ]
    yield 'judo', extrude_profile(judo_prof, 0.44 * s)

    # 2. Lower cheomcha (transverse arm along X, y in [0.12, 0.36], top notch at y=0.26)
    ch1_prof = [
        (-0.72 * s, 0.26 * s), (-0.56 * s, 0.16 * s), (-0.10 * s, 0.16 * s),
        (-0.10 * s, 0.12 * s), (0.10 * s, 0.12 * s), (0.10 * s, 0.16 * s),
        (0.56 * s, 0.16 * s), (0.72 * s, 0.26 * s), (0.72 * s, 0.36 * s),
        (0.10 * s, 0.36 * s), (0.10 * s, 0.26 * s), (-0.10 * s, 0.26 * s),
        (-0.10 * s, 0.36 * s), (-0.72 * s, 0.36 * s),
    ]
    yield 'cheomcha', extrude_profile(ch1_prof, 0.20 * s)

    # 3. Lower salmi1 (Korean curved ox-tongue soeseo nose sweeping forward & downward along +Z)
    sal1_prof = [
        (-0.62 * s, 0.26 * s), (0.52 * s, 0.26 * s), (0.88 * s, 0.18 * s),
        (0.96 * s, 0.28 * s), (0.72 * s, 0.48 * s), (0.10 * s, 0.50 * s),
        (0.10 * s, 0.40 * s), (-0.10 * s, 0.40 * s), (-0.10 * s, 0.50 * s),
        (-0.62 * s, 0.50 * s),
    ]
    sal1 = extrude_profile(sal1_prof, 0.20 * s)
    x, y, z = sal1.vertices.T
    sal1.vertices = np.column_stack((-z, y, x))
    yield 'salmi', sal1

    # 4. Upper cheomcha2 (wider transverse arm along X, seated at y=0.40, top y=0.64)
    ch2_prof = [
        (-0.96 * s, 0.54 * s), (-0.78 * s, 0.44 * s), (-0.10 * s, 0.44 * s),
        (-0.10 * s, 0.40 * s), (0.10 * s, 0.40 * s), (0.10 * s, 0.44 * s),
        (0.78 * s, 0.44 * s), (0.96 * s, 0.54 * s), (0.96 * s, 0.64 * s),
        (0.10 * s, 0.64 * s), (0.10 * s, 0.54 * s), (-0.10 * s, 0.54 * s),
        (-0.10 * s, 0.64 * s), (-0.96 * s, 0.64 * s),
    ]
    yield 'cheomchaUpper', extrude_profile(ch2_prof, 0.20 * s)

    # 5. Upper salmi2 (longer projecting ox-tongue lever sweeping out to Z=+1.34)
    sal2_prof = [
        (-0.74 * s, 0.54 * s), (0.86 * s, 0.54 * s), (1.28 * s, 0.44 * s),
        (1.36 * s, 0.56 * s), (1.06 * s, 0.78 * s), (-0.74 * s, 0.78 * s),
    ]
    sal2 = extrude_profile(sal2_prof, 0.20 * s)
    x, y, z = sal2.vertices.T
    sal2.vertices = np.column_stack((-z, y, x))
    yield 'salmiUpper', sal2

    # 6. Five soro small square bearing blocks capping the arms & cantilevered nose
    for sx in (-0.58 * s, 0.58 * s):
        yield 'soro', block(sx - 0.10 * s, sx + 0.10 * s, 0.36 * s, 0.46 * s, -0.11 * s, 0.11 * s)
    for sx in (-0.82 * s, 0.82 * s):
        yield 'soro', block(sx - 0.10 * s, sx + 0.10 * s, 0.64 * s, 0.74 * s, -0.11 * s, 0.11 * s)
    yield 'soro', block(-0.11 * s, 0.11 * s, 0.78 * s, 0.88 * s, 0.74 * s, 0.96 * s)


def _woldae_terrace_and_courtyard():
    """Royal granite courtyard (madang), pumgyeseok rank stones, double-tier woldae & dapdo ramp."""
    # Granite courtyard apron (y = -0.35 .. 0.0)
    yield 'courtyard', block(-24.0, 24.0, -0.40, 0.0, -25.0, 18.0)
    # Central raised royal granite walkway (eodo) leading toward the throne hall stairs
    yield 'graniteLight', block(-2.2, 2.2, -0.02, 0.12, -24.5, -12.0)
    # 12 pairs of Joseon court official rank marker stones (pumgyeseok) flanking the royal walkway
    for side in (-1, 1):
        for k in range(6):
            rz = -23.0 + k * 1.75
            rx = side * 3.35
            yield 'granite', block(rx - 0.16, rx + 0.16, 0.0, 0.22, rz - 0.16, rz + 0.16)
            yield 'graniteLight', block(rx - 0.10, rx + 0.10, 0.22, 0.98, rz - 0.09, rz + 0.09)

    # Double-tiered dressed granite woldae terrace (lower y=0..1.6, upper y=1.6..3.2)
    tiers = (
        (17.2, 12.2, 0.0, 1.6),
        (14.0, 9.6,  1.6, WOLDAE_TOP),
    )
    for t_i, (hw, hd, y0, y1) in enumerate(tiers):
        # Dressed stone masonry blocks around perimeter + core slab
        yield ('granite' if t_i == 0 else 'graniteLight'), block(-hw, hw, y0, y1 - 0.16, -hd, hd)
        yield 'graniteCap', block(-hw - 0.15, hw + 0.15, y1 - 0.16, y1, -hd - 0.15, hd + 0.15)

        # Carved granite stone balustrades (nangan) around terrace perimeter
        # Front (-Z) leaves central royal triple-stair opening x in [-4.0, 4.0]
        for x in np.linspace(-hw + 0.4, hw - 0.4, 15 if t_i == 0 else 13):
            if abs(x) > 4.2:
                yield 'graniteLight', block(x - 0.11, x + 0.11, y1, y1 + 1.02, -hd + 0.10, -hd + 0.32)
            yield 'graniteLight', block(x - 0.11, x + 0.11, y1, y1 + 1.02, hd - 0.32, hd - 0.10)
        for z in np.linspace(-hd + 0.4, hd - 0.4, 11 if t_i == 0 else 9):
            for s in (-1, 1):
                yield 'graniteLight', block(s * (hw - 0.21) - 0.11, s * (hw - 0.21) + 0.11, y1, y1 + 1.02, z - 0.11, z + 0.11)
        # Balustrade top & mid stone rails
        for lo, hi in ((-hw + 0.3, -4.3), (4.3, hw - 0.3)):
            yield 'graniteCap', block(lo, hi, y1 + 0.78, y1 + 0.94, -hd + 0.14, -hd + 0.28)
            yield 'granite', block(lo, hi, y1 + 0.34, y1 + 0.46, -hd + 0.16, -hd + 0.26)
        yield 'graniteCap', block(-hw + 0.3, hw - 0.3, y1 + 0.78, y1 + 0.94, hd - 0.28, hd - 0.14)
        for s in (-1, 1):
            yield 'graniteCap', block(s * (hw - 0.21) - 0.08, s * (hw - 0.21) + 0.08, y1 + 0.78, y1 + 0.94, -hd + 0.3, hd - 0.3)

        # Corner sculpted granite guardian posts (haetae / corner finials)
        for sx in (-1, 1):
            for sz in (-1, 1):
                yield 'graniteCap', block(sx * (hw - 0.2) - 0.24, sx * (hw - 0.2) + 0.24,
                                          y1, y1 + 1.48, sz * (hd - 0.2) - 0.24, sz * (hd - 0.2) + 0.24)

        # Triple royal front staircase: twin stair flights flanking the central carved phoenix dapdo ramp!
        n_steps = 8
        for k in range(n_steps):
            sz_lo = -hd - 2.8 + k * (2.8 / n_steps)
            sz_hi = sz_lo + (2.8 / n_steps)
            sy = y0 + (k + 1) * ((y1 - y0) / n_steps)
            for s in (-1, 1):
                lo_x, hi_x = sorted((s * 1.35, s * 3.85))
                yield 'graniteLight', block(lo_x, hi_x, y0, sy, sz_lo, sz_hi)
        # Central royal carved granite phoenix ramp (dapdo) at x in [-1.25, +1.25]
        dapdo = hex_solid(np.column_stack((
            -1.25 + 2.50 * _U,
            y0 + (y1 - y0) * _W + 0.18 * _V,
            -hd - 2.85 + 2.85 * _W,
        )))
        yield 'graniteCap', dapdo
        # Ramp side cheek walls (somatdol)
        for sx in (-4.0, -1.30, 1.30, 4.0):
            cheek = hex_solid(np.column_stack((
                sx - 0.14 + 0.28 * _U,
                y0 + (y1 - y0) * _W + 0.58 * _V,
                -hd - 2.95 + 2.95 * _W,
            )))
            yield 'granite', cheek

    # Twin ritual cast-bronze water cauldrons (deumeu) on front upper terrace corners
    for sx in (-11.6, 11.6):
        yield 'bronze', cylinder_y(0.55, WOLDAE_TOP, WOLDAE_TOP + 0.85, x=sx, z=-8.4, sections=14)
        yield 'gold', cylinder_y(0.60, WOLDAE_TOP + 0.72, WOLDAE_TOP + 0.86, x=sx, z=-8.4, sections=14)


def _timber_frame_and_throne_chamber():
    """5x4 bay crimson columns, dancheong friezes, lattice screens, daedeulbo beams & eojwa throne."""
    # Outer 5x4 bay perimeter column grid: X = [-11.0, -6.6, -2.2, 2.2, 6.6, 11.0], Z = [-7.6, -3.8, 0.0, 3.8, 7.6]
    xs_out = (-11.0, -6.6, -2.2, 2.2, 6.6, 11.0)
    zs_out = (-7.6, -3.8, 0.0, 3.8, 7.6)

    # Outer perimeter crimson entasis columns (y = WOLDAE_TOP .. LOWER_EAVE_Y - 0.45)
    for x in xs_out:
        for z in zs_out:
            if abs(x) < 10.5 and abs(z) < 7.0:
                continue  # Interior handled by tall goju columns
            yield 'granite', cylinder_y(0.46, WOLDAE_TOP, WOLDAE_TOP + 0.34, x=x, z=z, sections=14)
            yield 'column', cylinder_y(0.32, WOLDAE_TOP + 0.34, LOWER_EAVE_Y - 0.42, x=x, z=z, sections=16)
            yield 'dancheongGreen', cylinder_y(0.35, LOWER_EAVE_Y - 0.80, LOWER_EAVE_Y - 0.52, x=x, z=z, sections=16)

    # 8 Towering Inner High Columns (goju) rising unbroken through double-height chamber to upper eaves!
    xs_in = (-6.6, -2.2, 2.2, 6.6)
    zs_in = (-3.8, 3.8)
    for x in xs_in:
        for z in zs_in:
            # Omit front-center pair (x=+/-2.2, z=-3.8) only? No, keep royal open nave by using 8 perimeter goju
            # At Injeongjeon, the 2 rear-center goju frame the royal throne & front-center stays open for the King's sightline!
            if z < 0 and abs(x) < 3.0:
                continue
            yield 'granite', cylinder_y(0.50, WOLDAE_TOP, WOLDAE_TOP + 0.38, x=x, z=z, sections=14)
            yield 'column', cylinder_y(0.36, WOLDAE_TOP + 0.38, UPPER_EAVE_Y - 0.45, x=x, z=z, sections=16)
            yield 'gold', cylinder_y(0.39, UPPER_EAVE_Y - 0.85, UPPER_EAVE_Y - 0.58, x=x, z=z, sections=16)
    # 2 side-center inner high columns at (x=+/-6.6, z=0.0)
    for sx in (-6.6, 6.6):
        yield 'granite', cylinder_y(0.50, WOLDAE_TOP, WOLDAE_TOP + 0.38, x=sx, z=0.0, sections=14)
        yield 'column', cylinder_y(0.36, WOLDAE_TOP + 0.38, UPPER_EAVE_Y - 0.45, x=sx, z=0.0, sections=16)

    # Dancheong painted architrave lintels (changbang & pyeongbang) around both lower and upper stories
    for z in (-7.6, 7.6):
        yield 'dancheongGreen', block(-11.2, 11.2, LOWER_EAVE_Y - 0.95, LOWER_EAVE_Y - 0.55, z - 0.24, z + 0.24)
        yield 'dancheongRed', block(-11.2, 11.2, LOWER_EAVE_Y - 0.55, LOWER_EAVE_Y - 0.36, z - 0.26, z + 0.26)
    for x in (-11.0, 11.0):
        yield 'dancheongGreen', block(x - 0.24, x + 0.24, LOWER_EAVE_Y - 0.95, LOWER_EAVE_Y - 0.55, -7.8, 7.8)
        yield 'dancheongRed', block(x - 0.26, x + 0.26, LOWER_EAVE_Y - 0.55, LOWER_EAVE_Y - 0.36, -7.8, 7.8)

    for z in (-3.8, 3.8):
        yield 'dancheongGreen', block(-6.8, 6.8, UPPER_EAVE_Y - 1.05, UPPER_EAVE_Y - 0.60, z - 0.26, z + 0.26)
        yield 'dancheongBlue', block(-6.8, 6.8, UPPER_EAVE_Y - 0.60, UPPER_EAVE_Y - 0.40, z - 0.28, z + 0.28)
    for x in (-6.6, 6.6):
        yield 'dancheongGreen', block(x - 0.26, x + 0.26, UPPER_EAVE_Y - 1.05, UPPER_EAVE_Y - 0.60, -4.0, 4.0)
        yield 'dancheongBlue', block(x - 0.28, x + 0.28, UPPER_EAVE_Y - 0.60, UPPER_EAVE_Y - 0.40, -4.0, 4.0)

    # Carved crimson floral lattice doors (bunjangmun) & white hanji window screens around lower perimeter
    # Front (-Z) and Rear (+Z): 5 bays (leave center front bay open for royal throne vista!)
    for z in (-7.6, 7.6):
        for i in range(5):
            x0, x1 = xs_out[i] + 0.34, xs_out[i + 1] - 0.34
            if z < 0 and i == 2:
                continue  # Open center imperial entrance bay!
            yield 'screen', block(x0, x1, WOLDAE_TOP, WOLDAE_TOP + 1.05, z - 0.08, z + 0.08)
            yield 'paper', block(x0 + 0.04, x1 - 0.04, WOLDAE_TOP + 1.05, LOWER_EAVE_Y - 0.98, z - 0.03, z + 0.03)
            for m_i in range(7):
                mx = x0 + m_i * (x1 - x0) / 6.0
                yield 'screen', block(mx - 0.035, mx + 0.035, WOLDAE_TOP + 1.05, LOWER_EAVE_Y - 0.95, z - 0.07, z + 0.07)
            for t_i in range(5):
                ty = WOLDAE_TOP + 1.25 + t_i * 0.68
                yield 'screen', block(x0, x1, ty, ty + 0.06, z - 0.07, z + 0.07)
    # Side walls (+/- X): 4 bays
    for x in (-11.0, 11.0):
        for i in range(4):
            z0, z1 = zs_out[i] + 0.34, zs_out[i + 1] - 0.34
            yield 'screen', block(x - 0.08, x + 0.08, WOLDAE_TOP, WOLDAE_TOP + 1.15, z0, z1)
            yield 'paper', block(x - 0.03, x + 0.03, WOLDAE_TOP + 1.15, LOWER_EAVE_Y - 0.98, z0 + 0.04, z1 - 0.04)
            for m_i in range(6):
                mz = z0 + m_i * (z1 - z0) / 5.0
                yield 'screen', block(x - 0.07, x + 0.07, WOLDAE_TOP + 1.15, LOWER_EAVE_Y - 0.95, mz - 0.035, mz + 0.035)
    # Upper clerestory dancheong walls (y = 11.8 .. UPPER_EAVE_Y - 1.05)
    for z in (-3.8, 3.8):
        yield 'paper', block(-6.4, 6.4, 11.9, UPPER_EAVE_Y - 1.05, z - 0.05, z + 0.05)
        for i in range(-6, 7):
            yield 'screen', block(i * 1.0 - 0.04, i * 1.0 + 0.04, 11.9, UPPER_EAVE_Y - 1.05, z - 0.09, z + 0.09)
    for x in (-6.6, 6.6):
        yield 'paper', block(x - 0.05, x + 0.05, 11.9, UPPER_EAVE_Y - 1.05, -3.6, 3.6)

    # Heavy Exposed Interior Daedeulbo Main Transverse Tie-Beams & Stepped Roof Truss Framing!
    for x in (-6.6, -2.2, 2.2, 6.6):
        # Lower tie-beams (toeryang) tying outer columns to inner high columns
        for sz in (-1, 1):
            lo_z, hi_z = sorted((sz * 3.8, sz * 7.6))
            yield 'beam', block(x - 0.24, x + 0.24, LOWER_EAVE_Y - 0.65, LOWER_EAVE_Y - 0.15, lo_z, hi_z)
        # Colossal main transverse tie-beam (daedeulbo) spanning double-height throne hall at y = 13.8
        yield 'beam', block(x - 0.28, x + 0.28, UPPER_EAVE_Y - 0.72, UPPER_EAVE_Y - 0.10, -4.0, 4.0)
        # Upper stepped beam (jongbo) & king-post (daegong) carrying the main ridge purlin
        yield 'beam', block(x - 0.22, x + 0.22, 16.4, 16.95, -2.2, 2.2)
        yield 'column', block(x - 0.18, x + 0.18, 16.95, 20.3, -0.18, 0.18)
        for sz in (-2.0, 2.0):
            yield 'column', block(x - 0.18, x + 0.18, UPPER_EAVE_Y - 0.10, 16.4, sz - 0.18, sz + 0.18)

    # Coffered Dancheong Ceiling Grid (umulbanja) over the central throne hall at y = 13.2
    for ix in range(-6, 7):
        yield 'dancheongGreen', block(ix * 1.1 - 0.06, ix * 1.1 + 0.06, 13.25, 13.45, -3.6, 3.6)
    for iz in range(-3, 4):
        yield 'dancheongRed', block(-6.4, 6.4, 13.25, 13.45, iz * 1.15 - 0.06, iz * 1.15 + 0.06)

    # Paved Interior Brick-Tile Floor (jeon)
    yield 'paving', block(-10.8, 10.8, WOLDAE_TOP - 0.05, WOLDAE_TOP + 0.08, -7.4, 7.4)

    # ROYAL EOJWA THRONE, RAISED DAIS, COFFERED DATJIB BALDACHIN CANOPY & IRWOROBONGDO SCREEN!
    # 1. Stepped crimson & gold royal throne dais (centered at x=0, z=+2.1)
    for s_i in range(4):
        hw = 3.8 - s_i * 0.28
        hd = 2.4 - s_i * 0.22
        y0 = WOLDAE_TOP + 0.08 + s_i * 0.24
        yield ('dancheongRed' if s_i % 2 == 0 else 'gold'), block(-hw, hw, y0, y0 + 0.24, 2.1 - hd, 2.1 + hd)
    dais_top = WOLDAE_TOP + 1.04
    # Front triple miniature royal steps up to throne dais
    for k in range(4):
        yield 'gold', block(-0.85, 0.85, WOLDAE_TOP + 0.08, WOLDAE_TOP + 0.08 + 0.24 * (k + 1), -0.75 + k * 0.26, -0.49 + k * 0.26)

    # 2. Carved Red-and-Gold Joseon Royal Dragon Throne (Eojwa)
    yield 'column', block(-1.15, 1.15, dais_top, dais_top + 0.68, 1.15, 2.55)       # Throne seat
    yield 'column', block(-1.22, 1.22, dais_top + 0.68, dais_top + 2.15, 2.35, 2.62)  # High carved backrest
    yield 'gold', block(-1.02, 1.02, dais_top + 0.82, dais_top + 1.98, 2.29, 2.36)    # Gilded dragon relief
    for sx in (-1.10, 1.10):
        yield 'gold', block(sx - 0.14, sx + 0.14, dais_top + 0.68, dais_top + 1.25, 1.20, 2.45)  # Armrests

    # 3. Iconic 5-Panel Irworobongdo (Sun, Moon & Five Peaks) Folding Screen directly behind throne (z=3.15)
    for p_i in range(-2, 3):
        px = p_i * 1.12
        # Dark lacquered screen frame + deep indigo night/day sky ground
        yield 'giwaDark', block(px - 0.54, px + 0.54, dais_top, dais_top + 3.15, 3.12, 3.24)
        yield 'dancheongBlue', block(px - 0.48, px + 0.48, dais_top + 0.10, dais_top + 3.05, 3.07, 3.12)
        # Five stylized emerald & gold mountain peaks rising across the 5 panels!
        peak_h = 1.95 if p_i == 0 else (1.55 if abs(p_i) == 1 else 1.25)
        yield 'dancheongGreen', block(px - 0.36, px + 0.36, dais_top + 0.18, dais_top + peak_h, 3.03, 3.07)
        yield 'gold', block(px - 0.18, px + 0.18, dais_top + peak_h - 0.35, dais_top + peak_h + 0.18, 3.01, 3.04)
    # Crimson Sun (right panel) & Ivory Moon (left panel) gleaming above the Five Peaks!
    yield 'dancheongRed', block(1.12 - 0.22, 1.12 + 0.22, dais_top + 2.35, dais_top + 2.79, 3.00, 3.05)
    yield 'paper', block(-1.12 - 0.22, -1.12 + 0.22, dais_top + 2.35, dais_top + 2.79, 3.00, 3.05)

    # 4. Towering Coffered Crimson-and-Gold Royal Baldachin Canopy (Datjib) over the Throne!
    for sx in (-2.45, 2.45):
        for sz in (0.45, 3.45):
            yield 'column', cylinder_y(0.11, dais_top, dais_top + 3.85, x=sx, z=sz, sections=10)
            yield 'gold', cylinder_y(0.14, dais_top + 3.55, dais_top + 3.85, x=sx, z=sz, sections=10)
    # Stepped multi-tier gilded dragon canopy roof (datjib)
    for tier in range(4):
        hw = 2.95 - tier * 0.42
        hd = 1.95 - tier * 0.28
        yc = dais_top + 3.85 + tier * 0.36
        role = 'gold' if tier % 2 == 0 else 'dancheongRed'
        yield role, block(-hw, hw, yc, yc + 0.34, 1.95 - hd, 1.95 + hd)


def _dapo_bracket_bands():
    """Dense multi-tier Joseon dapo intercolumnar brackets along both lower and upper eaves."""
    # Lower eave dapo band (y = LOWER_EAVE_Y - 0.36 = 8.44): front/back (11 clusters each) & sides (9 each)
    for z, rot_a in ((-7.6, pi), (7.6, 0.0)):
        for x in np.linspace(-10.5, 10.5, 11):
            for role, m in dapo_bracket(scale=0.84):
                m = rot_y(m, rot_a).apply_translation([x, LOWER_EAVE_Y - 0.36, z])
                yield role, m
    for x, rot_a in ((-11.0, -pi / 2), (11.0, pi / 2)):
        for z in np.linspace(-7.0, 7.0, 9):
            for role, m in dapo_bracket(scale=0.84):
                m = rot_y(m, rot_a).apply_translation([x, LOWER_EAVE_Y - 0.36, z])
                yield role, m

    # Upper eave dapo band (y = UPPER_EAVE_Y - 0.40 = 14.0): front/back (7 each) & sides (5 each)
    for z, rot_a in ((-3.8, pi), (3.8, 0.0)):
        for x in np.linspace(-6.2, 6.2, 7):
            for role, m in dapo_bracket(scale=0.78):
                m = rot_y(m, rot_a).apply_translation([x, UPPER_EAVE_Y - 0.40, z])
                yield role, m
    for x, rot_a in ((-6.6, -pi / 2), (6.6, pi / 2)):
        for z in np.linspace(-3.4, 3.4, 5):
            for role, m in dapo_bracket(scale=0.78):
                m = rot_y(m, rot_a).apply_translation([x, UPPER_EAVE_Y - 0.40, z])
                yield role, m


def _korean_curved_hip_skirt(hw_out, hd_out, hw_in, hd_in, y_eave, rise, flare=1.05, n_r=7, n_u_long=34, n_u_short=22):
    """Four-sided sweeping Korean concave giwa tile hip skirt with upturned cheoma corners & rafters."""
    # Front (-Z), Rear (+Z), Left (-X), Right (+X)
    sides = (
        (True,  -hd_out, -hd_in, hw_out, hw_in, n_u_long),
        (True,   hd_out,  hd_in, hw_out, hw_in, n_u_long),
        (False, -hw_out, -hw_in, hd_out, hd_in, n_u_short),
        (False,  hw_out,  hw_in, hd_out, hd_in, n_u_short),
    )
    for s_idx, (along_x, d_out, d_in, span_out, span_in, n_u) in enumerate(sides):
        for j in range(n_r):
            t0, t1 = j / n_r, (j + 1) / n_r
            t = t0 + (t1 - t0) * _W  # 0 at outer eave, 1 at inner ridge/wall
            d_val = d_out + (d_in - d_out) * t
            half_s = span_out + (span_in - span_out) * t
            for i in range(n_u):
                u = 2.0 * (i + _U) / n_u - 1.0
                along = u * half_s
                # Pronounced Korean concave roof pitch + dramatic cheoma upward corner sweep
                y = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * (u ** 6) * ((1.0 - t) ** 2)
                role = 'giwa' if (i + j) % 2 else 'giwaDark'
                if along_x:
                    yield role, hex_solid(np.column_stack((along, y + 0.14 * _V, d_val)))
                else:
                    yield role, hex_solid(np.column_stack((d_val, y + 0.14 * _V, along)))
                # Raised cylindrical tile roll (sukkiwa) & exposed dancheong green seokkarae rafter
                if i % 2 == 0:
                    ur = 2.0 * (i + 0.30 + 0.40 * _U) / n_u - 1.0
                    ar = ur * half_s
                    yr = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * (ur ** 6) * ((1.0 - t) ** 2)
                    if along_x:
                        yield 'roll', hex_solid(np.column_stack((ar, yr + 0.14 + 0.08 * _V, d_val)))
                        yield 'dancheongGreen', hex_solid(np.column_stack((ar, yr - 0.18 + 0.18 * _V, d_val)))
                    else:
                        yield 'roll', hex_solid(np.column_stack((d_val, yr + 0.14 + 0.08 * _V, ar)))
                        yield 'dancheongGreen', hex_solid(np.column_stack((d_val, yr - 0.18 + 0.18 * _V, ar)))

    # Four white-plastered yangseong hip ridges + procession of 7 sculpted japsang roof guardian figures!
    for sx in (-1, 1):
        for sz in (-1, 1):
            for k in range(10):
                t = (k + _W) / 10.0
                rx = sx * (hw_out + (hw_in - hw_out) * t)
                rz = sz * (hd_out + (hd_in - hd_out) * t)
                ry = y_eave + rise * (0.40 * t + 0.60 * t * t) + flare * ((1.0 - t) ** 2)
                yield 'yangseong', hex_solid(np.column_stack((
                    rx - 0.16 + 0.32 * _U,
                    ry + 0.14 + 0.28 * _V,
                    rz - 0.16 + 0.32 * _W,
                )))
                # 7 sculpted clay japsang guardian figurines perched along the lower half of each hip ridge!
                if 1 <= k <= 7:
                    tm = (k + 0.35) / 10.0
                    jx = sx * (hw_out + (hw_in - hw_out) * tm)
                    jz = sz * (hd_out + (hd_in - hd_out) * tm)
                    jy = y_eave + rise * (0.40 * tm + 0.60 * tm * tm) + flare * ((1.0 - tm) ** 2)
                    yield 'japsang', block(jx - 0.09, jx + 0.09, jy + 0.42, jy + 0.78, jz - 0.09, jz + 0.09)


def _upper_paljak_roof():
    """Monumental upper Korean paljak (hip-and-gable) roof with yangseong ridges & gilded ihwa crests."""
    # Lower hipped collar of the paljak roof (y = 14.7 .. 17.6, sweeping from 9.2x6.4 inward to 6.8x3.6)
    yield from _korean_curved_hip_skirt(
        hw_out=9.35, hd_out=6.55, hw_in=6.80, hd_in=3.60,
        y_eave=14.65, rise=2.85, flare=0.95, n_r=6, n_u_long=26, n_u_short=16,
    )

    # Upper steep gable roof section (paljak happak, x in [-7.1, +7.1], z in [-3.7, +3.7], y = 17.45 .. 21.55)
    y_bot = 17.45
    y_top = 21.55
    n_z = 8
    n_x = 24
    for sz in (-1, 1):
        for j in range(n_z):
            t0, t1 = j / n_z, (j + 1) / n_z
            t = t0 + (t1 - t0) * _W  # 0 at z=sz*3.7, 1 at main ridge z=0
            z_val = sz * 3.70 * (1.0 - t)
            y_val = y_bot + (y_top - y_bot) * (0.55 * t + 0.45 * t * t)
            for i in range(n_x):
                x0 = -7.15 + i * (14.30 / n_x)
                x1 = x0 + (14.30 / n_x)
                role = 'giwa' if (i + j) % 2 else 'giwaDark'
                yield role, hex_solid(np.column_stack((x0 + (x1 - x0) * _U, y_val + 0.14 * _V, z_val)))
                if i % 2 == 0:
                    yield 'roll', hex_solid(np.column_stack((
                        x0 + (0.30 + 0.40 * _U) * (x1 - x0), y_val + 0.14 + 0.08 * _V, z_val
                    )))

        # Sweeping paljak gable bargeboards (baksong) & white yangseong gable verges on +/- X ends!
        for sx in (-1, 1):
            for j in range(n_z):
                t = (j + _W) / n_z
                z_val = sz * 3.70 * (1.0 - t)
                y_val = y_bot + (y_top - y_bot) * (0.55 * t + 0.45 * t * t)
                yield 'yangseong', hex_solid(np.column_stack((
                    sx * (6.95 + 0.36 * _U), y_val + 0.12 + 0.32 * _V, z_val
                )))
                # Recessed dancheong timber triangular gable wall (happak) inside the paljak gable!
                y_gbase = y_bot - 0.18
                yield 'dancheongRed', hex_solid(np.column_stack((
                    sx * (6.65 + 0.14 * _U), y_gbase + (y_val - y_gbase + 0.04) * _V, z_val
                )))

    # White-plastered royal main ridge (yongmaru / yangseong) + 5 Gilded Royal Plum-Blossom (Ihwa) Crests!
    yield 'yangseong', block(-7.35, 7.35, y_top + 0.12, y_top + 0.78, -0.26, 0.26)
    yield 'giwaDark', block(-7.42, 7.42, y_top + 0.78, y_top + 0.94, -0.32, 0.32)
    # 5 iconic gilded royal Joseon ihwa plum-blossom emblems along the main ridge of Injeongjeon!
    for ix in (-4.8, -2.4, 0.0, 2.4, 4.8):
        yield 'gold', cylinder_y(0.28, y_top + 0.94, y_top + 1.48, x=ix, z=0.0, sections=10)
        yield 'gold', block(ix - 0.34, ix + 0.34, y_top + 1.12, y_top + 1.38, -0.10, 0.10)
    # Sculpted yongdu / chimi ridge dragon-head finials at both gable peaks (x = +/- 7.25)
    for sx in (-1, 1):
        yield 'yangseong', block(sx * 7.25 - 0.24, sx * 7.25 + 0.24, y_top + 0.78, y_top + 1.65, -0.24, 0.24)
        yield 'gold', block(sx * 7.25 - 0.18, sx * 7.25 + 0.18, y_top + 1.45, y_top + 1.88, -0.16, 0.16)


def members():
    """Yield all solid watertight (role, trimesh.Trimesh) members of Changdeokgung Injeongjeon."""
    # 1. Courtyard, pumgyeseok rank stones, double-tiered granite woldae & phoenix dapdo stair
    yield from _woldae_terrace_and_courtyard()
    # 2. 5x4 bay crimson columns, dancheong friezes, lattice screens, daedeulbo beams & eojwa throne
    yield from _timber_frame_and_throne_chamber()
    # 3. Dense multi-tier Joseon dapo intercolumnar bracket clusters
    yield from _dapo_bracket_bands()
    # 4. Lower sweeping Korean cheoma giwa tile roof skirt (y = 9.15 .. 12.2)
    yield from _korean_curved_hip_skirt(
        hw_out=13.45, hd_out=10.05, hw_in=6.75, hd_in=3.85,
        y_eave=9.15, rise=3.05, flare=1.08, n_r=7, n_u_long=34, n_u_short=22,
    )
    # 5. Upper monumental Korean paljak (hip-and-gable) roof with yangseong ridges & ihwa crests
    yield from _upper_paljak_roof()
