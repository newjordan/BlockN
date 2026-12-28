"""Ise Jingu Naiku Inner Sanctuary (Yuiitsu Shinmei-zukuri, Mie): pure unpainted golden
hinoki cypress sanctuary on earth-fast hottate-bashira columns with freestanding
munamochi-bashira ridge-bearing gable pillars, straight crisp-pitched reed-thatch roof
crowned by ten golden-banded katsuogi logs and pierced chigi rafters, flanking twin
Hoden treasure houses, concentric Tamagaki cypress enclosures, and straight Shinmei torii.
"""
from __future__ import annotations

from math import cos, pi, sin
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    solid,
    taper_cylinder_y,
)
from .kigumi import _U, _V, _W

# Reference freestanding Munamochi-bashira ridge-cradle joint at the East gable end for tests & Panel 04 closeup
MUNAMOCHI_STATION = (7.4, 11.40, 0.0)


def munamochi_ridge_cradle_joint(
    cx: float,
    y_cradle: float,
    cz: float,
    col_w: float = 0.64,
    ridge_w: float = 0.44,
    ridge_h: float = 0.48,
):
    """Authentic Ise Jingu freestanding Munamochi-bashira gable column saddle-cradle joint.

    The freestanding earth-fast gable pillar (`hashira`) forks at its summit into twin
    cheek jaws (`cz - col_w/2 .. cz - ridge_w/2` and `cz + ridge_w/2 .. cz + col_w/2`)
    that cradle the heavy longitudinal ridge beam (`spine`) squarely along X, reinforced by
    twin horizontal `muchi-kake` collar-ties (`kanawa_a`, `kanawa_b`) and locked by a golden
    transverse draw-pin (`shachi_sen`) + gilded bronze saddle cap (`gold`)!
    """
    hw = col_w / 2.0
    hr = ridge_w / 2.0
    # Lower shaft & twin forked cradle cheeks around the ridge beam socket (y_cradle .. y_cradle + ridge_h)
    yield "hashira", block(cx - hw, cx + hw, y_cradle - 1.45, y_cradle, cz - hw, cz + hw)
    yield "hashira", block(cx - hw, cx + hw, y_cradle, y_cradle + ridge_h, cz - hw, cz - hr)
    yield "hashira", block(cx - hw, cx + hw, y_cradle, y_cradle + ridge_h, cz + hr, cz + hw)
    # Longitudinal heavy hinoki ridge beam (munagi) seated flush inside the forked saddle cradle!
    yield "spine", block(cx - 1.65, cx + 1.05, y_cradle, y_cradle + ridge_h, cz - hr, cz + hr)
    # Twin horizontal muchi-kake gable-bracing ties clamping the column directly below the cradle!
    yield "kanawa_a", block(cx - hw - 0.08, cx - hw + 0.14, y_cradle - 0.52, y_cradle - 0.18, cz - 1.45, cz + 1.45)
    yield "kanawa_b", block(cx + hw - 0.14, cx + hw + 0.08, y_cradle - 0.52, y_cradle - 0.18, cz - 1.45, cz + 1.45)
    # Transverse hardwood draw-pin (shachi_sen) piercing both cradle cheeks & ridge beam squarely!
    yield "shachi_sen", block(cx - 0.10, cx + 0.10, y_cradle + 0.14, y_cradle + 0.34, cz - hw - 0.18, cz + hw + 0.18)
    # Gilded bronze ornamental ridge end-cap (kazarikanagu) capping the saddle!
    yield "gold", block(cx + 0.96, cx + 1.12, y_cradle - 0.04, y_cradle + ridge_h + 0.04, cz - hr - 0.04, cz + hr + 0.04)


def _shinmei_katsuogi(cx: float, y: float, cz: float, length: float = 3.1, r_mid: float = 0.28, r_end: float = 0.19):
    """Tapered horizontal hinoki Katsuogi ridge log oriented along Z (across X-running ridge!) with gold bands."""
    for sz in SIDES:
        m = taper_cylinder_y(0.0, 0.0, 0.0, length / 2.0, r_mid, r_end, sections=12)
        v = m.vertices.copy()
        # Rotate Y -> sz * Z
        m.vertices = np.column_stack((cx + v[:, 0], y + v[:, 2], cz + sz * v[:, 1]))
        yield "board", ensure_outward(m)
        cap = taper_cylinder_y(0.0, 0.0, length / 2.0 - 0.28, length / 2.0 + 0.03, r_end + 0.03, r_end + 0.01, sections=12)
        vc = cap.vertices.copy()
        cap.vertices = np.column_stack((cx + vc[:, 0], y + vc[:, 2], cz + sz * vc[:, 1]))
        yield "gold", ensure_outward(cap)
    band = cylinder_y(0.0, 0.0, -0.12, 0.12, r_mid + 0.03, sections=12)
    vb = band.vertices.copy()
    band.vertices = np.column_stack((cx + vb[:, 0], y + vb[:, 2], cz + vb[:, 1]))
    yield "gold", ensure_outward(band)


def _shinmei_hall(
    cx: float,
    cz: float,
    a: float,
    b: float,
    y_floor: float,
    y_eave: float,
    y_ridge: float,
    n_katsuogi: int = 10,
    is_main: bool = True,
):
    """Pure unpainted hinoki Yuiitsu Shinmei-zukuri sanctuary hall with straight thatch roof, chigi & katsuogi."""
    # Earth-fast round cypress columns (hottate-bashira) planted straight into white sacred gravel!
    nx = 4 if is_main else 3
    nz = 3 if is_main else 2
    xs = np.linspace(cx - a, cx + a, nx)
    zs = np.linspace(cz - b, cz + b, nz)
    for x in xs:
        for z in zs:
            if abs(x - cx) == a or abs(z - cz) == b:
                yield "tread", cylinder_y(x, z, 0.0, y_eave, 0.28 if is_main else 0.20, sections=12)
                yield "gold", cylinder_y(x, z, y_floor - 0.15, y_floor + 0.08, (0.30 if is_main else 0.22), sections=12)

    # ICONIC FREESTANDING MUNAMOCHI-BASHIRA RIDGE-BEARING GABLE COLUMNS outside ±X gable walls!
    mx_off = a + (1.2 if is_main else 0.75)
    for sx in SIDES:
        mx = cx + sx * mx_off
        if is_main and sx > 0:
            # East freestanding munamochi-bashira uses our explicit verified cradle joint at y = 11.40!
            yield "hashira", block(mx - 0.32, mx + 0.32, 0.0, MUNAMOCHI_STATION[1] - 1.45, cz - 0.32, cz + 0.32)
            yield from munamochi_ridge_cradle_joint(MUNAMOCHI_STATION[0], MUNAMOCHI_STATION[1], MUNAMOCHI_STATION[2])
        else:
            yield "tread", cylinder_y(mx, cz, 0.0, y_ridge + 0.35, 0.34 if is_main else 0.24, sections=14)
            # Horizontal muchi-kake tie bars bracing the freestanding gable column
            for ym in (y_floor + 1.8, y_eave + 1.2, y_ridge - 0.45):
                yield "board", block(mx - 0.14, mx + 0.14, ym, ym + 0.22, cz - (1.8 if is_main else 1.1), cz + (1.8 if is_main else 1.1))

    # Elevated unpainted cypress veranda deck (engawa) & koran balustrade with gilded metal fittings!
    va = a + (1.45 if is_main else 0.85)
    vb = b + (1.45 if is_main else 0.85)
    for x in np.linspace(cx - va + 0.25, cx + va - 0.25, max(5, round(va * 1.4))):
        yield "joist", block(x - 0.08, x + 0.08, y_floor - 0.30, y_floor - 0.10, cz - vb, cz + vb)
    yield "board", block(cx - va, cx + va, y_floor - 0.10, y_floor, cz - vb, cz + vb)
    if is_main:
        # Wrap-around unpainted hinoki koran balustrade with gilded kazarikanagu brackets (open at central south stair!)
        yield from balustrade_run(cx - va, cz - vb, cx - 1.75, cz - vb, y_floor, height=0.95, role_rail="tread", role_cap="gold", role_giboshi="gold")
        yield from balustrade_run(cx + 1.75, cz - vb, cx + va, cz - vb, y_floor, height=0.95, role_rail="tread", role_cap="gold", role_giboshi="gold")
        yield from balustrade_run(cx - va, cz + vb, cx + va, cz + vb, y_floor, height=0.95, role_rail="tread", role_cap="gold", role_giboshi="gold")
        yield from balustrade_run(cx - va, cz - vb, cx - va, cz + vb, y_floor, height=0.95, role_rail="tread", role_cap="gold", role_giboshi="gold")
        yield from balustrade_run(cx + va, cz - vb, cx + va, cz + vb, y_floor, height=0.95, role_rail="tread", role_cap="gold", role_giboshi="gold")
        # Central south ceremonial cypress stairway (11 steps) descending to white sacred gravel!
        for i in range(11):
            za = cz - vb - (11 - i) * 0.30
            yt = y_floor * (i + 1) / 11
            yield "tread", block(cx - 1.65, cx + 1.65, yt - 0.20, yt, za, za + 0.30)
        for sx in (-1.75, 1.75):
            yield "board", block(cx + sx - 0.10, cx + sx + 0.10, 0.0, y_floor + 0.85, cz - vb - 3.3, cz - vb)

    # Pure unpainted horizontal hinoki wall planking (itakabe) & gilded sacred doors
    for sz in SIDES:
        z = cz + sz * b
        yield "board", block(cx - a, cx + a, y_floor, y_eave - 0.32, z - 0.12, z + 0.12)
        if is_main and sz < 0:
            yield "tread", block(cx - 1.35, cx + 1.35, y_floor, y_eave - 0.95, z - 0.18, z + 0.18)
            yield "gold", block(cx - 1.42, cx + 1.42, y_eave - 1.05, y_eave - 0.85, z - 0.22, z + 0.22)
    for sx in SIDES:
        x = cx + sx * a
        yield "board", block(x - 0.12, x + 0.12, y_floor, y_eave - 0.32, cz - b, cz + b)
        # Straight triangular gable boarding rising cleanly from y_eave to y_ridge!
        pts_g = [(cz - b, y_eave), (cz + b, y_eave), (cz, y_ridge)]
        yield "board", extrude_zy(pts_g, x - 0.12, x + 0.12)

    # Interior sacred cypress divine shrine box (Shinza) inside main Shoden
    if is_main:
        yield "gold", block(cx - 2.4, cx + 2.4, y_floor, y_floor + 0.55, cz - 1.4, cz + 1.4)
        yield "tread", block(cx - 1.8, cx + 1.8, y_floor + 0.55, y_floor + 2.65, cz - 1.0, cz + 1.0)
        yield "gold", block(cx - 1.9, cx + 1.9, y_floor + 2.65, y_floor + 2.95, cz - 1.1, cz + 1.1)

    # Perimeter eaves plates & ridge spine
    for sz in SIDES:
        yield "keta", block(cx - a - 0.35, cx + a + 0.35, y_eave - 0.32, y_eave, cz + sz * b - 0.18, cz + sz * b + 0.18)
    yield "spine", block(cx - mx_off - 0.8, cx + mx_off + 0.8, y_ridge - 0.10, y_ridge + 0.38, cz - 0.22, cz + 0.22)

    # STRAIGHT CRISP-PITCHED THICK REED-THATCH ROOF (Kaya-buki, zero curvature — pure Shinmei rigor!)
    rx = a + (2.9 if is_main else 1.8)
    rz = b + (2.8 if is_main else 1.7)
    y_roof_eave = y_eave - (0.65 if is_main else 0.45)
    y_roof_top = y_ridge + 0.35
    th_thick = 0.62 if is_main else 0.44
    n_c = 28 if is_main else 16
    n_x = 34 if is_main else 18
    for sz in SIDES:
        for i in range(n_x):
            xa = cx - rx + (2.0 * rx) * i / n_x
            xb = cx - rx + (2.0 * rx) * (i + 1) / n_x
            for j in range(n_c):
                t0, t1 = j / n_c, (j + 1) / n_c
                t = t0 + (t1 - t0) * _W
                z_in = cz + sz * rz * (1.0 - t)
                y_in = y_roof_eave + (y_roof_top - y_roof_eave) * t
                x = xa + (xb - xa) * _U
                z = z_in + sz * th_thick * 0.65 * _V
                y = y_in + th_thick * 0.72 * _V
                role = "fascia" if j % 2 == 0 else "approach"
                yield role, solid(np.column_stack((x, y, z)))

    # Gilded ridge housing box (mune-oi) & heavy straight gable bargeboards (hafu)
    yield "tread", block(cx - rx - 0.15, cx + rx + 0.15, y_roof_top + 0.22, y_roof_top + 0.82, cz - 0.46, cz + 0.46)
    yield "gold", block(cx - rx - 0.22, cx + rx + 0.22, y_roof_top + 0.82, y_roof_top + 1.02, cz - 0.50, cz + 0.50)

    # Iconic Pierced Forked CHIGI Rafters at BOTH gable ends (horizontal inner sky-cuts = Naiku Inner Shrine!)
    chigi_len = 3.8 if is_main else 2.2
    for sx in SIDES:
        gx = cx + sx * (rx - 0.45)
        for sz in SIDES:
            # Slope in YZ plane running upward from ridge outward along sz * Z!
            p0 = (cz - sz * 1.4, y_roof_top - 1.1)
            p1 = (cz + sz * (chigi_len * 0.68), y_roof_top + chigi_len)
            bw = 0.24 if is_main else 0.16
            prof_c = [(p0[0] - bw, p0[1]), (p0[0] + bw, p0[1]), (p1[0] + bw, p1[1]), (p1[0] - bw, p1[1])]
            yield "tread", extrude_zy(prof_c, gx - 0.15, gx + 0.15)
            # Horizontal golden sky-tip cap (uchi-sogi)
            yield "gold", block(gx - 0.18, gx + 0.18, p1[1] - 0.28, p1[1] + 0.04, p1[0] - bw - 0.04, p1[0] + bw + 0.04)

    # Ten (main Shoden) or Six (Hoden) Golden-Banded KATSUOGI Ridge Logs along the straight ridge!
    k_xs = np.linspace(cx - rx + 1.5, cx + rx - 1.5, n_katsuogi)
    for kx in k_xs:
        yield from _shinmei_katsuogi(
            float(kx), y_roof_top + (1.32 if is_main else 1.15), cz,
            length=(3.2 if is_main else 2.0), r_mid=(0.28 if is_main else 0.20), r_end=(0.19 if is_main else 0.14),
        )


def _concentric_tamagaki_and_shinmei_torii():
    """Sacred white-pebble precinct, concentric cypress Tamagaki fences, and crisp straight Shinmei Torii gate."""
    # Vast pure white sacred gravel court (Shirasu) bordered by mossy cedar-forest earth
    yield "moss", block(-26.0, 26.0, -0.50, -0.10, -26.0, 22.0)
    yield "approach", block(-23.5, 23.5, -0.40, 0.0, -24.0, 20.0)

    # Three Concentric Unpainted Cypress Fences (Mizugaki, Uchi-tamagaki & Soto-tamagaki) with Open South Sacred Gates!
    for idx, (fx, fz_s, fz_n, hf, gate_w) in enumerate([
        (11.4, -7.8, 6.4, 2.05, 2.4),
        (15.2, -11.5, 16.5, 2.40, 3.2),
        (21.2, -17.8, 19.2, 2.80, 4.2),
    ]):
        for sx in SIDES:
            yield "tread", block(sx * fx - 0.14, sx * fx + 0.14, hf - 0.22, hf, fz_s, fz_n)
            yield "fascia", block(sx * fx - 0.30, sx * fx + 0.30, hf, hf + 0.24, fz_s, fz_n)
            for z in np.linspace(fz_s + 0.35, fz_n - 0.35, 34):
                yield "board", block(sx * fx - 0.08, sx * fx + 0.08, 0.0, hf - 0.22, z - 0.14, z + 0.14)
        # Rear north fence
        yield "fascia", block(-fx, fx, hf, hf + 0.24, fz_n - 0.30, fz_n + 0.30)
        for x in np.linspace(-fx + 0.35, fx - 0.35, 38):
            yield "board", block(x - 0.14, x + 0.14, 0.0, hf, fz_n - 0.08, fz_n + 0.08)
        # South fence flanking the sacred central approach gate
        for xa, xb in ((-fx, -gate_w), (gate_w, fx)):
            yield "fascia", block(xa, xb, hf, hf + 0.24, fz_s - 0.30, fz_s + 0.30)
            for x in np.linspace(xa + 0.35, xb - 0.35, 16):
                yield "board", block(x - 0.14, x + 0.14, 0.0, hf, fz_s - 0.08, fz_s + 0.08)

        # Ceremonial Pure-Cypress Straight SHINMEI TORII Gate centered in each south fence opening!
        gz = fz_s
        th = 5.4 + idx * 1.1
        tw = gate_w - 0.55
        for sx in SIDES:
            yield "tread", cylinder_y(sx * tw, gz, 0.0, th, 0.26 + 0.04 * idx, sections=12)
        # Straight non-curved Shinmei nuki & kasagi crossbars (pure geometric elegance!)
        yield "tread", block(-tw - 0.85, tw + 0.85, th - 1.15, th - 0.78, gz - 0.14, gz + 0.14)
        yield "tread", block(-tw - 1.35, tw + 1.35, th - 0.10, th + 0.38, gz - 0.26, gz + 0.26)
        # Crisp white sacred silk veil curtain (Mitobari) draped across the inner torii portal!
        if idx == 0:
            yield "white_lacquer", block(-tw + 0.35, tw - 0.35, 0.45, th - 1.18, gz - 0.04, gz + 0.04)


def members():
    """Yield all watertight solid members of Ise Jingu Naiku Inner Sanctuary."""
    yield from _concentric_tamagaki_and_shinmei_torii()
    # Main Inner Sanctuary (Shoden) centered at (0.0, 0.0) with 10 golden-banded Katsuogi!
    yield from _shinmei_hall(0.0, 0.0, a=6.2, b=3.8, y_floor=2.35, y_eave=6.85, y_ridge=11.40, n_katsuogi=10, is_main=True)
    # Flanking Twin Sacred Treasure Houses (Higashi-hoden & Nishi-hoden) behind the Shoden!
    for sx in SIDES:
        yield from _shinmei_hall(sx * 8.2, 10.2, a=3.1, b=2.2, y_floor=1.85, y_eave=4.65, y_ridge=7.35, n_katsuogi=6, is_main=False)
