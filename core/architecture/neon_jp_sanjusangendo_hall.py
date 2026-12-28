"""Sanjusangendo (Rengeo-in, Kyoto, 1266 CE): Japan's longest wooden temple hall —
authentic 33-bay (118.8 m) rhythmic vermilion-and-plaster colonnade, Toshiya archery
veranda, sweeping unbroken irimoya roof, interior 32-truss Kamakura koryo & carved
kaerumata frog-leg strut framing, central giant seated Senju Kannon on a lotus dais,
and tiered golden galleries housing hundreds of standing golden Kannon statues.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np
import trimesh

from .neon_jp_kigumi import (
    SIDES,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference Kamakura Koryo rainbow tie-beam + sculpted Kaerumata frog-leg strut station for tests & Panel 04 closeup
KAERUMATA_STATION = (0.0, 8.60, 0.0)


def koryo_kaerumata_truss_joint(
    cx: float,
    y_beam: float,
    cz: float,
    beam_span_z: float = 5.6,
    beam_w: float = 0.34,
    beam_h: float = 0.56,
):
    """Authentic Kamakura temple Koryo (curved rainbow tie-beam) + sculpted Kaerumata (frog-leg strut) assembly.

    The cambered rainbow beam (`kanawa_a`) spans along Z, supporting a sculpted arched-leg
    `kaerumata` strut (`kanawa_b`) with flared frog-leg feet and hollow center arch, topped
    by a `daito` capital (`masu`), `hijiki` bearing arm (`hijiki`), and longitudinal ridge purlin (`spine`)!
    """
    hb = beam_w / 2.0
    hz = beam_span_z / 2.0
    # 1) Arched cambered Koryo rainbow beam in local (Z, Y) extruded along X!
    n_arc = 12
    zs_arc = np.linspace(cz - hz, cz + hz, n_arc + 1)
    top_pts = []
    bot_pts = []
    for z in zs_arc:
        u = (z - cz) / hz
        camber = 0.36 * (1.0 - u * u)
        top_pts.append((float(z), y_beam + beam_h + camber))
        bot_pts.append((float(z), y_beam + camber * 0.72))
    koryo_prof = top_pts + list(reversed(bot_pts))
    yield "kanawa_a", extrude_zy(koryo_prof, cx - hb, cx + hb)

    # 2) Sculpted Kaerumata (frog-leg strut) seated squarely atop the rainbow beam crown!
    # Builds the iconic sweeping flared frog-leg silhouette with twin splayed feet & central arched belly!
    y_seat = y_beam + beam_h + 0.36
    kaeru_h = 0.92
    kaeru_prof = [
        (cz - 1.15, y_seat - 0.08),
        (cz - 0.72, y_seat - 0.04),
        (cz - 0.42, y_seat + 0.34),
        (cz, y_seat + 0.46),
        (cz + 0.42, y_seat + 0.34),
        (cz + 0.72, y_seat - 0.04),
        (cz + 1.15, y_seat - 0.08),
        (cz + 0.96, y_seat + 0.38),
        (cz + 0.54, y_seat + 0.74),
        (cz + 0.24, y_seat + kaeru_h),
        (cz - 0.24, y_seat + kaeru_h),
        (cz - 0.54, y_seat + 0.74),
        (cz - 0.96, y_seat + 0.38),
    ]
    yield "kanawa_b", extrude_zy(kaeru_prof, cx - 0.14, cx + 0.14)

    # 3) Capital bearing block (daito) + flared hijiki arm + longitudinal purlin (spine)!
    y_cap = y_seat + kaeru_h
    yield "masu", block(cx - 0.24, cx + 0.24, y_cap, y_cap + 0.18, cz - 0.24, cz + 0.24)
    yield "hijiki", block(cx - 0.16, cx + 0.16, y_cap + 0.18, y_cap + 0.38, cz - 0.78, cz + 0.78)
    for sz in SIDES:
        yield "gold", block(cx - 0.15, cx + 0.15, y_cap + 0.38, y_cap + 0.50, cz + sz * 0.62 - 0.14, cz + sz * 0.62 + 0.14)
    yield "spine", block(cx - 1.45, cx + 1.45, y_cap + 0.50, y_cap + 0.86, cz - 0.22, cz + 0.22)


def _podium_and_toshiya_veranda():
    """Monumental 126-metre stone terrace, white gravel court, and famous Toshiya archery veranda."""
    # Broad temple white-gravel precinct
    yield "approach", block(-68.0, 68.0, -0.45, 0.0, -19.0, 19.0)
    # Two-tier dressed granite podium supporting the 33-bay hall
    yield "ishi", block(-62.5, 62.5, 0.0, 0.85, -10.8, 10.8)
    yield "sangi", block(-61.2, 61.2, 0.85, 1.55, -9.8, 9.8)
    # Five ceremonial stone approach stairs along the 120-metre front facade (center + quarter points + ends)
    for sx in (-46.0, -23.0, 0.0, 23.0, 46.0):
        hw = 3.2 if sx == 0.0 else 2.0
        for i in range(7):
            z0 = -10.8 - (7 - i) * 0.36
            yield "approach", block(sx - hw, sx + hw, 0.0, 1.55 * (i + 1) / 7, z0, z0 + 0.36)
    # Famous Toshiya wooden archery veranda deck wrapping the full 120-metre perimeter!
    yield "board", block(-60.8, 60.8, 1.55, 1.72, -9.4, 9.4)


def _thirty_three_bay_hall_and_roof():
    """Authentic 33-bay (34-column) vermilion colonnade, Kamakura trusses, and sweeping 124m irimoya roof."""
    y_fl = 1.72
    y_eave = 8.45
    bay = 3.50
    n_bays = 33
    half_x = (n_bays * bay) / 2.0   # 57.75 m -> 115.5 m hall!
    half_z = 7.40
    inner_z = 3.80

    xs = np.linspace(-half_x, half_x, n_bays + 1)  # 34 column stations!

    # 1) Colonnade: 34 vermilion outer columns front & back + 34 inner sanctuary columns!
    for idx, x in enumerate(xs):
        for sz in SIDES:
            z = sz * half_z
            yield "ishi", cylinder_y(x, z, y_fl, y_fl + 0.22, 0.32, sections=10)
            yield "vermilion", cylinder_y(x, z, y_fl + 0.22, y_eave - 0.36, 0.24, sections=10)
            yield from tokyo_bracket(x, y_eave, z, sz, scale=0.82, axis="z", role_masu="vermilion", role_hijiki="vermilion")
        # Inner gallery columns along z = ±inner_z (leaving wide central sanctuary bay at idx in [15, 18] clear!)
        if idx % 2 == 0 and not (15 <= idx <= 18):
            yield "hashira", cylinder_y(x, -inner_z, y_fl, y_eave + 0.20, 0.24, sections=10)
            yield "hashira", cylinder_y(x, inner_z, y_fl, y_eave + 0.20, 0.24, sections=10)

    # End gable wall columns along Z at x = ±half_x
    for sx in SIDES:
        for z in (-inner_z, 0.0, inner_z):
            yield "vermilion", cylinder_y(sx * half_x, z, y_fl, y_eave - 0.36, 0.24, sections=10)
            yield from tokyo_bracket(sx * half_x, y_eave, z, sx, scale=0.82, axis="x", role_masu="vermilion", role_hijiki="vermilion")

    # Continuous perimeter keta girders & nuki tie beams spanning all 33 bays!
    for sz in SIDES:
        yield "vermilion", block(-half_x - 0.35, half_x + 0.35, y_eave - 0.36, y_eave, sz * half_z - 0.20, sz * half_z + 0.20)
        yield "nuki", block(-half_x - 0.25, half_x + 0.25, y_fl + 4.4, y_fl + 4.72, sz * half_z - 0.14, sz * half_z + 0.14)
    for sx in SIDES:
        yield "vermilion", block(sx * half_x - 0.20, sx * half_x + 0.20, y_eave - 0.36, y_eave, -half_z - 0.35, half_z + 0.35)

    # 2) Crisp White Shikkui Plaster & Dark Timber Bay Doors along all 33 Bays!
    for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
        # Rear (north) wall: white plaster + dark timber wainscoting
        yield "dark_wood", block(x0 + 0.24, x1 - 0.24, y_fl, y_fl + 3.4, half_z - 0.12, half_z + 0.12)
        yield "plaster", block(x0 + 0.24, x1 - 0.24, y_fl + 3.4, y_eave - 0.36, half_z - 0.10, half_z + 0.10)
        # Front (south) wall: central 3 bays (15, 16, 17) open to frame the giant seated Senju Kannon!
        if i in (15, 16, 17):
            yield "gold", block(x0 + 0.24, x1 - 0.24, y_eave - 1.05, y_eave - 0.36, -half_z - 0.14, -half_z + 0.14)
        elif i % 3 == 1:
            # Dark double-leaf sanctuary doors (shitomido / karado) every 3rd bay
            yield "dark_wood", block(x0 + 0.26, x1 - 0.26, y_fl, y_fl + 4.4, -half_z - 0.12, -half_z + 0.12)
            yield "plaster", block(x0 + 0.24, x1 - 0.24, y_fl + 4.72, y_eave - 0.36, -half_z - 0.10, -half_z + 0.10)
        else:
            yield "plaster", block(x0 + 0.24, x1 - 0.24, y_fl, y_fl + 4.4, -half_z - 0.10, -half_z + 0.10)
            yield "plaster", block(x0 + 0.24, x1 - 0.24, y_fl + 4.72, y_eave - 0.36, -half_z - 0.10, -half_z + 0.10)
    for sx in SIDES:
        x = sx * half_x
        yield "dark_wood", block(x - 0.12, x + 0.12, y_fl, y_fl + 3.6, -half_z + 0.24, half_z - 0.24)
        yield "plaster", block(x - 0.10, x + 0.10, y_fl + 3.6, y_eave - 0.36, -half_z + 0.24, half_z - 0.24)

    # 3) Interior Rhythmic Kamakura Rainbow-Beam (Koryo) & Sculpted Kaerumata Roof Trusses!
    # Explicit verified Kamakura Koryo + Kaerumata truss right at center x = 0.0 (Panel 04 specimen!)
    yield from koryo_kaerumata_truss_joint(KAERUMATA_STATION[0], KAERUMATA_STATION[1], KAERUMATA_STATION[2])
    for idx in range(1, n_bays, 2):
        xt = float(xs[idx])
        if abs(xt) < 1.8:
            continue
        yield "beam", block(xt - 0.20, xt + 0.20, y_eave + 0.15, y_eave + 0.68, -half_z, half_z)
        yield "truss", block(xt - 0.16, xt + 0.16, y_eave + 0.68, 12.6, -2.6, -2.2)
        yield "truss", block(xt - 0.16, xt + 0.16, y_eave + 0.68, 12.6, 2.2, 2.6)
        yield "king", block(xt - 0.18, xt + 0.18, y_eave + 0.68, 15.2, -0.18, 0.18)
    yield "spine", block(-half_x + 4.0, half_x - 4.0, 15.0, 15.5, -0.26, 0.26)

    # 4) SWEEPING UNBROKEN 124-METRE HONGAWARA TILED IRIMOYA ROOF!
    eave_y = y_eave + 0.55  # 9.00
    yield from sori_roof(
        half_x + 3.4, half_z + 3.4, run=5.2, rise=3.25, y=eave_y,
        rows=7, corner_lift=0.88, tile_density=1.4,
    )
    crown_y = eave_y + 3.25
    yield from irimoya_upper_gable(
        half_x=half_x - 1.6, half_z=half_z - 1.6, y_base=crown_y, rise=3.65,
        steps=10, ridge_extend=1.0,
    )
    # Gilded ridge crest trim & end ridge finials
    ridge_top = crown_y + 3.65 + 0.82
    yield "gold", block(-half_x + 0.8, half_x - 0.8, ridge_top - 0.12, ridge_top + 0.08, -0.34, 0.34)
    for sx in SIDES:
        yield "gold", taper_cylinder_y(sx * (half_x - 0.9), 0.0, ridge_top, ridge_top + 1.35, 0.42, 0.12, sections=8)


def _thousand_golden_kannons_and_senju_buddha():
    """Stepped 5-tier golden altar galleries flanking the giant seated Senju Kannon (Tankei, 1254 CE)!"""
    y_fl = 1.72
    # 1) Five-tier stepped wooden altar staircase (Shumidan) stretching left & right of center:
    # Left wing: x in [-51.5, -6.5]; Right wing: x in [6.5, 51.5]
    for s_wing in SIDES:
        xa, xb = (6.5, 51.5) if s_wing > 0 else (-51.5, -6.5)
        for tier in range(5):
            zt = 1.2 + tier * 0.95
            yt = y_fl + 0.55 + tier * 0.34
            yield "dais", block(xa, xb, y_fl, yt, zt, zt + 0.92)
            # Row of gleaming standing golden Kannon statues along every tier!
            # 22 statues per tier x 5 tiers x 2 wings = 220 standing golden Kannons!
            k_xs = np.linspace(xa + 1.0, xb - 1.0, 22)
            for kx in k_xs:
                # Lotus pedestal + standing golden robe body + golden head + tiny halo disc!
                yield "lotus", cylinder_y(float(kx), zt + 0.46, yt, yt + 0.22, 0.24, sections=8)
                yield "gold", taper_cylinder_y(float(kx), zt + 0.46, yt + 0.22, yt + 1.48, 0.20, 0.14, sections=8)
                yield "gold", taper_cylinder_y(float(kx), zt + 0.46, yt + 1.48, yt + 1.82, 0.13, 0.08, sections=8)

    # 2) Colossal Central Seated SENJU KANNON (Thousand-Armed Avalokitesvara) on a Golden Lotus Throne!
    def oval(cx, cy, cz, rx, ry, rz):
        m = trimesh.creation.icosphere(subdivisions=2)
        m.apply_scale([rx, ry, rz])
        m.apply_translation([cx, cy, cz])
        return ensure_outward(m)

    yield "dais", taper_cylinder_y(0.0, 2.6, y_fl, y_fl + 1.15, 3.4, 3.0, sections=8)
    for i in range(20):
        t = i * tau / 20
        yield "lotus", oval(2.6 * cos(t), y_fl + 1.35, 2.6 + 2.0 * sin(t), 0.36, 0.38, 0.30)
    yk = y_fl + 1.55
    yield "gold", oval(0.0, yk + 0.65, 2.6, 2.25, 0.80, 1.55)
    yield "gold", oval(0.0, yk + 2.05, 2.6, 1.45, 1.75, 1.05)
    yield "gold", oval(0.0, yk + 4.05, 2.6, 0.85, 1.05, 0.85)
    # Radiating fan of golden Thousand-Arms & halo behind Senju Kannon!
    for i in range(24):
        ang = -0.35 * pi + (1.70 * pi) * i / 23
        ax = 3.25 * cos(ang)
        ay = yk + 2.65 + 3.25 * sin(ang)
        yield "gold", oval(ax, ay, 3.75, 0.22, 0.22, 0.14)
    # Suspended gilded coffered canopy (Tengai) overhead
    yield "coffer", block(-3.2, 3.2, 7.65, 7.95, 0.4, 4.8)
    yield "gold", block(-3.4, 3.4, 7.45, 7.65, 0.2, 5.0)


def members():
    """Yield all watertight solid members of Sanjusangendo 33-Bay Hall of a Thousand Kannons."""
    yield from _podium_and_toshiya_veranda()
    yield from _thirty_three_bay_hall_and_roof()
    yield from _thousand_golden_kannons_and_senju_buddha()
