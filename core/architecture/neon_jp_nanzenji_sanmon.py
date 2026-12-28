"""Nanzen-ji Sanmon Monumental Zen Mountain Gate (Kyoto, 1628 CE): colossal two-storey
unpainted dark-zelkova Zenshuyo Zen gatehouse — 18 massive round keyaki columns on
granite soseki boulders, open 3-portal passage flanked by twin yamaro stair wings,
dense continuous tsumegumi intercolumnar bracketry on daiwa crown plates, Goemon's
panoramic upper balcony, arched katomado flame windows, gilded Shaka & 16 Arhats altar,
and sweeping monumental hongawara irimoya roof.
"""
from __future__ import annotations

import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    irimoya_upper_gable,
    katomado_bay,
    mitesaki_bracket,
    sori_roof,
    taper_cylinder_y,
)

# Reference Zenshuyo Tsumegumi continuous intercolumnar bracket + daiwa plate station for tests & Panel 04 closeup
TSUMEGUMI_STATION = (0.0, 12.60, -4.6)


def zenshuyo_tsumegumi_bay(
    cx: float,
    y_plate: float,
    cz: float,
    bay_w: float = 2.8,
):
    """Authentic Zen Zenshuyo continuous Tsumegumi intercolumnar bracketry on a Daiwa crown plate!

    Demonstrates the unmistakable Zen structural system:
    - Lower penetrating tie-beam (`kashiranuki` -> `kanawa_a`)
    - Wide stepped crowning plate (`daiwa` -> `kanawa_b`) distributing roof loads continuously between columns!
    - Twin closely-packed multi-tier `mitesaki` brackets (`masu`, `makito`, `hijiki`, `odaruki`):
      one seated over the bay center AND one over the flanking column!
    - Sculpted Zen projecting nose-bracket (`kibana` -> `kusabi`) piercing the column head!
    """
    hw = bay_w / 2.0
    # 1) Kashiranuki penetrating tie beam & wider stepped Daiwa crown plate directly above!
    yield "kanawa_a", block(cx - hw, cx + hw, y_plate, y_plate + 0.30, cz - 0.16, cz + 0.16)
    yield "kanawa_b", block(cx - hw, cx + hw, y_plate + 0.30, y_plate + 0.48, cz - 0.24, cz + 0.24)
    # 2) Projecting carved Zen kibana nose-bracket on the right column head
    yield "kusabi", block(cx + hw * 0.45 - 0.10, cx + hw * 0.45 + 0.10, y_plate + 0.04, y_plate + 0.26, cz - 0.72, cz + 0.28)
    # 3) Twin closely-packed intercolumnar & column-top 2-tier Mitesaki brackets marching continuously along the Daiwa!
    for dx in (-hw * 0.45, hw * 0.45):
        yield from mitesaki_bracket(
            cx + dx, y_plate + 0.48, cz, -1, tiers=2, step=0.40, scale=0.72, axis="z", include_odaruki=True,
            role_masu="masu", role_hijiki="hijiki", role_makito="makito", role_odaruki="odaruki",
        )


def _sanmon_podium_and_lower_colonnade():
    """Broad Kyoto granite approach court, 18 colossal zelkova pillars, open triple portals, & flanking yamaro stair wings!"""
    # Flagstone temple plaza & broad Zen gravel approach walk
    yield "approach", block(-24.0, 24.0, -0.45, 0.0, -16.0, 16.0)
    yield "flagstone", block(-17.5, 17.5, 0.0, 0.48, -7.8, 7.8)
    # Stone approach ramps along south & north central portals
    for sz in SIDES:
        yield "approach", block(-6.4, 6.4, 0.0, 0.48, sz * 9.8 if sz < 0 else 7.8, -7.8 if sz < 0 else 9.8)

    y0 = 0.48
    y_bal = 8.45
    a, b = 11.4, 5.2

    # 1) 18 Colossal Unpainted Round Zelkova Columns (6 along X x 3 along Z = 18!) on Giant Granite Soseki Stones!
    xs = np.linspace(-a, a, 6)   # 5 monumental bays (width = 22.8 m!)
    zs = np.linspace(-b, b, 3)   # 2 deep bays (depth = 10.4 m!)
    for ix, x in enumerate(xs):
        for iz, z in enumerate(zs):
            yield "ishi", taper_cylinder_y(float(x), float(z), y0, y0 + 0.48, 0.62, 0.52, sections=12)
            # Stout entasis aged-zelkova pillars rising 7.6 metres to the balcony deck!
            yield "hashira", taper_cylinder_y(float(x), float(z), y0 + 0.48, y_bal - 0.55, 0.42, 0.36, sections=14)

    # Massive penetrating horizontal nuki ties & continuous lower Daiwa crown plates!
    for yn in (y0 + 4.4, y_bal - 0.85):
        for z in zs:
            yield "nuki", block(-a - 0.45, a + 0.45, yn, yn + 0.34, float(z) - 0.18, float(z) + 0.18)
        for x in xs:
            yield "nuki", block(float(x) - 0.18, float(x) + 0.18, yn, yn + 0.34, -b - 0.45, b + 0.45)
    for sz in SIDES:
        yield "keta", block(-a - 0.5, a + 0.5, y_bal - 0.55, y_bal - 0.32, sz * b - 0.28, sz * b + 0.28)
    for sx in SIDES:
        yield "keta", block(sx * a - 0.28, sx * a + 0.28, y_bal - 0.55, y_bal - 0.32, -b - 0.5, b + 0.5)

    # Heavy Double-Leaf Timber Gate Doors folded open in the central 3 bays (ix = 1, 2, 3)!
    for ix in (1, 2, 3):
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        # Heavy wooden door leaves swung inward along Z at both edges of each open portal!
        for x_hinge, dx_in in ((x0 + 0.42, 0.14), (x1 - 0.42, -0.14)):
            yield "dark_wood", block(min(x_hinge, x_hinge + dx_in), max(x_hinge, x_hinge + dx_in),
                                     y0 + 0.2, y0 + 4.35, -1.65, 0.0)
            yield "hoop", block(min(x_hinge, x_hinge + dx_in) - 0.02, max(x_hinge, x_hinge + dx_in) + 0.02,
                                y0 + 1.2, y0 + 1.38, -1.68, 0.02)
            yield "hoop", block(min(x_hinge, x_hinge + dx_in) - 0.02, max(x_hinge, x_hinge + dx_in) + 0.02,
                                y0 + 3.2, y0 + 3.38, -1.68, 0.02)

    # Dense Continuous Lower TSUMEGUMI Intercolumnar Brackets supporting the wide Goemon panoramic balcony!
    for sz in SIDES:
        for bx in np.linspace(-a, a, 15):
            yield from mitesaki_bracket(float(bx), y_bal - 0.32, sz * b, sz, tiers=2, step=0.38, scale=0.68, axis="z", include_odaruki=False)
    for sx in SIDES:
        for bz in np.linspace(-b, b, 7):
            yield from mitesaki_bracket(sx * a, y_bal - 0.32, float(bz), sx, tiers=2, step=0.38, scale=0.68, axis="x", include_odaruki=False)

    # Flanking Covered Staircase Wings (Yamaro) attached cleanly at x = ±(a + 3.4) housing steep access stairs!
    for sx in SIDES:
        wx = sx * (a + 3.2)
        wa, wb = 2.8, 3.6
        for px in (wx - wa, wx + wa):
            for pz in (-wb, wb):
                yield "ishi", cylinder_y(px, pz, y0, y0 + 0.35, 0.36, sections=10)
                yield "hashira", cylinder_y(px, pz, y0 + 0.35, y_bal - 0.35, 0.24, sections=10)
        # Enclosed timber stairhouse walls & steep wooden stairway rising inside to Goemon's balcony!
        yield "dark_wood", block(wx - wa, wx + wa, y0, y_bal - 0.35, -wb - 0.10, -wb + 0.10)
        yield "dark_wood", block(wx - wa, wx + wa, y0, y_bal - 0.35, wb - 0.10, wb + 0.10)
        edge_x = wx + sx * wa
        yield "dark_wood", block(edge_x - 0.10, edge_x + 0.10, y0, y_bal - 0.35, -wb, wb)
        for st in range(18):
            yt = y0 + (y_bal - y0) * (st + 1) / 18
            zt = -3.0 + (6.0 * st) / 18
            yield "tread", block(wx - 1.2, wx + 1.2, yt - 0.16, yt, zt, zt + 0.32)
        # Sweeping lower side-wing roof over each Yamaro stair tower
        yield from sori_roof(
            wa + 1.8, wb + 1.8, run=2.6, rise=1.85, y=y_bal - 0.15,
            rows=6, corner_lift=0.45, tile_density=3.2, cx=wx, cz=0.0,
        )


def _upper_gohoro_balcony_and_roof():
    """Goemon's iconic panoramic balcony, Gohōrō Zen upper hall with katomado windows, Shaka & 16 Arhats altar, & monumental irimoya roof!"""
    y_bal = 9.05
    y_top = 12.60
    a, b = 10.6, 4.6
    ba, bb = a + 1.85, b + 1.85

    # Wide overhanging panoramic wooden observation deck (Goemon's cherry-blossom balcony!)
    for x in np.linspace(-ba + 0.3, ba - 0.3, 18):
        yield "joist", block(float(x) - 0.10, float(x) + 0.10, y_bal - 0.36, y_bal - 0.12, -bb, bb)
    yield "board", block(-ba, ba, y_bal - 0.12, y_bal, -bb, bb)
    # Stout dark-timber Zen koran balcony balustrade wrapping all 4 sides!
    yield from balustrade_run(-ba + 0.1, -bb + 0.1, ba - 0.1, -bb + 0.1, y_bal, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="bronze")
    yield from balustrade_run(-ba + 0.1, bb - 0.1, ba - 0.1, bb - 0.1, y_bal, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="bronze")
    yield from balustrade_run(-ba + 0.1, -bb + 0.1, -ba + 0.1, bb - 0.1, y_bal, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="bronze")
    yield from balustrade_run(ba - 0.1, -bb + 0.1, ba - 0.1, bb - 0.1, y_bal, height=1.08, role_rail="hashira", role_cap="dark_wood", role_giboshi="bronze")

    # Upper Gohoro 5x2-bay Zen Sanctuary Hall with arched Katomado flame windows on all 4 elevations!
    xs = np.linspace(-a, a, 6)
    zs = np.linspace(-b, b, 3)
    for x in xs:
        for sz in SIDES:
            yield "hashira", cylinder_y(float(x), sz * b, y_bal, y_top, 0.26, sections=12)
    for z in zs[1:-1]:
        for sx in SIDES:
            yield "hashira", cylinder_y(sx * a, float(z), y_bal, y_top, 0.26, sections=12)
    for sz in SIDES:
        for x0, x1 in zip(xs[:-1], xs[1:]):
            yield from katomado_bay(float(x0) + 0.26, float(x1) - 0.26, y_bal, y_top, sz * b, axis="z",
                                    role_wall="dark_wood", role_frame="hashira", role_lattice="shoji")
    for sx in SIDES:
        for z0, z1 in zip(zs[:-1], zs[1:]):
            yield from katomado_bay(float(z0) + 0.26, float(z1) - 0.26, y_bal, y_top, sx * a, axis="x",
                                    role_wall="dark_wood", role_frame="hashira", role_lattice="shoji")

    # Sacred Upper Sanctuary Interior: Gilded Hokan Shaka Nyorai & Sixteen Arhats (Rakan) lined along the altar!
    yield "dais", block(-7.6, 7.6, y_bal, y_bal + 0.78, 0.4, 3.2)
    # Central Crowned Shaka Nyorai Buddha
    yield "gold", taper_cylinder_y(0.0, 1.8, y_bal + 0.78, y_bal + 2.55, 0.72, 0.36, sections=12)
    yield "gold", taper_cylinder_y(0.0, 1.8, y_bal + 2.55, y_bal + 3.15, 0.32, 0.16, sections=12)
    # Sixteen Golden Arhats (8 on left, 8 on right!) flanking Shaka Nyorai!
    for sx in SIDES:
        for ax in np.linspace(1.8, 7.0, 8):
            yield "gold", taper_cylinder_y(sx * float(ax), 1.8, y_bal + 0.78, y_bal + 1.95, 0.22, 0.12, sections=8)

    # Upper Continuous TSUMEGUMI Intercolumnar Zen Bracketry + Explicit Verified Central Specimen!
    yield from zenshuyo_tsumegumi_bay(TSUMEGUMI_STATION[0], TSUMEGUMI_STATION[1], TSUMEGUMI_STATION[2], bay_w=2.8)
    # Remaining perimeter Kashiranuki, Daiwa plates & dense continuous 2-tier Mitesaki brackets!
    for sz in SIDES:
        if sz > 0:
            yield "keta", block(-a - 0.4, a + 0.4, y_top, y_top + 0.48, sz * b - 0.24, sz * b + 0.24)
        else:
            yield "keta", block(-a - 0.4, -1.4, y_top, y_top + 0.48, -b - 0.24, -b + 0.24)
            yield "keta", block(1.4, a + 0.4, y_top, y_top + 0.48, -b - 0.24, -b + 0.24)
        for bx in np.linspace(-a, a, 15):
            if sz < 0 and abs(bx) < 1.6:
                continue  # already emitted inside zenshuyo_tsumegumi_bay!
            yield from mitesaki_bracket(float(bx), y_top + 0.48, sz * b, sz, tiers=2, step=0.40, scale=0.72, axis="z", include_odaruki=True)
    for sx in SIDES:
        yield "keta", block(sx * a - 0.24, sx * a + 0.24, y_top, y_top + 0.48, -b - 0.4, b + 0.4)
        for bz in np.linspace(-b, b, 7):
            yield from mitesaki_bracket(sx * a, y_top + 0.48, float(bz), sx, tiers=2, step=0.40, scale=0.72, axis="x", include_odaruki=True)

    # Heavy interior Zen roof trusses
    for x in xs[1:-1]:
        yield "beam", block(float(x) - 0.28, float(x) + 0.28, y_top + 0.55, y_top + 1.25, -b, b)
        yield "king", block(float(x) - 0.22, float(x) + 0.22, y_top + 1.25, 21.4, -0.22, 0.22)
    yield "spine", block(-8.4, 8.4, 21.2, 21.8, -0.28, 0.28)

    # COLOSSAL MONUMENTAL SWEEPING HONGAWARA TILED IRIMOYA ROOF (rising to 22.8 m!)
    eave_y = y_top + 1.28  # 13.88
    yield from sori_roof(
        a + 4.0, b + 4.0, run=5.4, rise=3.65, y=eave_y,
        rows=8, corner_lift=1.08, tile_density=2.8,
    )
    crown_y = eave_y + 3.65
    yield from irimoya_upper_gable(
        half_x=9.6, half_z=3.6, y_base=crown_y, rise=4.25,
        steps=10, ridge_extend=1.05,
    )
    ridge_top = crown_y + 4.25 + 0.82
    for sx in SIDES:
        yield "sangi", block(sx * 10.5 - 0.35, sx * 10.5 + 0.35, ridge_top - 0.1, ridge_top + 1.35, -0.45, 0.45)


def members():
    """Yield all watertight solid members of Nanzen-ji Sanmon Monumental Zen Mountain Gate."""
    yield from _sanmon_podium_and_lower_colonnade()
    yield from _upper_gohoro_balcony_and_roof()
