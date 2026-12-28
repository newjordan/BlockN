"""Chuson-ji Konjikido All-Gold Pure Land Relic Hall (Hiraizumi, Iwate, 1124 CE):
Northern Fujiwara jewel-box sanctuary sheathed entirely in gold leaf and black urushi
lacquer with iridescent mother-of-pearl (raden) inlays — square 3x3-bay golden hall
crowned by a gilded hogyo pyramidal shingle roof and hoju finial, housing three
black-and-gold Fujiwara relic altars, 33 gilded Pure Land deities, four pearl-banded
Maki-bashira columns, and an interlocking gilded coffered ceiling (gotenjo).
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    mitesaki_bracket,
    solid,
    taper_cylinder_y,
)
from .kigumi import _U, _V, _W

# Reference Heian Gotenjo coffered-ceiling & pearl-inlaid Maki-bashira capital joint station!
GOTENJO_STATION = (0.0, 5.15, 0.0)


def gotenjo_coffer_ceiling_joint(
    cx: float,
    y_grid: float,
    cz: float,
    span: float = 2.2,
    rib_w: float = 0.16,
    rib_h: float = 0.24,
):
    """Authentic Heian Konjikido interlocking coffered ceiling grid (gotenjo) + pearl-inlaid coffer panel!

    Two pairs of orthogonal ceiling ribs (`kanawa_a` along X, `kanawa_b` along Z) half-lap cleanly
    into a precision golden coffer square (`coffer`), pinned at the four corners by mother-of-pearl
    boss rosettes (`white_lacquer`) and capped above by a gilded lacquer ceiling board (`gold`)!
    """
    hs = span / 2.0
    hr = rib_w / 2.0
    hh = rib_h / 2.0
    cell = 0.56  # half-width of central coffer square
    # Lower half-lapped X-ribs (at z = cz ± cell)
    for sz in SIDES:
        yield "kanawa_a", block(cx - hs, cx + hs, y_grid, y_grid + hh, cz + sz * cell - hr, cz + sz * cell + hr)
    # Upper half-lapped Z-ribs (at x = cx ± cell) resting cleanly atop X-ribs
    for sx in SIDES:
        yield "kanawa_b", block(cx + sx * cell - hr, cx + sx * cell + hr, y_grid + hh, y_grid + rib_h, cz - hs, cz + hs)
    # Four mother-of-pearl (raden) corner boss ornaments pinning each half-lap intersection!
    for sx in SIDES:
        for sz in SIDES:
            yield "white_lacquer", block(
                cx + sx * cell - 0.10, cx + sx * cell + 0.10,
                y_grid - 0.05, y_grid,
                cz + sz * cell - 0.10, cz + sz * cell + 0.10,
            )
    # Recessed gilded lacquer coffer panel & crowning ceiling board seated flush atop the grid!
    yield "coffer", block(cx - cell + hr, cx + cell - hr, y_grid + rib_h, y_grid + rib_h + 0.08,
                          cz - cell + hr, cz + cell - hr)
    yield "gold", block(cx - hs + 0.15, cx + hs - 0.15, y_grid + rib_h + 0.08, y_grid + rib_h + 0.16,
                        cz - hs + 0.15, cz + hs - 0.15)


def _site_podium_and_golden_hall():
    """Mossy Hiraizumi cedar court, stepped granite podium, all-gold 3x3-bay hall, Maki-bashira & 3 Fujiwara altars!"""
    # Serene mossy Hiraizumi hilltop precinct
    yield "moss", block(-13.5, 13.5, -0.45, 0.0, -13.5, 13.5)
    yield "approach", block(-9.8, 9.8, -0.35, 0.08, -10.8, 9.8)
    # Stepped granite podium with gilded perimeter curbing
    yield "ishi", block(-6.8, 6.8, 0.08, 0.68, -6.8, 6.8)
    yield "sangi", block(-6.0, 6.0, 0.68, 1.25, -6.0, 6.0)
    # Central south stone entrance stair flanked by black-and-gold lacquer balustrades
    for i in range(6):
        za = -6.8 - (6 - i) * 0.34
        yield "approach", block(-1.65, 1.65, 0.08, 0.08 + 1.17 * (i + 1) / 6, za, za + 0.34)
    for sx in (-1.85, 1.85):
        yield "black", block(sx - 0.14, sx + 0.14, 0.08, 1.55, -8.85, -6.0)
        yield "gold", block(sx - 0.16, sx + 0.16, 1.55, 1.68, -8.88, -5.98)

    y0 = 1.25
    y1 = 5.45
    a = 4.5

    # Black-urushi lacquer & gold-trimmed veranda floor deck (engawa) wrapping the jewel-box hall!
    va = a + 1.05
    yield "black", block(-va, va, y0, y0 + 0.22, -va, va)
    yield "gold", block(-va - 0.05, va + 0.05, y0 + 0.16, y0 + 0.24, -va - 0.05, va + 0.05)
    y_fl = y0 + 0.22
    # Gilded & black-lacquer koran balustrades around the veranda (open at central south portal!)
    yield from balustrade_run(-va, -va, -1.6, -va, y_fl, height=0.88, role_rail="black", role_cap="gold", role_giboshi="gold")
    yield from balustrade_run(1.6, -va, va, -va, y_fl, height=0.88, role_rail="black", role_cap="gold", role_giboshi="gold")
    yield from balustrade_run(-va, va, va, va, y_fl, height=0.88, role_rail="black", role_cap="gold", role_giboshi="gold")
    yield from balustrade_run(-va, -va, -va, va, y_fl, height=0.88, role_rail="black", role_cap="gold", role_giboshi="gold")
    yield from balustrade_run(va, -va, va, va, y_fl, height=0.88, role_rail="black", role_cap="gold", role_giboshi="gold")

    # 3x3-Bay Exterior All-Gold Colonnade + Mother-of-Pearl (Raden) Inlaid Wall Bays!
    coords = np.linspace(-a, a, 4)
    for u in coords:
        for s in SIDES:
            yield "black", cylinder_y(float(u), s * a, y_fl, y_fl + 0.24, 0.24, sections=12)
            yield "gold", cylinder_y(float(u), s * a, y_fl + 0.24, y1 - 0.30, 0.20, sections=12)
            if abs(u) < a - 0.1:
                yield "black", cylinder_y(s * a, float(u), y_fl, y_fl + 0.24, 0.24, sections=12)
                yield "gold", cylinder_y(s * a, float(u), y_fl + 0.24, y1 - 0.30, 0.20, sections=12)
    # Perimeter gilded eaves girders & intricate gilded 2-tier Mitesaki brackets on all 4 sides!
    for s in SIDES:
        yield "gold", block(-a - 0.22, a + 0.22, y1 - 0.30, y1, s * a - 0.16, s * a + 0.16)
        yield "gold", block(s * a - 0.16, s * a + 0.16, y1 - 0.30, y1, -a - 0.22, a + 0.22)
        for u in np.linspace(-a, a, 7):
            yield from mitesaki_bracket(float(u), y1, s * a, s, tiers=2, step=0.36, scale=0.68, axis="z", include_odaruki=True,
                                        role_masu="gold", role_hijiki="coffer", role_makito="gold", role_odaruki="gold")
            if abs(u) < a - 0.1:
                yield from mitesaki_bracket(s * a, y1, float(u), s, tiers=2, step=0.36, scale=0.68, axis="x", include_odaruki=True,
                                            role_masu="gold", role_hijiki="coffer", role_makito="gold", role_odaruki="gold")

    # All-Gold Sheathed Exterior Wall Panels with Black Urushi Molding & Mother-of-Pearl Medallions (open central south bay!)
    for s in SIDES:
        for i, (u0, u1) in enumerate(zip(coords[:-1], coords[1:])):
            if s < 0 and i == 1:
                # Open central south doorway framing the dazzling inner pearl-and-gold Fujiwara altars!
                yield "gold", block(float(u0) + 0.20, float(u1) - 0.20, y1 - 0.88, y1 - 0.30, -a - 0.12, -a + 0.12)
                yield "white_lacquer", block(float(u0) + 0.45, float(u1) - 0.45, y1 - 0.72, y1 - 0.46, -a - 0.15, -a + 0.15)
            else:
                yield "gold", block(float(u0) + 0.20, float(u1) - 0.20, y_fl, y1 - 0.30, s * a - 0.10, s * a + 0.10)
                yield "black", block(float(u0) + 0.22, float(u1) - 0.22, y_fl + 1.05, y_fl + 1.22, s * a - 0.13, s * a + 0.13)
                yield "white_lacquer", block(0.5 * (u0 + u1) - 0.28, 0.5 * (u0 + u1) + 0.28, y_fl + 1.95, y_fl + 2.45, s * a - 0.13, s * a + 0.13)
            # East & West walls
            yield "gold", block(s * a - 0.10, s * a + 0.10, y_fl, y1 - 0.30, float(u0) + 0.20, float(u1) - 0.20)
            yield "black", block(s * a - 0.13, s * a + 0.13, y_fl + 1.05, y_fl + 1.22, float(u0) + 0.22, float(u1) - 0.22)
            yield "white_lacquer", block(s * a - 0.13, s * a + 0.13, y_fl + 1.95, y_fl + 2.45, 0.5 * (u0 + u1) - 0.28, 0.5 * (u0 + u1) + 0.28)

    # --- FOUR LEGENDARY MAKI-BASHIRA ("WRAPPED PILLARS") WITH MOTHER-OF-PEARL RADEN BANDS! ---
    for sx in SIDES:
        for sz in SIDES:
            px, pz = sx * 1.65, sz * 1.65
            yield "gold", cylinder_y(px, pz, y_fl, y1 - 0.15, 0.22, sections=14)
            # Six glowing iridescent mother-of-pearl (raden) inlaid rings wrapping every Maki-bashira column!
            for yr in np.linspace(y_fl + 0.45, y1 - 0.55, 6):
                yield "white_lacquer", cylinder_y(px, pz, float(yr), float(yr) + 0.16, 0.242, sections=14)
                yield "black", cylinder_y(px, pz, float(yr) + 0.16, float(yr) + 0.21, 0.232, sections=14)

    # --- THREE OPULENT FUJIWARA RELIC ALTARS (Shumidan: Central Kiyohira, West Motohira, East Hidehira!) ---
    # Each black-urushi & gold-trimmed stepped altar carries an Amida Triad + 8 Bodhisattvas (33 gilded statues total!)
    altars = [
        (0.0, 0.85, 1.55, 1.25),    # Central Fujiwara no Kiyohira Altar
        (-2.55, 1.45, 1.05, 1.15),  # Left (West) Motohira Altar
        (2.55, 1.45, 1.05, 1.15),   # Right (East) Hidehira Altar
    ]
    for ax, az, aw, ad in altars:
        yield "black", block(ax - aw, ax + aw, y_fl, y_fl + 0.68, az - ad, az + ad)
        yield "gold", block(ax - aw - 0.06, ax + aw + 0.06, y_fl + 0.68, y_fl + 0.84, az - ad - 0.06, az + ad + 0.06)
        yield "white_lacquer", block(ax - aw + 0.15, ax + aw - 0.15, y_fl + 0.28, y_fl + 0.46, az - ad - 0.03, az - ad + 0.03)
        # Central Amida Nyorai + 2 flanking Bodhisattvas + 8 guardian/attendant figures (11 per altar x 3 = 33!)
        yield "lotus", taper_cylinder_y(ax, az, y_fl + 0.84, y_fl + 1.10, 0.46, 0.36, sections=10)
        yield "gold", taper_cylinder_y(ax, az, y_fl + 1.10, y_fl + 2.35, 0.36, 0.18, sections=12)
        for s_att in SIDES:
            yield "gold", taper_cylinder_y(ax + s_att * (aw * 0.52), az - 0.15, y_fl + 0.84, y_fl + 1.85, 0.20, 0.11, sections=8)
        for idx_g in range(8):
            gx = ax - aw * 0.78 + (1.56 * aw) * idx_g / 7
            gz = az - ad * 0.62 if idx_g % 2 == 0 else az + ad * 0.55
            yield "gold", taper_cylinder_y(float(gx), gz, y_fl + 0.84, y_fl + 1.52, 0.12, 0.07, sections=8)

    # Explicit verified Gotenjo interlocking coffered ceiling grid right over the central altar (Panel 04 specimen!)
    yield from gotenjo_coffer_ceiling_joint(GOTENJO_STATION[0], GOTENJO_STATION[1], GOTENJO_STATION[2])
    # Surrounding full-hall gilded coffered ceiling grid + upper king-post spire mast
    for u in np.linspace(-a + 0.5, a - 0.5, 7):
        if abs(u) > 0.8:
            yield "coffer", block(float(u) - 0.08, float(u) + 0.08, y1 - 0.25, y1 - 0.05, -a + 0.2, a - 0.2)
            yield "coffer", block(-a + 0.2, a - 0.2, y1 - 0.25, y1 - 0.05, float(u) - 0.08, float(u) + 0.08)
    yield "king", block(-0.20, 0.20, y1 + 0.20, 10.6, -0.20, 0.20)

    # --- SOARING ALL-GOLD PYRAMIDAL HOGYO SHINGLE ROOF (Hongawara-gata gilded planks!) & GOLDEN HOJU CROWN! ---
    ra = a + 2.55
    eave_y = y1 + 0.72  # 6.17
    roof_rise = 4.55
    run_top = ra - 0.55
    for turn in range(4):
        count = 34
        rows = 16
        for i in range(count):
            u = 2.0 * (i + _U) / count - 1.0
            for j in range(rows):
                t = (j + _W) / rows
                x = u * (ra - run_top * t)
                z = -ra + run_top * t
                h = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.88 * (u ** 8) * ((1.0 - t) ** 2)
                for _ in range(turn):
                    x, z = -z, x
                # Alternating lustrous gold & warm antique-gold shingle courses!
                role_s = "gold" if (i + j) % 2 == 0 else "coffer"
                yield role_s, solid(np.column_stack((x, h + 0.14 * _V, z)))
                if j == 0:
                    yield "black", solid(np.column_stack((x, h - 0.22 + 0.10 * _V, z)))
                if i % 2 == 0:
                    v = (u - (2 * i + 1) / count + 1) * 0.28 + (2 * i + 1) / count - 1
                    hr = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.88 * (v ** 8) * ((1.0 - t) ** 2)
                    xx, zz = v * (ra - run_top * t), -ra + run_top * t
                    for _ in range(turn):
                        xx, zz = -zz, xx
                    yield "taruki", solid(np.column_stack((xx, hr - 0.16 + 0.15 * _V, zz)))

    # Sculpted Gilded Roban Lotus Basin & Sacred Hoju Jewel Finial crowning the Hall of Gold!
    yf = eave_y + roof_rise + 0.14
    yield "gold", block(-0.78, 0.78, yf, yf + 0.42, -0.78, 0.78)
    yield "gold", taper_cylinder_y(0.0, 0.0, yf + 0.42, yf + 0.95, 0.68, 0.84, sections=14)
    yield "gold", taper_cylinder_y(0.0, 0.0, yf + 0.95, yf + 2.25, 0.52, 0.04, sections=14)


def members():
    """Yield all watertight solid members of Chuson-ji Konjikido All-Gold Pure Land Relic Hall."""
    yield from _site_podium_and_golden_hall()
