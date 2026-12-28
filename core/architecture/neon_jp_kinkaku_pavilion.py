"""Kinkaku-ji (Golden Pavilion & Mirror Pond, Kyoto): three distinct architectural styles
stacked cleanly — Shinden-zukuri white-plaster lower hall (Hosui-in) with projecting
tsuridono fishing deck over the pond, Buke-zukuri gilded middle floor (Choon-do), and
Zenshuyo arched katomado gilded upper pavilion (Kukkyo-cho) crowned by a soaring hogyo
pyramidal hiwadabuki roof and bronze-gold Ho-o phoenix — set on Kyoko-chi Mirror Pond
with stone islets, garden pines, and an arched timber bridge.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np

from .neon_jp_kigumi import (
    SIDES,
    ari_tsugi,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    katomado_bay,
    mitesaki_bracket,
    phoenix_finial,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
    wedged_nuki_bent,
)
from .kigumi import _U, _V, _W

# Reference Ari-tsugi dovetail scarf + mitesaki eaves station for tests and Panel 04 closeup
JOINERY_STATION = (0.0, 11.78, -3.60)


def _mirror_pond_and_islets():
    """Kyoko-chi Mirror Pond, mossy shoreline, sculpted stone islets, pines, and arched timber bridge."""
    # Tranquil Mirror Pond water basin
    yield "water", block(-24.0, 24.0, -0.50, 0.0, -20.0, 15.0)
    # Stone pond coping embankments along north & east garden shore
    yield "ishi", block(-25.0, 25.0, -0.50, 0.72, 13.5, 16.5)
    yield "moss", block(-24.8, 24.8, 0.72, 0.92, 13.7, 16.3)
    yield "ishi", block(16.5, 25.0, -0.50, 0.72, -20.0, 14.0)
    yield "moss", block(16.8, 24.8, 0.72, 0.92, -19.8, 13.8)
    # Pavilion shoreline headland extending from north bank under Kinkaku-ji
    yield "ishi", block(-8.4, 9.2, -0.50, 0.65, -6.4, 13.8)
    yield "sangi", block(-7.6, 7.6, 0.65, 1.05, -5.8, 5.8)
    yield "moss", block(-8.2, 9.0, 0.65, 0.85, 6.2, 13.5)

    # Sculpted stone islets in Mirror Pond: Ashihara-jima (south-west), Kame-jima (south-east), Tsuru-jima
    islets = [
        (-9.5, -13.5, 3.6, 2.4, 1.15),
        (7.5, -13.2, 2.8, 2.0, 1.05),
        (-16.5, -5.8, 2.4, 2.2, 0.95),
    ]
    for ix, iz, rx, rz, h in islets:
        yield "ishi", taper_cylinder_y(ix, iz, -0.45, h * 0.65, max(rx, rz), max(rx, rz) * 0.78, sections=9)
        yield "sangi", taper_cylinder_y(ix + 0.4, iz - 0.2, h * 0.50, h, rx * 0.62, rx * 0.35, sections=7)
        yield "moss", taper_cylinder_y(ix, iz, h * 0.62, h * 0.82, rx * 0.76, rx * 0.56, sections=9)
        # Sculpted Japanese garden black pine (kuromatsu) leaning gracefully over the water
        yield "dark_wood", taper_cylinder_y(ix - 0.3, iz + 0.2, h * 0.75, h + 2.4, 0.24, 0.14, sections=8)
        yield "dark_wood", block(ix - 0.3, ix + 1.5, h + 1.7, h + 1.92, iz + 0.08, iz + 0.30)
        yield "dark_wood", block(ix - 1.6, ix - 0.2, h + 2.1, h + 2.30, iz - 0.10, iz + 0.12)
        for px, py, pz, pr in [
            (ix + 1.5, h + 1.95, iz + 0.2, 1.15),
            (ix - 1.5, h + 2.32, iz, 1.05),
            (ix - 0.2, h + 2.65, iz + 0.2, 1.35),
        ]:
            yield "moss", taper_cylinder_y(px, pz, py, py + 0.55, pr, pr * 0.65, sections=10)

    # Graceful arched timber garden bridge connecting east bank (x=16.8) to pavilion shore (x=8.4) at z=2.5
    bx0, bx1, bz = 8.4, 16.8, 2.5
    n_plank = 26
    for i in range(n_plank):
        t0, t1 = i / n_plank, (i + 1) / n_plank
        xa = bx0 + (bx1 - bx0) * t0
        xb = bx0 + (bx1 - bx0) * t1
        arch = 0.85 + 0.82 * sin(pi * (t0 + t1) * 0.5)
        yield "walk", block(xa, xb - 0.02, arch, arch + 0.12, bz - 1.15, bz + 1.15)
        if i % 4 == 0:
            for sz in SIDES:
                yield "hashira", block(xa - 0.06, xa + 0.06, arch + 0.12, arch + 0.92, bz + sz * 1.05 - 0.06, bz + sz * 1.05 + 0.06)
                yield "gold", taper_cylinder_y(xa, bz + sz * 1.05, arch + 0.92, arch + 1.12, 0.08, 0.03, sections=8)
        # Continuous curved stringer & handrail segments
        arch0 = 0.85 + 0.82 * sin(pi * t0)
        arch1 = 0.85 + 0.82 * sin(pi * t1)
        for sz in SIDES:
            for y_off, h_bar, role in [(-0.22, 0.22, "sleeper"), (0.78, 0.11, "hashira")]:
                p0, p1 = arch0 + y_off, arch1 + y_off
                xs = xa + (xb - xa) * _U
                ys = p0 + (p1 - p0) * _U + h_bar * _V
                zs = (bz + sz * 1.05 - 0.07) + 0.14 * _W
                yield role, solid(np.column_stack((xs, ys, zs)))
    # Bridge timber piers standing in the pond
    for px in (10.8, 14.4):
        for sz in SIDES:
            yield "ishi", block(px - 0.34, px + 0.34, -0.45, 0.15, bz + sz * 0.9 - 0.34, bz + sz * 0.9 + 0.34)
            yield "stilt", block(px - 0.14, px + 0.14, 0.15, 1.42, bz + sz * 0.9 - 0.14, bz + sz * 0.9 + 0.14)


def _deck_and_joists(a: float, b: float, y: float, cx: float = 0.0, cz: float = 0.0, role_board: str = "board"):
    for x in np.linspace(-a + 0.25, a - 0.25, max(5, round(a * 1.6))):
        yield "joist", block(cx + x - 0.08, cx + x + 0.08, y - 0.28, y - 0.09, cz - b + 0.15, cz + b - 0.15)
    zs = np.linspace(-b + 0.1, b - 0.1, max(8, round(b * 2.5)) + 1)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        yield role_board, block(cx - a + 0.1, cx + a - 0.1, y - 0.09, y, cz + z0, cz + z1)


def _floor1_shinden_and_tsuridono():
    """Floor 1 (Hosui-in): Heian Shinden-zukuri white plaster hall + projecting west tsuridono fishing deck."""
    y0, y1 = 1.05, 4.70
    a, b = 6.6, 5.0

    # Wide veranda engawa & floor deck
    yield from _deck_and_joists(a + 1.1, b + 1.1, y0 + 0.32)
    y_fl = y0 + 0.32

    # Unpainted hinoki Shinden columns + pierced wedged nuki bents
    xs = np.linspace(-a, a, 7)
    zs = np.linspace(-b, b, 5)
    for z in zs:
        yield from wedged_nuki_bent(a, z, y_fl, y1 - 0.34, post_w=0.28, depth=0.28, rise=0.24, tongue=0.14, seat_drop=0.52)
        yield "keta", block(-a - 0.18, a + 0.18, y1 - 0.34, y1, z - 0.16, z + 0.16)
    for x in xs[1:-1]:
        for s in SIDES:
            yield "hashira", block(x - 0.14, x + 0.14, y_fl, y1 - 0.34, s * b - 0.14, s * b + 0.14)
    for sx in SIDES:
        yield "keta", block(sx * a - 0.16, sx * a + 0.16, y1 - 0.34, y1, -b - 0.18, b + 0.18)

    # White shikkui plaster inner walls + open south Shinden lattice shutters (shitomido) propped outward!
    for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
        # Rear (north) & outer south bays have crisp white plaster + timber muntins
        yield "plaster", block(x0 + 0.16, x1 - 0.16, y_fl, y1 - 0.34, b - 0.08, b + 0.08)
        if i in (0, 5):
            yield "plaster", block(x0 + 0.16, x1 - 0.16, y_fl, y1 - 0.34, -b - 0.08, -b + 0.08)
        else:
            # Central 4 south bays: raised open shitomido lattice shutters overhanging the veranda
            yield "dark_wood", block(x0 + 0.18, x1 - 0.18, y1 - 0.65, y1 - 0.55, -b - 1.25, -b - 0.12)
            for mx in np.linspace(x0 + 0.28, x1 - 0.28, 5):
                yield "shoji", block(mx - 0.03, mx + 0.03, y1 - 0.68, y1 - 0.52, -b - 1.22, -b - 0.14)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        yield "plaster", block(a - 0.08, a + 0.08, y_fl, y1 - 0.34, z0 + 0.16, z1 - 0.16)
        # West wall leaves central 2 bays open onto the projecting tsuridono fishing deck
        if abs(0.5 * (z0 + z1)) > 2.2:
            yield "plaster", block(-a - 0.08, -a + 0.08, y_fl, y1 - 0.34, z0 + 0.16, z1 - 0.16)

    # Interior sacred altar & three gilded Shaka Triad statues
    yield "dais", block(-2.4, 2.4, y_fl, y_fl + 0.85, 0.8, 3.0)
    for sx, h_st in ((-1.35, 1.55), (0.0, 2.05), (1.35, 1.55)):
        yield "gold", taper_cylinder_y(sx, 1.9, y_fl + 0.85, y_fl + 0.85 + h_st * 0.65, 0.42, 0.28, sections=10)
        yield "gold", taper_cylinder_y(sx, 1.9, y_fl + 0.85 + h_st * 0.65, y_fl + 0.85 + h_st, 0.26, 0.16, sections=10)

    # Projecting West Tsuridono (Sosei Fishing Pavilion Deck) cantilevered out over Mirror Pond!
    tx0, tx1 = -12.0, -7.2
    tz0, tz1 = -2.6, 2.6
    # Pond foundation stones & timber stilts
    for px in (-11.6, -9.6, -7.8):
        for pz in (-2.3, 0.0, 2.3):
            yield "ishi", block(px - 0.42, px + 0.42, -0.45, 0.22, pz - 0.42, pz + 0.42)
            yield "stilt", block(px - 0.14, px + 0.14, 0.22, y_fl - 0.28, pz - 0.14, pz + 0.14)
    yield from _deck_and_joists(2.4, 2.6, y_fl, cx=-9.6, cz=0.0)
    # Low unpainted timber balustrade around the fishing deck
    yield from balustrade_run(tx0, tz0, tx1, tz0, y_fl, height=0.82, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(tx0, tz0, tx0, tz1, y_fl, height=0.82, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    yield from balustrade_run(tx0, tz1, tx1, tz1, y_fl, height=0.82, role_rail="hashira", role_cap="dark_wood", role_giboshi="gold")
    # Four corner columns & overhanging flat cypress-bark canopy over the tsuridono
    for px in (-11.5, -7.6):
        for pz in (-2.2, 2.2):
            yield "hashira", block(px - 0.13, px + 0.13, y_fl, y1 - 0.35, pz - 0.13, pz + 0.13)
    yield "keta", block(-11.8, -7.0, y1 - 0.35, y1 - 0.05, -2.35, -2.05)
    yield "keta", block(-11.8, -7.0, y1 - 0.35, y1 - 0.05, 2.05, 2.35)
    yield from sori_roof(
        3.2, 3.4, run=2.6, rise=1.15, y=y1 - 0.05, rows=5, corner_lift=0.28,
        tile_density=3.2, cx=-9.6, cz=0.0,
        role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="hashira",
        include_rolls=False,
    )

    # Floor 1 sweeping cypress-bark (hiwadabuki) skirt roof
    for s in SIDES:
        for x in np.linspace(-a + 0.8, a - 0.8, 7):
            yield from tokyo_bracket(x, y1, s * b, s, scale=0.72, axis="z")
    yield from sori_roof(
        a + 2.35, b + 2.35, run=2.65, rise=1.35, y=y1 + 0.32, rows=6, corner_lift=0.48,
        tile_density=3.8, role_tile="dark_wood", role_roll="soot", role_rafter="taruki",
        role_fascia="hashira", include_rolls=False,
    )


def _floor2_buke_gilded():
    """Floor 2 (Choon-do): Buke-zukuri samurai residence hall clad in gold leaf with koran veranda."""
    y0, y1 = 4.75, 8.35
    a, b = 6.2, 4.6

    yield from _deck_and_joists(a + 1.05, b + 1.05, y0 + 0.25)
    y_fl = y0 + 0.25

    # Surrounding gilded koran veranda balustrade
    va, vb = a + 0.95, b + 0.95
    yield from balustrade_run(-va, -vb, va, -vb, y_fl, height=0.92, role_rail="gold", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-va, vb, va, vb, y_fl, height=0.92, role_rail="gold", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-va, -vb, -va, vb, y_fl, height=0.92, role_rail="gold", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(va, -vb, va, vb, y_fl, height=0.92, role_rail="gold", role_cap="black", role_giboshi="gold")

    # Frame columns, gilded bents, and perimeter keta beams
    xs = np.linspace(-a, a, 7)
    zs = np.linspace(-b, b, 5)
    for z in zs:
        yield from wedged_nuki_bent(a, z, y_fl, y1 - 0.34, post_w=0.28, depth=0.28, rise=0.24, tongue=0.14, seat_drop=0.50, role_post="gold")
        yield "keta", block(-a - 0.16, a + 0.16, y1 - 0.34, y1, z - 0.15, z + 0.15)
    for x in xs[1:-1]:
        for s in SIDES:
            yield "gold", block(x - 0.14, x + 0.14, y_fl, y1 - 0.34, s * b - 0.14, s * b + 0.14)
    for sx in SIDES:
        yield "keta", block(sx * a - 0.15, sx * a + 0.15, y1 - 0.34, y1, -b - 0.16, b + 0.16)

    # Gold-leaf exterior wall panels & dark mairado sliding doors / shoji screens
    for s in SIDES:
        z = s * b
        for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            if i in (2, 3):
                # Sliding shoji / lattice bay framed in gold
                yield "gold", block(x0 + 0.15, x1 - 0.15, y_fl, y_fl + 0.85, z - 0.08, z + 0.08)
                yield "shoji", block(x0 + 0.22, x1 - 0.22, y_fl + 0.85, y1 - 0.55, z - 0.05, z + 0.05)
                yield "gold", block(x0 + 0.15, x1 - 0.15, y1 - 0.55, y1 - 0.34, z - 0.08, z + 0.08)
            else:
                yield "gold", block(x0 + 0.15, x1 - 0.15, y_fl, y1 - 0.34, z - 0.09, z + 0.09)
    for s in SIDES:
        x = s * a
        for i, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
            if i in (1, 2):
                yield "gold", block(x - 0.08, x + 0.08, y_fl, y_fl + 0.85, z0 + 0.15, z1 - 0.15)
                yield "shoji", block(x - 0.05, x + 0.05, y_fl + 0.85, y1 - 0.55, z0 + 0.22, z1 - 0.22)
                yield "gold", block(x - 0.08, x + 0.08, y1 - 0.55, y1 - 0.34, z0 + 0.15, z1 - 0.15)
            else:
                yield "gold", block(x - 0.09, x + 0.09, y_fl, y1 - 0.34, z0 + 0.15, z1 - 0.15)

    # Interior gilded Kannon altar & ceiling coffers
    yield "gold", block(-1.6, 1.6, y_fl, y_fl + 0.90, 0.6, 2.2)
    yield "gold", taper_cylinder_y(0.0, 1.4, y_fl + 0.90, y_fl + 2.45, 0.45, 0.22, sections=12)

    # Tokyo eaves brackets & sweeping second cypress-bark roof skirt
    for s in SIDES:
        for x in np.linspace(-a + 0.7, a - 0.7, 7):
            yield from tokyo_bracket(x, y1, s * b, s, scale=0.76, axis="z", role_masu="gold", role_hijiki="dark_wood")
        for z in np.linspace(-b + 0.7, b - 0.7, 5):
            yield from tokyo_bracket(s * a, y1, z, s, scale=0.76, axis="x", role_masu="gold", role_hijiki="dark_wood")
    yield from sori_roof(
        a + 2.45, b + 2.45, run=3.45, rise=1.65, y=y1 + 0.34, rows=7, corner_lift=0.62,
        tile_density=3.8, role_tile="dark_wood", role_roll="soot", role_rafter="taruki",
        role_fascia="fascia", include_rolls=False,
    )


def _floor3_zen_katomado_and_phoenix_roof():
    """Floor 3 (Kukkyo-cho): Zenshuyo gold-leaf upper pavilion with katomado flame windows,
    ari-tsugi scarfed eaves girders, mitesaki bracketry, soaring pyramidal roof, and golden phoenix."""
    y0, y1 = 8.45, 12.16
    a, b = 4.2, 3.6

    yield from _deck_and_joists(a + 1.0, b + 1.0, y0 + 0.25, role_board="gold")
    y_fl = y0 + 0.25

    # Upper gilded koran veranda balustrade
    va, vb = a + 0.92, b + 0.92
    yield from balustrade_run(-va, -vb, va, -vb, y_fl, height=0.88, role_rail="gold", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-va, vb, va, vb, y_fl, height=0.88, role_rail="gold", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(-va, -vb, -va, vb, y_fl, height=0.88, role_rail="gold", role_cap="black", role_giboshi="gold")
    yield from balustrade_run(va, -vb, va, vb, y_fl, height=0.88, role_rail="gold", role_cap="black", role_giboshi="gold")

    # 3x3 bay gilded Zen colonnade
    xs = np.linspace(-a, a, 4)
    zs = np.linspace(-b, b, 4)
    for x in xs:
        for z in zs:
            if abs(x) == a or abs(z) == b:
                yield "gold", cylinder_y(x, z, y_fl, y1 - 0.38, 0.16, sections=12)

    # Authentic ARI-TSUGI (dovetail scarf) eaves girders along south & north walls!
    for s in SIDES:
        yield from ari_tsugi(0.0, y1 - 0.38, s * b, a + 0.22, axis="x", width=0.34, height=0.38)
    for s in SIDES:
        yield "keta", block(s * a - 0.17, s * a + 0.17, y1 - 0.38, y1, -b - 0.22, b + 0.22)

    # Signature Zen arched cusped flame windows (katomado) in EVERY bay on all 4 faces!
    for s in SIDES:
        for x0, x1 in zip(xs[:-1], xs[1:]):
            yield from katomado_bay(x0 + 0.16, x1 - 0.16, y_fl, y1 - 0.38, s * b, axis="z",
                                    role_wall="gold", role_frame="dark_wood", role_lattice="shoji")
        for z0, z1 in zip(zs[:-1], zs[1:]):
            yield from katomado_bay(z0 + 0.16, z1 - 0.16, y_fl, y1 - 0.38, s * a, axis="x",
                                    role_wall="gold", role_frame="dark_wood", role_lattice="shoji")

    # Interior coffered gold ceiling & central king-post spire mast
    for x in np.linspace(-a + 0.5, a - 0.5, 5):
        yield "coffer", block(x - 0.08, x + 0.08, y1 - 0.20, y1, -b + 0.2, b - 0.2)
    for z in np.linspace(-b + 0.5, b - 0.5, 5):
        yield "coffer", block(-a + 0.2, a - 0.2, y1 - 0.20, y1, z - 0.08, z + 0.08)
    yield "king", block(-0.22, 0.22, y1, 17.55, -0.22, 0.22)
    for s in SIDES:
        yield "beam", block(-a + 0.2, a - 0.2, y1 + 0.15, y1 + 0.55, s * 1.4 - 0.16, s * 1.4 + 0.16)
        yield "truss", block(s * 1.6 - 0.14, s * 1.6 + 0.14, y1 + 0.55, 15.6, -0.14, 0.14)

    # Intricate two-tier MITESAKI bracket complexes supporting the soaring pyramidal roof
    for s in SIDES:
        for x in (-3.2, -1.6, 0.0, 1.6, 3.2):
            yield from mitesaki_bracket(
                x, y1, s * b, s, tiers=2, step=0.44, scale=0.72, axis="z",
                role_masu="masu", role_hijiki="hijiki", role_makito="makito", role_odaruki="odaruki",
            )
        for z in (-2.4, 0.0, 2.4):
            yield from mitesaki_bracket(
                s * a, y1, z, s, tiers=2, step=0.44, scale=0.72, axis="x",
                role_masu="masu", role_hijiki="hijiki", role_makito="makito", role_odaruki="odaruki",
            )

    # Soaring four-sided Hogyo-zukuri pyramidal cypress-bark roof rising to a sharp apex!
    # Use sori_roof with run equal to the full half-width so all 4 hips converge cleanly to the central pedestal!
    ra, rb = a + 2.65, b + 2.65
    eave_y = y1 + 0.72
    roof_rise = 4.65
    # Four hipped planes converging from (ra, rb) to a small top pedestal (0.65, 0.55)
    for turn in range(4):
        half, depth = (ra, rb) if turn % 2 == 0 else (rb, ra)
        top_half, top_depth = (0.55, 0.55)
        run_h, run_d = half - top_half, depth - top_depth
        count = max(10, round(half * 4.2))
        rows = 10
        for i in range(count):
            u = 2.0 * (i + _U) / count - 1.0
            for j in range(rows):
                t = (j + _W) / rows
                x = u * (half - run_h * t)
                z = -depth + run_d * t
                h = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.85 * (u ** 8) * ((1.0 - t) ** 2)
                for _ in range(turn):
                    x, z = -z, x
                yield "dark_wood", solid(np.column_stack((x, h + 0.14 * _V, z)))
                if j == 0:
                    yield "fascia", solid(np.column_stack((x, h - 0.22 + 0.10 * _V, z)))
                if i % 2 == 0:
                    v = (u - (2 * i + 1) / count + 1) * 0.28 + (2 * i + 1) / count - 1
                    hr = eave_y + roof_rise * (0.42 * t + 0.58 * t * t) + 0.85 * (v ** 8) * ((1.0 - t) ** 2)
                    xx, zz = v * (half - run_h * t), -depth + run_d * t
                    for _ in range(turn):
                        xx, zz = -zz, xx
                    yield "taruki", solid(np.column_stack((xx, hr - 0.16 + 0.14 * _V, zz)))

    # Sculpted gilded lotus cap (roban) + iconic golden Ho-o Phoenix finial!
    apex_y = eave_y + roof_rise + 0.14
    yield "gold", taper_cylinder_y(0.0, 0.0, apex_y, apex_y + 0.45, 0.88, 0.62, sections=8)
    yield "gold", taper_cylinder_y(0.0, 0.0, apex_y + 0.45, apex_y + 0.72, 0.56, 0.35, sections=12)
    yield from phoenix_finial(0.0, apex_y + 0.72, 0.0, scale=1.35, facing_z=-1, role="gold")


def members():
    """Yield all watertight solid members of Kinkaku-ji Golden Pavilion & Mirror Pond."""
    yield from _mirror_pond_and_islets()
    yield from _floor1_shinden_and_tsuridono()
    yield from _floor2_buke_gilded()
    yield from _floor3_zen_katomado_and_phoenix_roof()
