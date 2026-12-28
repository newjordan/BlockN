"""Byodo-in Phoenix Hall (Hoodo, Uji): symmetrical lakeside Heian Amitabha sanctuary
with soaring twin L-shaped colonnaded wing galleries (yokuro) terminating in two-storey
corner lookout pavilions (rokaku), rear tail corridor (biro), gilded Amida Buddha under
a suspended coffered canopy (tengai), twin golden roof phoenixes, and lotus pond bridges.
"""
from __future__ import annotations

from math import cos, pi, sin, tau
import numpy as np
import trimesh

from .neon_jp_kigumi import (
    SIDES,
    balustrade_run,
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    mitesaki_bracket,
    phoenix_finial,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference Watari-ago saddle-notched girder crossing on the Chudo eaves for tests and Panel 04 closeup
WATARI_STATION = (6.6, 10.20, -4.8)


def watari_ago_crossing(
    cx: float,
    y: float,
    cz: float,
    span_x: float = 2.6,
    span_z: float = 2.4,
    w: float = 0.32,
    h: float = 0.36,
    notch: float = 0.11,
):
    """Authentic Japanese watari-ago (saddle-notched crossed girder joint).

    Lower girder runs along X with a top-face saddle notch of depth `notch`;
    upper tie beam runs along Z with a matching bottom-face housing notch so
    the two beams lock orthogonally against racking in both X and Z!
    """
    hx, hz = span_x / 2.0, span_z / 2.0
    hw = w / 2.0
    # Lower X girder with top saddle notch centered at cx
    prof_x = [
        (cx - hx, y),
        (cx + hx, y),
        (cx + hx, y + h),
        (cx + hw, y + h),
        (cx + hw, y + h - notch),
        (cx - hw, y + h - notch),
        (cx - hw, y + h),
        (cx - hx, y + h),
    ]
    lower = extrude_xy(prof_x, cz - hw, cz + hw)

    # Upper Z tie beam seated at y + h - 2*notch with bottom saddle notch locking over lower girder
    y_up = y + h - 2.0 * notch
    prof_z = [
        (cz - hz, y_up + h),
        (cz + hz, y_up + h),
        (cz + hz, y_up),
        (cz + hw, y_up),
        (cz + hw, y_up + notch),
        (cz - hw, y_up + notch),
        (cz - hw, y_up),
        (cz - hz, y_up),
    ]
    upper = extrude_zy(prof_z, cx - hw, cx + hw)
    yield "kanawa_a", lower
    yield "kanawa_b", upper


def _pond_island_and_bridges():
    """Aji-ike lotus pond, central temple island, gravel forecourt, and twin crimson bridges."""
    # Wide Mirror Lotus Pond
    yield "water", block(-36.0, 36.0, -0.50, 0.0, -21.0, 24.0)
    # Stone-faced temple island underlying Chudo, twin wings, and rear tail corridor
    yield "ishi", block(-27.5, 27.5, -0.50, 0.55, -13.0, 22.0)
    yield "approach", block(-26.8, 26.8, 0.55, 0.72, -12.4, 21.4)
    # Cut water bay notches in front of the center court so the pond laps up right between the outstretched wings!
    # Instead of boolean subtraction, compose island cleanly from non-overlapping stone pads:
    # Actually let's place water *only* outside the U-shaped island footprint cleanly below!
    # Wait: the water sheet sits at y=-0.50..0.0 and the island rises to y=0.72, so instead of one big block
    # covering (-27.5..27.5, -13..22), let's sculpt the authentic U-shaped pond bay right in front of Chudo!
    return


def _sculpted_site_and_pond():
    """Authentic Aji-ike Pond with U-shaped water court lapping right between the outstretched phoenix wings."""
    yield "water", block(-37.0, 37.0, -0.50, 0.0, -22.0, 24.5)
    # Central island pad under Chudo & front white-gravel terrace
    yield "ishi", block(-12.5, 12.5, -0.50, 0.65, -9.8, 10.5)
    yield "approach", block(-11.8, 11.8, 0.65, 0.80, -9.2, 10.0)
    # Rear island pad under Biro tail corridor
    yield "ishi", block(-5.2, 5.2, -0.50, 0.65, 10.5, 21.8)
    yield "approach", block(-4.6, 4.6, 0.65, 0.80, 10.5, 21.2)
    # Left & Right wing causeway embankments under the Yokuro wings
    for s in SIDES:
        x0, x1 = (12.5, 27.2) if s > 0 else (-27.2, -12.5)
        yield "ishi", block(x0, x1, -0.50, 0.65, -3.6, 3.6)
        yield "approach", block(x0 + 0.3 * s, x1 - 0.3 * s, 0.65, 0.80, -3.1, 3.1)
        # Forward-projecting wing piers into the lotus pond
        fx0, fx1 = (20.6, 27.2) if s > 0 else (-27.2, -20.6)
        yield "ishi", block(fx0, fx1, -0.50, 0.65, -12.6, -3.6)
        yield "approach", block(fx0 + 0.4, fx1 - 0.4, 0.65, 0.80, -12.0, -3.6)

    # Outer shore embankments on far west/east banks + twin arched crimson bridges onto the temple island!
    for s in SIDES:
        bx0, bx1 = (32.5, 37.0) if s > 0 else (-37.0, -32.5)
        yield "ishi", block(bx0, bx1, -0.50, 0.70, -16.0, 16.0)
        yield "moss", block(bx0 + 0.2, bx1 - 0.2, 0.70, 0.90, -15.6, 15.6)
        # Arched vermilion garden bridge spanning from x = ±27.2 to ±32.6 at z = -7.5
        ba, bb = (27.2, 32.6) if s > 0 else (-32.6, -27.2)
        bz = -7.5
        n_s = 16
        for i in range(n_s):
            t0, t1 = i / n_s, (i + 1) / n_s
            xa = ba + (bb - ba) * t0
            xb = ba + (bb - ba) * t1
            y_m = 0.78 + 0.65 * sin(pi * 0.5 * (t0 + t1))
            yield "walk", block(xa, xb - 0.02, y_m, y_m + 0.12, bz - 1.05, bz + 1.05)
            y0_a = 0.78 + 0.65 * sin(pi * t0)
            y1_a = 0.78 + 0.65 * sin(pi * t1)
            for sz in SIDES:
                for dy, hb, role in [(-0.18, 0.18, "sleeper"), (0.76, 0.12, "vermilion")]:
                    xs = xa + (xb - xa) * _U
                    ys = (y0_a + dy) + (y1_a - y0_a) * _U + hb * _V
                    zs = (bz + sz * 0.96 - 0.06) + 0.12 * _W
                    yield role, solid(np.column_stack((xs, ys, zs)))
            if i % 4 == 0:
                for sz in SIDES:
                    yield "vermilion", block(xa - 0.06, xa + 0.06, y_m + 0.12, y_m + 0.92, bz + sz * 0.96 - 0.06, bz + sz * 0.96 + 0.06)
                    yield "gold", taper_cylinder_y(xa, bz + sz * 0.96, y_m + 0.92, y_m + 1.12, 0.08, 0.03, sections=8)

    # Lotus pond stepping stones / moss islets in the south reflection basin
    for ix, iz, rad in ((-9.0, -15.5, 2.2), (10.5, -16.0, 2.5)):
        yield "ishi", taper_cylinder_y(ix, iz, -0.45, 0.55, rad, rad * 0.75, sections=8)
        yield "moss", taper_cylinder_y(ix, iz, 0.55, 0.76, rad * 0.72, rad * 0.48, sections=8)


def _chudo_central_hall():
    """Central Amitabha Sanctuary (Chudo) with double roofs, gilded Amida Buddha, coffered tengai canopy, and twin phoenixes."""
    y_base = 0.80
    # Dressed two-tier granite altar podium
    yield "ishi", block(-10.2, 10.2, y_base, y_base + 0.65, -7.8, 7.8)
    yield "sangi", block(-9.4, 9.4, y_base + 0.65, y_base + 1.25, -7.0, 7.0)
    y_fl = y_base + 1.25  # 2.05

    # Ceremonial south stone entrance stairway
    for i in range(6):
        z = -7.8 - (6 - i) * 0.36
        yield "approach", block(-2.4, 2.4, y_base, y_fl * (i + 1) / 6 + y_base * (1 - (i + 1) / 6), z, z + 0.36)

    # Lower encircling Mokoshi aisle (a = 8.4, b = 6.2, y = 2.05..6.85)
    la, lb, l_top = 8.4, 6.2, 6.85
    xs_l = np.linspace(-la, la, 7)
    zs_l = np.linspace(-lb, lb, 5)
    for x in xs_l:
        for s in SIDES:
            yield "ishi", cylinder_y(x, s * lb, y_fl, y_fl + 0.22, 0.28, sections=10)
            yield "vermilion", cylinder_y(x, s * lb, y_fl + 0.22, l_top - 0.30, 0.20, sections=12)
            yield from tokyo_bracket(x, l_top, s * lb, s, scale=0.72, axis="z", role_masu="vermilion", role_hijiki="vermilion")
    for z in zs_l[1:-1]:
        for s in SIDES:
            yield "ishi", cylinder_y(s * la, z, y_fl, y_fl + 0.22, 0.28, sections=10)
            yield "vermilion", cylinder_y(s * la, z, y_fl + 0.22, l_top - 0.30, 0.20, sections=12)
            yield from tokyo_bracket(s * la, l_top, z, s, scale=0.72, axis="x", role_masu="vermilion", role_hijiki="vermilion")

    # Perimeter tie beams (nuki) & eaves purlins on lower aisle
    for s in SIDES:
        yield "vermilion", block(-la - 0.25, la + 0.25, l_top - 0.30, l_top, s * lb - 0.16, s * lb + 0.16)
        yield "vermilion", block(s * la - 0.16, s * la + 0.16, l_top - 0.30, l_top, -lb - 0.25, lb + 0.25)

    # White plaster walls & crimson framed doors (leave central 2 south bays open to view the golden Amida!)
    for i, (x0, x1) in enumerate(zip(xs_l[:-1], xs_l[1:])):
        # North wall (rear connects to Biro tail corridor in central 2 bays)
        if i not in (2, 3):
            yield "plaster", block(x0 + 0.20, x1 - 0.20, y_fl, l_top - 0.30, lb - 0.08, lb + 0.08)
        # South facade: open central 2 bays with gilded lintel + slatted lattice side bays
        if i in (2, 3):
            yield "gold", block(x0 + 0.20, x1 - 0.20, l_top - 0.95, l_top - 0.30, -lb - 0.10, -lb + 0.10)
        else:
            yield "plaster", block(x0 + 0.20, x1 - 0.20, y_fl, y_fl + 1.4, -lb - 0.08, -lb + 0.08)
            yield "plaster", block(x0 + 0.20, x1 - 0.20, l_top - 1.3, l_top - 0.30, -lb - 0.08, -lb + 0.08)
            for mx in np.linspace(x0 + 0.32, x1 - 0.32, 7):
                yield "vermilion", block(mx - 0.035, mx + 0.035, y_fl + 1.4, l_top - 1.3, -lb - 0.06, -lb + 0.06)
    for s in SIDES:
        x = s * la
        for i, (z0, z1) in enumerate(zip(zs_l[:-1], zs_l[1:])):
            if i in (1, 2):
                continue  # open east/west passages into the wing galleries
            yield "plaster", block(x - 0.08, x + 0.08, y_fl, l_top - 0.30, z0 + 0.20, z1 - 0.20)

    # Lower sweeping sori hip skirt roof (mokoshi)
    yield from sori_roof(
        la + 2.4, lb + 2.4, run=3.2, rise=1.85, y=l_top + 0.22,
        rows=6, corner_lift=0.68, tile_density=3.6,
    )

    # --- UPPER CORE (Moya): a = 6.6, b = 4.8, top = 10.56 ---
    ua, ub, u_top = 6.6, 4.8, 10.56
    xs_u = np.linspace(-ua, ua, 5)
    zs_u = np.linspace(-ub, ub, 5)
    for x in xs_u:
        for s in SIDES:
            yield "vermilion", cylinder_y(x, s * ub, y_fl, u_top - 0.36, 0.24, sections=12)
    for z in zs_u[1:-1]:
        for s in SIDES:
            yield "vermilion", cylinder_y(s * ua, z, y_fl, u_top - 0.36, 0.24, sections=12)

    # Authentic Watari-ago saddle-notched girder crossings at all 4 upper Moya corners!
    for sx in SIDES:
        for sz in SIDES:
            yield from watari_ago_crossing(sx * ua, u_top - 0.36, sz * ub, span_x=2.6, span_z=2.4, w=0.32, h=0.36)
    # Connecting central stretches of upper perimeter girders
    for sz in SIDES:
        yield "keta", block(-ua + 1.3, ua - 1.3, u_top - 0.36, u_top, sz * ub - 0.16, sz * ub + 0.16)
    for sx in SIDES:
        yield "keta", block(sx * ua - 0.16, sx * ua + 0.16, u_top - 0.22, u_top + 0.14, -ub + 1.2, ub - 1.2)

    # Upper white-plaster clerestory band (y = 8.4..10.2) + golden circular face-window over south portal!
    for s in SIDES:
        z = s * ub
        for i, (x0, x1) in enumerate(zip(xs_u[:-1], xs_u[1:])):
            if s == -1 and i in (1, 2):
                yield "gold", block(x0 + 0.24, x1 - 0.24, 8.4, 8.65, z - 0.16, z + 0.16)
                yield "plaster", block(x0 + 0.24, x1 - 0.24, 8.65, 10.2, z - 0.09, z + 0.09)
            else:
                yield "plaster", block(x0 + 0.24, x1 - 0.24, 8.4, 10.2, z - 0.09, z + 0.09)
    for s in SIDES:
        x = s * ua
        for z0, z1 in zip(zs_u[:-1], zs_u[1:]):
            yield "plaster", block(x - 0.09, x + 0.09, 8.4, 10.2, z0 + 0.24, z1 - 0.24)

    # Rich two-tier Mitesaki bracket complexes along upper Moya eaves
    for s in SIDES:
        for x in xs_u:
            yield from mitesaki_bracket(
                x, u_top + 0.14, s * ub, s, tiers=2, step=0.45, scale=0.76, axis="z",
                role_masu="masu", role_hijiki="vermilion", role_makito="gold", role_odaruki="odaruki",
            )
        for z in zs_u[1:-1]:
            yield from mitesaki_bracket(
                s * ua, u_top + 0.14, z, s, tiers=2, step=0.45, scale=0.76, axis="x",
                role_masu="masu", role_hijiki="vermilion", role_makito="gold", role_odaruki="odaruki",
            )

    # Interior coffered timber ceiling, suspended gilded Tengai canopy, and transverse roof trusses
    for x in np.linspace(-ua + 0.6, ua - 0.6, 7):
        yield "coffer", block(x - 0.10, x + 0.10, 9.6, 9.88, -ub + 0.3, ub - 0.3)
    for z in np.linspace(-ub + 0.6, ub - 0.6, 6):
        yield "coffer", block(-ua + 0.3, ua - 0.3, 9.6, 9.88, z - 0.10, z + 0.10)
    # Suspended openwork gilded Tengai canopy directly over the Amida Buddha (y = 7.7..9.6)
    yield "gold", block(-2.5, 2.5, 8.05, 8.32, -2.1, 2.1)
    yield "coffer", block(-2.1, 2.1, 8.32, 8.75, -1.7, 1.7)
    yield "gold", taper_cylinder_y(0.0, 0.0, 8.75, 9.55, 1.65, 0.45, sections=8)
    for sx in (-2.3, 0.0, 2.3):
        for sz in (-1.9, 1.9):
            yield "gold", block(sx - 0.08, sx + 0.08, 7.65, 8.05, sz - 0.08, sz + 0.08)
    # Upper roof king-post trusses
    for x in (-3.3, 0.0, 3.3):
        yield "beam", block(x - 0.24, x + 0.24, u_top + 0.20, u_top + 0.72, -ub, ub)
        yield "king", block(x - 0.20, x + 0.20, u_top + 0.72, 16.2, -0.20, 0.20)
    yield "spine", block(-5.2, 5.2, 16.0, 16.45, -0.24, 0.24)

    # Seated Golden Amida Nyorai Buddha (Jocho 1053 masterpiece) on multi-tier lotus dais!
    def oval(cx, cy, cz, rx, ry, rz):
        m = trimesh.creation.icosphere(subdivisions=2)
        m.apply_scale([rx, ry, rz])
        m.apply_translation([cx, cy, cz])
        return ensure_outward(m)

    yield "dais", taper_cylinder_y(0.0, 0.2, y_fl, y_fl + 0.95, 2.75, 2.45, sections=8)
    for i in range(20):
        t = i * tau / 20
        yield "lotus", oval(2.25 * cos(t), y_fl + 1.15, 0.2 + 1.85 * sin(t), 0.34, 0.36, 0.28)
    ya = y_fl + 1.35
    yield "gold", oval(0.0, ya + 0.55, 0.2, 2.05, 0.72, 1.45)  # crossed meditation knees
    yield "gold", oval(0.0, ya + 1.85, 0.2, 1.35, 1.65, 1.02)  # torso
    yield "gold", oval(0.0, ya + 3.65, 0.2, 0.78, 0.95, 0.78)  # serene golden head
    yield "gold", oval(0.0, ya + 4.45, 0.2, 0.38, 0.32, 0.38)  # ushnisha
    # Flaming golden halo mandorla behind Amida
    for i in range(32):
        t = i * tau / 32
        yield "lotus", oval(2.6 * cos(t), ya + 2.4 + 3.1 * sin(t), 1.65, 0.18, 0.18, 0.12)

    # Soaring Upper Chudo Sori + Irimoya Roof + Twin Golden Roof Phoenixes (Ho-o)!
    eave_y = u_top + 0.95
    yield from sori_roof(
        ua + 3.1, ub + 3.1, run=4.2, rise=2.65, y=eave_y,
        rows=7, corner_lift=0.92, tile_density=3.4,
    )
    crown_y = eave_y + 2.65
    yield from irimoya_upper_gable(
        half_x=5.6, half_z=3.7, y_base=crown_y, rise=2.85,
        steps=10, ridge_extend=0.85,
    )
    ridge_top = crown_y + 2.85 + 0.82
    yield "gold", block(-6.2, 6.2, ridge_top - 0.12, ridge_top + 0.06, -0.32, 0.32)
    # Twin gilded Ho-o phoenixes perched at both ridge ends facing the pond!
    for sx in SIDES:
        yield from phoenix_finial(sx * 5.65, ridge_top, 0.0, scale=1.12, facing_z=-1, role="gold")


def _wing_galleries_and_corner_towers():
    """Symmetrical twin L-shaped elevated wing galleries (Yokuro) + 2-storey corner lookout pavilions (Rokaku)."""
    y_ground = 0.80
    y_deck = 3.65
    y_eave = 7.05

    for side in SIDES:
        # 1) Lateral wing gallery stretching along X from |x| = 8.6 to 22.0 at z = 0.0 (half_z = 2.0)
        x_in = side * 8.6
        x_out = side * 22.0
        xa, xb = min(x_in, x_out), max(x_in, x_out)
        wb = 2.0
        xs = np.linspace(xa, xb, 7)

        # Elevated vermilion stilt colonnade + ground cross-bracing
        for x in xs:
            for sz in SIDES:
                yield "ishi", cylinder_y(x, sz * wb, y_ground, y_ground + 0.25, 0.24, sections=10)
                yield "vermilion", cylinder_y(x, sz * wb, y_ground + 0.25, y_eave - 0.26, 0.16, sections=10)
                yield from tokyo_bracket(x, y_eave, sz * wb, sz, scale=0.62, axis="z", role_masu="vermilion", role_hijiki="vermilion")
            yield "sleeper", block(x - 0.14, x + 0.14, y_deck - 0.30, y_deck - 0.08, -wb - 0.35, wb + 0.35)
        # Planked gallery deck & lower white-plaster spandrel + upper vermilion balustrades
        yield "board", block(xa, xb, y_deck - 0.08, y_deck, -wb - 0.30, wb + 0.30)
        for sz in SIDES:
            yield "vermilion", block(xa, xb, y_eave - 0.26, y_eave, sz * wb - 0.14, sz * wb + 0.14)
            yield "plaster", block(xa, xb, y_deck, y_deck + 0.65, sz * wb - 0.08, sz * wb + 0.08)
            yield from balustrade_run(xa, sz * (wb + 0.25), xb, sz * (wb + 0.25), y_deck, height=0.92)
            # Decorative upper mullion grille along the wing clerestory
            for x0, x1 in zip(xs[:-1], xs[1:]):
                yield "plaster", block(x0 + 0.16, x1 - 0.16, y_eave - 0.85, y_eave - 0.26, sz * wb - 0.07, sz * wb + 0.07)

        # Sweeping tiled gable roof covering the lateral wing
        yield from irimoya_upper_gable(
            half_x=(xb - xa) / 2.0 + 0.3, half_z=wb + 1.35, y_base=y_eave + 0.28, rise=2.15,
            cx=(xa + xb) / 2.0, cz=0.0, steps=7, ridge_extend=0.25,
        )

        # 2) Two-storey Corner Lookout Pavilion (Rokaku) at the 90-degree bend (cx = side * 24.0, cz = 0.0)!
        rx, rz = side * 24.0, 0.0
        ra, rb = 2.35, 2.35
        # Lower story connecting seamlessly to the lateral & forward wing decks
        for sx in SIDES:
            for sz in SIDES:
                px, pz = rx + sx * ra, rz + sz * rb
                yield "ishi", cylinder_y(px, pz, y_ground, y_ground + 0.28, 0.28, sections=10)
                yield "vermilion", cylinder_y(px, pz, y_ground + 0.28, 11.45, 0.19, sections=12)
        yield "board", block(rx - ra - 0.3, rx + ra + 0.3, y_deck - 0.08, y_deck, rz - rb - 0.3, rz + rb + 0.3)
        # Intermediate floor deck & wrap-around upper lookout balcony at y = 7.40
        yield "board", block(rx - ra - 0.55, rx + ra + 0.55, 7.30, 7.45, rz - rb - 0.55, rz + rb + 0.55)
        yield from balustrade_run(rx - ra - 0.48, rz - rb - 0.48, rx + ra + 0.48, rz - rb - 0.48, 7.45, height=0.88)
        yield from balustrade_run(rx - ra - 0.48, rz + rb + 0.48, rx + ra + 0.48, rz + rb + 0.48, 7.45, height=0.88)
        yield from balustrade_run(rx - ra - 0.48, rz - rb - 0.48, rx - ra - 0.48, rz + rb + 0.48, 7.45, height=0.88)
        yield from balustrade_run(rx + ra + 0.48, rz - rb - 0.48, rx + ra + 0.48, rz + rb + 0.48, 7.45, height=0.88)
        # Upper tower white plaster panels & crimson lattice windows
        for s in SIDES:
            yield "plaster", block(rx - ra + 0.2, rx + ra - 0.2, 7.45, 8.65, rz + s * rb - 0.08, rz + s * rb + 0.08)
            yield "plaster", block(rx - ra + 0.2, rx + ra - 0.2, 10.35, 11.45, rz + s * rb - 0.08, rz + s * rb + 0.08)
            yield "plaster", block(rx + s * ra - 0.08, rx + s * ra + 0.08, 7.45, 8.65, rz - rb + 0.2, rz + rb - 0.2)
            yield "plaster", block(rx + s * ra - 0.08, rx + s * ra + 0.08, 10.35, 11.45, rz - rb + 0.2, rz + rb - 0.2)
            for u in np.linspace(-1.6, 1.6, 7):
                yield "vermilion", block(rx + u - 0.035, rx + u + 0.035, 8.65, 10.35, rz + s * rb - 0.06, rz + s * rb + 0.06)
                yield "vermilion", block(rx + s * ra - 0.06, rx + s * ra + 0.06, 8.65, 10.35, rz + u - 0.035, rz + u + 0.035)
            yield "vermilion", block(rx - ra - 0.2, rx + ra + 0.2, 11.45, 11.75, rz + s * rb - 0.16, rz + s * rb + 0.16)
            yield "vermilion", block(rx + s * ra - 0.16, rx + s * ra + 0.16, 11.45, 11.75, rz - rb - 0.2, rz + rb + 0.2)
            for u in (-1.5, 0.0, 1.5):
                yield from tokyo_bracket(rx + u, 11.75, rz + s * rb, s, scale=0.68, axis="z", role_masu="vermilion", role_hijiki="vermilion")
                yield from tokyo_bracket(rx + s * ra, 11.75, rz + u, s, scale=0.68, axis="x", role_masu="vermilion", role_hijiki="vermilion")

        # Pyramidal curved roof (hogyo) + golden hoju jewel finial atop each Rokaku corner tower!
        yield from sori_roof(
            ra + 1.85, rb + 1.85, run=ra + 1.45, rise=2.85, y=12.05,
            rows=7, corner_lift=0.65, tile_density=3.6, cx=rx, cz=rz,
        )
        yield "gold", taper_cylinder_y(rx, rz, 14.95, 15.65, 0.42, 0.08, sections=10)

        # 3) Forward-projecting wing arm extending toward the pond along -Z (z in [-10.8, -2.35])!
        za, zb = -10.8, -2.35
        zs_f = np.linspace(za, zb, 5)
        for z in zs_f:
            for sx in SIDES:
                px = rx + sx * wb
                yield "ishi", cylinder_y(px, z, y_ground, y_ground + 0.25, 0.24, sections=10)
                yield "vermilion", cylinder_y(px, z, y_ground + 0.25, y_eave - 0.26, 0.16, sections=10)
                yield from tokyo_bracket(px, y_eave, z, sx, scale=0.62, axis="x", role_masu="vermilion", role_hijiki="vermilion")
            yield "sleeper", block(rx - wb - 0.35, rx + wb + 0.35, y_deck - 0.30, y_deck - 0.08, z - 0.14, z + 0.14)
        yield "board", block(rx - wb - 0.30, rx + wb + 0.30, y_deck - 0.08, y_deck, za, zb)
        for sx in SIDES:
            px = rx + sx * wb
            yield "vermilion", block(px - 0.14, px + 0.14, y_eave - 0.26, y_eave, za, zb)
            yield "plaster", block(px - 0.08, px + 0.08, y_deck, y_deck + 0.65, za, zb)
            yield from balustrade_run(rx + sx * (wb + 0.25), za, rx + sx * (wb + 0.25), zb, y_deck, height=0.92)
        # Open pond-front end balustrade at z = za
        yield from balustrade_run(rx - wb - 0.25, za, rx + wb + 0.25, za, y_deck, height=0.92)
        # Forward wing tiled roof rotated 90 deg so ridge runs along Z!
        fwd_roof = list(irimoya_upper_gable(
            half_x=(zb - za) / 2.0 + 0.5, half_z=wb + 1.35, y_base=y_eave + 0.28, rise=2.15,
            cx=0.0, cz=0.0, steps=7, ridge_extend=0.45,
        ))
        for role, m in fwd_roof:
            v = m.vertices.copy()
            # Rotate local X -> world Z, local Z -> world -X
            m.vertices = np.column_stack((-v[:, 2] + rx, v[:, 1], v[:, 0] + (za + zb) / 2.0))
            yield role, ensure_outward(m)


def _rear_tail_corridor():
    """Rear tail corridor (Biro) extending back along +Z behind Chudo (z in [6.4, 19.6])."""
    y_ground = 0.80
    y_deck = 2.05
    y_eave = 6.20
    za, zb = 6.4, 19.6
    wb = 2.35
    zs = np.linspace(za, zb, 7)

    for z in zs:
        for sx in SIDES:
            yield "ishi", cylinder_y(sx * wb, z, y_ground, y_ground + 0.25, 0.24, sections=10)
            yield "vermilion", cylinder_y(sx * wb, z, y_ground + 0.25, y_eave - 0.26, 0.17, sections=10)
            yield from tokyo_bracket(sx * wb, y_eave, z, sx, scale=0.64, axis="x", role_masu="vermilion", role_hijiki="vermilion")
        yield "sleeper", block(-wb - 0.3, wb + 0.3, y_deck - 0.28, y_deck - 0.08, z - 0.14, z + 0.14)
    yield "board", block(-wb - 0.25, wb + 0.25, y_deck - 0.08, y_deck, za, zb)
    for sx in SIDES:
        yield "vermilion", block(sx * wb - 0.14, sx * wb + 0.14, y_eave - 0.26, y_eave, za, zb)
        yield "plaster", block(sx * wb - 0.08, sx * wb + 0.08, y_deck, y_eave - 0.26, za, zb)
    yield "plaster", block(-wb, wb, y_deck, y_eave - 0.26, zb - 0.08, zb + 0.08)

    # Tail corridor gable roof oriented along Z
    tail_roof = list(irimoya_upper_gable(
        half_x=(zb - za) / 2.0 + 0.4, half_z=wb + 1.45, y_base=y_eave + 0.25, rise=2.35,
        cx=0.0, cz=0.0, steps=7, ridge_extend=0.45,
    ))
    for role, m in tail_roof:
        v = m.vertices.copy()
        m.vertices = np.column_stack((-v[:, 2], v[:, 1], v[:, 0] + (za + zb) / 2.0))
        yield role, ensure_outward(m)


def members():
    """Yield all watertight solid members of Byodo-in Phoenix Hall (Hoodo)."""
    yield from _sculpted_site_and_pond()
    yield from _chudo_central_hall()
    yield from _wing_galleries_and_corner_towers()
    yield from _rear_tail_corridor()
