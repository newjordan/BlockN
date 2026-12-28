"""Konpira Kanamaruza Historic Edo Kabuki Playhouse (Kotohira, Kagawa, 1835 CE):
Japan's oldest surviving wooden Kabuki theatre — namako-kabe tiled facade, crowning
heraldic Yagura drum tower over the entrance eaves, gridded masu-seki wooden box-seat
auditorium, raised hanamichi actor runway, two-tier crimson sajiki galleries, and a
true hand-turned wooden revolving stage (mawari-butai) driven by an underground
spoked wooden turntable capstan inside the sunken Naraku cellar.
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
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference Mawari-butai Naraku underground revolving-stage pivot & spoked wheel hub station!
MAWARI_HUB_STATION = (0.0, -0.55, 8.2)


def mawari_butai_pivot_hub(
    cx: float,
    y_hub: float,
    cz: float,
    r_wheel: float = 4.2,
    y_cellar: float = -2.20,
    y_stage: float = 1.65,
):
    """Authentic Edo Kabuki Mawari-butai (revolving stage) subterranean Naraku timber pivot & spoked capstan wheel!

    Includes:
    - Granite pivot thrust-bearing stone (`ishi`) on the Naraku cellar floor
    - Massive vertical oak central pivot axle (`shinbashira`) rising from thrust stone to revolving stage deck
    - Split collar hub clamping rings (`hoop`) & mortised cross-hub (`kanawa_a` along X, `kanawa_b` along Z)
      locked by tapered hardwood `kusabi` wedges
    - 8 radial capstan push-spokes (`beam`) & laminated wooden circular roller track rim (`keta`)!
    """
    # 1) Dressed stone pivot thrust bearing on cellar floor & towering oak central axle (shingi)
    yield "ishi", cylinder_y(cx, cz, y_cellar, y_cellar + 0.45, 0.85, sections=12)
    yield "shinbashira", cylinder_y(cx, cz, y_cellar + 0.45, y_stage - 0.14, 0.36, sections=12)

    # 2) Interlocking crossed main turntable carrier girders (`kanawa_a` along X, `kanawa_b` along Z) at y_hub!
    yield "kanawa_a", block(cx - r_wheel, cx + r_wheel, y_hub, y_hub + 0.34, cz - 0.16, cz + 0.16)
    yield "kanawa_b", block(cx - 0.16, cx + 0.16, y_hub + 0.34, y_hub + 0.68, cz - r_wheel, cz + r_wheel)
    # Four iron clamping hub collars & four golden hardwood kusabi wedges locking the crossed hub to the pivot shaft!
    for sx in SIDES:
        for sz in SIDES:
            yield "kusabi", block(cx + sx * 0.46 - 0.12, cx + sx * 0.46 + 0.12, y_hub + 0.68, y_hub + 0.82,
                                  cz + sz * 0.46 - 0.12, cz + sz * 0.46 + 0.12)
    yield "hoop", cylinder_y(cx, cz, y_hub - 0.12, y_hub, 0.54, sections=12)
    yield "hoop", cylinder_y(cx, cz, y_hub + 0.68, y_hub + 0.80, 0.54, sections=12)

    # 3) Diagonal spokes & circular laminated wheel track rim + vertical struts supporting the circular revolving stage!
    n_sp = 8
    for i in range(n_sp):
        ang = i * tau / n_sp
        ca, sa = cos(ang), sin(ang)
        if i % 2 == 1:
            # Diagonal push-spoke radiating out to the capstan push-bars where stagehands walk!
            r_v = 0.36 + (r_wheel - 0.36) * _U
            t_v = -0.10 + 0.20 * _W
            yield "beam", solid(np.column_stack((cx + r_v * ca - t_v * sa, y_hub + 0.14 + 0.24 * _V, cz + r_v * sa + t_v * ca)))
        # Vertical support struts rising from the turntable wheel rim to carry the circular stage planks above!
        sx, sz = cx + (r_wheel - 0.35) * ca, cz + (r_wheel - 0.35) * sa
        yield "stilt", cylinder_y(sx, sz, y_hub + 0.34, y_stage - 0.14, 0.13, sections=8)
        # Hanging subterranean capstan push-handle bars (y = y_cellar + 0.8 .. y_hub) pushed by stagehands!
        px, pz = cx + (r_wheel - 0.85) * ca, cz + (r_wheel - 0.85) * sa
        yield "tread", cylinder_y(px, pz, y_cellar + 0.75, y_hub + 0.14, 0.08, sections=8)

    # Circular laminated roller-track ring (n_rim = 24 segments) carrying the spinning stage edge!
    n_rim = 24
    for i in range(n_rim):
        a0, a1 = i * tau / n_rim, (i + 1) * tau / n_rim
        ang = a0 + (a1 - a0) * _U
        rad = (r_wheel - 0.45) + 0.45 * _W
        yield "keta", solid(np.column_stack((cx + rad * np.cos(ang), y_hub + 0.08 + 0.30 * _V, cz + rad * np.sin(ang))))
        # Circular revolving stage plank wedge flush with main stage at y_stage!
        rad_d = 0.05 + (r_wheel + 0.25) * _W
        yield "tread", solid(np.column_stack((cx + rad_d * np.cos(ang), y_stage - 0.14 + 0.14 * _V, cz + rad_d * np.sin(ang))))


def _auditorium_stage_and_naraku():
    """Sunken Naraku cellar, Mawari-butai turntable, proscenium stage, hanamichi runway, masu-seki pit & sajiki galleries!"""
    a, b = 12.6, 15.0
    y_cellar = -2.20
    y_pit = 0.25
    y_stage = 1.65

    # Ground site plaza & subterranean sunken stone Naraku cellar pit beneath the stage (z in [2.6, 14.8])!
    yield "flagstone", block(-17.5, 17.5, -0.45, 0.0, -21.0, 2.6)
    yield "cellar", block(-13.2, 13.2, y_cellar - 0.35, y_cellar, 2.4, 15.6)
    # Stone retaining cellar walls lining the Naraku underground pit
    yield "ishi", block(-13.2, -12.2, y_cellar, 0.0, 2.4, 15.6)
    yield "ishi", block(12.2, 13.2, y_cellar, 0.0, 2.4, 15.6)
    yield "ishi", block(-13.2, 13.2, y_cellar, 0.0, 14.8, 15.6)
    yield "ishi", block(-13.2, 13.2, y_cellar, 0.0, 2.4, 3.1)

    # 1) AUTHENTIC MAWARI-BUTAI REVOLVING STAGE & NARAKU SPOKED TURNTABLE MECHANISM centered at (0, :, 8.2)!
    yield from mawari_butai_pivot_hub(MAWARI_HUB_STATION[0], MAWARI_HUB_STATION[1], MAWARI_HUB_STATION[2],
                                      r_wheel=4.2, y_cellar=y_cellar, y_stage=y_stage)

    # Main fixed wooden stage deck framing the circular Mawari-butai cutout (z in [3.0, 14.6])!
    for xa, xb, za, zb in [
        (-a + 0.4, -4.5, 3.0, 14.6),
        (4.5, a - 0.4, 3.0, 14.6),
        (-4.5, 4.5, 3.0, 3.7),
        (-4.5, 4.5, 12.7, 14.6),
    ]:
        yield "board", block(xa, xb, y_stage - 0.16, y_stage, za, zb)
    # Stage apron front curb facing the auditorium
    yield "dark_wood", block(-a + 0.4, a - 0.4, 0.0, y_stage, 2.85, 3.05)

    # Signature Iconic Kabuki Joshiki-maku Striped Curtain Valance (green copper / vermilion / black) framing the stage!
    for i, x0 in enumerate(np.linspace(-9.2, 9.2, 19)[:-1]):
        role_stripe = ("copper", "vermilion", "black")[i % 3]
        yield role_stripe, block(float(x0), float(x0) + 1.0, 5.45, 6.85, 2.88, 3.08)
    # Backdrop painted pine-tree stage screen (Kagami-ita golden cedar board) at rear of stage!
    yield "screen", block(-7.6, 7.6, y_stage, 6.6, 13.6, 13.85)
    yield "moss", taper_cylinder_y(0.0, 13.45, y_stage + 2.4, y_stage + 4.0, 2.4, 1.4, sections=10)
    yield "dark_wood", block(-0.35, 0.35, y_stage, y_stage + 2.6, 13.40, 13.58)
    # Left-wing Geza musician lattice box (kuromisu) with gilded trim
    yield "dark_wood", block(-12.2, -9.2, y_stage, 5.8, 3.6, 9.6)
    yield "gold", block(-9.25, -9.12, y_stage + 1.6, 4.2, 4.2, 8.8)

    # 2) RAISED WOODEN HANAMICHI ("Flower Path") ACTOR RUNWAY slicing straight through the audience box seats!
    # Main Hanamichi at x in [-5.4, -3.6], z in [-12.6, 3.0], height y = y_stage!
    yield "tread", block(-5.4, -3.6, y_stage - 0.16, y_stage, -12.6, 3.0)
    for z_s in np.linspace(-12.0, 2.0, 7):
        yield "stilt", block(-5.25, -5.05, y_pit, y_stage - 0.16, float(z_s) - 0.10, float(z_s) + 0.10)
        yield "stilt", block(-3.95, -3.75, y_pit, y_stage - 0.16, float(z_s) - 0.10, float(z_s) + 0.10)
    # Secondary Kari-hanamichi runway on the right side (x in [5.4, 6.6])!
    yield "tread", block(5.4, 6.6, y_stage - 0.16, y_stage, -12.6, 3.0)

    # 3) GRIDDED MASU-SEKI WOODEN BOX-SEATING AUDITORIUM PIT (z in [-12.2, 2.6])!
    yield "tatami", block(-9.2, 9.2, 0.0, y_pit, -12.4, 2.8)
    # Wooden checkerboard grid dividers forming individual Edo family viewing boxes!
    for gx in np.linspace(-8.8, 8.8, 10):
        if -5.5 < gx < -3.5 or 5.3 < gx < 6.7:
            continue
        yield "hashira", block(float(gx) - 0.06, float(gx) + 0.06, y_pit, y_pit + 0.36, -12.0, 2.4)
    for gz in np.linspace(-11.8, 2.2, 9):
        yield "hashira", block(-8.8, -5.45, y_pit, y_pit + 0.36, float(gz) - 0.06, float(gz) + 0.06)
        yield "hashira", block(-3.55, 5.35, y_pit, y_pit + 0.36, float(gz) - 0.06, float(gz) + 0.06)
        yield "hashira", block(6.65, 8.8, y_pit, y_pit + 0.36, float(gz) - 0.06, float(gz) + 0.06)

    # 4) TWO-TIER FLANKING WOODEN SIDE GALLERIES (Sajiki-seki) with Crimson Koran Balustrades & Lanterns!
    for sx in SIDES:
        gx0, gx1 = (9.2, 12.2) if sx > 0 else (-12.2, -9.2)
        inner_x = 9.25 if sx > 0 else -9.25
        for y_gal in (1.45, 4.35):
            yield "board", block(gx0, gx1, y_gal - 0.14, y_gal, -14.2, 2.8)
            yield from balustrade_run(inner_x, -14.0, inner_x, 2.6, y_gal, height=0.82)
            # Supporting gallery posts & glowing white/gold paper lanterns (chochin)!
            for z_p in np.linspace(-13.5, 2.2, 8):
                yield "hashira", block(inner_x - 0.10, inner_x + 0.10, 0.0, 7.6, float(z_p) - 0.10, float(z_p) + 0.10)
                if y_gal > 3.0:
                    yield "white_lacquer", cylinder_y(inner_x - sx * 0.45, float(z_p), y_gal + 1.85, y_gal + 2.45, 0.20, sections=10)
                    yield "vermilion", cylinder_y(inner_x - sx * 0.45, float(z_p), y_gal + 2.45, y_gal + 2.55, 0.16, sections=10)


def _exterior_shell_yagura_and_roof():
    """Namako-kabe tiled walls, Edo ticket portals, heraldic Yagura drum tower, & sweeping irimoya theatre roof!"""
    a, b = 12.6, 15.0
    y_eave = 8.15
    xs = np.linspace(-a, a, 9)
    zs = np.linspace(-b, b, 11)

    # Outer timber structural frame columns & heavy eaves beams
    for x in xs:
        for sz in SIDES:
            yield "dark_wood", block(x - 0.18, x + 0.18, 0.0, y_eave - 0.36, sz * b - 0.18, sz * b + 0.18)
            yield from tokyo_bracket(float(x), y_eave, sz * b, sz, scale=0.78, axis="z")
    for z in zs[1:-1]:
        for sx in SIDES:
            yield "dark_wood", block(sx * a - 0.18, sx * a + 0.18, 0.0, y_eave - 0.36, z - 0.18, z + 0.18)
            yield from tokyo_bracket(sx * a, y_eave, float(z), sx, scale=0.78, axis="x")
    for sz in SIDES:
        yield "keta", block(-a - 0.3, a + 0.3, y_eave - 0.36, y_eave, sz * b - 0.20, sz * b + 0.20)
    for sx in SIDES:
        yield "keta", block(sx * a - 0.20, sx * a + 0.20, y_eave - 0.36, y_eave, -b - 0.3, b + 0.3)

    # Authentic NAMAKO-KABE (dark slate tiles with raised white shikkui mortar lattice!) + upper white plaster!
    for sz in SIDES:
        z = sz * b
        for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            if sz < 0 and i in (2, 3, 4, 5):
                # South entrance: low Edo crawl-in wooden ticket portals (nezumi-kido) & brightly painted Edo billboards!
                yield "dark_wood", block(x0 + 0.18, x1 - 0.18, 1.85, 2.35, z - 0.18, z + 0.18)
                yield "screen", block(x0 + 0.32, x1 - 0.32, 2.55, 5.25, z - 0.22, z - 0.08)  # painted Kabuki kanban signboards!
                yield "plaster", block(x0 + 0.18, x1 - 0.18, 2.35, y_eave - 0.36, z - 0.10, z + 0.10)
            else:
                # Lower namako-kabe tiled waist + crisp white diagonal plaster lattice + upper white shikkui!
                yield "shitami", block(x0 + 0.18, x1 - 0.18, 0.0, 3.2, z - 0.12, z + 0.12)
                for gx in np.linspace(x0 + 0.45, x1 - 0.45, 5):
                    yield "white_lacquer", block(gx - 0.035, gx + 0.035, 0.05, 3.15, z - 0.15, z + 0.15)
                for gy in (0.8, 1.6, 2.4):
                    yield "white_lacquer", block(x0 + 0.20, x1 - 0.20, gy - 0.035, gy + 0.035, z - 0.15, z + 0.15)
                yield "plaster", block(x0 + 0.18, x1 - 0.18, 3.2, y_eave - 0.36, z - 0.10, z + 0.10)
    for sx in SIDES:
        x = sx * a
        for z0, z1 in zip(zs[:-1], zs[1:]):
            yield "shitami", block(x - 0.12, x + 0.12, 0.0, 3.2, z0 + 0.18, z1 - 0.18)
            for gy in (0.8, 1.6, 2.4):
                yield "white_lacquer", block(x - 0.15, x + 0.15, gy - 0.035, gy + 0.035, z0 + 0.20, z1 - 0.20)
            yield "plaster", block(x - 0.10, x + 0.10, 3.2, y_eave - 0.36, z0 + 0.18, z1 - 0.18)

    # Interior soaring exposed theatre roof king-trusses spanning the 25-metre auditorium width!
    for z in zs[1:-1]:
        yield "beam", block(-a, a, y_eave + 0.10, y_eave + 0.78, float(z) - 0.22, float(z) + 0.22)
        yield "king", block(-0.20, 0.20, y_eave + 0.78, 15.8, float(z) - 0.20, float(z) + 0.20)
        for sx in (-4.8, 4.8):
            yield "truss", block(sx - 0.18, sx + 0.18, y_eave + 0.78, 13.0, float(z) - 0.18, float(z) + 0.18)
    yield "spine", block(-0.26, 0.26, 15.6, 16.1, -11.5, 11.5)

    # Grand Sweeping Hongawara Tiled Theatre Roof (ridge running along Z so the grand front gable faces south!)
    eave_y = y_eave + 0.48  # 8.63
    yield from sori_roof(
        a + 2.8, b + 2.8, run=5.4, rise=3.45, y=eave_y,
        rows=8, corner_lift=0.68, tile_density=2.6,
    )
    crown_y = eave_y + 3.45
    # Rotate irimoya upper gable 90 deg so the dramatic triangular theatre gable faces the street (-Z)!
    crown_parts = list(irimoya_upper_gable(
        half_x=11.6, half_z=9.6, y_base=crown_y, rise=4.25,
        steps=10, ridge_extend=0.85,
    ))
    for role, m in crown_parts:
        v = m.vertices.copy()
        m.vertices = np.column_stack((-v[:, 2], v[:, 1], v[:, 0]))
        yield role, ensure_outward(m)

    # Lower projecting entrance porch roof (hisashi) & ICONIC HERALDIC KABUKI DRUM TOWER (YAGURA) at z = -15.6!
    for j in range(5):
        t0, t1 = j / 5, (j + 1) / 5
        t = t0 + (t1 - t0) * _W
        z = -17.6 + 2.6 * t
        h = 3.25 + 1.15 * t
        x = -9.6 + 19.2 * _U
        yield "kawara", solid(np.column_stack((x, h + 0.16 * _V, z)))
    # Yagura Drum Tower rising directly out of the front entrance eaves (x in [-2.6, 2.6], z in [-17.4, -14.2], y = 4.4..10.6)!
    yz = -15.8
    for sx in (-2.4, 2.4):
        for sz in (-1.4, 1.4):
            yield "hashira", block(sx - 0.14, sx + 0.14, 4.4, 10.2, yz + sz - 0.14, yz + sz + 0.14)
    yield "board", block(-2.6, 2.6, 6.2, 6.45, yz - 1.6, yz + 1.6)
    # Iconic striped crimson-and-white ceremonial Yagura-maku curtain wrapping the drum tower!
    for idx, x0 in enumerate(np.linspace(-2.5, 2.5, 11)[:-1]):
        role_c = "vermilion" if idx % 2 == 0 else "white_lacquer"
        yield role_c, block(float(x0), float(x0) + 0.50, 6.45, 9.65, yz - 1.56, yz - 1.42)
        yield role_c, block(float(x0), float(x0) + 0.50, 6.45, 9.65, yz + 1.42, yz + 1.56)
    for idx, z0 in enumerate(np.linspace(yz - 1.5, yz + 1.5, 7)[:-1]):
        role_c = "vermilion" if idx % 2 == 0 else "white_lacquer"
        yield role_c, block(-2.56, -2.42, 6.45, 9.65, float(z0), float(z0) + 0.50)
        yield role_c, block(2.42, 2.56, 6.45, 9.65, float(z0), float(z0) + 0.50)
    # Golden ceremonial heraldic crests & crossed spears (bonten) atop the Yagura drum tower!
    yield "gold", block(-1.2, 1.2, 7.6, 8.8, yz - 1.64, yz - 1.56)
    for sx in (-2.4, 0.0, 2.4):
        yield "gold", taper_cylinder_y(sx, yz - 1.45, 9.65, 11.45, 0.12, 0.03, sections=8)


def members():
    """Yield all watertight solid members of Konpira Kanamaruza Historic Edo Kabuki Playhouse."""
    yield from _auditorium_stage_and_naraku()
    yield from _exterior_shell_yagura_and_roof()
