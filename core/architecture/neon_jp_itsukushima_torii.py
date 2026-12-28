"""Itsukushima-jinja Floating Tidal Shrine & Grand O-Torii (Miyajima, Hiroshima):
colossal six-pillar Ryobu-torii rising directly out of the Seto Inland Sea tide, facing
the floating vermilion Shinden-zukuri sanctuary complex on slatted sea stilts — Hitasaki
lantern jetty, Hirabutai flat terrace, raised crimson Takabutai Bugaku dance stage,
Honsha & Haiden cypress-bark halls, and embracing East/West Kairo sea-corridors.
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
    irimoya_upper_gable,
    solid,
    sori_roof,
    taper_cylinder_y,
    tokyo_bracket,
)
from .kigumi import _U, _V, _W

# Reference Ryobu-torii pierced main pillar + chigo-bashira buttress cross-tie joint for tests & Panel 04 closeup
TORII_JOINT_STATION = (5.4, 5.2, -24.5)


def ryobu_torii_buttress_joint(
    cx: float,
    y_tie: float,
    cz: float,
    buttress_dz: float = 2.35,
    main_w: float = 1.08,
    tie_h: float = 0.44,
    tie_w: float = 0.30,
    y_foot: float = 0.0,
    y_buttress_top: float = 7.2,
):
    """Authentic Itsukushima Ryobu-torii pierced main-pillar & twin chigo-bashira buttress cross-tenon joint.

    Builds the lower main camphor pillar (`vermilion`) with a real horizontal through-mortise
    at `y_tie` carrying the continuous Z-axis cross-tie (`kanawa_a`) linking both fore & aft
    `chigo-bashira` buttress legs (`hashira` / `vermilion`), locked tightly with tapered hardwood
    `kusabi` wedges at the main column and twin mortise pins (`shachi_sen`) at the buttress legs!
    """
    hw = main_w / 2.0
    ht = tie_w / 2.0
    wedge_h = 0.12
    slot_h = tie_h + wedge_h

    # Main pillar lower section below mortise
    yield "vermilion", block(cx - hw, cx + hw, y_foot, y_tie, cz - hw, cz + hw)
    # Main pillar pierced mortise cheeks (left & right of Z-axis channel)
    yield "vermilion", block(cx - hw, cx - ht, y_tie, y_tie + slot_h, cz - hw, cz + hw)
    yield "vermilion", block(cx + ht, cx + hw, y_tie, y_tie + slot_h, cz - hw, cz + hw)
    # Main pillar upper section above mortise up to y_buttress_top
    yield "vermilion", block(cx - hw, cx + hw, y_tie + slot_h, y_buttress_top, cz - hw, cz + hw)

    # Twin fore & aft chigo-bashira buttress columns (z = cz ± buttress_dz)
    bw = 0.56
    hbw = bw / 2.0
    for sz in SIDES:
        bz = cz + sz * buttress_dz
        yield "ishi", block(cx - 0.52, cx + 0.52, -0.80, 0.35, bz - 0.52, bz + 0.52)
        yield "black", block(cx - 0.34, cx + 0.34, 0.35, 1.35, bz - 0.34, bz + 0.34)
        # Pierced buttress legs split around y_tie..y_tie+tie_h
        yield "vermilion", block(cx - hbw, cx + hbw, 1.35, y_tie, bz - hbw, bz + hbw)
        yield "vermilion", block(cx - hbw, cx - ht, y_tie, y_tie + tie_h, bz - hbw, bz + hbw)
        yield "vermilion", block(cx + ht, cx + hbw, y_tie, y_tie + tie_h, bz - hbw, bz + hbw)
        yield "vermilion", block(cx - hbw, cx + hbw, y_tie + tie_h, y_buttress_top, bz - hbw, bz + hbw)
        # Transverse locking draw-pin (shachi_sen) piercing each buttress leg through the cross-tie!
        yield "shachi_sen", block(cx - hbw - 0.14, cx + hbw + 0.14, y_tie + 0.14, y_tie + 0.30, bz - 0.08, bz + 0.08)

    # Continuous Z-axis buttress through-tie (nuki) uniting both chigo-bashira legs through the main column!
    tie_len = buttress_dz + hbw + 0.65
    yield "kanawa_a", block(cx - ht, cx + ht, y_tie, y_tie + tie_h, cz - tie_len, cz + tie_len)

    # Tapered golden hardwood kusabi wedge driven tightly above the through-tie inside the main pillar!
    w_mesh = block(cx - ht + 0.01, cx + ht - 0.01, y_tie + tie_h, y_tie + slot_h, cz - hw - 0.18, cz + hw + 0.18)
    top_m = _V == 1
    w_mesh.vertices[top_m, 1] = y_tie + tie_h + wedge_h * (0.62 + 0.38 * _W[top_m])
    yield "kusabi", ensure_outward(w_mesh)


def _grand_o_torii():
    """Colossal 16.6-metre floating Ryobu-torii standing out in the Seto Inland Sea at z = -24.5."""
    tz = -24.5
    half_x = 5.4
    y_butt = 7.2
    y_nuki = 11.4
    y_top = 13.8

    for sx in SIDES:
        px = sx * half_x
        # Submerged granite foundation crib & dark anti-rot marine collar (nemaki)
        yield "ishi", cylinder_y(px, tz, -0.80, 0.45, 0.92, sections=14)
        yield "black", cylinder_y(px, tz, 0.45, 1.85, 0.68, sections=14)
        # Authentic pierced Ryobu-torii buttress joint at the right (+X) and left (-X) main pillars!
        yield from ryobu_torii_buttress_joint(px, 5.2, tz, buttress_dz=2.35, y_foot=1.85, y_buttress_top=y_butt)
        # Upper round camphor column shaft rising from y_butt up to the sweeping kasagi lintel!
        yield "vermilion", taper_cylinder_y(px, tz, y_butt, y_top, 0.56, 0.48, sections=16)
        # Lower secondary buttress tie at y = 2.6
        yield "vermilion", block(px - 0.14, px + 0.14, 2.60, 2.98, tz - 2.95, tz + 2.95)
        # Miniature protective cypress-bark gable roofs (sho-yane) capping the four chigo-bashira legs!
        for sz in SIDES:
            bz = tz + sz * 2.35
            yield from sori_roof(
                1.05, 1.15, run=0.85, rise=0.68, y=y_butt + 0.05,
                rows=4, corner_lift=0.14, tile_density=4.0, cx=px, cz=bz,
                role_tile="dark_wood", role_roll="soot", role_rafter="taruki",
                role_fascia="vermilion", include_rolls=False,
            )

    # Massive penetrating horizontal Nuki tie-beam (with protruding wedges & central gilded plaque!)
    yield "vermilion", block(-9.4, 9.4, y_nuki, y_nuki + 0.78, tz - 0.28, tz + 0.28)
    for sx in SIDES:
        yield "kusabi", block(sx * half_x - 0.85, sx * half_x + 0.85, y_nuki + 0.78, y_nuki + 0.98, tz - 0.16, tz + 0.16)
    # Central imperial tablet (Hengaku) between nuki and kasagi
    yield "black", block(-0.92, 0.92, y_nuki + 0.78, y_top - 0.10, tz - 0.24, tz + 0.24)
    yield "gold", block(-0.74, 0.74, y_nuki + 0.95, y_top - 0.26, tz - 0.28, tz + 0.28)

    # Sweeping curved Kasagi & Shimaki roof-lintel (23.6 m wide!) with graceful upturned tips & sun/moon medallions!
    n_seg = 28
    span_half = 11.8
    for i in range(n_seg):
        u0 = -1.0 + 2.0 * i / n_seg
        u1 = -1.0 + 2.0 * (i + 1) / n_seg
        x0, x1 = u0 * span_half, u1 * span_half
        lift0 = 1.65 * (abs(u0) ** 3.2)
        lift1 = 1.65 * (abs(u1) ** 3.2)
        xs = x0 + (x1 - x0) * _U
        lift = lift0 + (lift1 - lift0) * _U
        # Lower crimson shimaki beam
        yield "vermilion", solid(np.column_stack((xs, y_top + lift + 0.52 * _V, tz - 0.52 + 1.04 * _W)))
        # Upper black-lacquered kasagi beam
        yield "black", solid(np.column_stack((xs, y_top + 0.52 + lift + 0.44 * _V, tz - 0.68 + 1.36 * _W)))
        # Dark cypress-bark pitched roof cap over the entire kasagi!
        for sz in SIDES:
            z_eave = tz + sz * 1.15
            z_ridge = tz
            zs = z_eave + (z_ridge - z_eave) * _W
            ys = y_top + 0.86 + lift + 0.68 * _W + 0.18 * _V
            yield "dark_wood", solid(np.column_stack((xs, ys, zs)))
    # Gilded Sun & Moon roundels at both upturned Kasagi end caps!
    for sx in SIDES:
        yield "gold", block(sx * span_half - 0.12, sx * span_half + 0.12, y_top + 1.85, y_top + 2.55, tz - 0.36, tz + 0.36)

    # Flanking ceremonial stone sea-lanterns (Toro) rising out of the shallows along the bay axis!
    for lx, lz in [(-4.2, -16.5), (4.2, -16.5), (-9.8, -11.5), (9.8, -11.5)]:
        yield "ishi", block(lx - 0.55, lx + 0.55, -0.80, 0.45, lz - 0.55, lz + 0.55)
        yield "sangi", cylinder_y(lx, lz, 0.45, 2.05, 0.24, sections=8)
        yield "ishi", block(lx - 0.48, lx + 0.48, 2.05, 2.30, lz - 0.48, lz + 0.48)
        yield "gold", block(lx - 0.24, lx + 0.24, 2.30, 2.85, lz - 0.24, lz + 0.24)
        yield "ishi", taper_cylinder_y(lx, lz, 2.85, 3.35, 0.72, 0.18, sections=6)


def _tidal_platform(x0: float, x1: float, z0: float, z1: float, y_deck: float = 1.95):
    """Slatted storm-vented tidal timber deck supported on submerged granite stones & wooden stilts."""
    xs = np.linspace(x0 + 0.5, x1 - 0.5, max(2, round((x1 - x0) / 3.0) + 1))
    zs = np.linspace(z0 + 0.5, z1 - 0.5, max(2, round((z1 - z0) / 3.0) + 1))
    for x in xs:
        for z in zs:
            yield "ishi", block(x - 0.36, x + 0.36, -0.80, 0.12, z - 0.36, z + 0.36)
            yield "stilt", block(x - 0.13, x + 0.13, 0.12, y_deck - 0.32, z - 0.13, z + 0.13)
        yield "sleeper", block(x - 0.14, x + 0.14, y_deck - 0.32, y_deck - 0.12, z0, z1)
    # Individual slatted tidal deck planks with real surge-relief spacing!
    n_p = max(6, round((z1 - z0) / 0.42))
    pz = np.linspace(z0, z1, n_p + 1)
    for za, zb in zip(pz[:-1], pz[1:]):
        yield "walk", block(x0, x1, y_deck - 0.12, y_deck, za, zb - 0.04)


def _floating_shrine_and_kairo():
    """Floating Shinden-zukuri shrine on stilts: Hitasaki jetty, Hirabutai, raised Takabutai, Honsha/Haiden, & Kairo wings."""
    # Vast Seto Inland Sea tidal bay
    yield "water", block(-34.0, 34.0, -0.85, 0.0, -33.0, 18.5)
    # Distant mossy Miyajima shoreline behind the Honsha sanctuary
    yield "ishi", block(-34.0, 34.0, -0.85, 1.35, 15.2, 18.5)
    yield "moss", block(-33.8, 33.8, 1.35, 1.65, 15.4, 18.3)

    y_deck = 1.95
    # 1) Projecting Hitasaki Ceremonial Jetty pointing directly toward the O-Torii (x in [-2.6, 2.6], z in [-13.2, -7.4])
    yield from _tidal_platform(-2.6, 2.6, -13.2, -7.4, y_deck)
    yield from balustrade_run(-2.5, -13.1, -2.5, -7.4, y_deck, height=0.88)
    yield from balustrade_run(2.5, -13.1, 2.5, -7.4, y_deck, height=0.88)
    # Twin bronze flame-lanterns at the very tip of Hitasaki jetty!
    for sx in SIDES:
        yield "bronze", cylinder_y(sx * 2.1, -12.7, y_deck, y_deck + 1.55, 0.16, sections=10)
        yield "gold", block(sx * 2.1 - 0.22, sx * 2.1 + 0.22, y_deck + 1.55, y_deck + 2.05, -12.92, -12.48)
        yield "bronze", taper_cylinder_y(sx * 2.1, -12.7, y_deck + 2.05, y_deck + 2.48, 0.45, 0.10, sections=6)

    # 2) Hirabutai Flat Ceremonial Sea-Court & Iconic Raised Crimson Takabutai Bugaku Dance Stage!
    yield from _tidal_platform(-9.8, 9.8, -7.4, 0.6, y_deck)
    yield from balustrade_run(-9.7, -7.3, -2.5, -7.3, y_deck, height=0.92)
    yield from balustrade_run(2.5, -7.3, 9.7, -7.3, y_deck, height=0.92)
    yield from balustrade_run(-9.7, -7.3, -9.7, 0.6, y_deck, height=0.92)
    yield from balustrade_run(9.7, -7.3, 9.7, 0.6, y_deck, height=0.92)
    # Raised Lacquered Takabutai Bugaku Dance Platform centered at (0, -3.4)!
    yield "black", block(-3.5, 3.5, y_deck, y_deck + 0.72, -6.2, -0.6)
    yield "vermilion", block(-3.3, 3.3, y_deck + 0.72, y_deck + 0.84, -6.0, -0.8)
    yield from balustrade_run(-3.4, -6.1, 3.4, -6.1, y_deck + 0.84, height=0.72)
    yield from balustrade_run(-3.4, -0.7, 3.4, -0.7, y_deck + 0.84, height=0.72)
    yield from balustrade_run(-3.4, -6.1, -3.4, -0.7, y_deck + 0.84, height=0.72)
    yield from balustrade_run(3.4, -6.1, 3.4, -0.7, y_deck + 0.84, height=0.72)

    # 3) Grand Haiden Worship Hall & Honsha Main Sanctuary (x in [-11.4, 11.4], z in [0.6, 13.4])
    yield from _tidal_platform(-11.8, 11.8, 0.6, 13.8, y_deck)
    ha, z0_h, z1_h = 11.0, 1.0, 12.6
    cz_h = 0.5 * (z0_h + z1_h)  # 6.8
    hb = 0.5 * (z1_h - z0_h)    # 5.8
    y_eave = 6.95
    xs_h = np.linspace(-ha, ha, 9)
    zs_h = np.linspace(z0_h, z1_h, 5)
    for x in xs_h:
        for z in (z0_h, z0_h + 3.8, z1_h - 3.8, z1_h):
            yield "vermilion", cylinder_y(x, z, y_deck, y_eave - 0.34, 0.22, sections=12)
    for s in SIDES:
        yield "vermilion", block(-ha - 0.25, ha + 0.25, y_eave - 0.34, y_eave, (z0_h if s < 0 else z1_h) - 0.18, (z0_h if s < 0 else z1_h) + 0.18)
        yield "vermilion", block(s * ha - 0.18, s * ha + 0.18, y_eave - 0.34, y_eave, z0_h - 0.25, z1_h + 0.25)
        for x in xs_h:
            yield from tokyo_bracket(x, y_eave, z0_h if s < 0 else z1_h, s, scale=0.76, axis="z", role_masu="vermilion", role_hijiki="vermilion")
    # Crisp white plaster rear & flank walls + open south Haiden bays framing the golden inner shrine!
    for i, (x0, x1) in enumerate(zip(xs_h[:-1], xs_h[1:])):
        yield "plaster", block(x0 + 0.22, x1 - 0.22, y_deck, y_eave - 0.34, z1_h - 0.10, z1_h + 0.10)
        if i in (0, 7):
            yield "plaster", block(x0 + 0.22, x1 - 0.22, y_deck, y_eave - 0.34, z0_h - 0.10, z0_h + 0.10)
        else:
            yield "vermilion", block(x0 + 0.22, x1 - 0.22, y_eave - 0.95, y_eave - 0.34, z0_h - 0.12, z0_h + 0.12)
    # Sacred Golden Inner Shrine Sanctuary (Honden) inside the Honsha!
    yield "dais", block(-4.2, 4.2, y_deck, y_deck + 0.95, 6.2, 10.6)
    yield "vermilion", block(-3.2, 3.2, y_deck + 0.95, y_deck + 4.15, 6.8, 10.0)
    yield "gold", block(-2.6, 2.6, y_deck + 1.25, y_deck + 3.85, 6.68, 6.95)
    for sx in (-1.4, 0.0, 1.4):
        yield "gold", taper_cylinder_y(sx, 7.6, y_deck + 1.25, y_deck + 3.25, 0.36, 0.18, sections=10)
    # Interior roof king-post trusses
    for x in xs_h[1:-1]:
        yield "beam", block(x - 0.22, x + 0.22, y_eave + 0.10, y_eave + 0.65, z0_h, z1_h)
        yield "king", block(x - 0.18, x + 0.18, y_eave + 0.65, 13.8, cz_h - 0.18, cz_h + 0.18)
    yield "spine", block(-8.6, 8.6, 13.6, 14.0, cz_h - 0.24, cz_h + 0.24)
    # Sweeping dark cypress-bark (hiwadabuki) main sanctuary roof!
    yield from sori_roof(
        ha + 3.2, hb + 3.2, run=5.0, rise=3.25, y=y_eave + 0.42,
        rows=7, corner_lift=0.82, tile_density=3.2, cx=0.0, cz=cz_h,
        role_tile="dark_wood", role_roll="soot", role_rafter="taruki", role_fascia="vermilion",
        include_rolls=False,
    )
    yield from irimoya_upper_gable(
        half_x=8.8, half_z=4.0, y_base=y_eave + 0.42 + 3.25, rise=3.45,
        cx=0.0, cz=cz_h, steps=9,
        role_roof="dark_wood", role_gable="plaster", role_barge="dark_wood",
        role_ridge="soot", role_gegyo="gold", ridge_extend=0.85,
    )

    # 4) Embracing Symmetrical East & West Winding Kairo Floating Sea-Corridors!
    y_keave = 5.65
    for side in SIDES:
        # Lateral corridor segment extending along X from |x| = 11.4 to 24.8 at z in [3.2, 7.6]
        xa, xb = (11.4, 24.8) if side > 0 else (-24.8, -11.4)
        yield from _tidal_platform(xa, xb, 3.2, 7.6, y_deck)
        xs_k = np.linspace(xa + 0.4, xb - 0.4, 6)
        for x in xs_k:
            for z in (3.5, 7.3):
                yield "vermilion", cylinder_y(x, z, y_deck, y_keave - 0.26, 0.16, sections=10)
                yield from tokyo_bracket(x, y_keave, z, -1 if z < 5.0 else 1, scale=0.60, axis="z", role_masu="vermilion", role_hijiki="vermilion")
            # Hanging bronze corridor lantern (tsuri-doro) centered under eaves!
            yield "bronze", cylinder_y(x, 5.4, y_keave - 1.35, y_keave - 0.75, 0.16, sections=8)
            yield "gold", block(x - 0.11, x + 0.11, y_keave - 1.25, y_keave - 0.85, 5.29, 5.51)
        for z in (3.5, 7.3):
            yield "vermilion", block(xa, xb, y_keave - 0.26, y_keave, z - 0.14, z + 0.14)
        yield from balustrade_run(xa, 3.35, xb, 3.35, y_deck, height=0.82)
        yield from balustrade_run(xa, 7.45, xb, 7.45, y_deck, height=0.82)
        yield from irimoya_upper_gable(
            half_x=(xb - xa) / 2.0 + 0.4, half_z=3.1, y_base=y_keave + 0.26, rise=2.15,
            cx=(xa + xb) / 2.0, cz=5.4, steps=7,
            role_roof="dark_wood", role_gable="plaster", role_barge="dark_wood", role_ridge="soot",
            role_gegyo="gold", ridge_extend=0.35,
        )

        # Forward-turning sea-arm extending along -Z from z = 3.2 out to z = -8.6 at |x| in [20.8, 25.2]!
        fx0, fx1 = (20.8, 25.2) if side > 0 else (-25.2, -20.8)
        fxc = 0.5 * (fx0 + fx1)
        yield from _tidal_platform(fx0, fx1, -8.6, 3.2, y_deck)
        zs_f = np.linspace(-8.2, 2.8, 6)
        for z in zs_f:
            for x in (fx0 + 0.3, fx1 - 0.3):
                yield "vermilion", cylinder_y(x, z, y_deck, y_keave - 0.26, 0.16, sections=10)
        for x in (fx0 + 0.3, fx1 - 0.3):
            yield "vermilion", block(x - 0.14, x + 0.14, y_keave - 0.26, y_keave, -8.6, 3.2)
        yield from balustrade_run(fx0 + 0.15, -8.5, fx0 + 0.15, 3.2, y_deck, height=0.82)
        yield from balustrade_run(fx1 - 0.15, -8.5, fx1 - 0.15, 3.2, y_deck, height=0.82)
        yield from balustrade_run(fx0 + 0.15, -8.5, fx1 - 0.15, -8.5, y_deck, height=0.82)
        arm_roof = list(irimoya_upper_gable(
            half_x=6.2, half_z=3.1, y_base=y_keave + 0.26, rise=2.15,
            cx=0.0, cz=0.0, steps=7,
            role_roof="dark_wood", role_gable="plaster", role_barge="dark_wood", role_ridge="soot",
            role_gegyo="gold", ridge_extend=0.45,
        ))
        for role, m in arm_roof:
            v = m.vertices.copy()
            m.vertices = np.column_stack((-v[:, 2] + fxc, v[:, 1], v[:, 0] - 2.7))
            yield role, ensure_outward(m)


def members():
    """Yield all watertight solid members of Itsukushima-jinja Floating Tidal Shrine & Grand O-Torii."""
    yield from _floating_shrine_and_kairo()
    yield from _grand_o_torii()
