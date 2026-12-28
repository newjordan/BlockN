"""Seville Cathedral & La Giralda (1184-1568) — Almohad Sebka Minaret-Belfry, Orange Courtyard & Five-Aisled Gothic Hall.

Largest Gothic cathedral in the world joined seamlessly to the Almohad masterpiece of Moorish Seville:
  - **La Giralda (`104.5 m` Tower)**:
      1. Massive square Almohad brick shaft (`y = 0.8..70.0 m`) sculpted on all
         four faces with Seville's signature **Sebka diamond-lattice relief panels**
         flanking paired Moorish *ajimez* twin windows.
      2. **Internal Helical Equestrian Ramp**: continuous vaulted stone ramps
         spiraling around the central core tower (revealed in section cut!).
      3. **1568 Renaissance Belfry (`Cuerpo de Campanas`, `y = 70..104.5 m`)**:
         arched belfry openings hung with **cast-bronze cathedral bells**,
         corner bronze lily urns (*jarrones*), stepped circular lantern dome, and
         the crowning bronze **Giraldillo** weathervane statue!
  - **Patio de los Naranjos**: Moorish horseshoe-arcaded cloister courtyard
    planted with symmetrical rows of orange trees around an octagonal fountain.
  - **Five-Aisled Castilian Gothic Cathedral Hall**: flat terraced stone roof
    with flying buttresses & pinnacles, 20 towering clustered piers carrying
    tierceron ribbed vaults, and the colossal **20 m Gilded `Retablo Mayor`**
    (largest Gothic altarpiece in Christendom!).
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    clustered_pier,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pinnacle,
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up; 5-Aisled Gothic Hall z = -18..+10, Patio de los Naranjos z = +10..+26, La Giralda at x = +19.5, z = +10.0)
Y_FLOOR = 0.8
GX, GZ = 20.5, 10.0  # La Giralda center
GW = 6.2             # La Giralda half-width (12.4 m square Almohad shaft!)
Y_ALM_TOP = 68.0     # Top of Almohad brick minaret shaft
Y_BELF_TOP = 82.0    # Top of Renaissance arched belfry stage
Y_GIR_TOP = 104.5    # Top of Giraldillo bronze weathervane statue!

# 5-Aisled Castilian Hall Church spans x = -18..+14 (center x = -2.0), z = -18..+6
HC_X = -2.0
AISLE_XS = (-18.0, -12.0, -6.5, 2.5, 8.0, 14.0)  # 5 aisles: outer(-18..-12), inner(-12..-6.5), nave(-6.5..+2.5), inner(+2.5..+8), outer(+8..+14)
HALL_ZS = (-18.0, -12.0, -6.0, 0.0, 6.0)
Y_AISLE_V = 22.0
Y_NAVE_SPR = 26.5
Y_NAVE_CR = 35.5
Y_ROOF = 36.8


def _la_giralda_tower():
    """La Giralda (104.5 m): Almohad Sebka diamond-lattice shaft, internal helical ramp, Renaissance belfry, bells & Giraldillo!"""
    # Deep stepped stone base pedestal (`y = 0.8..15.0 m`) + hollow outer masonry walls (`y = 15..68 m`) enclosing the internal ramp!
    t_wall = 1.45
    # Central square masonry core shaft (`3.6 m` square) around which the 35 equestrian ramps spiral!
    yield "travertine", block(GX - 1.85, GX + 1.85, Y_FLOOR, Y_ALM_TOP, GZ - 1.85, GZ + 1.85)
    # Continuous 3D INTERNAL HELICAL EQUESTRIAN RAMP spiraling 7 full turns around the central core from y = 1.5 to y = 66.0!
    n_turns = 7
    r_mid = 3.35
    for it in range(n_turns * 4):
        side = it % 4
        y0 = Y_FLOOR + 0.8 + it * ((Y_ALM_TOP - Y_FLOOR - 2.6) / (n_turns * 4.0))
        y1 = Y_FLOOR + 0.8 + (it + 1) * ((Y_ALM_TOP - Y_FLOOR - 2.6) / (n_turns * 4.0))
        # Each quarter-turn ramp runs along one side of the square corridor between core (1.85) and outer wall (4.75)!
        corners = [
            (GX - r_mid, GZ - r_mid),
            (GX + r_mid, GZ - r_mid),
            (GX + r_mid, GZ + r_mid),
            (GX - r_mid, GZ + r_mid),
        ]
        p0 = corners[side]
        p1 = corners[(side + 1) % 4]
        yield from strut((p0[0], y0, p0[1]), (p1[0], y1, p1[1]), 2.55, 0.45, "terracotta")

    # 4 Exterior Almohad Brick Walls with recessed **SEBKA DIAMOND-LATTICE PANELS** & paired Moorish *ajimez* windows!
    for face in range(4):
        def _giralda_face():
            # Base ashlar stone plinth wall (`y = 0.8..16.5 m`)
            yield "travertine", block(-GW, GW, Y_FLOOR, 16.5, GW - t_wall, GW)
            # Warm Almohad brick main shaft (`y = 16.5..68.0 m`)
            yield "terracotta", block(-GW, GW, 16.5, Y_ALM_TOP, GW - t_wall, GW)
            # Corner stone quoin strips & horizontal decorative Almohad blind-arch frieze at y = 64..68 m!
            for sx in (-1.0, 1.0):
                yield "travertine", block(sx * (GW - 0.55) - 0.55, sx * (GW - 0.55) + 0.55, 16.5, Y_ALM_TOP, GW - 0.12, GW + 0.14)
            # Central vertical column of 5 paired Moorish *ajimez* twin windows (`x = -1.6..+1.6`)
            for kw in range(5):
                yw = 21.0 + kw * 8.6
                yield "travertine", block(-1.75, 1.75, yw - 0.3, yw + 4.4, GW - 0.05, GW + 0.22)
                for off in (-0.72, 0.72):
                    yield "slate", block(off - 0.42, off + 0.42, yw + 0.2, yw + 3.4, GW + 0.08, GW + 0.28)
                yield "marble_white", cylinder(0.11, yw + 0.2, yw + 3.0, 0.0, GW + 0.24, sections=6)
            # SIGNATURE SEBKA DIAMOND-LATTICE BRICK RELIEF PANELS flanking BOTH sides of the central windows (`y = 20..62 m`)!
            for sx in (-1.0, 1.0):
                px_c = sx * 3.85
                w_p = 1.65
                # Vertical frame borders around the Sebka panel
                yield "brick_header", block(px_c - w_p, px_c - w_p + 0.24, 19.5, 62.5, GW - 0.05, GW + 0.26)
                yield "brick_header", block(px_c + w_p - 0.24, px_c + w_p, 19.5, 62.5, GW - 0.05, GW + 0.26)
                # Criss-crossing diagonal diamond Sebka relief ribs marching up all 42 metres!
                n_row = 12
                dh = (61.5 - 20.5) / n_row
                for ir in range(n_row):
                    yr0 = 20.5 + ir * dh
                    yr1 = yr0 + dh
                    yield from strut((px_c - w_p + 0.22, yr0, GW + 0.16), (px_c + w_p - 0.22, yr1, GW + 0.16), 0.15, 0.20, "brick_header", ref_normal=(0, 0, 1))
                    yield from strut((px_c + w_p - 0.22, yr0, GW + 0.16), (px_c - w_p + 0.22, yr1, GW + 0.16), 0.15, 0.20, "brick_header", ref_normal=(0, 0, 1))
            # Almohad Upper Polylobed Blind-Arcade Frieze (`y = 63.0..67.6 m`) & projecting stone cornice!
            for ka in range(7):
                xa = -4.8 + ka * 1.6
                yield "travertine", cylinder(0.16, 63.2, 66.8, xa, GW + 0.16, sections=6)
            yield "travertine", block(-GW - 0.45, GW + 0.45, Y_ALM_TOP - 0.65, Y_ALM_TOP + 0.35, GW - 0.35, GW + 0.55)
        for role, m in rot_y(_giralda_face(), face * 0.5 * pi):
            m.vertices[:, 0] += GX
            m.vertices[:, 2] += GZ
            yield role, m

    # 1568 SPANISH RENAISSANCE BELFRY (`Cuerpo de Campanas`, y = 68.0..82.0 m) + CAST-BRONZE BELLS + CORNER LILY URNS!
    bw = GW - 0.45
    yield "travertine", block(GX - GW, GX + GW, Y_ALM_TOP, Y_ALM_TOP + 0.6, GZ - GW, GZ + GW)
    # 4 Corner Bronze Lily Urns (*Jarrones de Azucenas*) perched on the Almohad cornice terrace!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            ux, uz = GX + sx * (GW - 0.1), GZ + sz * (GW - 0.1)
            yield "travertine", block(ux - 0.58, ux + 0.58, Y_ALM_TOP + 0.5, Y_ALM_TOP + 2.3, uz - 0.58, uz + 0.58)
            yield "bronze", frustum(0.45, 0.62, Y_ALM_TOP + 2.2, Y_ALM_TOP + 3.6, ux, uz, sections=8)
            yield "gold", frustum(0.55, 0.12, Y_ALM_TOP + 3.5, Y_ALM_TOP + 4.8, ux, uz, sections=6)
    # Open Arched Renaissance Belfry Stage (`y = 68.5..82.0 m`) with 5 arched openings per face & hanging cast-bronze bells!
    for face in range(4):
        def _belfry_face():
            # 6 paired Tuscan/Renaissance piers dividing 5 arched bell openings
            for kp in range(6):
                xp = -bw + kp * (2.0 * bw / 5.0)
                yield "travertine", block(xp - 0.42, xp + 0.42, Y_ALM_TOP + 0.5, Y_BELF_TOP - 1.8, bw - 0.85, bw + 0.15)
                if kp < 5:
                    xm = xp + bw / 5.0
                    # Hanging Cast-Bronze Cathedral Bell suspended inside every belfry arch!
                    yield "bronze", frustum(0.52, 0.24, Y_ALM_TOP + 4.5, Y_ALM_TOP + 6.4, xm, bw - 0.3, sections=8)
                    yield "oak", block(xm - 0.65, xm + 0.65, Y_ALM_TOP + 6.3, Y_ALM_TOP + 6.7, bw - 0.5, bw - 0.1)
            yield "travertine", block(-bw - 0.4, bw + 0.4, Y_BELF_TOP - 2.0, Y_BELF_TOP + 0.4, bw - 0.9, bw + 0.45)
        for role, m in rot_y(_belfry_face(), face * 0.5 * pi):
            m.vertices[:, 0] += GX
            m.vertices[:, 2] += GZ
            yield role, m

    # STEPPED RENAISSANCE LANTERN TIERS (`y = 82..98.5 m`) + GOLDEN CUPOLA + BRONZE `GIRALDILLO` STATUE (`104.5 m`)!
    # Square Clock/Attic Stage (`y = 82..88.5 m`)
    yield "travertine", block(GX - 4.2, GX + 4.2, Y_BELF_TOP, 88.5, GZ - 4.2, GZ + 4.2)
    yield "brick_header", block(GX - 4.55, GX + 4.55, 88.1, 88.8, GZ - 4.55, GZ + 4.55)
    # Circular Colonnetted Renaissance Lantern Drum (`y = 88.5..95.5 m`)
    yield "travertine", cylinder(2.6, 88.5, 95.5, GX, GZ, sections=16)
    for k in range(12):
        a = k * tau / 12.0
        yield "marble_white", cylinder(0.22, 88.8, 95.0, GX + 3.05 * cos(a), GZ + 3.05 * sin(a), sections=8)
    yield "travertine", frustum(3.35, 3.35, 95.0, 95.7, GX, GZ, sections=16)
    # Ribbed Renaissance Cupola Dome (`y = 95.5..99.8 m`) & crowning Bronze `Giraldillo` Weathervane Statue (`99.8..104.5 m`)!
    yield "terracotta", frustum(3.05, 1.85, 95.6, 98.2, GX, GZ, sections=16)
    yield "gold", frustum(1.85, 0.45, 98.1, 100.0, GX, GZ, sections=12)
    # Iconic Bronze Giraldillo Statue holding victory banner & palm frond at 104.5 m!
    yield "bronze", frustum(0.55, 0.36, 99.9, 102.6, GX, GZ, sections=8)
    yield "bronze", frustum(0.32, 0.28, 102.6, 103.5, GX, GZ, sections=8)
    yield "gold", block(GX - 0.12, GX + 1.55, 102.0, 104.4, GZ - 0.12, GZ + 0.12)  # Spinning victory banner vane!


def _five_aisled_gothic_hall_and_retablo():
    """World's largest Gothic Cathedral Hall (5 aisles, 20 clustered piers, flat Castilian roof, flyers & 20 m Gilded Retablo)!"""
    # Monumental Andalusian limestone plaza plinth (`x = -21..+29, z = -21..+28`)
    yield "plinth", block(-21.5, 29.0, 0.0, Y_FLOOR, -21.5, 28.5)
    # Checkered marble cathedral hall floor (`x = -18..+14, z = -18..+6`)
    for ix in range(16):
        for iz in range(12):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-18.0 + ix * 2.0, -16.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -18.0 + iz * 2.0, -16.0 + iz * 2.0)

    # 20 Towering Castilian Clustered Piers carrying the 5-Aisled Gothic Hall!
    for z in HALL_ZS:
        for ix, x in enumerate(AISLE_XS):
            is_outer = (ix in (0, 5))
            is_nave = (ix in (2, 3))
            if is_outer:
                # Heavy exterior hall buttress pier rising cleanly past the flat terraced Castilian roof into a pinnacle!
                sx = -1.0 if ix == 0 else 1.0
                yield "buttress", block(x + sx * 0.45 - 0.65, x + sx * 0.45 + 0.65, Y_FLOOR, 25.0, z - 0.65, z + 0.65)
                yield from pinnacle(x + sx * 0.45, z, 25.0, shaft_h=2.0, spire_h=4.6, width=1.15, role_stone="limestone", role_trim="carving")
            elif is_nave:
                # Colossal 26.5 m Nave Clustered Pier!
                yield from clustered_pier(
                    x, z, Y_FLOOR + 0.14, Y_NAVE_SPR,
                    r_core=0.88, n_shafts=8, r_shaft=0.20,
                    role_stone="limestone", role_shaft="travertine", role_cap="carving",
                )
                # Double-tier Flying Buttress arches spanning BOTH aisles (outer -> inner -> high nave clerestory)!
                sx = -1.0 if ix == 2 else 1.0
                x_mid = AISLE_XS[1] if ix == 2 else AISLE_XS[4]
                x_out = AISLE_XS[0] if ix == 2 else AISLE_XS[5]
                # Intermediate buttress pinnacle rising over the inner-aisle pier!
                yield "buttress", block(x_mid - 0.62, x_mid + 0.62, Y_AISLE_V, 31.5, z - 0.62, z + 0.62)
                yield from pinnacle(x_mid, z, 31.5, shaft_h=2.0, spire_h=4.8, width=1.2, role_stone="limestone", role_trim="carving")
                for y_lo, y_hi in ((24.0, 29.5), (29.2, 34.8)):
                    pts_f = [
                        (x_mid + t * (x + sx * 0.35 - x_mid), y_lo + t * (y_hi - y_lo) + 1.0 * sin(pi * t), z)
                        for t in np.linspace(0.0, 1.0, 7)
                    ]
                    yield from rib_chain(pts_f, 0.44, 0.56, "buttress", ref_normal=(0, 0, 1))
                # Outer flyer bridging outer pier (24 m) -> inner pier (27 m)
                pts_fo = [
                    (x_out + sx * 0.3 + t * (x_mid - (x_out + sx * 0.3)), 23.0 + t * 4.5 + 0.85 * sin(pi * t), z)
                    for t in np.linspace(0.0, 1.0, 6)
                ]
                yield from rib_chain(pts_fo, 0.42, 0.52, "buttress", ref_normal=(0, 0, 1))
            else:
                # Inner Aisle Clustered Pier (`x = -12.0, +8.0`, rising to `Y_AISLE_V = 22.0 m`)!
                yield from clustered_pier(
                    x, z, Y_FLOOR + 0.14, Y_AISLE_V,
                    r_core=0.72, n_shafts=6, r_shaft=0.16,
                    role_stone="limestone", role_shaft="travertine", role_cap="carving",
                )

    # 4 Vaulted Bays across ALL 5 AISLES + Flat Terraced Castilian Parapet Roofs + Stained Glass Clerestory!
    for ib in range(len(HALL_ZS) - 1):
        za, zb = HALL_ZS[ib], HALL_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Central High Nave Vault (`x = -6.5..+2.5, y = 26.5..35.5 m`) with extra golden star-vault liernes!
        yield from quadripartite_vault(
            AISLE_XS[2], AISLE_XS[3], za, zb, Y_NAVE_SPR, Y_NAVE_CR,
            role_rib="carving", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.28, rib_h=0.34, web_t=0.22,
            include_transverse=(ib == 0, True), include_ridge=True,
        )
        # Flat Castilian Terraced Stone Roof Deck over the High Nave (`y = 35.8..36.6 m`) + Pierced Gothic Parapet!
        yield "travertine", block(AISLE_XS[2] - 0.4, AISLE_XS[3] + 0.4, Y_ROOF - 0.55, Y_ROOF, za, zb)
        for nx in (AISLE_XS[2], AISLE_XS[3]):
            yield "carving", block(nx - 0.25, nx + 0.25, Y_ROOF, Y_ROOF + 1.35, za, zb)
            # High Nave Stained-Glass Clerestory (`y = 25.0..34.8 m`)!
            yield from gothic_lancet_window(
                nx, 25.2, zm, zb - za - 0.9, 9.6, n_lancets=3, depth=0.38, axis="x", n_transoms=2,
                role_tracery="carving", glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )
            yield "limestone", block(nx - 0.35, nx + 0.35, 34.6, Y_ROOF, za, zb)
        # All 4 Side Aisles (Outer Left, Inner Left, Inner Right, Outer Right) Vaulted & Flat-Roofed!
        for ia in (0, 1, 3, 4):
            xa, xb = AISLE_XS[ia], AISLE_XS[ia + 1]
            y_v0 = 16.5 if ia in (0, 4) else 19.2
            y_v1 = 21.8 if ia in (0, 4) else 24.4
            yield from quadripartite_vault(
                xa, xb, za, zb, y_v0, y_v1,
                role_rib="carving", role_web="vault", role_boss="gold",
                n_seg=5, n_courses=3, rib_w=0.22, rib_h=0.26, web_t=0.18,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            yield "travertine", block(xa, xb, y_v1 + 0.15, y_v1 + 0.65, za, zb)
        # Outer Side Chapel Walls (`x = -18.0` and `x = +14.0`) with stained-glass Gothic lancets
        for ox in (AISLE_XS[0], AISLE_XS[5]):
            yield "limestone", block(ox - 0.45, ox + 0.45, Y_FLOOR, 4.5, za + 0.5, zb - 0.5)
            yield from gothic_lancet_window(
                ox, 4.5, zm, zb - za - 1.2, 14.5, n_lancets=3, depth=0.42, axis="x", n_transoms=3,
                role_tracery="carving", glass_roles=("glass_gold", "glass_red", "glass_blue"),
            )
            yield "limestone", block(ox - 0.45, ox + 0.45, 19.0, 22.8, za, zb)

    # Solid West & East Hall End Walls with Great Rose Windows & Triple Portals (`z = -18.0` and `z = +6.0`)!
    for fz in (HALL_ZS[0], HALL_ZS[-1]):
        yield "limestone", block(AISLE_XS[0], AISLE_XS[5], Y_FLOOR, 22.5, fz - 0.45, fz + 0.45)
        yield "limestone", block(AISLE_XS[2] - 0.4, AISLE_XS[3] + 0.4, 22.5, Y_ROOF + 0.4, fz - 0.45, fz + 0.45)
        yield from gothic_lancet_window(HC_X, 23.5, fz, 7.2, 11.2, n_lancets=4, depth=0.45, axis="z", n_transoms=2, role_tracery="carving", glass_roles=("glass_red", "glass_gold", "glass_blue"))
        if fz == HALL_ZS[0]:
            for px in (-10.0, HC_X, 6.0):
                yield "oak", block(px - 1.8, px + 1.8, Y_FLOOR, 8.8, fz - 0.58, fz + 0.25)

    # WORLD'S LARGEST GILDED ALTARPIECE: SEVILLE'S 20 m-TALL `RETABLO MAYOR` (`x = -6.0..+2.0, z = +2.5..+4.2, y = 1.0..21.5 m`)!
    # 5 towering architectural tiers of carved gilded wood niches, pinnacled canopy & gleaming gilt choir grilles (`rejas`)!
    yield "gold", block(HC_X - 4.0, HC_X + 4.0, Y_FLOOR + 0.14, 20.8, 3.0, 4.1)
    for row in range(5):
        yr = 2.6 + row * 3.6
        yield "carving", block(HC_X - 4.2, HC_X + 4.2, yr - 0.18, yr + 0.18, 2.75, 4.15)
        for col in range(7):
            xc = HC_X - 3.6 + col * 1.2
            yield "gold", cylinder(0.11, yr, yr + 3.4, xc, 2.82, sections=6)
    # Crowned with 7 golden canopy spirelets rising to y = 23.6 m!
    for col in range(7):
        xc = HC_X - 3.6 + col * 1.2
        yield "gold", frustum(0.45, 0.05, 20.7, 23.8, xc, 3.2, sections=6)
    # Towering Gilt Bronze Choir Screen Grille (`Reja Mayor`) standing across the nave sanctuary!
    for kr in range(11):
        xr = HC_X - 4.0 + kr * 0.8
        yield "bronze", cylinder(0.08, Y_FLOOR + 0.14, 11.2, xr, -4.5, sections=6)
    yield "gold", block(HC_X - 4.2, HC_X + 4.2, 10.8, 11.5, -4.68, -4.32)


def _patio_de_los_naranjos():
    """Moorish Almohad Courtyard of the Oranges (`Patio de los Naranjos`, z = +6.5..+26.0) with horseshoe arcades, orange trees & fountain!"""
    z0, z1 = 6.5, 25.5
    x0, x1 = -16.5, 13.8
    # Sunlit cobblestone courtyard pavement
    yield "travertine", block(x0, x1, Y_FLOOR, Y_FLOOR + 0.12, z0, z1)
    # Outer Almohad stepped-crenellation courtyard enclosure walls (`y = 0.8..9.6 m`) on West (-16.5) & North (+25.5)!
    yield "terracotta", block(x0 - 0.8, x0 + 0.2, Y_FLOOR, 9.2, z0, z1 + 0.6)
    yield "terracotta", block(x0 - 0.6, x1 + 0.6, Y_FLOOR, 9.2, z1 - 0.2, z1 + 0.8)
    # Moorish stepped merlon battlements marching along the outer courtyard wall!
    for km in range(16):
        xm = x0 + 0.5 + km * 1.9
        yield "travertine", block(xm - 0.45, xm + 0.45, 9.2, 10.35, z1 - 0.1, z1 + 0.7)
    for km in range(10):
        zm = z0 + 0.8 + km * 1.9
        yield "travertine", block(x0 - 0.7, x0 + 0.1, 9.2, 10.35, zm - 0.45, zm + 0.45)
    # Interior Horseshoe-Arched Moorish Cloister Arcade wrapping the North & West sides (`3.4 m` deep covered walk)!
    for k in range(8):
        xa = x0 + 3.4 + k * 3.3
        if xa < x1 - 1.5:
            yield "travertine", block(xa - 0.38, xa + 0.38, Y_FLOOR + 0.12, 7.6, z1 - 3.6, z1 - 2.9)
    yield "terracotta", block(x0 + 3.0, x1, 7.4, 8.8, z1 - 3.7, z1 + 0.2)
    # Central Octagonal Marble Visigothic-Almohad Ablution Fountain (`Fuente del Patio`) with shimmering blue water!
    fx, fz = -1.5, 15.8
    yield "marble_white", frustum(2.8, 2.95, Y_FLOOR + 0.12, Y_FLOOR + 1.15, fx, fz, sections=8)
    yield "water", frustum(2.45, 2.45, Y_FLOOR + 0.95, Y_FLOOR + 1.10, fx, fz, sections=8)
    yield "marble_white", frustum(0.45, 1.15, Y_FLOOR + 1.0, Y_FLOOR + 2.6, fx, fz, sections=8)
    # 12 Symmetrical Andalusian Bitter-Orange Trees (`Naranjos`) planted in irrigation channels across the Patio!
    for tx in (-10.5, -6.5, 3.5, 7.5):
        for tz in (10.8, 15.8, 20.6):
            yield "oak", cylinder(0.24, Y_FLOOR + 0.12, Y_FLOOR + 2.4, tx, tz, sections=6)
            yield "foliage", frustum(1.42, 1.15, Y_FLOOR + 2.2, Y_FLOOR + 3.7, tx, tz, sections=8)
            yield "foliage", frustum(1.18, 0.32, Y_FLOOR + 3.65, Y_FLOOR + 4.7, tx, tz, sections=8)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Seville Cathedral & La Giralda."""
    yield from _la_giralda_tower()
    yield from _five_aisled_gothic_hall_and_retablo()
    yield from _patio_de_los_naranjos()
