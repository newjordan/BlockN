"""Speyer Imperial Cathedral / Kaiserdom (1030-1061) — Four-Tower Rhenish Romanesque Basilica, Dwarf Gallery & Imperial Crypt.

Largest surviving Romanesque cathedral in the world and burial church of the Salian Holy Roman Emperors:
  - **Iconic Four-Tower, Two-Dome Silhouette**: twin soaring `71 m` East Choir
    towers and twin `66 m` Westwerk towers with Rhenish diamond-helm copper
    spires framing TWO octagonal crossing cupolas!
  - **Continuous Rhenish Dwarf-Arcade Gallery (`Zwerggalerie`)**: Speyer's
    signature open miniature colonnade marching uninterrupted beneath the roof
    eaves around the East Apse, Transepts, Nave clerestory, and Westwerk.
  - **Vast Columned Imperial Crypt (`Kaisergruft`)**: subterranean hall beneath
    the raised East Choir & Crossing, supported by stout Romanesque cushion-
    capital columns carrying groin vaults and eight Imperial limestone sarcophagi!
  - **Colossal Blind-Arcaded Nave**: alternating compound piers with giant
    attached half-columns soaring continuously from floor to groin-vault springers,
    round-arched clerestory windows, and semicircular East Apse.
"""
from math import cos, pi, sin, tau
import numpy as np

from .neon_cathedral_craft import (
    block,
    cylinder,
    frustum,
    hexa,
    quadripartite_vault,
    rib_chain,
    rot_y,
    strut,
)

# Primary coordinates (metres, Y-up; Westwerk at z = -22, 5-bay Nave z = -18..+12, East Crossing at z = +18, East Apse z > +24)
Y_CRYPT_F = 0.6     # Imperial Crypt floor level
Y_FLOOR = 4.6       # Main Nave floor (4.0 m above crypt floor — raised East Choir sits at y = 6.2 m!)
Y_CHOIR_F = 6.2     # Raised East Choir platform above the Imperial Crypt!
HALF_N = 6.4        # 12.8 m clear Romanesque nave span
AISLE_X = 12.6      # Outer aisle wall
BAY_ZS = (-18.0, -12.0, -6.0, 0.0, 6.0, 12.0)
Z_WEST = -22.0
Z_EAST = 18.0
Y_ARCADE = 14.5
Y_VAULT_SPR = 22.8
Y_VAULT_CR = 31.6
Y_EAVE = 32.8
Y_RIDGE = 41.2


def _round_arch_3d(a0, a1, y_spr, fixed_coord, n=9, axis="z"):
    """True semicircular Romanesque arch polyline along axis='z' (fixed x) or axis='x' (fixed z)."""
    mid = 0.5 * (a0 + a1)
    r = 0.5 * abs(a1 - a0)
    pts = []
    for k in range(n + 1):
        ang = pi * k / n
        u = -r * cos(ang)
        dy = r * sin(ang)
        pts.append((fixed_coord, y_spr + dy, mid + u) if axis == "z" else (mid + u, y_spr + dy, fixed_coord))
    return pts


def _rhenish_tower(cx, cz, y0, y_top, spire_h, hw=3.15):
    """Slender Rhenish Romanesque bell tower with Lombard frieze bands, paired bifora arches & copper diamond-helm spire!"""
    # Warm red-sandstone & cream banded tower shaft in 5 Romanesque tiers
    n_tiers = 5
    th = (y_top - y0) / n_tiers
    for it in range(n_tiers):
        yt0 = y0 + it * th
        yt1 = yt0 + th
        w = hw * (1.0 - 0.04 * it)
        role_m = "marble_pink" if it % 2 == 0 else "travertine"
        yield role_m, block(cx - w, cx + w, yt0, yt1, cz - w, cz + w)
        # Projecting Lombard pilaster strips & horizontal cornice band at each stage!
        yield "brick_header", block(cx - w - 0.25, cx + w + 0.25, yt1 - 0.55, yt1 + 0.15, cz - w - 0.25, cz + w + 0.25)
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                yield "brick_header", block(cx + sx * w - 0.28, cx + sx * w + 0.28, yt0, yt1, cz + sz * w - 0.28, cz + sz * w + 0.28)
        # Paired Romanesque round-arched bifora belfry openings in upper 3 stages!
        if it >= 2:
            for face in range(4):
                def _bif():
                    for off in (-0.95, 0.95):
                        yield "slate", block(off - 0.44, off + 0.44, yt0 + 1.8, yt1 - 1.5, w - 0.05, w + 0.16)
                        yield "travertine", cylinder(0.11, yt0 + 1.8, yt1 - 2.0, off, w + 0.18, sections=6)
                for role, m in rot_y(_bif(), face * 0.5 * pi):
                    m.vertices[:, 0] += cx
                    m.vertices[:, 2] += cz
                    yield role, m
    # Four Rhenish Triangular Gables crowning the tower top + Steep Copper Diamond-Helm Spire (`Rautendach`)!
    w_top = hw * 0.84
    for face in range(4):
        def _gable():
            for k in range(4):
                t0, t1 = k / 4.0, (k + 1) / 4.0
                gw = w_top * (1.0 - t0)
                if gw > 0.2:
                    yield "brick_header", block(-gw, gw, y_top + t0 * 3.4, y_top + t1 * 3.4 + 0.1, w_top - 0.25, w_top + 0.18)
        for role, m in rot_y(_gable(), face * 0.5 * pi):
            m.vertices[:, 0] += cx
            m.vertices[:, 2] += cz
            yield role, m
    yield "copper", frustum(w_top * 1.24, 0.12, y_top + 0.4, y_top + spire_h, cx, cz, sections=4, phase=pi / 4.0)
    # Gilt Imperial orb & cross finial
    yield "gold", frustum(0.32, 0.32, y_top + spire_h - 0.2, y_top + spire_h + 0.5, cx, cz, sections=8)
    yield "gold", cylinder(0.09, y_top + spire_h + 0.4, y_top + spire_h + 2.4, cx, cz, sections=6)
    yield "gold", block(cx - 0.75, cx + 0.75, y_top + spire_h + 1.55, y_top + spire_h + 1.82, cz - 0.10, cz + 0.10)


def _octagonal_crossing_dome(cx, cz, y_base, r_oct=5.6, h_drum=9.5, h_roof=6.8):
    """Rhenish octagonal crossing cupola with continuous Dwarf-Arcade Gallery (`Zwerggalerie`) & copper pyramid dome!"""
    # Octagonal sandstone drum base & main drum wall
    yield "marble_pink", frustum(r_oct + 0.4, r_oct + 0.2, y_base, y_base + h_drum - 2.2, cx, cz, sections=8, phase=pi / 8.0)
    # Recessed dark dwarf-gallery shadow band + 24 miniature colonnettes ringing the entire octagonal cupola!
    y_gal0 = y_base + h_drum - 2.2
    y_gal1 = y_base + h_drum
    yield "slate", frustum(r_oct - 0.45, r_oct - 0.45, y_gal0, y_gal1, cx, cz, sections=8, phase=pi / 8.0)
    for k in range(24):
        a = k * tau / 24.0
        yield "travertine", cylinder(0.14, y_gal0, y_gal1, cx + (r_oct + 0.05) * cos(a), cz + (r_oct + 0.05) * sin(a), sections=6)
    # Projecting cornice ring + octagonal copper cupola roof + gilt Imperial orb & cross!
    yield "brick_header", frustum(r_oct + 0.45, r_oct + 0.55, y_gal1 - 0.2, y_gal1 + 0.45, cx, cz, sections=8, phase=pi / 8.0)
    yield "copper", frustum(r_oct + 0.45, 0.28, y_gal1 + 0.4, y_gal1 + h_roof, cx, cz, sections=8, phase=pi / 8.0)
    yield "gold", frustum(0.45, 0.45, y_gal1 + h_roof - 0.1, y_gal1 + h_roof + 0.65, cx, cz, sections=8)
    yield "gold", cylinder(0.11, y_gal1 + h_roof + 0.5, y_gal1 + h_roof + 2.8, cx, cz, sections=6)
    yield "gold", block(cx - 0.85, cx + 0.85, y_gal1 + h_roof + 1.8, y_gal1 + h_roof + 2.08, cz - 0.12, cz + 0.12)


def _imperial_crypt_and_nave():
    """Subterranean Salian Imperial Crypt (`Kaisergruft`) beneath East Choir + monumental 5-bay blind-arcaded Nave!"""
    # Deep terraced Rhine-bank foundation slab
    yield "plinth", block(-21.0, 21.0, 0.0, Y_CRYPT_F, -29.0, 34.0)
    # Raised main nave floor podium (z = -27..+12) stepping up cleanly over the East Imperial Crypt!
    yield "plinth", block(-AISLE_X - 1.5, AISLE_X + 1.5, Y_CRYPT_F, Y_FLOOR, -27.0, 12.2)

    # Checkered red-sandstone & travertine Nave Floor
    for ix in range(12):
        for iz in range(14):
            role = "floor_light" if (ix + iz) % 2 == 0 else "floor_dark"
            yield role, block(-12.0 + ix * 2.0, -10.0 + ix * 2.0, Y_FLOOR, Y_FLOOR + 0.14, -18.0 + iz * 2.15, -15.85 + iz * 2.15)

    # 1. SUBTERRANEAN SALIAN IMPERIAL CRYPT (`Kaisergruft`, y = 0.6..6.2 m, z = 12.0..28.0, |x| <= 16.5)!
    # Outer retaining walls of the raised East Choir & Transept Crypt
    yield "brick_header", block(-17.5, 17.5, Y_CRYPT_F, Y_CRYPT_F + 0.16, 12.0, 27.0)
    # 5x4 grid of stout Romanesque cushion-capital crypt columns carrying low groin vaults!
    crypt_xs = (-12.0, -6.4, -2.2, 2.2, 6.4, 12.0)
    crypt_zs = (13.2, 17.6, 22.0, 26.2)
    for cx_c in crypt_xs:
        for cz_c in crypt_zs:
            if abs(cx_c) > 7.0 and cz_c > 23.0:
                continue
            yield "marble_pink", cylinder(0.46, Y_CRYPT_F + 0.14, Y_CHOIR_F - 1.25, cx_c, cz_c, sections=10)
            # Bold Romanesque cushion capital & square abacus
            yield "travertine", frustum(0.46, 0.72, Y_CHOIR_F - 1.30, Y_CHOIR_F - 0.72, cx_c, cz_c, sections=8)
            yield "brick_header", block(cx_c - 0.68, cx_c + 0.68, Y_CHOIR_F - 0.75, Y_CHOIR_F - 0.45, cz_c - 0.68, cz_c + 0.68)
    # Crypt groin vault ribs & choir platform deck slab above (`y = 5.75..6.20`)
    for ix in range(len(crypt_xs) - 1):
        for iz in range(len(crypt_zs) - 1):
            x0, x1 = crypt_xs[ix], crypt_xs[ix + 1]
            z0, z1 = crypt_zs[iz], crypt_zs[iz + 1]
            if max(abs(x0), abs(x1)) > 7.0 and z1 > 23.0:
                continue
            yield from quadripartite_vault(
                x0, x1, z0, z1, Y_CHOIR_F - 1.2, Y_CHOIR_F - 0.25,
                role_rib="brick_header", role_web="vault", role_boss="travertine",
                n_seg=4, n_courses=2, rib_w=0.16, rib_h=0.20, web_t=0.14,
                include_transverse=(True, True), include_ridge=False,
            )
    # Raised Choir Sanctuary Platform Deck & Monumental Flight of Imperial Steps rising from Nave (4.6) -> Choir (6.2)!
    yield "travertine", block(-17.2, 17.2, Y_CHOIR_F - 0.22, Y_CHOIR_F, 12.0, 24.0)
    for ks in range(6):
        y_st = Y_FLOOR + (ks + 1) * (Y_CHOIR_F - Y_FLOOR) / 6.0
        yield "travertine", block(-5.2, 5.2, Y_FLOOR, y_st, 10.0 + ks * 0.35, 12.2)
    # 8 Salian & Hohenstaufen Imperial Limestone Sarcophagi arranged in two rows inside the Imperial Crypt!
    for s_row in (-1.0, 1.0):
        for kt in range(4):
            xt = -4.2 + kt * 2.8
            zt = 15.4 + (0.0 if s_row < 0 else 4.4)
            yield "travertine", block(xt - 0.48, xt + 0.48, Y_CRYPT_F + 0.16, Y_CRYPT_F + 1.15, zt - 1.05, zt + 1.05)
            yield "gold", block(xt - 0.38, xt + 0.38, Y_CRYPT_F + 1.14, Y_CRYPT_F + 1.28, zt - 0.92, zt + 0.92)

    # 2. MONUMENTAL 5-BAY ROMANESQUE NAVE WITH GIANT BLIND WALL ARCADES & CONTINUOUS DWARF GALLERY!
    for k, z in enumerate(BAY_ZS):
        is_major = (k % 2 == 0)
        for sx in (-1.0, 1.0):
            # Massive square Romanesque pier + Speyer's famous GIANT HALF-COLUMN rising all 23 m to the vault springer!
            yield "marble_pink", block(sx * HALF_N - 0.95, sx * HALF_N + 0.95, Y_FLOOR + 0.14, Y_ARCADE, z - 0.95, z + 0.95)
            yield "brick_header", block(sx * HALF_N - 1.12, sx * HALF_N + 1.12, Y_ARCADE - 0.55, Y_ARCADE + 0.05, z - 1.12, z + 1.12)
            # Giant attached half-column shaft soaring uninterrupted up the nave face (`x = sx*(HALF_N - 0.95)`)!
            r_col = 0.52 if is_major else 0.36
            yield "travertine", cylinder(r_col, Y_FLOOR + 0.4, Y_VAULT_SPR, sx * (HALF_N - 0.92), z, sections=10)
            yield "brick_header", frustum(r_col, r_col * 1.45, Y_VAULT_SPR - 0.7, Y_VAULT_SPR + 0.1, sx * (HALF_N - 0.92), z, sections=8)
            # Outer aisle pilaster strip (Lombard *Lesene*)
            yield "brick_header", block(sx * (AISLE_X + 0.1) - 0.45, sx * (AISLE_X + 0.1) + 0.45, Y_FLOOR, 17.5, z - 0.55, z + 0.55)

    for ib in range(len(BAY_ZS) - 1):
        za, zb = BAY_ZS[ib], BAY_ZS[ib + 1]
        zm = 0.5 * (za + zb)
        # Monumental Romanesque Nave Groin Vaults with broad flat transverse arches!
        yield from quadripartite_vault(
            -HALF_N, HALF_N, za, zb, Y_VAULT_SPR, Y_VAULT_CR,
            role_rib="brick_header", role_web="vault", role_boss="gold",
            n_seg=7, n_courses=4, rib_w=0.45, rib_h=0.52, web_t=0.26,
            include_transverse=(ib == 0, True), include_ridge=False,
        )
        for sx in (-1.0, 1.0):
            # Heavy Semicircular Ground Arcade Arch (alternating pink & travertine voussoirs)
            pts_a = _round_arch_3d(za, zb, Y_ARCADE, sx * HALF_N, n=10, axis="z")
            for j in range(10):
                yield from strut(pts_a[j], pts_a[j + 1], 0.95, 1.05, "brick_header" if j % 2 == 0 else "travertine", ref_normal=(1, 0, 0))
            # Giant Blind Wall Arch framing the Romanesque Clerestory window (Speyer's revolutionary giant order!)
            yield "marble_pink", block(sx * HALF_N - 0.55, sx * HALF_N + 0.55, Y_ARCADE + 2.8, 22.8, za + 0.6, zb - 0.6)
            pts_bl = _round_arch_3d(za + 0.3, zb - 0.3, 22.8, sx * (HALF_N - 0.45), n=10, axis="z")
            yield from rib_chain(pts_bl, 0.42, 0.55, "travertine", ref_normal=(1, 0, 0))
            # Round-arched Clerestory Window (y = 23.0..28.8)
            yield "marble_pink", block(sx * HALF_N - 0.55, sx * HALF_N + 0.55, 22.8, 30.2, za + 0.4, zm - 1.35)
            yield "marble_pink", block(sx * HALF_N - 0.55, sx * HALF_N + 0.55, 22.8, 30.2, zm + 1.35, zb - 0.4)
            yield "marble_pink", block(sx * HALF_N - 0.55, sx * HALF_N + 0.55, 28.4, 30.2, zm - 1.4, zm + 1.4)
            yield "glass_gold" if ib % 2 == 0 else "glass_blue", block(sx * HALF_N - 0.14, sx * HALF_N + 0.14, 23.2, 28.4, zm - 1.32, zm + 1.32)
            # CONTINUOUS RHENISH DWARF-ARCADE GALLERY (`Zwerggalerie`) right under the nave eaves (y = 30.2..32.6)!
            yield "slate", block(sx * HALF_N - 0.45, sx * HALF_N + 0.35, 30.2, 32.5, za, zb)
            for kc in range(5):
                zc = za + (kc + 0.5) * (zb - za) / 5.0
                yield "travertine", cylinder(0.14, 30.2, 32.5, sx * (HALF_N + 0.52), zc, sections=6)
            yield "brick_header", block(sx * HALF_N - 0.55, sx * HALF_N + 0.72, 32.4, Y_EAVE + 0.2, za, zb)
            # Side Aisle Groin Vault, Thick Romanesque Outer Wall & Round-Arched Window
            xa_a, xb_a = sorted((sx * HALF_N, sx * AISLE_X))
            yield from quadripartite_vault(
                xa_a, xb_a, za, zb, 11.8, 15.8,
                role_rib="brick_header", role_web="vault", role_boss="travertine",
                n_seg=4, n_courses=3, rib_w=0.28, rib_h=0.32, web_t=0.20,
                include_transverse=(ib == 0, True), include_ridge=False,
            )
            ox = sx * AISLE_X
            yield "marble_pink", block(ox - 0.55, ox + 0.55, Y_FLOOR, 7.6, za + 0.4, zb - 0.4)
            yield "marble_pink", block(ox - 0.55, ox + 0.55, 7.6, 17.5, za + 0.4, zm - 1.25)
            yield "marble_pink", block(ox - 0.55, ox + 0.55, 7.6, 17.5, zm + 1.25, zb - 0.4)
            yield "marble_pink", block(ox - 0.55, ox + 0.55, 14.2, 17.5, zm - 1.3, zm + 1.3)
            yield "glass_red" if ib % 2 == 0 else "glass_gold", block(ox - 0.15, ox + 0.15, 7.8, 14.2, zm - 1.22, zm + 1.22)
            # Sloped copper aisle roof & pitched copper nave roof!
            yield "copper", hexa(
                (sx * (HALF_N + 0.5), 21.8, za), (sx * (AISLE_X + 0.7), 17.2, za),
                (sx * (HALF_N + 0.5), 22.1, za), (sx * (AISLE_X + 0.7), 17.5, za),
                (sx * (HALF_N + 0.5), 21.8, zb), (sx * (AISLE_X + 0.7), 17.2, zb),
                (sx * (HALF_N + 0.5), 22.1, zb), (sx * (AISLE_X + 0.7), 17.5, zb),
            )
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                xa, xb = sx * (HALF_N + 0.8) * (1.0 - t0), sx * (HALF_N + 0.8) * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "copper", hexa(
                    (xa, ya, za), (xb, yb, za),
                    (xa, ya + 0.28, za), (xb, yb + 0.28, za),
                    (xa, ya, zb), (xb, yb, zb),
                    (xa, ya + 0.28, zb), (xb, yb + 0.28, zb),
                )
        yield "timber", block(-HALF_N, HALF_N, Y_EAVE + 0.3, Y_EAVE + 0.65, zm - 0.18, zm + 0.18)


def _east_choir_transepts_westwerk_and_four_towers():
    """East Crossing Cupola, Semicircular Apse with Dwarf Gallery, Twin 71 m East Towers, Westwerk & Twin 66 m West Towers!"""
    # 1. EAST TRANSEPTS (|x| = 6.4..17.5, z = 12.0..24.0) + EAST CROSSING OCTAGONAL CUPOLA + TWIN 71 m EAST TOWERS!
    ze = Z_EAST
    for sx in (-1.0, 1.0):
        x0, x1 = sorted((sx * HALF_N, sx * 17.5))
        # Transept walls rising solidly from crypt ground (0.6 m) to Y_EAVE!
        yield "marble_pink", block(x0, x1, Y_CRYPT_F, Y_EAVE - 2.6, ze - 6.0, ze - 4.8)
        yield "marble_pink", block(x0, x1, Y_CRYPT_F, Y_EAVE - 2.6, ze + 4.8, ze + 6.0)
        tx_end = sx * 17.5
        yield "marble_pink", block(tx_end - 0.65, tx_end + 0.65, Y_CRYPT_F, Y_EAVE - 2.6, ze - 6.0, ze + 6.0)
        # Transept Dwarf Gallery band wrapping all 3 faces!
        yield "slate", block(x0, x1, Y_EAVE - 2.6, Y_EAVE - 0.2, ze - 5.9, ze + 5.9)
        yield "brick_header", block(x0, x1, Y_EAVE - 0.3, Y_EAVE + 0.25, ze - 6.2, ze + 6.2)
        for kz in range(7):
            zc = ze - 5.1 + kz * 1.7
            yield "travertine", cylinder(0.14, Y_EAVE - 2.6, Y_EAVE - 0.2, tx_end + sx * 0.55, zc, sections=6)
        # Round-arched transept windows & triangular gable + copper transept roof
        for wz in (ze - 2.2, ze + 2.2):
            yield "glass_blue", block(tx_end - 0.72, tx_end + 0.72, 11.5, 22.0, wz - 1.05, wz + 1.05)
        for k in range(5):
            t0, t1 = k / 5.0, (k + 1) / 5.0
            hw = 6.0 * (1.0 - t0)
            if hw > 0.35:
                yield "marble_pink", block(tx_end - 0.6, tx_end + 0.6, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.15, ze - hw, ze + hw)
        for sz in (-1.0, 1.0):
            for jc in range(4):
                t0, t1 = jc / 4.0, (jc + 1) / 4.0
                za, zb = ze + sz * 6.3 * (1.0 - t0), ze + sz * 6.3 * (1.0 - t1)
                ya, yb = Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE)
                yield "copper", hexa(
                    (x0, ya, za), (x0, yb, zb), (x0, ya + 0.28, za), (x0, yb + 0.28, zb),
                    (x1, ya, za), (x1, yb, zb), (x1, ya + 0.28, za), (x1, yb + 0.28, zb),
                )
        # TWIN 71 m EAST CHOIR TOWERS tucked into the angles between East Transepts & Apse (`x = ±9.6, z = 25.5`)!
        yield from _rhenish_tower(sx * 9.6, 25.5, Y_CRYPT_F, 56.0, spire_h=15.0, hw=3.1)

    # Solid East Crossing drum base & Octagonal Crossing Cupola (`y = 32..51 m`)!
    yield "marble_pink", block(-HALF_N, HALF_N, Y_VAULT_SPR, Y_EAVE, ze - 6.0, ze - 4.8)
    yield "marble_pink", block(-HALF_N, HALF_N, Y_VAULT_SPR, Y_EAVE, ze + 4.8, ze + 6.0)
    yield from _octagonal_crossing_dome(0.0, ze, Y_EAVE - 0.2, r_oct=5.8, h_drum=10.5, h_roof=7.2)

    # SEMICIRCULAR EAST APSE (`z = 24.0..30.6`) with Continuous Dwarf-Arcade Gallery (`Zwerggalerie`) & Conical Copper Roof!
    n_ap = 10
    r_ap = HALF_N
    z_ap = 24.0
    for k in range(n_ap):
        a0, a1 = k * pi / n_ap, (k + 1) * pi / n_ap
        am = 0.5 * (a0 + a1)
        x0, z0 = r_ap * cos(a0), z_ap + r_ap * sin(a0)
        x1, z1 = r_ap * cos(a1), z_ap + r_ap * sin(a1)
        # Thick curved Romanesque apse masonry wall rising from crypt to dwarf gallery
        yield "marble_pink", hexa(
            (x0 * 0.86, Y_CRYPT_F, z_ap + (z0 - z_ap) * 0.86), (x1 * 0.86, Y_CRYPT_F, z_ap + (z1 - z_ap) * 0.86),
            (x0, Y_CRYPT_F, z0), (x1, Y_CRYPT_F, z1),
            (x0 * 0.86, 28.4, z_ap + (z0 - z_ap) * 0.86), (x1 * 0.86, 28.4, z_ap + (z1 - z_ap) * 0.86),
            (x0, 28.4, z0), (x1, 28.4, z1),
        )
        # Apse Dwarf Gallery dark shadow core + 20 curved miniature colonnettes wrapping the semicircle!
        yield "slate", hexa(
            (x0 * 0.84, 28.4, z_ap + (z0 - z_ap) * 0.84), (x1 * 0.84, 28.4, z_ap + (z1 - z_ap) * 0.84),
            (x0 * 0.94, 28.4, z_ap + (z0 - z_ap) * 0.94), (x1 * 0.94, 28.4, z_ap + (z1 - z_ap) * 0.94),
            (x0 * 0.84, 30.8, z_ap + (z0 - z_ap) * 0.84), (x1 * 0.84, 30.8, z_ap + (z1 - z_ap) * 0.84),
            (x0 * 0.94, 30.8, z_ap + (z0 - z_ap) * 0.94), (x1 * 0.94, 30.8, z_ap + (z1 - z_ap) * 0.94),
        )
        yield "travertine", cylinder(0.14, 28.4, 30.8, (r_ap + 0.05) * cos(am), z_ap + (r_ap + 0.05) * sin(am), sections=6)
        # Tall round-arched Romanesque apse windows glowing around the curved apse wall
        if k % 2 == 1:
            wx, wz = (r_ap + 0.06) * cos(am), z_ap + (r_ap + 0.06) * sin(am)
            yield "glass_gold", frustum(0.62, 0.62, 14.5, 23.0, wx, wz, sections=6)
        # Conical copper apse roof
        yield "copper", hexa(
            ((r_ap + 0.4) * cos(a0), 30.8, z_ap + (r_ap + 0.4) * sin(a0)),
            ((r_ap + 0.4) * cos(a1), 30.8, z_ap + (r_ap + 0.4) * sin(a1)),
            ((r_ap + 0.4) * cos(a0), 31.1, z_ap + (r_ap + 0.4) * sin(a0)),
            ((r_ap + 0.4) * cos(a1), 31.1, z_ap + (r_ap + 0.4) * sin(a1)),
            (0.2 * cos(a0), 36.2, z_ap + 0.2 * sin(a0)), (0.2 * cos(a1), 36.2, z_ap + 0.2 * sin(a1)),
            (0.2 * cos(a0), 36.5, z_ap + 0.2 * sin(a0)), (0.2 * cos(a1), 36.5, z_ap + 0.2 * sin(a1)),
        )
    # High Altar Golden Baldachin standing atop the raised East Choir Platform!
    yield "gold", block(-2.2, 2.2, Y_CHOIR_F, Y_CHOIR_F + 1.2, ze - 1.2, ze + 1.2)
    for ax in (-2.0, 2.0):
        for az in (ze - 1.0, ze + 1.0):
            yield "gold", cylinder(0.16, Y_CHOIR_F + 1.1, Y_CHOIR_F + 7.2, ax, az, sections=8)
    yield "gold", frustum(2.9, 0.35, Y_CHOIR_F + 7.0, Y_CHOIR_F + 10.2, 0.0, ze, sections=8)

    # 2. MONUMENTAL WESTWERK (`z = -26.5..-18.0`), WEST OCTAGONAL CUPOLA & TWIN 66 m WEST TOWERS!
    zw = Z_WEST
    yield "marble_pink", block(-AISLE_X, AISLE_X, Y_FLOOR, Y_EAVE - 2.6, zw - 4.4, zw + 4.0)
    # Triple Deeply Arched Romanesque West Porch (`Vorhalle`) portals carved into the red-sandstone Westwerk!
    for px in (-6.8, 0.0, 6.8):
        w_p = 4.2 if px == 0.0 else 3.0
        h_p = 11.2 if px == 0.0 else 9.0
        yield "oak", block(px - 0.5 * w_p, px + 0.5 * w_p, Y_FLOOR, Y_FLOOR + h_p * 0.72, zw - 4.55, zw - 4.15)
        pts_wp = _round_arch_3d(px - 0.5 * w_p - 0.4, px + 0.5 * w_p + 0.4, Y_FLOOR + h_p * 0.65, zw - 4.5, n=8, axis="x")
        yield from rib_chain(pts_wp, 0.52, 0.62, "brick_header", ref_normal=(0, 0, -1))
    # Circular recessed West Oculi window framed in brick-red sandstone
    pts_oc = [(3.4 * cos(i * tau / 20.0), 23.0 + 3.4 * sin(i * tau / 20.0), zw - 4.45) for i in range(20)]
    yield from rib_chain(pts_oc, 0.42, 0.45, "brick_header", closed=True, ref_normal=(0, 0, -1))
    yield "glass_gold", block(-2.6, 2.6, 20.4, 25.6, zw - 4.55, zw - 4.35)
    # Westwerk continuous Dwarf Gallery (`y = 30.2..32.6`)
    yield "slate", block(-AISLE_X - 0.1, AISLE_X + 0.1, 30.2, 32.5, zw - 4.45, zw + 4.05)
    for kx in range(15):
        xc = -11.9 + kx * 1.7
        yield "travertine", cylinder(0.14, 30.2, 32.5, xc, zw - 4.55, sections=6)
    yield "brick_header", block(-AISLE_X - 0.4, AISLE_X + 0.4, 32.4, Y_EAVE + 0.25, zw - 4.7, zw + 4.3)
    # West Gable & West Octagonal Crossing Cupola + Twin 66 m West Bell Towers!
    for k in range(5):
        t0, t1 = k / 5.0, (k + 1) / 5.0
        hw = 7.4 * (1.0 - t0)
        if hw > 0.35:
            yield "marble_pink", block(-hw, hw, Y_EAVE + t0 * (Y_RIDGE - Y_EAVE), Y_EAVE + t1 * (Y_RIDGE - Y_EAVE) + 0.15, zw - 4.5, zw - 3.4)
    yield from _octagonal_crossing_dome(0.0, zw + 0.4, Y_EAVE - 0.2, r_oct=5.2, h_drum=9.0, h_roof=6.4)
    for sx in (-1.0, 1.0):
        yield from _rhenish_tower(sx * 10.6, zw, Y_FLOOR, 52.0, spire_h=14.0, hw=2.95)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Speyer Imperial Cathedral."""
    yield from _imperial_crypt_and_nave()
    yield from _east_choir_transepts_westwerk_and_four_towers()
