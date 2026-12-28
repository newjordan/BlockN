"""Kurashiki Bikan Canal Merchant Kura Storehouse & Arched Bridge (Okayama, Edo Period).

Features the iconic fireproof `dozo-zukuri` Edo merchant storehouse along the
granite-lined Kurashiki canal: diagonal-framed `namako-kabe` charcoal tile and
raised white lime-plaster lower walls, thick white `shikkui` upper plaster with
triple-stepped fireproof clay vault doors (`do-do`) and iron-hinged shutters,
projecting `udatsu` firebreak gable wings, heavy curved-pine `koya-gumi` attic
queen-post trusses, stone `gangi` boat-landing steps, a moored wooden `kawabune`
canal boat, and the humped stone-and-timber `Naka-bashi` canal bridge.
"""
from __future__ import annotations

import math
import numpy as np

from .neon_jp_kigumi import (
    block,
    cylinder_y,
    ensure_outward,
    extrude_xy,
    extrude_zy,
    irimoya_upper_gable,
    solid,
    taper_cylinder_y,
)

# Signature Heavy Fireproof Storehouse Koya-gumi Queen-Post Roof Truss Station
KOYA_TRUSS_STATION = (-2.00, 6.25, 2.60)

Y_QUAY = 1.35
Y_FL2 = 4.05
Y_EAVE = 6.25
X_LO, X_HI = -7.20, 3.20
Z_LO, Z_HI = -0.30, 5.50


def _curved_pine_tie_beam(cx: float, y0: float, cz: float, half_span: float, arch: float, depth: float, thick: float, role: str):
    """Natural cambered red-pine tie-beam (chona-bari / koya-bari) spanning Z across the kura loft."""
    n = 10
    top_pts, bot_pts = [], []
    for i in range(n + 1):
        u = -1.0 + 2.0 * i / n
        z = cz + u * half_span
        camber = arch * (1.0 - u * u)
        top_pts.append((z, y0 + camber + depth))
        bot_pts.append((z, y0 + camber))
    yield role, extrude_zy(top_pts + list(reversed(bot_pts)), cx - thick / 2.0, cx + thick / 2.0)


def _koya_gumi_signature_truss(sx: float, sy: float, sz: float):
    """Explicit interlocking Edo Kura Koya-gumi Heavy Queen-Post Roof Truss at (-2.0, 6.25, 2.60):
    supporting eaves wall-plates (hashira) + cambered pine tie-beam (kanawa_a) + twin stepped
    queen-posts (kanawa_b) + mortised upper collar-beam (ari_o) + locking kusabi wedges +
    central king-post (king) + vertical draw-pin (shachi_sen) + heavy ridge purlin (spine)!
    """
    # 1. Supporting stout wall posts & wall-plate bearings at front & rear walls (z = sz ± 2.80)
    for side in (-1, 1):
        zp = sz + side * 2.80
        yield "hashira", block(sx - 0.16, sx + 0.16, sy - 0.95, sy + 0.04, zp - 0.16, zp + 0.16)
        yield "keta", block(sx - 0.42, sx + 0.42, sy - 0.14, sy + 0.12, zp - 0.18, zp + 0.18)

    # 2. Heavy naturally cambered red-pine tie-beam (chona-bari, role kanawa_a) spanning Z = -2.95..+2.95!
    yield from _curved_pine_tie_beam(sx, sy + 0.06, sz, half_span=2.98, arch=0.34, depth=0.38, thick=0.30, role="kanawa_a")

    # 3. Twin stepped queen-posts (koya-zuka, role kanawa_b) mortised atop the tie-beam at dz = ±1.45!
    for side in (-1, 1):
        zq = sz + side * 1.45
        y_seat = sy + 0.06 + 0.34 * (1.0 - (1.45 / 2.98) ** 2) + 0.34
        yield "kanawa_b", block(sx - 0.12, sx + 0.12, y_seat - 0.06, sy + 1.88, zq - 0.12, zq + 0.12)
        # Tapered kusabi locking wedges tightening each queen-post mortise
        yield "kusabi", block(sx - 0.19, sx + 0.19, sy + 1.54, sy + 1.72, zq - 0.17, zq + 0.17)

    # 4. Upper horizontal collar-beam (koya-nuki / moya-bari, role ari_o) piercing both queen-posts!
    yield "ari_o", block(sx - 0.14, sx + 0.14, sy + 1.50, sy + 1.82, sz - 1.95, sz + 1.95)

    # 5. Central king-post (muna-zuka, role king) rising from the collar-beam center to the ridge purlin!
    yield "king", block(sx - 0.13, sx + 0.13, sy + 1.76, sy + 2.86, sz - 0.13, sz + 0.13)

    # 6. Vertical locking draw-pin (shachi_sen) piercing collar-beam -> king-post -> ridge purlin!
    yield "shachi_sen", block(sx - 0.055, sx + 0.055, sy + 1.42, sy + 3.06, sz - 0.055, sz + 0.055)

    # 7. Heavy ridge purlin segment (munagi, role spine) seated squarely over the king-post!
    yield "spine", block(sx - 1.10, sx + 1.10, sy + 2.82, sy + 3.16, sz - 0.16, sz + 0.16)


def _canal_quay_boat_and_bridge():
    """Kurashiki granite-walled canal, stepped gangi landing, moored kawabune boat, willows & arched bridge."""
    # Canal water surface (-11.5 .. +11.5, z = -9.5 .. -2.65)
    yield "water", block(-11.5, 11.5, -0.30, 0.08, -9.6, -2.65)
    # Stone canal embankment walls along north bank (z = -2.65) and south bank (z = -8.65)
    for ix in range(-11, 12):
        # Leave recess at x = -4.5 .. -1.5 on north bank for stepped granite gangi boat-landing!
        if not (-4.5 <= ix < -1.5):
            yield "ishi", block(ix - 0.48, ix + 0.48, -0.25, Y_QUAY - 0.16, -2.95, -2.55)
        yield "ishi", block(ix - 0.48, ix + 0.48, -0.25, Y_QUAY - 0.16, -8.95, -8.55)
    # Granite coping stones & paved stone quayside promenade
    yield "sangi", block(-11.5, -4.5, Y_QUAY - 0.18, Y_QUAY, -3.02, -2.50)
    yield "sangi", block(-1.5, 11.5, Y_QUAY - 0.18, Y_QUAY, -3.02, -2.50)
    yield "sangi", block(-11.5, 11.5, Y_QUAY - 0.18, Y_QUAY, -9.02, -8.50)
    # North promenade paving & south bank paving
    for ix in range(-11, 12, 2):
        for iz in (-2, 0, 2, 4, 6):
            yield "flagstone", block(ix - 0.96, ix + 0.96, 0.0, Y_QUAY, iz - 0.96, iz + 0.96)
        yield "flagstone", block(ix - 0.96, ix + 0.96, 0.0, Y_QUAY, -10.4, -8.95)

    # Stepped Granite Gangi Boat-Landing descending cleanly to the canal water (x = -4.5 .. -1.5)!
    for s in range(6):
        sy0 = 0.05 + s * ((Y_QUAY - 0.05) / 6.0)
        sy1 = 0.05 + (s + 1) * ((Y_QUAY - 0.05) / 6.0)
        z0 = -3.35 + s * 0.24
        z1 = -3.35 + (s + 1) * 0.24 + 0.06
        yield "threshold", block(-4.48, -1.52, sy0 - 0.22, sy1, z0, z1)

    # Moored Wooden Flat-Bottomed Canal Punting Boat (Kawabune) floating beside the gangi landing!
    bx, bz = -3.0, -4.55
    yield "board", block(bx - 2.10, bx + 2.10, 0.02, 0.22, bz - 0.62, bz + 0.62)
    # Tapered bow & stern prows
    yield "board", block(bx - 2.85, bx - 2.08, 0.12, 0.42, bz - 0.44, bz + 0.44)
    yield "board", block(bx + 2.08, bx + 2.85, 0.12, 0.42, bz - 0.44, bz + 0.44)
    # Raised gunwale rails & cross thwarts
    for side in (-1, 1):
        yield "hashira", block(bx - 2.15, bx + 2.15, 0.20, 0.50, bz + side * 0.56 - 0.06, bz + side * 0.56 + 0.06)
    for tx in (-1.2, 0.0, 1.2):
        yield "tread", block(bx + tx - 0.16, bx + tx + 0.16, 0.28, 0.38, bz - 0.54, bz + 0.54)
    # Woven bamboo sun-canopy hoops over rear of boat
    yield "approach", block(bx + 0.15, bx + 1.55, 1.05, 1.15, bz - 0.56, bz + 0.56)
    for px in (bx + 0.22, bx + 1.48):
        for side in (-1, 1):
            yield "stilt", block(px - 0.04, px + 0.04, 0.38, 1.08, bz + side * 0.50 - 0.04, bz + side * 0.50 + 0.04)

    # Iconic Humped Stone-and-Timber Arched Canal Bridge (Naka-bashi) spanning the canal at x = +6.80!
    cx_b = 6.80
    hw_b = 1.65
    z_n, z_s = -2.55, -8.65
    z_mid = 0.5 * (z_n + z_s)
    half_l = 0.5 * (z_n - z_s)
    n_seg = 12
    for k in range(n_seg):
        u0 = -1.0 + 2.0 * k / n_seg
        u1 = -1.0 + 2.0 * (k + 1) / n_seg
        um = 0.5 * (u0 + u1)
        za = z_mid + u0 * half_l
        zb = z_mid + u1 * half_l
        arch_y = Y_QUAY + 0.92 * (1.0 - um * um)
        # Twin stone-and-timber arch ribs & planked walkway deck
        yield "sangi", block(cx_b - hw_b, cx_b - hw_b + 0.28, arch_y - 0.38, arch_y, za, zb)
        yield "sangi", block(cx_b + hw_b - 0.28, cx_b + hw_b, arch_y - 0.38, arch_y, za, zb)
        yield "tread", block(cx_b - hw_b + 0.24, cx_b + hw_b - 0.24, arch_y - 0.14, arch_y + 0.06, za + 0.02, zb - 0.02)
        # Arched timber parapet rails & balusters on both sides of the bridge
        for side in (-1, 1):
            rx = cx_b + side * (hw_b - 0.14)
            yield "hashira", block(rx - 0.08, rx + 0.08, arch_y + 0.62, arch_y + 0.78, za, zb)
            yield "hashira", block(rx - 0.06, rx + 0.06, arch_y + 0.30, arch_y + 0.40, za, zb)
            if k % 2 == 0:
                zm = 0.5 * (za + zb)
                yield "hashira", block(rx - 0.08, rx + 0.08, arch_y, arch_y + 0.86, zm - 0.08, zm + 0.08)
                yield "gold", taper_cylinder_y(rx, zm, arch_y + 0.86, arch_y + 1.06, 0.09, 0.03, sections=10)

    # Pair of picturesque canal-side weeping willows (Kurashiki signature!) at x=-8.8 and x=+4.3
    for wx, wz in [(-8.6, -2.1), (4.3, -2.1)]:
        yield "brace", taper_cylinder_y(wx, wz, Y_QUAY, Y_QUAY + 2.65, 0.16, 0.10, sections=10)
        for dy, dx, dz, rad in [(2.55, 0.0, -0.25, 0.75), (2.15, -0.45, -0.55, 0.62), (2.05, 0.42, -0.45, 0.58)]:
            yield "moss", taper_cylinder_y(wx + dx, wz + dz, Y_QUAY + dy - 0.85, Y_QUAY + dy + 0.35, rad * 0.78, rad, sections=12)


def _namako_kabe_wall(x0: float, x1: float, z0: float, z1: float, y0: float, y1: float, face_axis: str = "z", outward: int = -1):
    """Authentic Edo Namako-kabe wall: dark charcoal tiles framed in crisp raised white lime-plaster ribs!"""
    # Thick solid earthen plaster backing core
    yield "plaster", block(x0, x1, y0, y1, z0, z1)
    if face_axis == "z":
        zf = z0 if outward < 0 else z1
        length = x1 - x0
        h = y1 - y0
        nx = max(2, int(round(length / 0.38)))
        ny = max(2, int(round(h / 0.38)))
        dx, dy = length / nx, h / ny
        for i in range(nx):
            for j in range(ny):
                xa = x0 + i * dx + 0.055
                xb = x0 + (i + 1) * dx - 0.055
                ya = y0 + j * dy + 0.055
                yb = y0 + (j + 1) * dy - 0.055
                z_lo = zf - 0.05 if outward < 0 else zf
                z_hi = zf if outward < 0 else zf + 0.05
                yield "char", block(xa, xb, ya, yb, z_lo, z_hi)
        # Raised white lime-plaster namako mortar ribs (grid + corner bevel bosses!)
        for i in range(nx + 1):
            rx = x0 + i * dx
            z_lo = zf - 0.08 if outward < 0 else zf
            z_hi = zf if outward < 0 else zf + 0.08
            yield "white_lacquer", block(rx - 0.042, rx + 0.042, y0, y1, z_lo, z_hi)
        for j in range(ny + 1):
            ry = y0 + j * dy
            z_lo = zf - 0.08 if outward < 0 else zf
            z_hi = zf if outward < 0 else zf + 0.08
            yield "white_lacquer", block(x0, x1, ry - 0.042, ry + 0.042, z_lo, z_hi)
    else:
        xf = x0 if outward < 0 else x1
        length = z1 - z0
        h = y1 - y0
        nz = max(2, int(round(length / 0.38)))
        ny = max(2, int(round(h / 0.38)))
        dz, dy = length / nz, h / ny
        for i in range(nz):
            for j in range(ny):
                za = z0 + i * dz + 0.055
                zb = z0 + (i + 1) * dz - 0.055
                ya = y0 + j * dy + 0.055
                yb = y0 + (j + 1) * dy - 0.055
                x_lo = xf - 0.05 if outward < 0 else xf
                x_hi = xf if outward < 0 else xf + 0.05
                yield "char", block(x_lo, x_hi, ya, yb, za, zb)
        for i in range(nz + 1):
            rz = z0 + i * dz
            x_lo = xf - 0.08 if outward < 0 else xf
            x_hi = xf if outward < 0 else xf + 0.08
            yield "white_lacquer", block(x_lo, x_hi, y0, y1, rz - 0.042, rz + 0.042)
        for j in range(ny + 1):
            ry = y0 + j * dy
            x_lo = xf - 0.08 if outward < 0 else xf
            x_hi = xf if outward < 0 else xf + 0.08
            yield "white_lacquer", block(x_lo, x_hi, ry - 0.042, ry + 0.042, z0, z1)


def _kura_storehouse_body():
    """Two-storey fireproof dozo-zukuri merchant kura: stone plinth, namako-kabe walls, vault doors & interior frame."""
    sx, sy, sz = KOYA_TRUSS_STATION

    # Granite base foundation course (mizukiri-ishi) beneath the kura walls
    yield "sangi", block(X_LO - 0.16, X_HI + 0.16, Y_QUAY, Y_QUAY + 0.42, Z_LO - 0.16, Z_HI + 0.16)
    y_wall0 = Y_QUAY + 0.42
    y_namako_top = Y_FL2 - 0.05

    # 1. Heavy Interior Structural Timber Frame (2-storey keyaki column grid, loft joists & staircase!)
    cxs = (-7.0, -4.5, -2.0, 0.5, 3.0)
    czs = (-0.10, 2.60, 5.30)
    for x in cxs:
        for z in czs:
            # Skip upper stub at signature truss stations (-2.0, -0.20/+5.40) so hashira isn't doubled
            y_top = Y_EAVE - 0.96 if (abs(x - sx) < 0.05 and z in (-0.10, 5.30)) else Y_EAVE
            yield "hashira", block(x - 0.15, x + 0.15, y_wall0, y_top, z - 0.15, z + 0.15)
    # Second-floor girders (obiki), floor joists & thick cedar loft planking (with stair opening on east bay!)
    for z in czs:
        yield "keta", block(X_LO + 0.1, X_HI - 0.1, Y_FL2 - 0.34, Y_FL2 - 0.06, z - 0.15, z + 0.15)
        yield "keta", block(X_LO + 0.1, X_HI - 0.1, Y_EAVE - 0.32, Y_EAVE - 0.04, z - 0.15, z + 0.15)
    for x in cxs:
        yield "beam", block(x - 0.14, x + 0.14, Y_FL2 - 0.30, Y_FL2 - 0.04, Z_LO + 0.1, Z_HI - 0.1)
    for ix in range(-12, 6):
        jx = ix * 0.54
        if X_LO + 0.25 < jx < X_HI - 0.25:
            yield "joist", block(jx - 0.06, jx + 0.06, Y_FL2 - 0.16, Y_FL2 - 0.02, Z_LO + 0.2, Z_HI - 0.2)
    # Loft decking (leaving stairwell cutout on east side x = 1.2..2.8)
    yield "board", block(X_LO + 0.2, 1.15, Y_FL2 - 0.02, Y_FL2 + 0.06, Z_LO + 0.2, Z_HI - 0.2)
    yield "board", block(1.15, X_HI - 0.2, Y_FL2 - 0.02, Y_FL2 + 0.06, 2.8, Z_HI - 0.2)
    # Interior wooden merchant loft stairs (hashigo-dan)
    for s in range(9):
        ty = y_wall0 + (s + 0.5) * ((Y_FL2 - y_wall0) / 9.0)
        tz = 0.65 + s * 0.24
        yield "tread", block(1.35, 2.55, ty - 0.04, ty + 0.04, tz - 0.12, tz + 0.12)
    for sx_st in (1.30, 2.60):
        yield "string", block(sx_st - 0.05, sx_st + 0.05, y_wall0, Y_FL2 + 0.08, 0.55, 2.85)
    # Stacked Edo merchant rice-bales / lacquered chests inside ground & loft levels!
    for gx, gz in [(-5.8, 3.8), (-4.2, 3.8), (-5.8, 1.4)]:
        yield "tatami", block(gx - 0.62, gx + 0.62, y_wall0, y_wall0 + 0.72, gz - 0.42, gz + 0.42)
        yield "tatami", block(gx - 0.58, gx + 0.58, y_wall0 + 0.72, y_wall0 + 1.38, gz - 0.38, gz + 0.38)
    for gx, gz in [(-5.6, 3.6), (-3.8, 3.6)]:
        yield "sill", block(gx - 0.55, gx + 0.55, Y_FL2 + 0.06, Y_FL2 + 0.78, gz - 0.42, gz + 0.42)

    # 2. Lower-Storey Namako-kabe Cladding (leaving front vault portal opening at x = -3.15 .. -0.85!)
    yield from _namako_kabe_wall(X_LO, -3.15, Z_LO - 0.14, Z_LO + 0.14, y_wall0, y_namako_top, face_axis="z", outward=-1)
    yield from _namako_kabe_wall(-0.85, X_HI, Z_LO - 0.14, Z_LO + 0.14, y_wall0, y_namako_top, face_axis="z", outward=-1)
    yield from _namako_kabe_wall(X_LO, X_HI, Z_HI - 0.14, Z_HI + 0.14, y_wall0, y_namako_top, face_axis="z", outward=1)
    yield from _namako_kabe_wall(X_LO - 0.14, X_LO + 0.14, Z_LO, Z_HI, y_wall0, y_namako_top, face_axis="x", outward=-1)
    yield from _namako_kabe_wall(X_HI - 0.14, X_HI + 0.14, Z_LO, Z_HI, y_wall0, y_namako_top, face_axis="x", outward=1)

    # 3. Monumental Triple-Stepped Fireproof Clay Vault Portal (Kura-guchi) on Canal Facade (x = -3.15..-0.85)!
    for step in range(3):
        ins = step * 0.10
        z_f = Z_LO - 0.24 + step * 0.12
        # Stepped white-plaster vault jambs & lintel
        yield "white_lacquer", block(-3.28 + ins, -3.02 + ins, y_wall0, Y_FL2 - 0.05 - ins, z_f, z_f + 0.14)
        yield "white_lacquer", block(-0.98 - ins, -0.72 - ins, y_wall0, Y_FL2 - 0.05 - ins, z_f, z_f + 0.14)
        yield "white_lacquer", block(-3.28 + ins, -0.72 - ins, Y_FL2 - 0.30 - ins, Y_FL2 - 0.05 - ins, z_f, z_f + 0.14)
    # Pair of heavy thick black-lacquer fireproof vault doors (do-do) swung wide open on iron pintles!
    for side, dx_h in [(-1, -3.22), (1, -0.78)]:
        yield "black", block(dx_h + side * 0.04, dx_h + side * 0.22, y_wall0 + 0.04, Y_FL2 - 0.32, Z_LO - 1.25, Z_LO - 0.24)
        # Iron strap hinges & gold merchant crest plaque
        for hy in (y_wall0 + 0.48, y_wall0 + 1.55):
            yield "hoop", block(dx_h + side * 0.02, dx_h + side * 0.24, hy - 0.07, hy + 0.07, Z_LO - 1.18, Z_LO - 0.22)
        yield "gold", block(dx_h + side * 0.02, dx_h + side * 0.24, y_wall0 + 0.95, y_wall0 + 1.25, Z_LO - 0.88, Z_LO - 0.58)
    # Inner cedar lattice sliding screen (koshi-do) inside the open vault portal
    for k in range(7):
        gx = -2.85 + k * 0.28
        yield "renji", block(gx - 0.035, gx + 0.035, y_wall0 + 0.06, Y_FL2 - 0.45, Z_LO + 0.02, Z_LO + 0.10)

    # 4. Upper-Storey Thick White Shikkui Lime-Plaster Walls + Fireproof Clay-Vault Shutter Windows (Do-do)!
    yield "plaster", block(X_LO, X_HI, y_namako_top, Y_EAVE, Z_LO - 0.14, Z_LO + 0.14)
    yield "plaster", block(X_LO, X_HI, y_namako_top, Y_EAVE, Z_HI - 0.14, Z_HI + 0.14)
    yield "plaster", block(X_LO - 0.14, X_LO + 0.14, y_namako_top, Y_EAVE, Z_LO, Z_HI)
    yield "plaster", block(X_HI - 0.14, X_HI + 0.14, y_namako_top, Y_EAVE, Z_LO, Z_HI)
    # Projecting stepped plaster fireproof cornice molding (dashi-geta) directly under eaves
    yield "white_lacquer", block(X_LO - 0.34, X_HI + 0.34, Y_EAVE - 0.24, Y_EAVE + 0.06, Z_LO - 0.34, Z_HI + 0.34)

    # Three upper-storey fireproof windows along the canal face with thick open black clay shutters!
    for wx in (-5.15, -2.00, 1.15):
        yield "black", block(wx - 0.62, wx + 0.62, Y_FL2 + 0.62, Y_FL2 + 1.66, Z_LO - 0.20, Z_LO - 0.08)
        for k in range(5):
            bx = wx - 0.44 + k * 0.22
            yield "hoop", block(bx - 0.03, bx + 0.03, Y_FL2 + 0.68, Y_FL2 + 1.60, Z_LO - 0.24, Z_LO - 0.16)
        # Open twin thick clay shutters swung to left and right of window
        for side in (-1, 1):
            sx_sh = wx + side * 0.64
            yield "black", block(sx_sh - 0.07, sx_sh + 0.07, Y_FL2 + 0.60, Y_FL2 + 1.68, Z_LO - 0.82, Z_LO - 0.18)

    # 5. Projecting Front Entry Eaves Canopy (Hisashi) over the Vault Portal + Traditional Merchant Noren!
    y_his = Y_FL2 + 0.08
    for hx in (-3.55, -0.45):
        yield "hashira", block(hx - 0.09, hx + 0.09, Y_QUAY, y_his - 0.18, Z_LO - 1.48, Z_LO - 1.30)
    yield "keta", block(-3.85, -0.15, y_his - 0.22, y_his - 0.04, Z_LO - 1.50, Z_LO - 1.30)
    # Sloped hisashi pent tile canopy
    for k in range(10):
        xa = -3.95 + k * (3.90 / 10.0)
        xb = -3.95 + (k + 1) * (3.90 / 10.0)
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            zz0, zz1 = Z_LO - 1.65 + 1.55 * t0, Z_LO - 1.65 + 1.55 * t1
            yy = y_his - 0.06 + 0.56 * (0.5 * (t0 + t1))
            yield "kawara", block(xa + 0.01, xb - 0.01, yy, yy + 0.12, zz0, zz1)
    # Hanging indigo/slate merchant Noren curtains in 3 panels under the entry canopy!
    for k in range(3):
        nx0 = -3.15 + k * 0.78
        yield "kawara", block(nx0, nx0 + 0.68, y_his - 1.05, y_his - 0.22, Z_LO - 1.44, Z_LO - 1.38)
        yield "white_lacquer", block(nx0 + 0.22, nx0 + 0.46, y_his - 0.78, y_his - 0.52, Z_LO - 1.46, Z_LO - 1.36)


def _koya_trusses_and_kirizuma_roof():
    """Heavy curved-pine Koya-gumi queen-post roof trusses + sweeping Kirizuma tile roof & Udatsu fire walls."""
    sx, sy, sz = KOYA_TRUSS_STATION

    # 1. Explicit signature Koya-gumi Queen-Post Roof Truss at x = -2.00!
    yield from _koya_gumi_signature_truss(sx, sy, sz)

    # 2. Additional heavy Koya-gumi trusses at x = -7.0, -4.5, +0.5, +3.0
    for tx in (-7.0, -4.5, 0.5, 3.0):
        yield from _curved_pine_tie_beam(tx, sy + 0.06, sz, half_span=2.92, arch=0.32, depth=0.36, thick=0.26, role="truss")
        for side in (-1, 1):
            zq = sz + side * 1.45
            yield "truss", block(tx - 0.11, tx + 0.11, sy + 0.55, sy + 1.85, zq - 0.11, zq + 0.11)
        yield "beam", block(tx - 0.12, tx + 0.12, sy + 1.50, sy + 1.80, sz - 1.90, sz + 1.90)
        yield "king", block(tx - 0.11, tx + 0.11, sy + 1.76, sy + 2.86, sz - 0.11, sz + 0.11)

    # Flanking longitudinal ridge purlins (leaving central ±1.10 around sx=-2.0 for signature spine!)
    yield "spine", block(X_LO - 0.3, sx - 1.10, sy + 2.82, sy + 3.16, sz - 0.16, sz + 0.16)
    yield "spine", block(sx + 1.10, X_HI + 0.3, sy + 2.82, sy + 3.16, sz - 0.16, sz + 0.16)
    for side in (-1, 1):
        yield "beam", block(X_LO - 0.2, X_HI + 0.2, sy + 1.78, sy + 2.02, sz + side * 1.45 - 0.12, sz + side * 1.45 + 0.12)

    # 3. Bold Edo Kirizuma (Gabled) Curved Hongawara Tile Roof!
    cx_r = 0.5 * (X_LO + X_HI)
    hx_r = 0.5 * (X_HI - X_LO) + 0.45
    yield from irimoya_upper_gable(
        half_x=hx_r,
        half_z=4.25,
        y_base=Y_EAVE - 0.08,
        rise=3.45,
        cx=cx_r,
        cz=sz,
        steps=14,
        role_roof="kawara",
        role_gable="plaster",
        role_barge="barge",
        role_ridge="ridge",
        role_gegyo="white_lacquer",
        ridge_extend=0.55,
    )
    # Dense exposed eaves rafters (taruki) & tile-roll ribs (kawara_roll) along front & rear roof slopes!
    n_x = 34
    for side in (-1, 1):
        for i in range(n_x):
            rx = (cx_r - hx_r - 0.4) + (2 * hx_r + 0.8) * (i + 0.5) / n_x
            for j in range(16):
                t = (j + 0.5) / 16.0
                rz = sz + side * 4.25 * (1.0 - t)
                ry = (Y_EAVE - 0.08) + 3.45 * (0.55 * t + 0.45 * t * t)
                yield "kawara_roll", block(rx - 0.055, rx + 0.055, ry + 0.14, ry + 0.22, rz - 0.15, rz + 0.15)
                if j < 4:
                    yield "taruki", block(rx - 0.045, rx + 0.045, ry - 0.14, ry - 0.02, rz - 0.15, rz + 0.15)

    # Iconic Edo Firebreak Udatsu Wing-Walls projecting forward from east & west gable ends!
    for side_x, ux in [(-1, X_LO - 0.12), (1, X_HI + 0.12)]:
        yield "white_lacquer", block(ux - 0.20, ux + 0.20, Y_FL2 - 0.10, Y_EAVE + 0.45, Z_LO - 1.10, Z_LO + 0.10)
        # Miniature tiled cap roof atop each udatsu firebreak wing
        yield "kawara", block(ux - 0.36, ux + 0.36, Y_EAVE + 0.42, Y_EAVE + 0.62, Z_LO - 1.25, Z_LO + 0.18)
        yield "ridge", block(ux - 0.14, ux + 0.14, Y_EAVE + 0.60, Y_EAVE + 0.78, Z_LO - 1.25, Z_LO + 0.15)


def _adjoining_machiya_annex():
    """Adjoining Edo Kurashiki merchant machiya timber annex (x = 3.4 .. 9.8, z = 0.4 .. 5.2)
    with dark charred cedar koshi-do street lattice screens, mushiko-mado upper grilles & tiled eaves.
    """
    ax0, ax1 = 3.45, 9.75
    az0, az1 = 0.45, 5.25
    y0 = Y_QUAY
    y_meave = 4.95
    # Stone sill & timber frame
    yield "sangi", block(ax0, ax1, y0, y0 + 0.26, az0, az1)
    for x in (ax0 + 0.15, 5.55, 7.65, ax1 - 0.15):
        for z in (az0 + 0.12, az1 - 0.12):
            yield "hashira", block(x - 0.11, x + 0.11, y0 + 0.24, y_meave, z - 0.11, z + 0.11)
    # Charred wood lower wall + fine vertical koshi lattice screens facing the canal!
    yield "plaster", block(ax0 + 0.10, ax1 - 0.10, y0 + 0.26, y_meave, az1 - 0.18, az1 - 0.04)
    yield "plaster", block(ax1 - 0.18, ax1 - 0.04, y0 + 0.26, y_meave, az0 + 0.10, az1 - 0.10)
    yield "shitami", block(ax0 + 0.12, ax1 - 0.12, y0 + 0.26, y0 + 2.35, az0 + 0.06, az0 + 0.18)
    for bay_x0, bay_x1 in [(3.75, 5.35), (5.75, 7.45), (7.85, 9.45)]:
        yield "sill", block(bay_x0, bay_x1, y0 + 0.72, y0 + 0.84, az0 - 0.08, az0 + 0.12)
        yield "sill", block(bay_x0, bay_x1, y0 + 2.22, y0 + 2.34, az0 - 0.08, az0 + 0.12)
        for k in range(11):
            kx = bay_x0 + 0.10 + k * ((bay_x1 - bay_x0 - 0.20) / 10.0)
            yield "renji", block(kx - 0.028, kx + 0.028, y0 + 0.82, y0 + 2.24, az0 - 0.05, az0 + 0.05)
    # Upper white-plaster attic frieze with traditional Edo mushiko-mado (insect-cage) plaster grilles!
    yield "plaster", block(ax0 + 0.08, ax1 - 0.08, y0 + 2.35, y_meave, az0 + 0.04, az0 + 0.18)
    for wx in (4.55, 6.60, 8.65):
        yield "black", block(wx - 0.62, wx + 0.62, y0 + 2.68, y0 + 3.25, az0 - 0.02, az0 + 0.08)
        for k in range(7):
            mx = wx - 0.50 + k * (1.00 / 6.0)
            yield "white_lacquer", block(mx - 0.032, mx + 0.032, y0 + 2.70, y0 + 3.23, az0 - 0.05, az0 + 0.02)
    # Lower projecting hisashi canopy over machiya lattice
    for k in range(16):
        xa = ax0 + k * ((ax1 - ax0) / 16.0)
        xb = ax0 + (k + 1) * ((ax1 - ax0) / 16.0)
        for j in range(4):
            t = (j + 0.5) / 4.0
            yield "kawara", block(xa + 0.01, xb - 0.01, y0 + 2.25 + 0.42 * t, y0 + 2.37 + 0.42 * t, az0 - 1.05 + 1.05 * t - 0.14, az0 - 1.05 + 1.05 * t + 0.14)
    # Main gabled tiled roof over machiya annex
    yield from irimoya_upper_gable(
        half_x=0.5 * (ax1 - ax0) + 0.35,
        half_z=3.35,
        y_base=y_meave - 0.05,
        rise=2.35,
        cx=0.5 * (ax0 + ax1),
        cz=0.5 * (az0 + az1),
        steps=10,
        role_roof="kawara",
        role_gable="plaster",
        role_barge="barge",
        role_ridge="ridge",
        role_gegyo="white_lacquer",
        ridge_extend=0.35,
    )


def members():
    """Yield watertight `(role, trimesh.Trimesh)` pairs for Kurashiki Bikan Canal Merchant Kura."""
    yield from _canal_quay_boat_and_bridge()
    yield from _kura_storehouse_body()
    yield from _koya_trusses_and_kirizuma_roof()
    yield from _adjoining_machiya_annex()
