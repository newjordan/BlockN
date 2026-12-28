"""Mont-Saint-Michel 'La Merveille' Three-Tier Cliff Abbey (Normandy, 1203-1228).

Stacked three-storey Norman Gothic monastic block climbing a sheer coastal
granite cliff face:
  - Tier 1 (Lower): Vaulted Almonry (East) & Cellar (West) with heavy piers.
  - Tier 2 (Middle): Four-aisled Knights' Hall (Salle des Chevaliers) with
    triple interior colonnade & ribbed vaults (West), plus two-aisled Guests'
    Hall (Salle des Hôtes) with twin hooded stone hearths (East).
  - Tier 3 (Upper): Suspended sunlit Cloister Garth (Le Cloître) with staggered
    double colonnade (quinconce) and cliff belvedere (West), plus the tall
    lancet-lined Refectory (Le Réfectoire) under an arched oak barrel ceiling
    and steep Norman slate roof (East).
  - North Cliff Elevation: Eleven towering stepped granite buttresses rising
    sheer above rocky Normandy crags and tidal sea.
"""
from math import cos, pi, sin, sqrt
import numpy as np

from .neon_cathedral_craft import (
    block,
    clustered_pier,
    cylinder,
    frustum,
    gothic_lancet_window,
    hexa,
    pointed_arch_points,
    quadripartite_vault,
    rib_chain,
    strut,
)

# Primary dimensions (metres, Y-up; X longitudinal West -27..0..+27 East; Z north cliff -8.5..+12.5 south rock)
N_BAYS = 10  # 5 West bays (-27..0) + 5 East bays (0..+27)
BAY_W = 5.4
X_MIN = -27.0
X_MAX = 27.0
PIER_XS = [X_MIN + k * BAY_W for k in range(N_BAYS + 1)]
Z_NORTH = -8.5
Z_MID_S = 5.5     # Rear wall of lower/east halls
Z_CLOISTER_S = 11.5  # Upper cloister extends further south into the cliff terrace

Y_SEA = 0.4
Y_T1_FLOOR = 4.2
Y_T1_SPRING = 8.4
Y_T1_CROWN = 11.8
Y_T2_FLOOR = 12.6
Y_T2_SPRING = 17.6
Y_T2_CROWN = 21.4
Y_T3_FLOOR = 22.4
Y_REF_EAVE = 32.8
Y_REF_RIDGE = 39.2


def _cliff_and_tidal_base():
    """Steep stratified Normandy granite cliff rising from tidal sea behind and beneath La Merveille."""
    # Tidal Normandy bay water plate at foot of north cliff
    yield "water", block(X_MIN - 6.0, X_MAX + 6.0, 0.0, Y_SEA, Z_NORTH - 9.0, Z_NORTH + 1.0)
    # Stratified stepped granite bedrock crags climbing steeply from north (-14) to south (+16)
    nx_c = 16
    dx = (X_MAX - X_MIN + 10.0) / nx_c
    z_tiers = [
        (Z_NORTH - 5.2, Z_NORTH - 1.2, 2.6, 4.4),
        (Z_NORTH - 1.2, Z_NORTH + 4.0, 4.0, 6.2),
        (Z_NORTH + 4.0, Z_MID_S + 2.5, 11.8, 14.5),
        (Z_MID_S + 2.5, Z_CLOISTER_S + 1.8, 21.4, 23.4),
        (Z_CLOISTER_S + 1.8, Z_CLOISTER_S + 5.0, 24.5, 28.5),
    ]
    for it, (za, zb, h_lo, h_hi) in enumerate(z_tiers):
        for ix in range(nx_c):
            xa = X_MIN - 5.0 + ix * dx
            xb = xa + dx
            # Organic jagged granite strata variation (deterministic, watertight)
            wave_a = 0.55 * sin(ix * 1.3 + it * 1.9) + 0.35 * cos(ix * 2.1 - it)
            wave_b = 0.55 * sin((ix + 1) * 1.3 + it * 1.9) + 0.35 * cos((ix + 1) * 2.1 - it)
            # Keep rock cleanly below the Abbey rooms in each tier
            if it == 1:
                # Below Tier 1 floor (4.2 m)
                ya, yb = Y_T1_FLOOR - 0.15, Y_T1_FLOOR - 0.15
                h_back_a, h_back_b = Y_T1_FLOOR - 0.15, Y_T1_FLOOR - 0.15
            elif it == 2:
                # Rock ledge tucked behind lower tier (z > Z_MID_S) and beneath Tier 2 south bays
                ya = min(Y_T2_FLOOR - 0.25, h_lo + 0.4 * wave_a)
                yb = min(Y_T2_FLOOR - 0.25, h_lo + 0.4 * wave_b)
                h_back_a = min(Y_T2_FLOOR - 0.20, h_hi + 0.6 * wave_a)
                h_back_b = min(Y_T2_FLOOR - 0.20, h_hi + 0.6 * wave_b)
            elif it == 3:
                # Rock shelf supporting the southern Cloister terrace (y <= Y_T3_FLOOR)
                ya = min(Y_T3_FLOOR - 0.2, h_lo + 0.3 * wave_a)
                yb = min(Y_T3_FLOOR - 0.2, h_lo + 0.3 * wave_b)
                h_back_a = min(Y_T3_FLOOR - 0.1, h_lo + 0.4 * wave_a)
                h_back_b = min(Y_T3_FLOOR - 0.1, h_lo + 0.4 * wave_b)
            else:
                ya = max(1.2, h_lo + wave_a)
                yb = max(1.2, h_lo + wave_b)
                h_back_a = max(ya + 0.6, h_hi + wave_a)
                h_back_b = max(yb + 0.6, h_hi + wave_b)
            role = "cliff" if (ix + it) % 2 == 0 else "granite"
            yield role, hexa(
                (xa, 0.0, za), (xb, 0.0, za),
                (xa, ya, za), (xb, yb, za),
                (xa, 0.0, zb), (xb, 0.0, zb),
                (xa, h_back_a, zb), (xb, h_back_b, zb),
            )

    # Fortified battered coastal granite curtain wall along the base of the cliff
    yield "granite", block(X_MIN - 1.4, X_MAX + 1.4, 0.2, Y_T1_FLOOR, Z_NORTH - 1.4, Z_NORTH + 0.6)


def _tier1_cellar_and_almonry():
    """Lower Level (y = 4.2..12.6): stoutly vaulted West Cellar (Cellier) & East Almonry (Aumônerie)."""
    # Stone pavement slab
    yield "plinth", block(X_MIN - 0.4, X_MAX + 0.4, Y_T1_FLOOR - 0.25, Y_T1_FLOOR + 0.15, Z_NORTH - 0.3, Z_MID_S + 0.4)
    # Structural floor slab carrying Tier 2 above Tier 1 vault extrados
    yield "granite", block(X_MIN - 0.4, X_MAX + 0.4, Y_T1_CROWN + 0.15, Y_T2_FLOOR, Z_NORTH - 0.3, Z_MID_S + 0.4)

    # Transverse dividing wall between Cellar (x < 0) and Almonry (x > 0) with arched service door
    for za, zb in ((Z_NORTH, -2.5), (0.5, Z_MID_S)):
        yield "granite", block(-0.45, 0.45, Y_T1_FLOOR, Y_T2_FLOOR, za, zb)
    yield "granite", block(-0.45, 0.45, Y_T1_FLOOR + 3.6, Y_T2_FLOOR, -2.5, 0.5)

    # Rear retaining wall against cliff rock (z = Z_MID_S) & East/West end walls
    yield "granite", block(X_MIN - 0.6, X_MAX + 0.6, Y_T1_FLOOR, Y_T2_FLOOR, Z_MID_S - 0.4, Z_MID_S + 0.6)
    for x_end in (X_MIN, X_MAX):
        yield "granite", block(x_end - 0.55, x_end + 0.55, Y_T1_FLOOR, Y_T2_FLOOR, Z_NORTH - 0.4, Z_MID_S + 0.4)

    # Stout central row of cylindrical Norman piers (z = -1.5, dividing 14m depth into 2 broad 7m aisles)
    z_mid = 0.5 * (Z_NORTH + Z_MID_S)  # -1.5
    for k in range(1, N_BAYS):
        x = PIER_XS[k]
        if abs(x) < 0.2:
            continue
        # Massive Norman pier with octagonal plinth & cushion capital
        yield "granite", frustum(0.82, 0.76, Y_T1_FLOOR + 0.12, Y_T1_FLOOR + 0.72, x, z_mid, sections=8, phase=pi / 8.0)
        yield "granite", cylinder(0.62, Y_T1_FLOOR + 0.70, Y_T1_SPRING - 0.65, x, z_mid, sections=12)
        yield "limestone", frustum(0.65, 0.88, Y_T1_SPRING - 0.68, Y_T1_SPRING, x, z_mid, sections=8, phase=pi / 8.0)

    # Heavy double-aisle ribbed groin vaults across all 10 lower bays
    for ib in range(N_BAYS):
        x0, x1 = PIER_XS[ib], PIER_XS[ib + 1]
        for za, zb in ((Z_NORTH + 0.4, z_mid), (z_mid, Z_MID_S - 0.4)):
            yield from quadripartite_vault(
                x0,
                x1,
                za,
                zb,
                Y_T1_SPRING,
                Y_T1_CROWN,
                role_rib="granite",
                role_web="vault",
                role_boss="limestone",
                n_seg=6,
                n_courses=4,
                rib_w=0.28,
                rib_h=0.34,
                web_t=0.22,
                include_transverse=(ib == 0, True),
                include_formeret=(True, True),
                include_ridge=False,
            )

        # Fortified north cliff wall pierced by deep splayed narrow lancet slits
        xm = 0.5 * (x0 + x1)
        yield "granite", block(x0 + 0.5, x1 - 0.5, Y_T1_FLOOR, Y_T1_FLOOR + 2.4, Z_NORTH - 0.65, Z_NORTH + 0.45)
        yield "granite", block(x0 + 0.5, xm - 0.75, Y_T1_FLOOR + 2.4, Y_T2_FLOOR, Z_NORTH - 0.65, Z_NORTH + 0.45)
        yield "granite", block(xm + 0.75, x1 - 0.5, Y_T1_FLOOR + 2.4, Y_T2_FLOOR, Z_NORTH - 0.65, Z_NORTH + 0.45)
        yield "granite", block(xm - 0.75, xm + 0.75, Y_T1_SPRING + 1.4, Y_T2_FLOOR, Z_NORTH - 0.65, Z_NORTH + 0.45)
        yield from gothic_lancet_window(
            xm,
            Y_T1_FLOOR + 2.4,
            Z_NORTH - 0.10,
            1.45,
            Y_T1_SPRING - Y_T1_FLOOR - 1.0,
            n_lancets=1,
            depth=0.42,
            axis="z",
            n_transoms=2,
            glass_roles=("glass_blue", "glass_gold"),
        )


def _tier2_knights_and_guests_halls():
    """Middle Level (y = 12.6..22.4): 4-aisled Salle des Chevaliers (West) & 2-aisled Salle des Hôtes (East)."""
    # Paved limestone floor & heavy vault-carrying slab for Tier 3 above
    for ib in range(N_BAYS):
        x0, x1 = PIER_XS[ib], PIER_XS[ib + 1]
        z_back = Z_MID_S + 3.8 if ib < 5 else Z_MID_S + 0.3
        role = "floor_light" if ib % 2 == 0 else "ashlar"
        yield role, block(x0, x1, Y_T2_FLOOR, Y_T2_FLOOR + 0.16, Z_NORTH - 0.2, z_back)
    yield "limestone", block(X_MIN - 0.4, X_MAX + 0.4, Y_T2_CROWN + 0.16, Y_T3_FLOOR, Z_NORTH - 0.3, Z_MID_S + 0.4)
    yield "limestone", block(X_MIN - 0.4, 0.2, Y_T2_CROWN + 0.16, Y_T3_FLOOR, Z_MID_S + 0.2, Z_CLOISTER_S + 0.4)

    # Transverse dividing wall between Knights' Hall (West) and Guests' Hall (East)
    yield "ashlar", block(-0.42, 0.42, Y_T2_FLOOR, Y_T3_FLOOR, Z_NORTH - 0.3, Z_MID_S + 0.3)
    # East & West gable end walls
    yield "ashlar", block(X_MIN - 0.55, X_MIN + 0.55, Y_T2_FLOOR, Y_T3_FLOOR, Z_NORTH - 0.3, Z_MID_S + 3.8)
    yield "ashlar", block(X_MAX - 0.55, X_MAX + 0.55, Y_T2_FLOOR, Y_T3_FLOOR, Z_NORTH - 0.3, Z_MID_S + 0.4)
    # South retaining walls against rock slope
    yield "ashlar", block(X_MIN - 0.4, 0.4, Y_T2_FLOOR, Y_T3_FLOOR, Z_MID_S + 3.4, Z_MID_S + 4.2)
    yield "ashlar", block(-0.4, X_MAX + 0.4, Y_T2_FLOOR, Y_T3_FLOOR, Z_MID_S - 0.3, Z_MID_S + 0.5)

    # WEST WING: SALLE DES CHEVALIERS (Knights' Hall — famous 4-aisled hall with TRIPLE interior colonnade!)
    z_knights = (Z_NORTH + 0.4, -4.0, 0.2, 4.4, Z_MID_S + 3.4)  # 4 aisles -> 3 interior colonnade rows!
    for k in range(1, 5):
        x = PIER_XS[k]
        for zc in z_knights[1:-1]:
            yield from clustered_pier(
                x,
                zc,
                Y_T2_FLOOR + 0.14,
                Y_T2_SPRING,
                r_core=0.34,
                n_shafts=4,
                r_shaft=0.10,
                role_stone="granite",
                role_shaft="limestone",
                role_cap="carving",
            )
    # 5 bays x 4 aisles = 20 ribbed quadripartite Gothic vaults in the Knights' Hall!
    for ib in range(5):
        x0, x1 = PIER_XS[ib], PIER_XS[ib + 1]
        for ia in range(4):
            za, zb = z_knights[ia], z_knights[ia + 1]
            yield from quadripartite_vault(
                x0,
                x1,
                za,
                zb,
                Y_T2_SPRING,
                Y_T2_CROWN,
                role_rib="rib",
                role_web="vault",
                role_boss="carving",
                n_seg=6,
                n_courses=4,
                rib_w=0.18,
                rib_h=0.24,
                web_t=0.16,
                include_transverse=(ib == 0, True),
                include_formeret=(ia == 0, True),
                include_ridge=False,
            )

    # EAST WING: SALLE DES HÔTES (Guests' Hall — refined 2-aisled hall with ultra-slender central colonnade!)
    z_guests = (Z_NORTH + 0.4, -1.5, Z_MID_S - 0.3)
    for k in range(6, N_BAYS):
        x = PIER_XS[k]
        yield from clustered_pier(
            x,
            z_guests[1],
            Y_T2_FLOOR + 0.14,
            Y_T2_SPRING,
            r_core=0.25,
            n_shafts=4,
            r_shaft=0.075,
            role_stone="limestone",
            role_shaft="shaft",
            role_cap="carving",
        )
    for ib in range(5, N_BAYS):
        x0, x1 = PIER_XS[ib], PIER_XS[ib + 1]
        for ia in range(2):
            za, zb = z_guests[ia], z_guests[ia + 1]
            yield from quadripartite_vault(
                x0,
                x1,
                za,
                zb,
                Y_T2_SPRING,
                Y_T2_CROWN,
                role_rib="rib",
                role_web="vault",
                role_boss="gold",
                n_seg=7,
                n_courses=4,
                rib_w=0.18,
                rib_h=0.24,
                web_t=0.16,
                include_transverse=(ib == 5, True),
                include_formeret=(ia == 0, True),
                include_ridge=False,
            )

    # Twin monumental medieval hooded stone fireplaces in the Guests' Hall against x = 0.42!
    for fz in (-4.8, 2.0):
        yield "carving", block(0.42, 1.35, Y_T2_FLOOR + 0.15, Y_T2_FLOOR + 2.9, fz - 1.45, fz - 1.05)
        yield "carving", block(0.42, 1.35, Y_T2_FLOOR + 0.15, Y_T2_FLOOR + 2.9, fz + 1.05, fz + 1.45)
        yield "carving", block(0.42, 1.55, Y_T2_FLOOR + 2.85, Y_T2_FLOOR + 3.45, fz - 1.55, fz + 1.55)
        # Tapered pyramidal stone chimney hood rising to vault
        yield "limestone", hexa(
            (0.42, Y_T2_FLOOR + 3.45, fz - 1.50), (1.50, Y_T2_FLOOR + 3.45, fz - 1.50),
            (0.42, Y_T2_CROWN - 0.4, fz - 0.72), (0.95, Y_T2_CROWN - 0.4, fz - 0.72),
            (0.42, Y_T2_FLOOR + 3.45, fz + 1.50), (1.50, Y_T2_FLOOR + 3.45, fz + 1.50),
            (0.42, Y_T2_CROWN - 0.4, fz + 0.72), (0.95, Y_T2_CROWN - 0.4, fz + 0.72),
        )

    # North cliff facade windows of Tier 2 (all 10 bays: tall 2-lancet Gothic hall windows!)
    for ib in range(N_BAYS):
        x0, x1 = PIER_XS[ib], PIER_XS[ib + 1]
        xm = 0.5 * (x0 + x1)
        yield "ashlar", block(x0 + 0.45, x1 - 0.45, Y_T2_FLOOR, Y_T2_FLOOR + 2.0, Z_NORTH - 0.55, Z_NORTH + 0.42)
        yield "ashlar", block(x0 + 0.45, xm - 1.45, Y_T2_FLOOR + 2.0, Y_T3_FLOOR, Z_NORTH - 0.55, Z_NORTH + 0.42)
        yield "ashlar", block(xm + 1.45, x1 - 0.45, Y_T2_FLOOR + 2.0, Y_T3_FLOOR, Z_NORTH - 0.55, Z_NORTH + 0.42)
        yield "ashlar", block(xm - 1.45, xm + 1.45, Y_T2_CROWN - 0.4, Y_T3_FLOOR, Z_NORTH - 0.55, Z_NORTH + 0.42)
        yield from gothic_lancet_window(
            xm,
            Y_T2_FLOOR + 2.0,
            Z_NORTH - 0.08,
            2.85,
            Y_T2_CROWN - Y_T2_FLOOR - 2.3,
            n_lancets=2,
            depth=0.38,
            axis="z",
            n_transoms=3,
            glass_roles=("glass_blue", "glass_gold", "glass_red"),
        )


def _tier3_cloister_and_refectory():
    """Upper Sunlit Tier (y = 22.4..39.2): Suspended Cloister Garth (West) & Lancet Refectory (East)."""
    # =========================================================================
    # WEST WING: LE CLOÎTRE (Elevated Sunlit Cloister Garth with Quinconce Colonnade!)
    # =========================================================================
    cx0, cx1 = X_MIN + 0.3, -0.4
    cz0, cz1 = Z_NORTH + 0.2, Z_CLOISTER_S
    walk_w = 3.2
    gx0, gx1 = cx0 + walk_w, cx1 - walk_w
    gz0, gz1 = cz0 + walk_w, cz1 - walk_w

    # Cloister paved stone ambulatory walkways
    yield "floor_light", block(cx0, cx1, Y_T3_FLOOR, Y_T3_FLOOR + 0.16, cz0, gz0)
    yield "floor_light", block(cx0, cx1, Y_T3_FLOOR, Y_T3_FLOOR + 0.16, gz1, cz1)
    yield "floor_light", block(cx0, gx0, Y_T3_FLOOR, Y_T3_FLOOR + 0.16, gz0, gz1)
    yield "floor_light", block(gx1, cx1, Y_T3_FLOOR, Y_T3_FLOOR + 0.16, gz0, gz1)

    # Lush sunken Cloister Garth Garden Parterres + cross paths + carved central stone fountain!
    gcm_x, gcm_z = 0.5 * (gx0 + gx1), 0.5 * (gz0 + gz1)
    yield "plinth", block(gx0, gx1, Y_T3_FLOOR - 0.05, Y_T3_FLOOR + 0.12, gz0, gz1)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            px0 = gcm_x + (0.85 if sx > 0 else -(gcm_x - gx0 - 0.55))
            px1 = gcm_x + ((gx1 - gcm_x - 0.55) if sx > 0 else -0.85)
            pz0 = gcm_z + (0.85 if sz > 0 else -(gcm_z - gz0 - 0.55))
            pz1 = gcm_z + ((gz1 - gcm_z - 0.55) if sz > 0 else -0.85)
            yield "foliage", block(px0, px1, Y_T3_FLOOR + 0.12, Y_T3_FLOOR + 0.52, pz0, pz1)
            # Low clipped boxwood garden border hedges & sculpted corner topiary shrubs
            yield "foliage", block(px0 + 0.2, px1 - 0.2, Y_T3_FLOOR + 0.52, Y_T3_FLOOR + 0.88, pz0 + 0.2, pz1 - 0.2)
            for tx_t in (px0 + 0.55, px1 - 0.55):
                yield "foliage", frustum(0.32, 0.12, Y_T3_FLOOR + 0.85, Y_T3_FLOOR + 1.55, tx_t, 0.5 * (pz0 + pz1), sections=8)
    # Central octagonal carved medieval stone fountain in the garth
    yield "carving", frustum(1.35, 1.45, Y_T3_FLOOR + 0.12, Y_T3_FLOOR + 0.92, gcm_x, gcm_z, sections=8, phase=pi / 8.0)
    yield "water", frustum(1.12, 1.12, Y_T3_FLOOR + 0.65, Y_T3_FLOOR + 0.85, gcm_x, gcm_z, sections=8, phase=pi / 8.0)
    yield "carving", frustum(0.32, 0.14, Y_T3_FLOOR + 0.65, Y_T3_FLOOR + 2.15, gcm_x, gcm_z, sections=8)

    # Outer perimeter walls of the Cloister:
    # - South & East walls solid Norman stone with blind arcading
    y_cl_eave = Y_T3_FLOOR + 5.4
    yield "ashlar", block(cx0 - 0.3, cx1 + 0.3, Y_T3_FLOOR, y_cl_eave + 1.8, cz1 - 0.35, cz1 + 0.45)
    yield "ashlar", block(cx1 - 0.35, cx1 + 0.45, Y_T3_FLOOR, y_cl_eave + 1.8, cz0 - 0.3, cz1 + 0.4)
    # - West cliff-edge open 3-bay Gothic Belvedere Loggia peering out over the sea!
    yield "ashlar", block(cx0 - 0.45, cx0 + 0.35, Y_T3_FLOOR, Y_T3_FLOOR + 1.15, cz0, cz1)
    yield "ashlar", block(cx0 - 0.45, cx0 + 0.35, y_cl_eave - 0.4, y_cl_eave + 1.6, cz0, cz1)
    for k in range(5):
        bz = cz0 + 1.2 + k * ((cz1 - cz0 - 2.4) / 4.0)
        yield "limestone", block(cx0 - 0.45, cx0 + 0.35, Y_T3_FLOOR + 1.1, y_cl_eave, bz - 0.35, bz + 0.35)
    # - North sheer cliff cloister wall with narrow arched embrasures & parapet
    for ib in range(5):
        x0, x1 = PIER_XS[ib], PIER_XS[ib + 1]
        xm = 0.5 * (x0 + x1)
        yield "ashlar", block(x0 + 0.4, x1 - 0.4, Y_T3_FLOOR, Y_T3_FLOOR + 1.5, Z_NORTH - 0.50, Z_NORTH + 0.35)
        yield "ashlar", block(x0 + 0.4, xm - 0.9, Y_T3_FLOOR + 1.5, y_cl_eave + 1.4, Z_NORTH - 0.50, Z_NORTH + 0.35)
        yield "ashlar", block(xm + 0.9, x1 - 0.4, Y_T3_FLOOR + 1.5, y_cl_eave + 1.4, Z_NORTH - 0.50, Z_NORTH + 0.35)
        yield "ashlar", block(xm - 0.9, xm + 0.9, y_cl_eave - 0.5, y_cl_eave + 1.4, Z_NORTH - 0.50, Z_NORTH + 0.35)

    # FAMOUS STAGGERED DOUBLE COLONNADE (QUINCONCE) wrapping all 4 sides of the Cloister Garth!
    y_col0 = Y_T3_FLOOR + 0.72
    y_col1 = Y_T3_FLOOR + 3.45
    y_arc_top = Y_T3_FLOOR + 4.85
    # Low carved stone parapet bench supporting the double colonnettes
    yield "limestone", block(gx0 - 0.45, gx1 + 0.45, Y_T3_FLOOR, y_col0, gz0 - 0.45, gz0 + 0.35)
    yield "limestone", block(gx0 - 0.45, gx1 + 0.45, Y_T3_FLOOR, y_col0, gz1 - 0.35, gz1 + 0.45)
    yield "limestone", block(gx0 - 0.45, gx0 + 0.35, Y_T3_FLOOR, y_col0, gz0 + 0.35, gz1 - 0.35)
    yield "limestone", block(gx1 - 0.35, gx1 + 0.45, Y_T3_FLOOR, y_col0, gz0 + 0.35, gz1 - 0.35)

    # North & South garth colonnades (staggered outer & inner rows of slender pink/granite colonnettes + pointed arches!)
    n_ns = 14
    dx_c = (gx1 - gx0) / n_ns
    for gz, s_in in ((gz0, 1.0), (gz1, -1.0)):
        for j in range(n_ns + 1):
            xc = gx0 + j * dx_c
            # Outer row shaft
            yield "marble_pink" if j % 2 == 0 else "shaft", cylinder(0.085, y_col0, y_col1, xc, gz - s_in * 0.22, sections=8)
            yield "carving", frustum(0.10, 0.16, y_col1 - 0.25, y_col1 + 0.08, xc, gz - s_in * 0.22, sections=8)
            # Staggered inner row shaft (offset by half-bay -> authentic Mont-Saint-Michel quinconce!)
            if j < n_ns:
                x_stag = xc + 0.5 * dx_c
                yield "shaft" if j % 2 == 0 else "marble_pink", cylinder(0.085, y_col0, y_col1, x_stag, gz + s_in * 0.22, sections=8)
                yield "carving", frustum(0.10, 0.16, y_col1 - 0.25, y_col1 + 0.08, x_stag, gz + s_in * 0.22, sections=8)
                # Pointed arcade arch spanning between outer shafts
                arc = pointed_arch_points(dx_c, 0.82, n_half=4)
                yield from rib_chain([(x_stag + u, y_col1 + 0.05 + y, gz - s_in * 0.18) for u, y in arc], 0.12, 0.16, "carving", ref_normal=(0, 0, 1))
                # Carved Gothic spandrel rose rosette between arches
                yield "gold", cylinder(0.13, y_col1 + 0.65, y_col1 + 0.85, xc, gz - s_in * 0.20, sections=6)
        # Spandrel frieze wall above the cloister arcade
        yield "limestone", block(gx0 - 0.3, gx1 + 0.3, y_col1 + 0.85, y_arc_top, gz - 0.34, gz + 0.34)
        yield "carving", block(gx0 - 0.4, gx1 + 0.4, y_arc_top - 0.12, y_arc_top + 0.14, gz - 0.42, gz + 0.42)

    # East & West garth colonnades
    n_ew = 9
    dz_c = (gz1 - gz0) / n_ew
    for gx, s_in in ((gx0, 1.0), (gx1, -1.0)):
        for j in range(n_ew + 1):
            zc = gz0 + j * dz_c
            yield "marble_pink" if j % 2 == 0 else "shaft", cylinder(0.085, y_col0, y_col1, gx - s_in * 0.22, zc, sections=8)
            yield "carving", frustum(0.10, 0.16, y_col1 - 0.25, y_col1 + 0.08, gx - s_in * 0.22, zc, sections=8)
            if j < n_ew:
                z_stag = zc + 0.5 * dz_c
                yield "shaft" if j % 2 == 0 else "marble_pink", cylinder(0.085, y_col0, y_col1, gx + s_in * 0.22, z_stag, sections=8)
                yield "carving", frustum(0.10, 0.16, y_col1 - 0.25, y_col1 + 0.08, gx + s_in * 0.22, z_stag, sections=8)
                arc = pointed_arch_points(dz_c, 0.82, n_half=4)
                yield from rib_chain([(gx - s_in * 0.18, y_col1 + 0.05 + y, z_stag + u) for u, y in arc], 0.12, 0.16, "carving", ref_normal=(1, 0, 0))
        yield "limestone", block(gx - 0.34, gx + 0.34, y_col1 + 0.85, y_arc_top, gz0 - 0.3, gz1 + 0.3)
        yield "carving", block(gx - 0.42, gx + 0.42, y_arc_top - 0.12, y_arc_top + 0.14, gz0 - 0.4, gz1 + 0.4)

    # Sloped dark slate lean-to cloister gallery roofs (sloping inward toward the open sunlit garth!)
    y_outer_roof = y_cl_eave + 1.55
    y_inner_roof = y_arc_top + 0.10
    # North & South gallery roofs
    for z_out, z_in in ((cz0 - 0.2, gz0 + 0.45), (cz1 + 0.2, gz1 - 0.45)):
        for ix in range(8):
            xa = cx0 + ix * ((cx1 - cx0) / 8.0)
            xb = xa + (cx1 - cx0) / 8.0
            yield "slate", hexa(
                (xa, y_outer_roof, z_out), (xb, y_outer_roof, z_out),
                (xa, y_outer_roof + 0.24, z_out), (xb, y_outer_roof + 0.24, z_out),
                (xa, y_inner_roof, z_in), (xb, y_inner_roof, z_in),
                (xa, y_inner_roof + 0.24, z_in), (xb, y_inner_roof + 0.24, z_in),
            )
    # West & East gallery roofs
    for x_out, x_in in ((cx0 - 0.2, gx0 + 0.45), (cx1 + 0.2, gx1 - 0.45)):
        for iz in range(6):
            za = gz0 + iz * ((gz1 - gz0) / 6.0)
            zb = za + (gz1 - gz0) / 6.0
            yield "slate", hexa(
                (x_out, y_outer_roof, za), (x_in, y_inner_roof, za),
                (x_out, y_outer_roof + 0.24, za), (x_in, y_inner_roof + 0.24, za),
                (x_out, y_outer_roof, zb), (x_in, y_inner_roof, zb),
                (x_out, y_outer_roof + 0.24, zb), (x_in, y_inner_roof + 0.24, zb),
            )

    # =========================================================================
    # EAST WING: LE RÉFECTOIRE (Sunlit Cliffside Refectory — narrow slit lancets & oak barrel vault!)
    # =========================================================================
    rx0, rx1 = 0.0, X_MAX
    rz0, rz1 = Z_NORTH, Z_MID_S
    r_mid_z = 0.5 * (rz0 + rz1)  # -1.5
    r_half_z = 0.5 * (rz1 - rz0)  # 7.0 m

    # Warm paved stone refectory floor & long monastic oak refectory tables!
    yield "floor_light", block(rx0, rx1, Y_T3_FLOOR, Y_T3_FLOOR + 0.16, rz0 + 0.2, rz1 - 0.2)
    for tz in (-4.4, 1.4):
        yield "oak", block(3.0, X_MAX - 3.0, Y_T3_FLOOR + 0.82, Y_T3_FLOOR + 0.96, tz - 0.65, tz + 0.65)
        for lx in np.linspace(4.0, X_MAX - 4.0, 6):
            yield "oak", block(lx - 0.10, lx + 0.10, Y_T3_FLOOR + 0.16, Y_T3_FLOOR + 0.84, tz - 0.50, tz + 0.50)

    # Signature Refectory walls: rhythmic series of 15 tall slender recessed lancet windows per side!
    n_slits = 15
    dx_s = (rx1 - rx0 - 1.2) / n_slits
    for wz, s_out in ((rz0, -1.0), (rz1, 1.0)):
        # Continuous lower dado wall & upper wall cornice
        yield "ashlar", block(rx0, rx1, Y_T3_FLOOR, Y_T3_FLOOR + 2.2, wz - 0.45, wz + 0.45)
        yield "ashlar", block(rx0, rx1, Y_REF_EAVE - 1.2, Y_REF_EAVE + 0.3, wz - 0.45, wz + 0.45)
        yield "carving", block(rx0 - 0.2, rx1 + 0.2, Y_REF_EAVE, Y_REF_EAVE + 0.38, wz - 0.62, wz + 0.62)
        for j in range(n_slits + 1):
            px = rx0 + 0.6 + j * dx_s
            # Deep inward-projecting stone fin pier (creating the famous Refectory indirect-light baffle!)
            yield "limestone", block(px - 0.26, px + 0.26, Y_T3_FLOOR + 2.1, Y_REF_EAVE - 1.1, wz - 0.55, wz + 0.55)
            if j < n_slits:
                sx_mid = px + 0.5 * dx_s
                yield from gothic_lancet_window(
                    sx_mid,
                    Y_T3_FLOOR + 2.2,
                    wz,
                    dx_s - 0.55,
                    Y_REF_EAVE - Y_T3_FLOOR - 3.5,
                    n_lancets=1,
                    depth=0.30,
                    axis="z",
                    n_transoms=4,
                    glass_roles=("glass_gold", "glass_blue"),
                )

    # Refectory East & West gable end walls + tall triple-lancet East window
    for x_g, has_win in ((rx0, False), (rx1, True)):
        yield "ashlar", block(x_g - 0.48, x_g + 0.48, Y_T3_FLOOR, Y_REF_EAVE, rz0 - 0.4, rz1 + 0.4)
        # Triangular masonry gable rising to Y_REF_RIDGE
        for j in range(7):
            t0, t1 = j / 7.0, (j + 1) / 7.0
            hw0 = (r_half_z + 0.4) * (1.0 - t0)
            hw1 = max(0.25, (r_half_z + 0.4) * (1.0 - t1))
            ya = Y_REF_EAVE + t0 * (Y_REF_RIDGE - Y_REF_EAVE)
            yb = Y_REF_EAVE + t1 * (Y_REF_RIDGE - Y_REF_EAVE)
            yield "ashlar", hexa(
                (x_g - 0.45, ya, r_mid_z - hw0), (x_g + 0.45, ya, r_mid_z - hw0),
                (x_g - 0.45, yb, r_mid_z - hw1), (x_g + 0.45, yb, r_mid_z - hw1),
                (x_g - 0.45, ya, r_mid_z + hw0), (x_g + 0.45, ya, r_mid_z + hw0),
                (x_g - 0.45, yb, r_mid_z + hw1), (x_g + 0.45, yb, r_mid_z + hw1),
            )
        # Finial cross atop gable
        yield "carving", frustum(0.24, 0.06, Y_REF_RIDGE, Y_REF_RIDGE + 1.6, x_g, r_mid_z, sections=6)
        if has_win:
            yield from gothic_lancet_window(
                x_g + 0.32,
                Y_T3_FLOOR + 2.4,
                r_mid_z,
                5.4,
                7.6,
                n_lancets=3,
                depth=0.28,
                axis="x",
                n_transoms=4,
                glass_roles=("glass_blue", "glass_gold", "glass_red"),
            )

    # Exposed Curved Oak Barrel-Vault Timber Ceiling inside the Refectory!
    for j in range(14):
        tx = rx0 + 1.1 + j * ((rx1 - rx0 - 2.2) / 13.0)
        # Semicircular/pointed timber arch rib spanning Z from rz0 to rz1
        arc = pointed_arch_points(2.0 * (r_half_z - 0.35), 4.8, n_half=6)
        pts = [(tx, Y_REF_EAVE - 0.5 + y, r_mid_z + u) for u, y in arc]
        yield from rib_chain(pts, 0.22, 0.28, "oak", ref_normal=(1, 0, 0))
        # Tie beam & king post above barrel ceiling
        yield "timber", block(tx - 0.11, tx + 0.11, Y_REF_EAVE - 0.3, Y_REF_EAVE - 0.05, rz0 + 0.3, rz1 - 0.3)

    # Steep Norman Coursed Slate Roof over the Refectory (y = 32.8 to 39.2 m)
    n_c = 7
    for sz in (-1.0, 1.0):
        for jc in range(n_c):
            t0, t1 = jc / n_c, (jc + 1) / n_c
            z0 = r_mid_z + sz * ((r_half_z + 0.75) * (1.0 - t0))
            z1 = r_mid_z + sz * ((r_half_z + 0.75) * (1.0 - t1))
            y0 = Y_REF_EAVE - 0.1 + t0 * (Y_REF_RIDGE - Y_REF_EAVE + 0.1)
            y1 = Y_REF_EAVE - 0.1 + t1 * (Y_REF_RIDGE - Y_REF_EAVE + 0.1)
            for ix in range(9):
                xa = rx0 + ix * ((rx1 - rx0) / 9.0)
                xb = xa + (rx1 - rx0) / 9.0
                yield "slate", hexa(
                    (xa, y0, z0), (xb, y0, z0),
                    (xa, y0 + 0.26, z0), (xb, y0 + 0.26, z0),
                    (xa, y1, z1), (xb, y1, z1),
                    (xa, y1 + 0.26, z1), (xb, y1 + 0.26, z1),
                )
    yield "lead", block(rx0 - 0.2, rx1 + 0.2, Y_REF_RIDGE - 0.1, Y_REF_RIDGE + 0.35, r_mid_z - 0.22, r_mid_z + 0.22)


def _north_cliff_buttresses():
    """Eleven towering vertical stepped Normandy granite buttresses marching across the sheer north facade."""
    for k, x in enumerate(PIER_XS):
        # West half rises to Cloister parapet (y = 30.2); East half soars to Refectory eave (y = 34.4)!
        is_east = k >= 5
        top_y = Y_REF_EAVE + 1.4 if is_east else Y_T3_FLOOR + 7.6
        # Four colossal weathered buttress tiers plunging down to the granite reef (y = 1.6 m!)
        tiers = [
            (1.6, Y_T1_CROWN + 0.5, 3.25),
            (Y_T1_CROWN + 0.5, Y_T2_CROWN + 0.5, 2.45),
            (Y_T2_CROWN + 0.5, top_y - 2.2, 1.75),
            (top_y - 2.2, top_y, 1.25),
        ]
        for y0, y1, proj in tiers:
            yield "buttress", block(x - 0.62, x + 0.62, y0, y1, Z_NORTH - proj, Z_NORTH - 0.35)
            yield "granite", block(x - 0.70, x + 0.70, y1 - 0.26, y1 + 0.08, Z_NORTH - proj - 0.10, Z_NORTH - 0.30)
        # Weathered stone pinnacle cap atop every cliff buttress
        yield "carving", frustum(0.68, 0.10, top_y, top_y + 2.4, x, Z_NORTH - 0.82, sections=4, phase=pi / 4.0)


def members():
    """Yield all watertight solid (role, trimesh.Trimesh) members of Mont-Saint-Michel La Merveille."""
    yield from _cliff_and_tidal_base()
    yield from _tier1_cellar_and_almonry()
    yield from _tier2_knights_and_guests_halls()
    yield from _tier3_cloister_and_refectory()
    yield from _north_cliff_buttresses()
