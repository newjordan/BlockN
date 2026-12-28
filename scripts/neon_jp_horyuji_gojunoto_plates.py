"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Horyu-ji Five-Storey Pagoda.

Run: python -m scripts.neon_jp_horyuji_gojunoto_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_horyuji_gojunoto as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "horyuji_gojunoto"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the iconic 2:1 tapering 5-storey silhouette, wind-bells & 9-ring sorin spire
    # Panel 2: Interior cutaway revealing the continuous seismic-damping shinbashira mast, stacked floor wells & Asuka brackets
    # Panel 3: True orthogonal section slicing right through the subterranean shinso stone, shinbashira core & towering sorin spire
    # Panel 4: Exploded Asuka Kumo-hijiki cloud-scroll stepped bracket complex (daito, hijiki, kumo-hijiki scroll & makito blocks)
    kx, ky, kz = monument.KUMO_STATION
    views = [
        ("exterior", [0.56, 0.26, -1.0], [0.0, 17.5, 0.0], 42.0, None),
        ("interior", [-0.55, 0.30, -1.0], [0.0, 14.5, 0.0], 26.0, (2, -1.2)),
        ("section", [0.0, 0.0, -1.0], [0.0, 17.5, 0.0], 40.0, (2, 0.0)),
        ("joinery", [0.76, 0.28, -0.82], [kx, ky + 0.95, kz - 0.35], 3.1, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            # Strip exterior roof tiles/plaster AND the hanging corner wind-bells attached to the stripped roof corners
            is_windbell = (np.abs(cx) > 3.4) & (np.abs(cz) > 3.4) & (cy > 5.0) & np.isin(roles, ["copper", "gold"])
            return ~is_windbell & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "dark_wood"])
        if i == 3:
            # Isolate ONLY the central Floor-2 south Asuka Kumo-hijiki cloud-scroll bracket at (0.0, 10.60, -4.60)!
            # Sculpted kumo-hijiki sits strictly at |x| <= 0.12*0.90 = 0.11; exclude neighboring Tier-3 veranda balusters!
            in_box = (
                (np.abs(cx - kx) < 0.78)
                & (cy >= ky - 0.02)
                & (cy < ky + 1.25)
                & (cz > kz - 1.35)
                & (cz < kz + 0.65)
            )
            is_baluster = (roles == "vermilion") & (np.abs(cx - kx) > 0.14)
            is_giboshi = (roles == "gold") & (np.abs(cx - kx) > 0.60) & (cy > ky + 0.70)
            keep = in_box & ~is_baluster & ~is_giboshi & np.isin(roles, ["masu", "hijiki", "vermilion", "gold"])
            t_exp = tri.copy()
            low_hijiki = keep & (roles == "hijiki") & (cy < ky + 0.50)
            high_hijiki = keep & (roles == "hijiki") & (cy >= ky + 0.50)
            low_makito = keep & (roles == "gold") & (cy < ky + 0.52)
            high_makito = keep & (roles == "gold") & (cy >= ky + 0.52)
            t_exp[low_hijiki, :, 1] += 0.20
            t_exp[low_makito, :, 1] += 0.28
            t_exp[keep & (roles == "vermilion"), :, 1] += 0.54
            t_exp[high_makito, :, 1] += 0.80
            t_exp[high_hijiki, :, 1] += 1.04
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
