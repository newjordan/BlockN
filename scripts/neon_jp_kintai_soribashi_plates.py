"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kintaikyo Five-Arch Bridge.

Run: python -m scripts.neon_jp_kintai_soribashi_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kintai_soribashi as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kintai_soribashi"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Sweeping 3/4 view across the Nishiki River showcasing all 5 soaring wooden arches & 4 cutwater stone piers!
    # Panel 2: Dramatic underside/cutaway view of the central self-supporting 5-layer stepped arch-rib lattice!
    # Panel 3: True orthogonal elevation-section revealing the iconic 5-arch brocade silhouette & cutwater prows!
    # Panel 4: Exploded Kintaikyo multi-layer arch-rib stack + transverse harigi ties + iron hoops + golden kusabi wedges!
    ax, ay, az = monument.ARCH_JOINERY_STATION
    views = [
        ("exterior", [0.36, 0.34, -1.0], [0.0, 4.5, 0.0], 112.0, None),
        ("interior", [0.52, -0.22, -1.0], [0.0, 7.6, 0.0], 26.0, None),
        ("section", [0.0, 0.0, -1.0], [0.0, 5.2, 0.0], 118.0, (2, 0.0)),
        ("joinery", [0.56, 0.38, -1.0], [ax, ay + 0.10, az], 4.2, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            # Strip pedestrian deck treads & railings on the central arch so the 5-layer stepped rib truss & braces shine!
            return (
                (cx > -15.5)
                & (cx < 15.5)
                & ~np.isin(roles, ["tread", "hashira", "dark_wood", "bronze", "water"])
            )
        if i == 3:
            # Isolate ONLY the explicit crown kintai_rib_interlock_module at (0.0, 8.55..9.6, 0.0)!
            # Crown module ties sit strictly at |x| in [0.56, 0.88], whereas neighboring bridge ties sit at |x| = 1.0 ± 0.13!
            x_lo = tri[:, :, 0].min(1)
            x_hi = tri[:, :, 0].max(1)
            z_lo = tri[:, :, 2].min(1)
            z_hi = tri[:, :, 2].max(1)
            is_rib = np.isin(roles, ["kanawa_a", "kanawa_b"])
            is_crown_tie = (
                np.isin(roles, ["nuki", "hoop", "kusabi"])
                & (x_lo > -0.87)
                & (x_hi < 0.87)
                & (z_lo > -1.02)
                & (z_hi < 1.02)
                & (cy > 8.2)
                & (cy < 10.0)
            )
            keep = is_rib | is_crown_tie
            t_exp = tri.copy()
            y0 = ay - 0.65
            for layer in range(4):
                lm = is_rib & (cy >= y0 + layer * 0.26 - 0.02) & (cy < y0 + (layer + 1) * 0.26 + 0.02)
                t_exp[lm, :, 1] += 0.20 * layer
            t_exp[keep & (roles == "nuki") & (cy < y0 + 0.2), :, 1] -= 0.34
            t_exp[keep & (roles == "nuki") & (cy > y0 + 0.8), :, 1] += 0.88
            t_exp[keep & (roles == "kusabi"), :, 1] += 1.16
            t_exp[keep & (roles == "hoop"), :, 2] += np.where(cz[keep & (roles == "hoop")] > 0, 0.34, -0.34)[:, None]
            t_exp[keep & (roles == "hoop"), :, 1] += 0.28
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
