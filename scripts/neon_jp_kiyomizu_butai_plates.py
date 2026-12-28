"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kiyomizu-dera Butai Stage.

Run: python -m scripts.neon_jp_kiyomizu_butai_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kiyomizu_butai as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kiyomizu_butai"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Iconic cliffside 3/4 view looking up at the towering kakezukuri scaffold, Butai stage & sweeping Hondo roof!
    # Panel 2: Interior cutaway into Hondo sanctuary & under-stage kakezukuri lattice showing Kannon zushi shrine & roof truss
    # Panel 3: True orthogonal side section (along X!) slicing straight through the mountain slope, cliff truss, Butai & Hondo!
    # Panel 4: Exploded 3-axis Kakezukuri cross-pierced cliff-pillar joint (X-nuki + Z-nuki + twin tapered kusabi wedges)!
    kx, ky, kz = monument.KAKEZUKURI_STATION
    views = [
        ("exterior", [0.68, 0.28, -1.0], [0.0, 13.5, -1.5], 58.0, None),
        ("interior", [-0.54, 0.36, -1.0], [0.0, 18.0, 4.0], 34.0, (2, -3.5)),
        ("section", [-1.0, 0.0, 0.0], [0.0, 14.5, 0.0], 46.0, (0, 0.0)),
        ("joinery", [0.64, 0.36, -1.0], [kx, ky + 0.45, kz], 3.3, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -16.0)
                & (cx < 16.0)
                & (cy > 11.5)
                & ~((roles == "gold") & (cy > 26.5))
                & ~np.isin(roles, ["dark_wood", "soot", "taruki", "fascia", "plaster", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate the 3-axis Kakezukuri cross-pierced cliff-pillar joint at (7.2, 8.0, -10.8)!
            # Select by overlapping Y bounds (not centroid) so both end-caps of the lower & upper pillar shafts stay intact!
            y_lo = tri[:, :, 1].min(1)
            y_hi = tri[:, :, 1].max(1)
            keep = (
                (cx > kx - 1.9)
                & (cx < kx + 1.9)
                & (cz > kz - 1.7)
                & (cz < kz + 1.7)
                & (y_hi > ky - 0.5)
                & (y_lo < ky + 1.2)
                & np.isin(roles, ["hashira", "kanawa_a", "kanawa_b", "kusabi"])
            )
            t_exp = tri.copy()
            # Cleanly clamp both shaft end caps horizontally so saw-cut top & bottom are razor-flat!
            t_exp[keep, :, 1] = np.clip(t_exp[keep, :, 1], ky - 0.72, ky + 1.48)
            # Explode the X-tie along -X, the Z-tie along -Z, and draw BOTH tapered kusabi wedges cleanly out!
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.45
            t_exp[keep & (roles == "kanawa_b"), :, 2] -= 0.45
            wx_mask = keep & (roles == "kusabi") & (cy < ky + 0.45)
            wz_mask = keep & (roles == "kusabi") & (cy >= ky + 0.45)
            t_exp[wx_mask, :, 0] += 0.62
            t_exp[wx_mask, :, 1] += 0.08
            t_exp[wz_mask, :, 2] += 0.62
            t_exp[wz_mask, :, 1] += 0.14
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
