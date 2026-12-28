"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Nijō Castle Ninomaru Palace.

Run: python -m scripts.neon_jp_nijo_ninomaru_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_nijo_ninomaru as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "nijo_ninomaru"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.UGUISU_BARI_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [0.0, 4.6, -1.4], 31.5, None),
        ("interior", [-0.50, 0.38, -1.0], [0.0, 4.2, 2.8], 21.5, (2, -2.2)),
        ("section", [0.0, 0.0, -1.0], [0.0, 4.8, 1.5], 28.0, (2, 2.6)),
        ("joinery", [0.54, 0.32, -1.0], [sx, sy - 0.15, sz], 3.45, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cz > -2.5)
                & (cy > 0.1)
                & (cy < 9.6)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge", "plaster"])
                & ~((roles == "gold") & (cy > 7.5))
            )
        if i == 3:
            # Isolate ONLY the explicit Uguisu-bari Nightingale Floor anti-assassin mechanism!
            x_lo, x_hi = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
            z_lo, z_hi = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
            in_box = (
                (x_lo > sx - 1.32)
                & (x_hi < sx + 1.32)
                & (z_lo > sz - 1.00)
                & (z_hi < sz + 1.00)
                & (tri[:, :, 1].min(1) > -0.02)
                & (tri[:, :, 1].max(1) < sy + 0.15)
            )
            keep = in_box & np.isin(
                roles,
                ["sangi", "hashira", "kanawa_a", "kanawa_b", "kusabi", "hoop", "shachi_sen", "board"],
            )
            t_exp = tri.copy()
            # Clean vertical explosion revealing the V-shaped iron chirp-clamps & nails beneath the floorboards!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.12
            t_exp[keep & (roles == "hoop"), :, 1] -= 0.16
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.28
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.42
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.62
            t_exp[keep & (roles == "board"), :, 1] += 0.92
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
