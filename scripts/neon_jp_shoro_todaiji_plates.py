"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Tōdai-ji Shōrō Great Belfry.

Run: python -m scripts.neon_jp_shoro_todaiji_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_shoro_todaiji as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "shoro_todaiji"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.BELL_YOKE_STATION
    views = [
        ("exterior", [0.48, 0.32, -1.0], [0.0, 6.8, -0.4], 23.0, None),
        ("interior", [-0.52, 0.34, -1.0], [0.0, 6.8, -0.3], 17.5, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 7.2, 0.0], 21.5, (2, 0.0)),
        ("joinery", [0.54, 0.34, -1.0], [sx, sy + 0.05, sz], 4.25, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cy > 0.1)
                & (cy < 12.6)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge"])
                & ~((roles == "gold") & (cy > 10.5))
            )
        if i == 3:
            # Isolate ONLY the explicit central Bell-Suspension Yoke (Tsurigi) + Shackle + Ryuzu Bell Crown!
            is_yoke = (
                (np.abs(cx - sx) < 1.72)
                & (np.abs(cz - sz) < 1.15)
                & (tri[:, :, 1].min(1) > sy - 1.62)
                & (tri[:, :, 1].max(1) < sy + 0.78)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "ari_o", "kusabi", "hoop", "shachi_sen", "bronze"])
            )
            keep = is_yoke
            t_exp = tri.copy()
            # Clean vertical + directional explosion of the Great Bell suspension yoke!
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.24
            t_exp[keep & (roles == "kanawa_b"), :, 2] += 0.24
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.32
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.56
            t_exp[keep & (roles == "shachi_sen"), :, 0] -= 0.52
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.56
            t_exp[keep & (roles == "hoop"), :, 1] += 0.14
            t_exp[keep & (roles == "bronze"), :, 1] -= 0.32
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
