"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Hōryū-ji Chūmon Inner Gate.

Run: python -m scripts.neon_jp_horyuji_chumon_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_horyuji_chumon as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "horyuji_chumon"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.ASUKA_PORTAL_STATION
    views = [
        ("exterior", [0.42, 0.34, -1.0], [0.0, 6.2, 0.0], 39.0, None),
        ("interior", [-0.52, 0.38, -1.0], [0.0, 6.4, 0.0], 19.5, (2, -1.4)),
        ("section", [0.0, 0.0, -1.0], [0.0, 7.6, 0.0], 36.0, (2, -0.35)),
        ("joinery", [0.48, 0.36, -1.0], [sx, sy + 0.42, sz + 0.15], 3.35, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 7.25)
                & (cy > 0.2)
                & (cy < 13.8)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge", "plaster"])
                & ~((roles == "gold") & ((cy > 12.5) | (np.abs(cx) > 6.5)))
            )
        if i == 3:
            # Isolate ONLY the explicit central entasis portal column head + ari-tsugi lintel + kumo-hijiki!
            is_joint = (
                (np.abs(cx - sx) < 1.42)
                & (cz > sz - 1.25)
                & (cz < sz + 1.25)
                & (tri[:, :, 1].min(1) > sy - 1.05)
                & (tri[:, :, 1].max(1) < sy + 1.22)
                & np.isin(roles, ["hashira", "sill", "ari_o", "ari_me", "shachi_sen", "nuki", "kusabi", "masu", "hijiki", "makito"])
            )
            keep = is_joint
            t_exp = tri.copy()
            # Clean multi-axis explosion of the Asuka central portal joint!
            t_exp[keep & (roles == "ari_o"), :, 0] -= 0.44
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.28
            t_exp[keep & (roles == "ari_me"), :, 0] += 0.44
            t_exp[keep & (roles == "ari_me"), :, 1] += 0.28
            t_exp[keep & (roles == "nuki"), :, 2] += 0.34
            t_exp[keep & (roles == "nuki"), :, 1] += 0.28
            t_exp[keep & (roles == "kusabi"), :, 2] -= 0.38
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.28
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.78
            t_exp[keep & np.isin(roles, ["masu", "hijiki", "makito"]), :, 1] += 0.74
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
