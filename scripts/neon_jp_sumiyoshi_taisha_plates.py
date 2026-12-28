"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Sumiyoshi Taisha Grand Shrine.

Run: python -m scripts.neon_jp_sumiyoshi_taisha_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_sumiyoshi_taisha as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "sumiyoshi_taisha"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.SUMIYOSHI_RIDGE_STATION
    views = [
        ("exterior", [0.54, 0.34, -1.0], [0.0, 4.4, -1.2], 29.5, None),
        ("interior", [-0.54, 0.36, -1.0], [0.0, 4.8, 4.4], 15.8, (2, 0.2)),
        ("section", [1.0, 0.0, 0.0], [0.0, 5.2, -1.0], 29.0, (0, 0.0)),
        ("joinery", [0.56, 0.32, -1.0], [sx, sy + 0.42, sz + 0.35], 5.65, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 4.5)
                & (cz > -2.8)
                & (cz < 9.5)
                & (cy > 1.2)
                & (cy < 10.6)
                & ~np.isin(roles, ["brace", "taruki", "barge", "dark_wood", "plaster"])
                & ~((roles == "gold") & (cy > 8.6))
            )
        if i == 3:
            # Isolate ONLY the explicit Sumiyoshi straight-gable ridge apex + crossed chigi + katsuogi!
            is_apex = (
                (np.abs(cx - sx) < 2.20)
                & (cz > sz - 0.65)
                & (cz < sz + 1.62)
                & (tri[:, :, 1].min(1) > sy - 2.15)
                & (tri[:, :, 1].max(1) < sy + 1.85)
                & np.isin(roles, ["hashira", "nuki", "kanawa_a", "kanawa_b", "spine", "ari_o", "ari_me", "kusabi", "shachi_sen", "gold"])
            )
            keep = is_apex
            t_exp = tri.copy()
            # Clean multi-axis architectural explosion of the straight-gable apex & crossed Chigi!
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.28
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.28
            t_exp[keep & (roles == "spine"), :, 1] += 0.36
            t_exp[keep & (roles == "ari_o"), :, 0] -= 0.22
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.72
            t_exp[keep & (roles == "ari_me"), :, 0] += 0.22
            t_exp[keep & (roles == "ari_me"), :, 1] += 0.72
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.98
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.32
            t_exp[keep & (roles == "gold"), :, 1] += 0.92
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
