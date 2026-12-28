"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Nanzen-ji Sanmon Zen Gate.

Run: python -m scripts.neon_jp_nanzenji_sanmon_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_nanzenji_sanmon as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "nanzenji_sanmon"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the colossal dark-zelkova gate, open triple portals, Goemon's balcony & soaring roof!
    # Panel 2: Interior cutaway exposing the 18 massive zelkova columns, yamaro stairs, upper Shaka & 16 Arhats sanctuary & dense tsumegumi!
    # Panel 3: True orthogonal section slicing straight across both yamaro stair wings, open portals, upper sanctuary & towering roof!
    # Panel 4: Exploded Zenshuyo Tsumegumi twin intercolumnar brackets + stepped Daiwa crown plate + Kashiranuki + carved Kibana nose!
    tx, ty, tz = monument.TSUMEGUMI_STATION
    views = [
        ("exterior", [0.46, 0.32, -1.0], [0.0, 11.2, 0.0], 46.0, None),
        ("interior", [-0.52, 0.34, -1.0], [0.0, 10.2, 0.0], 30.0, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 11.8, 0.0], 42.0, (2, 0.0)),
        ("joinery", [0.48, 0.34, -1.0], [tx, ty + 1.05, tz - 0.35], 3.85, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return ~((roles == "gold") & (cy > 20.0)) & ~((roles == "sangi") & (cy > 20.0)) & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge", "dark_wood", "shoji", "hoop"])
        if i == 3:
            # Isolate ONLY the explicit central south Zenshuyo Tsumegumi bay at (0.0, 12.60, -4.6)!
            keep = (
                (np.abs(cx - tx) < 1.50)
                & (cy >= ty - 0.05)
                & (cy < ty + 2.25)
                & (cz > tz - 1.65)
                & (cz < tz + 0.90)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "kusabi", "masu", "makito", "hijiki", "odaruki"])
            )
            t_exp = tri.copy()
            # Clean vertical explosion: Kashiranuki stays at base; carved Kibana pulls forward; Daiwa plate +0.26;
            # Twin intercolumnar Mitesaki brackets +0.62; diagonal Odaruki tail-rafters +0.96!
            t_exp[keep & (roles == "kusabi"), :, 2] -= 0.42
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.26
            t_exp[keep & np.isin(roles, ["masu", "makito", "hijiki"]), :, 1] += 0.62
            t_exp[keep & (roles == "odaruki"), :, 1] += 0.96
            t_exp[keep & (roles == "odaruki"), :, 2] -= 0.14
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
