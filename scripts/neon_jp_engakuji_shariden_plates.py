"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Engaku-ji Shariden Reliquary Hall.

Run: python -m scripts.neon_jp_engakuji_shariden_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_engakuji_shariden as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "engakuji_shariden"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.EBI_KORYO_STATION
    views = [
        ("exterior", [0.46, 0.30, -1.0], [0.0, 6.4, 0.0], 21.5, None),
        ("interior", [-0.50, 0.32, -1.0], [0.0, 5.8, 0.0], 17.5, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 6.8, 0.0], 20.5, (2, 0.15)),
        ("joinery", [0.68, 0.28, -0.74], [sx, sy + 0.15, sz - 0.30], 4.25, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cy > 0.1)
                & (cy < 12.6)
                & ~np.isin(roles, ["brace", "dark_wood", "taruki", "fascia", "plaster", "shoji"])
                & ~((roles == "gold") & (cy > 9.5))
            )
        if i == 3:
            # Isolate ONLY the explicit Kamakura Zenshuyo Ebi-koryo Shrimp-Beam & Tsumegumi Bracket Joint!
            is_ebi = (
                (np.abs(cx - sx) < 0.88)
                & (cz > sz - 1.55)
                & (cz < sz + 0.95)
                & (tri[:, :, 1].min(1) > sy - 1.62)
                & (tri[:, :, 1].max(1) < sy + 1.45)
                & np.isin(roles, ["stilt", "hashira", "keta", "kanawa_a", "kusabi", "shachi_sen", "masu", "hijiki", "makito"])
            )
            # Exclude lower perimeter mokoshi keta & neighboring u=±1.2 mitesaki blocks below sy - 0.25
            is_ebi &= ~((np.isin(roles, ["keta", "masu", "hijiki", "makito"])) & (tri[:, :, 1].min(1) < sy - 0.25))
            is_ebi &= ~((np.isin(roles, ["masu", "hijiki", "makito"])) & (np.abs(cx - sx) > 0.70))
            keep = is_ebi
            t_exp = tri.copy()
            # Clean multi-axis explosion of the S-curved Ebi-koryo shrimp-beam & tsumegumi capital!
            t_exp[keep & (roles == "keta"), :, 1] += 0.14
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.42
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.42
            t_exp[keep & (roles == "kusabi"), :, 2] += 0.24
            t_exp[keep & np.isin(roles, ["masu", "hijiki", "makito"]), :, 1] += 0.78
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.05
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
