"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Fushimi Inari-taisha & Senbon Torii.

Run: python -m scripts.neon_jp_fushimi_inari_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_fushimi_inari as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "fushimi_inari"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.MYOJIN_TORII_STATION
    views = [
        ("exterior", [0.46, 0.38, -1.0], [0.0, 5.2, 2.2], 35.5, None),
        ("interior", [-0.50, 0.36, -1.0], [0.0, 5.4, -4.2], 16.5, (2, -6.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 5.8, 2.5], 34.5, (0, 2.35)),
        ("joinery", [0.42, 0.28, -1.0], [sx, sy - 0.55, sz], 5.65, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 6.0)
                & (cz > -7.2)
                & (cz < -1.2)
                & (cy > 1.0)
                & (cy < 12.2)
                & ~np.isin(roles, ["brace", "dark_wood", "taruki", "fascia", "plaster"])
                & ~((roles == "gold") & (cy > 10.2))
            )
        if i == 3:
            # Isolate ONLY the explicit signature Myojin-torii Crown Joinery at (-2.35, 5.10, 1.40)!
            is_torii = (
                (np.abs(cx - sx) < 2.08)
                & (np.abs(cz - sz) < 0.36)
                & (tri[:, :, 1].min(1) > sy - 3.90)
                & (tri[:, :, 1].max(1) < sy + 0.65)
                & np.isin(roles, ["sangi", "hoop", "hashira", "kusabi", "kanawa_a", "king", "gold", "kanawa_b", "ari_o", "shachi_sen"])
            )
            keep = is_torii
            t_exp = tri.copy()
            # Clean multi-axis architectural explosion of the Myojin-torii crown!
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.36
            t_exp[keep & (roles == "kusabi"), :, 2] += 0.34
            t_exp[keep & (roles == "king"), :, 1] += 0.32
            t_exp[keep & (roles == "gold"), :, 1] += 0.32
            t_exp[keep & (roles == "gold"), :, 2] -= 0.24
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.42
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.84
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.24
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
