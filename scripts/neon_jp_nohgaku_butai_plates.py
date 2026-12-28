"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kita-Nōbutai Classical Noh Stage.

Run: python -m scripts.neon_jp_nohgaku_butai_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_nohgaku_butai as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "nohgaku_butai"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.NOH_RESONANCE_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [-3.2, 4.2, 1.4], 27.5, None),
        ("interior", [0.44, 0.36, -1.0], [0.8, 3.8, 1.2], 14.8, (2, -3.5)),
        ("section", [0.0, 0.0, -1.0], [-2.5, 4.6, 1.5], 25.0, (2, 1.25)),
        ("joinery", [0.56, 0.42, -1.0], [sx + 0.65, sy - 0.10, sz + 0.65], 3.15, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (tri[:, :, 0].min(1) > -3.50)
                & (tri[:, :, 0].max(1) < 5.20)
                & (cy > -0.05)
                & (cy < 9.5)
                & (
                    ~np.isin(roles, ["brace", "dark_wood", "taruki", "fascia", "plaster", "gold"])
                    | ((roles == "brace") & (cz > 5.0) & (cy < 5.2))
                    | ((roles == "moss") & (cz > 5.0) & (cy < 5.2))
                )
            )
        if i == 3:
            # Isolate ONLY the Metsuke-bashira corner post + kamachi sill joint + joists + floorboards + resonance jar!
            x_hi = tri[:, :, 0].max(1)
            z_hi = tri[:, :, 2].max(1)
            in_box = (
                (tri[:, :, 0].min(1) > sx - 0.32)
                & (x_hi < sx + 1.66)
                & (tri[:, :, 2].min(1) > sz - 0.32)
                & (z_hi < sz + 1.63)
                & (tri[:, :, 1].min(1) > -0.02)
                & (tri[:, :, 1].max(1) < sy + 1.10)
            )
            keep = in_box & np.isin(
                roles,
                ["sangi", "hashira", "kanawa_a", "kanawa_b", "shachi_sen", "kusabi", "joist", "board", "bronze"],
            )
            # Exclude any neighboring pier pad outside the corner post or jar tripod
            keep &= ~((roles == "sangi") & ((x_hi > sx + 1.48) | (z_hi > sz + 1.48)))
            t_exp = tri.copy()
            # Clean vertical + directional explosion exposing the corner mortise, joists, boards & acoustic jar!
            t_exp[keep & (roles == "kanawa_a"), :, 0] += 0.22
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.14
            t_exp[keep & (roles == "kanawa_b"), :, 2] += 0.22
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.04
            t_exp[keep & (roles == "shachi_sen"), :, 0] -= 0.34
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.14
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.42
            t_exp[keep & (roles == "joist"), :, 1] += 0.44
            t_exp[keep & (roles == "board"), :, 1] += 0.80
            t_exp[keep & (roles == "bronze"), :, 1] -= 0.14
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
