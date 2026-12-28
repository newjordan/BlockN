"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Katsura Imperial Villa.

Run: python -m scripts.neon_jp_katsura_rikyu_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_katsura_rikyu as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "katsura_rikyu"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.TSUKIMI_DAI_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [0.8, 3.6, -1.2], 27.5, None),
        ("interior", [-0.52, 0.38, -1.0], [-0.8, 3.4, -0.4], 14.5, (2, -3.5)),
        ("section", [0.0, 0.0, -1.0], [0.2, 3.6, 0.0], 25.0, (2, 0.8)),
        ("joinery", [0.54, 0.36, -1.0], [sx + 0.35, sy - 0.55, sz - 0.55], 4.25, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -4.5)
                & (cx < 3.2)
                & (cz > -5.2)
                & (cz < 3.2)
                & (cy > -0.05)
                & (cy < 8.6)
                & (
                    (
                        ~np.isin(roles, ["brace", "dark_wood", "taruki", "fascia", "plaster", "water", "moss"])
                        & ~((roles == "sill") & (cy > 6.0))
                    )
                    | ((roles == "dark_wood") & (cz > 1.9) & (cz < 2.8) & (cx > -2.0) & (cx < 2.4) & (cy < 5.0))
                )
            )
        if i == 3:
            # Isolate ONLY the explicit cantilevered Tsukimi-dai outrigger & floodplain stilt joint!
            x_lo, x_hi = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
            z_lo, z_hi = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
            in_box = (
                (x_lo > sx - 0.62)
                & (x_hi < sx + 1.50)
                & (z_lo > sz - 1.92)
                & (z_hi < sz + 1.24)
                & (tri[:, :, 1].min(1) > -0.02)
                & (tri[:, :, 1].max(1) < sy + 0.25)
            )
            keep = in_box & np.isin(
                roles,
                ["sangi", "hashira", "nuki", "kusabi", "kanawa_a", "kanawa_b", "shachi_sen", "joist", "tread"],
            )
            t_exp = tri.copy()
            # Clean multi-axis architectural explosion of the Sukiya moon-viewing outrigger!
            t_exp[keep & (roles == "nuki"), :, 2] += 0.26
            t_exp[keep & (roles == "kusabi"), :, 2] -= 0.34
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.28
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.68
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.50
            t_exp[keep & (roles == "joist"), :, 1] += 1.02
            t_exp[keep & (roles == "tread"), :, 1] += 1.38
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
