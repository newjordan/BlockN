"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Ryōan-ji Hōjō & 15-Stone Karesansui Garden.

Run: python -m scripts.neon_jp_ryoanji_karesansui_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_ryoanji_karesansui as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "ryoanji_karesansui"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.ENGAWA_SHIKII_STATION
    views = [
        ("exterior", [0.42, 0.44, -1.0], [0.0, 3.8, 0.8], 35.5, None),
        ("interior", [-0.46, 0.36, -1.0], [0.0, 4.0, 6.2], 25.5, (2, 1.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 4.4, 2.5], 32.0, (2, 5.4)),
        ("joinery", [0.54, 0.28, -1.0], [sx, sy + 0.92, sz - 0.15], 4.85, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 11.8)
                & (cz > 0.8)
                & (cy > 0.05)
                & (cy < 9.5)
                & (
                    (
                        ~np.isin(roles, ["brace", "dark_wood", "taruki", "fascia", "plaster", "dais", "kawara", "ridge"])
                        & ~((roles == "sill") & (cy > 6.5))
                    )
                    | ((roles == "dark_wood") & (cz > 8.5) & (cy < 2.6))
                )
            )
        if i == 3:
            # Isolate ONLY the explicit Hojo Engawa Veranda + Double-Grooved Shoji Track (Shikii) Joint!
            x_lo, x_hi = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
            z_lo, z_hi = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
            in_box = (
                (x_lo > sx - 1.42)
                & (x_hi < sx + 1.42)
                & (z_lo > sz - 1.32)
                & (z_hi < sz + 1.02)
                & (tri[:, :, 1].min(1) > -0.02)
                & (tri[:, :, 1].max(1) < sy + 1.65)
            )
            keep = in_box & np.isin(
                roles,
                ["sangi", "hashira", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen", "ari_o", "board", "shoji", "renji"],
            )
            t_exp = tri.copy()
            # Clean multi-axis architectural explosion of the Zen Engawa & grooved Shoji track!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.14
            t_exp[keep & (roles == "kusabi"), :, 0] += 0.34
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.14
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.34
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.62
            t_exp[keep & (roles == "board"), :, 1] += 0.56
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.88
            t_exp[keep & np.isin(roles, ["shoji", "renji"]), :, 1] += 0.96
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
