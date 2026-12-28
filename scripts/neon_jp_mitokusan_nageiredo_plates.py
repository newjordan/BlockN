"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Mitokusan Nageire-dō Cliff Sanctuary.

Run: python -m scripts.neon_jp_mitokusan_nageiredo_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_mitokusan_nageiredo as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "mitokusan_nageiredo"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.NAGEIRE_STILT_STATION
    views = [
        ("exterior", [0.42, 0.24, -1.0], [0.0, 8.6, 0.4], 25.5, None),
        ("interior", [-0.48, 0.30, -1.0], [0.2, 6.8, 0.6], 15.8, (2, -2.8)),
        ("section", [1.0, 0.0, 0.0], [0.0, 8.8, 0.8], 24.5, (0, 0.0)),
        ("joinery", [0.56, 0.28, -1.0], [sx + 0.35, sy - 1.05, sz + 0.15], 5.55, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 6.0)
                & (cz < 3.6)
                & (cy > 2.0)
                & (cy < 12.6)
                & ~np.isin(roles, ["ishi", "cellar", "moss", "brace", "dark_wood", "taruki", "fascia", "plaster"])
                & ~((roles == "gold") & (cy > 10.0))
            )
        if i == 2:
            # Slice away the foreground +X cliff buttress so the recessed cave & Nageire-do sanctuary shine in true section!
            return cx < 5.6
        if i == 3:
            # Isolate ONLY the explicit Nageire-do Cliffside Stilt Socket + Crossed Nuki + Veranda Outrigger!
            x_lo, x_hi = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
            z_lo, z_hi = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
            in_box = (
                (x_lo > sx - 0.57)
                & (x_hi < sx + 1.47)
                & (z_lo > sz - 1.07)
                & (z_hi < sz + 1.47)
                & (tri[:, :, 1].min(1) > 2.15)
                & (tri[:, :, 1].max(1) < sy + 0.20)
            )
            keep = in_box & np.isin(
                roles,
                ["sangi", "hashira", "kanawa_a", "kanawa_b", "kusabi", "ari_o", "keta", "shachi_sen", "joist", "board"],
            )
            # Exclude balustrade balusters above deck & neighboring veranda board/keta end-caps
            keep &= ~((roles == "hashira") & (tri[:, :, 1].min(1) > sy - 0.50))
            keep &= ~((roles == "board") & ((np.abs(cx - (sx + 0.47)) > 0.72) | (z_hi > sz + 0.35)))
            keep &= ~((roles == "keta") & ((np.abs(cx - (sx + 0.45)) > 0.72) | (z_lo < sz - 0.16) | (z_hi > sz + 0.16)))
            t_exp = tri.copy()
            # Clean multi-axis explosion of the cliffside Kakezukuri stilt & cantilevered outrigger!
            t_exp[keep & (roles == "kanawa_a"), :, 0] += 0.28
            t_exp[keep & (roles == "kanawa_b"), :, 2] += 0.28
            t_exp[keep & (roles == "kusabi"), :, 0] -= 0.26
            t_exp[keep & (roles == "kusabi"), :, 2] -= 0.26
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.24
            t_exp[keep & (roles == "keta"), :, 1] += 0.54
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.88
            t_exp[keep & (roles == "joist"), :, 1] += 0.82
            t_exp[keep & (roles == "board"), :, 1] += 1.16
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
