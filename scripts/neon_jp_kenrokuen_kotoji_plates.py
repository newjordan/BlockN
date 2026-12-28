"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kenroku-en Kotoji-tōrō & Yukitsuri.

Run: python -m scripts.neon_jp_kenrokuen_kotoji_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kenrokuen_kotoji as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kenrokuen_kotoji"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.YUKITSURI_MAST_STATION
    views = [
        ("exterior", [0.44, 0.36, -1.0], [0.2, 3.6, 0.2], 27.5, None),
        ("interior", [-0.52, 0.36, -1.0], [5.6, 3.8, 3.5], 13.8, (2, 0.1)),
        ("section", [0.0, 0.0, -1.0], [0.2, 4.2, 0.5], 25.5, (2, -1.65)),
        ("joinery", [0.54, 0.28, -1.0], [sx, sy + 0.12, sz], 4.25, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > 1.2)
                & (cx < 10.0)
                & (cz > -0.2)
                & (cz < 7.2)
                & (cy > -0.1)
                & (cy < 8.4)
                & ~np.isin(roles, ["brace", "taruki", "fascia", "plaster", "water", "moss"])
                & ~((roles == "dark_wood") & (cy > 5.2))
                & ~((roles == "sill") & (cy > 5.2))
            )
        if i == 3:
            # Isolate ONLY the explicit Yukitsuri Mast Crown + Cross-Arms + Rope Anchor Ring + Warabochi Cap!
            is_crown = (
                (np.abs(cx - sx) < 1.35)
                & (np.abs(cz - sz) < 1.35)
                & (tri[:, :, 1].min(1) > sy - 1.62)
                & (tri[:, :, 1].max(1) < sy + 0.72)
                & np.isin(roles, ["shinbashira", "kanawa_a", "kanawa_b", "kusabi", "hoop", "ari_o", "tatami", "shachi_sen"])
            )
            keep = is_crown
            t_exp = tri.copy()
            # Clean vertical explosion of the Yukitsuri conical snow-guard mast crown!
            t_exp[keep & (roles == "kanawa_a"), :, 0] += 0.22
            t_exp[keep & (roles == "kanawa_b"), :, 2] -= 0.22
            t_exp[keep & (roles == "kusabi"), :, 1] -= 0.22
            t_exp[keep & (roles == "hoop"), :, 1] += 0.26
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.26
            t_exp[keep & (roles == "tatami"), :, 1] += 0.62
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.96
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
