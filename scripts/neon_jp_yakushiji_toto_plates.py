"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Yakushi-ji Tōtō East Pagoda.

Run: python -m scripts.neon_jp_yakushiji_toto_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_yakushiji_toto as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "yakushiji_toto"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.MOKOSHI_CANTILEVER_STATION
    views = [
        ("exterior", [0.52, 0.24, -1.0], [0.0, 13.8, 0.0], 33.5, None),
        ("interior", [-0.52, 0.24, -1.0], [0.0, 14.2, 0.0], 31.5, (2, -1.8)),
        ("section", [0.0, 0.0, -1.0], [0.0, 14.2, 0.0], 32.5, (2, 0.0)),
        ("joinery", [0.68, 0.28, -0.74], [sx, sy + 0.35, sz + 0.55], 4.85, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cy > 0.2)
                & (cy < 28.8)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "dark_wood"])
            )
        if i == 3:
            # Isolate ONLY the explicit Mokoshi Pent-Roof Cantilever & Main Pillar Joint!
            is_mok = (
                (np.abs(cx - sx) < 0.78)
                & (cz > sz - 0.88)
                & (cz < sz + 1.95)
                & (tri[:, :, 1].min(1) > sy - 1.42)
                & (tri[:, :, 1].max(1) < sy + 1.72)
                & np.isin(roles, ["hashira", "stilt", "kanawa_a", "kusabi", "keta", "kanawa_b", "shachi_sen", "masu", "hijiki"])
            )
            keep = is_mok
            t_exp = tri.copy()
            # Clean multi-axis explosion of the "Frozen Music" mokoshi pent-roof cantilever!
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.26
            t_exp[keep & (roles == "kusabi"), :, 0] += 0.36
            t_exp[keep & (roles == "keta"), :, 1] += 0.22
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.48
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.82
            t_exp[keep & np.isin(roles, ["masu", "hijiki"]), :, 1] += 0.42
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
