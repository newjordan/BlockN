"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Hikone Castle Gabled Keep.

Run: python -m scripts.neon_jp_hikone_tenshu_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_hikone_tenshu as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "hikone_tenshu"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.KATOU_KARAHAFU_STATION
    views = [
        ("exterior", [0.44, 0.34, -1.0], [-1.5, 10.6, 0.0], 37.5, None),
        ("interior", [-0.52, 0.36, -1.0], [0.0, 14.2, 0.0], 19.5, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [-1.5, 11.4, 0.0], 35.5, (2, 0.0)),
        ("joinery", [0.46, 0.28, -1.0], [sx, sy + 0.52, sz], 5.65, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 7.2)
                & (cy > 5.8)
                & (cy < 23.2)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge", "plaster", "shachi", "renji", "shoji", "sill"])
                & ~((roles == "dark_wood") & (cy < 16.4))
                & ~((roles == "gold") & ((cy > 18.8) | (np.abs(cx) > 4.6) | (np.abs(cz) > 4.1)))
            )
        if i == 3:
            # Isolate ONLY the explicit Tier-2 Karahafu undulating barge-arch & Katomado cusped frame!
            is_frame = (
                (np.abs(cx - sx) < 1.85)
                & (np.abs(cz - sz) < 0.35)
                & (tri[:, :, 1].min(1) > sy - 1.72)
                & (tri[:, :, 1].max(1) < sy + 1.85)
                & np.isin(roles, ["sill", "hashira", "kanawa_a", "kanawa_b", "kusabi", "ari_o", "ari_me", "shachi_sen", "gold"])
            )
            keep = is_frame
            t_exp = tri.copy()
            # Clean multi-axis explosion of the Katomado cusped arch & undulating Karahafu ribs!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.22
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.56
            t_exp[keep & (roles == "kusabi"), :, 2] -= 0.34
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.56
            t_exp[keep & (roles == "ari_o"), :, 0] -= 0.28
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.92
            t_exp[keep & (roles == "ari_me"), :, 0] += 0.28
            t_exp[keep & (roles == "ari_me"), :, 1] += 0.92
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.38
            t_exp[keep & (roles == "gold"), :, 2] -= 0.38
            t_exp[keep & (roles == "gold"), :, 1] += 0.92
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
