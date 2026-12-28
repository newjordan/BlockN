"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Grand Shrine Kaguraden & Ō-Shimenawa.

Run: python -m scripts.neon_jp_suwa_kaguraden_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_suwa_kaguraden as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "suwa_kaguraden"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.SHIMENAWA_PORCH_STATION
    views = [
        ("exterior", [0.46, 0.32, -1.0], [0.0, 6.4, -1.0], 31.5, None),
        ("interior", [-0.50, 0.36, -1.0], [0.0, 6.0, 0.0], 23.5, (2, -5.8)),
        ("section", [0.0, 0.0, -1.0], [0.0, 7.2, 0.0], 29.0, (2, 0.5)),
        ("joinery", [0.48, 0.30, -1.0], [sx, sy - 0.52, sz], 5.65, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cy > 0.2)
                & (cy < 12.6)
                & ~np.isin(roles, ["copper", "taruki", "fascia", "barge", "gable", "bronze", "plaster"])
                & ~((roles == "gold") & (cy > 6.8))
            )
        if i == 3:
            # Isolate ONLY the explicit Kanawa-tsugi Porch Lintel + O-Shimenawa Suspension Joint!
            x_lo, x_hi = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
            is_joint = (
                (np.abs(cx - sx) < 2.35)
                & (np.abs(cz - sz) < 0.85)
                & (tri[:, :, 1].min(1) > sy - 3.25)
                & (tri[:, :, 1].max(1) < sy + 1.35)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "king", "kusabi", "hoop", "tatami", "white_lacquer"])
            )
            # Keep only the 7 complete central O-Shimenawa coils (no partially-clipped neighbor wing coils!)
            is_joint &= ~((roles == "tatami") & ((x_lo < sx - 1.74) | (x_hi > sx + 1.74)))
            keep = is_joint
            t_exp = tri.copy()
            # Clean multi-axis explosion of the kanawa-tsugi scarf lintel, iron suspension loops & O-Shimenawa rope!
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.36
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.36
            t_exp[keep & (roles == "shachi_sen"), :, 2] -= 0.45
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.42
            t_exp[keep & (roles == "king"), :, 1] += 0.56
            t_exp[keep & (roles == "hoop"), :, 1] -= 0.16
            t_exp[keep & np.isin(roles, ["tatami", "white_lacquer"]), :, 1] -= 0.36
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
