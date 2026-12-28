"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Dōgo Onsen Honkan Bathhouse.

Run: python -m scripts.neon_jp_dogo_onsen_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_dogo_onsen as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "dogo_onsen"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.SHINROKAKU_DRUM_STATION
    views = [
        ("exterior", [0.46, 0.34, -1.0], [0.0, 8.2, -0.5], 26.5, None),
        ("interior", [-0.50, 0.34, -1.0], [0.0, 7.6, 0.0], 22.5, (2, -2.8)),
        ("section", [0.0, 0.0, -1.0], [0.0, 8.8, 0.0], 25.5, (2, -0.25)),
        ("joinery", [0.54, 0.30, -1.0], [sx, sy + 1.38, sz], 5.15, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cy > 0.1)
                & (cy < 17.6)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge", "plaster", "shitami"])
                & ~((roles == "gold") & (cy > 14.5))
                & ~((roles == "bronze") & (cy > 14.5))
                & ~((roles == "white_lacquer") & (cy > 15.2))
            )
        if i == 3:
            # Isolate ONLY the explicit Shinrokaku Drum-Tower Frame & Toki-daiko Drum Suspension Assembly!
            is_drum = (
                (np.abs(cx - sx) < 1.55)
                & (np.abs(cz - sz) < 1.55)
                & (tri[:, :, 1].min(1) > sy - 0.22)
                & (tri[:, :, 1].max(1) < sy + 2.45)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "hashira", "kusabi", "ari_o", "shachi_sen", "hoop", "gold", "dark_wood", "white_lacquer"])
            )
            keep = is_drum
            t_exp = tri.copy()
            # Clean multi-axis explosion of the Meiji Shinrokaku drum tower frame & suspended drum!
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.22
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.38
            t_exp[keep & (roles == "hashira"), :, 1] += 0.44
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.84
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.24
            t_exp[keep & np.isin(roles, ["hoop", "gold", "dark_wood", "white_lacquer"]), :, 1] += 0.56
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
