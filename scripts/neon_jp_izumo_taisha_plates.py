"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Izumo Taisha Grand Sanctuary.

Run: python -m scripts.neon_jp_izumo_taisha_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_izumo_taisha as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "izumo_taisha"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the soaring concave cypress-bark roof, giant crossed Chigi,
    #          golden Katsuogi logs, asymmetric covered Kizahashi stairway, & braided Shimenawa front gate!
    # Panel 2: Interior cutaway revealing the 9 giant cypress columns, sacred central Shin-no-mihashira heart pillar & Gozaza shrine!
    # Panel 3: True orthogonal section slicing through the elevated sanctuary, Shin-no-mihashira, giant Chigi & Katsuogi!
    # Panel 4: Exploded Taisha-zukuri crossed Chigi forked-rafter half-lap (aikaki) + ridge beam + golden shachi_sen draw-pin!
    cx0, cy0, cz0 = monument.CHIGI_STATION
    views = [
        ("exterior", [0.56, 0.34, -1.0], [0.0, 11.2, -1.5], 44.0, None),
        ("interior", [-0.56, 0.34, -1.0], [0.0, 8.2, 0.0], 22.0, (2, -1.8)),
        ("section", [0.0, 0.0, -1.0], [0.0, 13.0, 0.0], 34.0, (2, 0.0)),
        ("joinery", [0.46, 0.24, -1.0], [cx0, cy0 + 0.95, cz0], 8.6, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -9.0)
                & (cx < 9.0)
                & (cz > -13.5)
                & (cz < 9.0)
                & ~((roles == "board") & (cy > 10.8))
                & ~np.isin(roles, ["dark_wood", "soot", "taruki"])
            )
        if i == 3:
            # Isolate ONLY the South Chigi crossed forked-rafter half-lap (cz = -5.8) + ridge beam cradle + shachi_sen pin!
            keep = (
                (cz < -4.2)
                & (cz > -8.2)
                & (cy > 16.5)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "spine", "gold"])
            )
            is_ridge_gold = (roles == "gold") & (cy < 22.5)
            keep = keep & ~is_ridge_gold
            t_exp = tri.copy()
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.42
            t_exp[keep & (roles == "gold") & (cx > 0.0), :, 2] -= 0.42
            t_exp[keep & (roles == "kanawa_b"), :, 2] += 0.42
            t_exp[keep & (roles == "gold") & (cx < 0.0), :, 2] += 0.42
            t_exp[keep & (roles == "shachi_sen"), :, 2] -= 1.05
            t_exp[keep & (roles == "spine"), :, 1] -= 0.65
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
