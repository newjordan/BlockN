"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Byodo-in Phoenix Hall.

Run: python -m scripts.neon_jp_byodoin_wings_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_byodoin_wings as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "byodoin_wings"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Iconic symmetric lakeside 3/4 view showing Chudo, outstretched L-shaped wings, corner towers & pond
    # Panel 2: Interior cutaway of Chudo revealing gilded Amida Nyorai, suspended Tengai canopy, coffers & roof trusses
    # Panel 3: True orthogonal elevation-section slicing straight across Chudo and both soaring wing galleries
    # Panel 4: Exploded Watari-ago saddle-notched girder crossing + Mitesaki bracket & odaruki tail-rafter closeup
    wx, wy, wz = monument.WATARI_STATION
    views = [
        ("exterior", [0.34, 0.44, -1.0], [0.0, 5.5, 0.0], 72.0, None),
        ("interior", [-0.52, 0.36, -1.0], [0.0, 7.6, 0.0], 21.0, (2, -2.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 8.8, 0.0], 62.0, (2, 0.0)),
        ("joinery", [0.62, 0.40, -1.0], [wx, wy + 1.05, wz], 3.8, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -10.5)
                & (cx < 10.5)
                & (cz > -7.5)
                & (cz < 7.5)
                & (cy < 16.50)
                & ~((roles == "gold") & (cy > 14.5))
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate the southeast upper Chudo corner Watari-ago saddle-notched crossing + Mitesaki bracket
            keep = (
                (cx > wx - 1.55)
                & (cx < wx + 1.55)
                & (cz > wz - 1.55)
                & (cz < wz + 1.55)
                & (cy > wy - 0.50)
                & (cy < wy + 2.60)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "masu", "makito", "odaruki", "vermilion"])
            )
            t_exp = tri.copy()
            # Lift the upper saddle-notched Z-girder cleanly off the lower X-girder notch!
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.44
            # Lift the Mitesaki bracket & odaruki cleanly above the joint
            top_b = keep & (cy > wy + 0.30) & np.isin(roles, ["masu", "makito", "odaruki", "vermilion"])
            t_exp[top_b, :, 1] += 0.80
            t_exp[keep & (roles == "odaruki"), :, 1] += 0.16
            # Exclude the tiny red column sliver peeking below the bottom beam so the joinery reads cleanly
            keep = keep & ~((roles == "vermilion") & (cy < wy))
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
