"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Himeji White Heron Castle.

Run: python -m scripts.neon_jp_himeji_shirasagi_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_himeji_shirasagi as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "himeji_shirasagi"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the pure-white 4-keep Renritsu-shiki White Heron complex
    # Panel 2: Interior cutaway of Dai-tenshu revealing the twin great shinbashira masts (with West spliced mast!) & 5-tier frame
    # Panel 3: True orthogonal section slicing straight through Inui Keep, Dai-tenshu, & Higashi Keep!
    # Panel 4: Exploded vertical Okkake-daisen-tsugi rabbeted oblique scarf joint + dual shachi_sen draw-pins on West Shinbashira!
    ox, oy, oz = monument.OKKAKE_STATION
    views = [
        ("exterior", [0.56, 0.44, -1.0], [-1.0, 14.0, -3.5], 76.0, None),
        ("interior", [-0.54, 0.38, -1.0], [0.0, 20.5, 2.0], 29.0, (2, -0.5)),
        ("section", [0.0, 0.0, -1.0], [0.5, 18.0, 2.0], 66.0, (2, 2.0)),
        ("joinery", [0.46, 0.24, -1.0], [ox + 0.05, oy + 0.25, oz], 4.45, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -10.5)
                & (cx < 10.5)
                & (cz > -7.5)
                & (cz < 11.5)
                & (cy > 9.5)
                & (cy < 32.5)
                & ~np.isin(roles, ["white_lacquer", "plaster", "kawara", "kawara_roll", "taruki", "barge", "gable", "ridge", "renji", "sangi", "gold"])
            )
        if i == 3:
            # Isolate ONLY the vertical Okkake-daisen-tsugi oblique scarf joint & dual shachi_sen draw-pins on West Shinbashira!
            keep = np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen"])
            t_exp = tri.copy()
            # Cleanly saw-cut top & bottom of the two 13m mast halves into a crisp 3.4m workshop specimen!
            t_exp[keep, :, 1] = np.clip(t_exp[keep, :, 1], oy - 1.45, oy + 1.55)
            # Slide the upper rabbeted oblique half up+right so the diagonal scarf & abutment shoulders read crystal clearly!
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.48
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.32
            # Draw both transverse shachi_sen hardwood pins cleanly forward/sideways out of the oblique lap!
            t_exp[keep & (roles == "shachi_sen"), :, 0] -= 0.72
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.24
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
