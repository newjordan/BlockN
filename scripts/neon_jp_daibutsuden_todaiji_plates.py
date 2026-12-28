"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Todai-ji Daibutsuden.

Run: python -m scripts.neon_jp_daibutsuden_todaiji_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_daibutsuden_todaiji as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "daibutsuden_todaiji"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior 3/4 view showcasing double eaves, golden shibi, central karahafu, & bronze octagonal lantern
    # Panel 2: Interior cutaway into sacred nave revealing Vairocana Buddha on golden lotus dais & 6-tier daibutsuyo masts
    # Panel 3: True orthogonal section slicing through central nave, Buddha, roof truss, & golden shibi
    # Panel 4: Exploded closeup of a 6-tier Daibutsuyo sashi-hijiki through-bracket column assembly
    mx, _, mz = monument.JOINERY_MAST_POS
    views = [
        ("exterior", [0.45, 0.36, -1.0], [0.0, 17.0, -4.0], 78.0, None),
        ("interior", [-0.52, 0.34, -1.0], [0.0, 16.5, 0.0], 42.0, (2, -10.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 22.5, 0.0], 70.0, (2, -0.65)),
        ("joinery", [0.76, 0.28, -0.82], [mx + 0.15, 25.0, mz - 1.2], 8.8, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "renji", "dark_wood", "barge", "gable", "ridge"])
        if i == 3:
            # Isolate the upper-east-south Daibutsuyo 6-tier through-bracket mast at (16.8, :, -12.0)
            y_hi = tri[:, :, 1].max(1)
            keep = (
                (cx > mx - 1.2)
                & (cx < mx + 1.2)
                & (cz > mz - 4.8)
                & (cz < mz + 2.8)
                & (y_hi > 22.8)
                & (cy < 28.6)
                & np.isin(roles, ["hashira", "sashi_hijiki", "masu", "hoop"])
            )
            t_exp = tri.copy()
            # Clamp tall cheek bottom for clean architectural detail cut at y=21.2
            t_exp[keep, :, 1] = np.maximum(t_exp[keep, :, 1], 21.4)
            # Slide right laminated cheek stave outward (+X) to expose the pierced heart mortises!
            cheek_r = keep & (roles == "hashira") & (cx > mx + 0.18)
            t_exp[cheek_r, :, 0] += 0.95
            t_exp[keep & (roles == "sashi_hijiki"), :, 2] -= 0.70
            t_exp[keep & (roles == "masu"), :, 1] += 0.18
            t_exp[keep & (roles == "masu"), :, 2] -= 0.70
            t_exp[keep & (roles == "hoop"), :, 1] -= 0.45
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
