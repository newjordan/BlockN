"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Nikko Yomeimon & Shinkyo Bridge.

Run: python -m scripts.neon_jp_nikko_yomeimon_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_nikko_yomeimon as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "nikko_yomeimon"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing crimson arched Shinkyo bridge, torii, Yomeimon gate, & Kairo cloisters
    # Panel 2: Interior cutaway of Yomeimon revealing white-lacquer columns, guardian niches, coffered ceiling & roof truss
    # Panel 3: True orthogonal section slicing through Yomeimon & both flanking carved Kairo cloisters
    # Panel 4: Exploded three-tier polychrome Mitesaki-tokyo bracket complex (gold masu, white makito, vermilion hijiki, gold odaruki)
    mx, my, mz = monument.MITESAKI_STATION
    views = [
        ("exterior", [0.42, 0.40, -1.0], [0.0, 7.2, -7.5], 64.0, None),
        ("interior", [-0.54, 0.34, -1.0], [0.0, 9.8, 0.0], 20.0, (2, -1.2)),
        ("section", [0.0, 0.0, -1.0], [0.0, 9.5, 0.0], 56.0, (2, 0.0)),
        ("joinery", [0.56, 0.32, -1.0], [mx, my + 1.10, mz - 0.55], 3.30, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -7.2)
                & (cx < 7.2)
                & (cz > -5.5)
                & (cz < 5.5)
                & (cy < 17.8)
                & ~((roles == "black") & (cy > 12.6))
                & ~((roles == "gold") & (cy > 13.8))
                & ~np.isin(roles, ["copper", "kawara_roll", "taruki", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate central upper-south 3-tier polychrome Mitesaki bracket + odaruki tail-rafter + white eave girder!
            keep = (
                (np.abs(cx - mx) < 0.85)
                & (cy >= my - 0.36)
                & (cy < my + 1.65)
                & (cz > mz - 1.55)
                & (cz < mz + 0.70)
                & np.isin(roles, ["gold", "vermilion", "white_lacquer", "odaruki"])
            )
            t_exp = tri.copy()
            # Trim long horizontal eaves girder neatly to [-0.95, 0.95] so it frames the base cleanly
            base_girder = keep & (roles == "white_lacquer") & (cy < my)
            t_exp[base_girder, :, 0] = np.clip(t_exp[base_girder, :, 0], mx - 0.95, mx + 0.95)
            # Explode each of the 3 polychrome bracket tiers cleanly vertically!
            is_odaruki = keep & (roles == "odaruki")
            t0 = keep & ~is_odaruki & (cy >= my) & (cy < my + 0.37)
            t1 = keep & ~is_odaruki & (cy >= my + 0.37) & (cy < my + 0.74)
            t2 = keep & ~is_odaruki & (cy >= my + 0.74)
            t_exp[t0, :, 1] += 0.22
            t_exp[t1, :, 1] += 0.56
            t_exp[t2, :, 1] += 0.92
            t_exp[is_odaruki, :, 1] += 1.24
            t_exp[is_odaruki, :, 2] -= 0.14
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
