"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Horyu-ji Yumedono Hall of Dreams.

Run: python -m scripts.neon_jp_yumedono_horyuji_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_yumedono_horyuji as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "yumedono_horyuji"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the 8-sided sanctuary, double octagonal podium & colossal lotus Hoju finial!
    # Panel 2: Interior cutaway exposing the octagonal inner colonnade, gilded Guze Kannon, canopy & radial octagonal roof trusses!
    # Panel 3: True orthogonal section slicing straight through Guze Kannon, radial trusses, octagonal roof & colossal lotus crown!
    # Panel 4: Exploded octagonal 135-degree corner ring-beam half-lap + vertical shachi_sen dowel + daito + inclined sumigi hip-rafter!
    jx, jy, jz = monument.OCT_JOINERY_STATION
    views = [
        ("exterior", [0.46, 0.34, -1.0], [0.0, 8.2, 0.0], 26.0, None),
        ("interior", [-0.52, 0.36, -1.0], [0.0, 7.2, 0.0], 17.5, (2, -2.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 8.8, 0.0], 24.5, (2, 0.0)),
        ("joinery", [0.56, 0.38, -1.0], [jx, jy + 0.65, jz], 4.2, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "dark_wood"])
        if i == 3:
            # Isolate ONLY the explicit octagonal_corner_sumigi_joint!
            keep = np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "masu", "odaruki"])
            t_exp = tri.copy()
            # Clean vertical explosion of the 135-deg corner ring-beam half-lap, vertical pin, daito & sumigi hip-rafter!
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.32
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.68
            t_exp[keep & (roles == "masu"), :, 1] += 0.92
            t_exp[keep & (roles == "odaruki"), :, 1] += 1.24
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
