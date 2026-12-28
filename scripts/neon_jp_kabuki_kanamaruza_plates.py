"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Konpira Kanamaruza Kabuki Playhouse.

Run: python -m scripts.neon_jp_kabuki_kanamaruza_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kabuki_kanamaruza as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kabuki_kanamaruza"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior 3/4 street view showcasing namako-kabe tiled facade, Edo billboards, & striped crimson-white Yagura drum tower!
    # Panel 2: Interior cutaway revealing gridded masu-seki box seats, raised hanamichi runway, striped curtain, & circular Mawari-butai!
    # Panel 3: True orthogonal longitudinal section slicing straight along the Hanamichi, stage, & underground Naraku turntable cellar!
    # Panel 4: Exploded Mawari-butai subterranean Naraku central pivot axle (shingi), crossed hub girders, iron collars & kusabi wedges!
    mx, my, mz = monument.MAWARI_HUB_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [0.0, 7.2, -1.5], 44.0, None),
        ("interior", [-0.52, 0.44, -1.0], [0.0, 3.2, 1.5], 30.0, None),
        ("section", [-1.0, 0.0, 0.0], [0.0, 7.2, 0.0], 42.0, (0, 0.0)),
        ("joinery", [0.54, 0.40, -1.0], [mx, my + 0.45, mz], 4.6, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            # Strip roof & front/west walls so the entire auditorium, hanamichi runway, sajiki galleries & revolving stage shine!
            return (
                (cy < 7.8)
                & (cz > -13.2)
                & (cz < 14.5)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "shitami", "barge", "gable", "ridge"])
                & ~((roles == "white_lacquer") & (cz < -14.2))
                & ~((roles == "vermilion") & (cz < -14.2))
            )
        if i == 3:
            # Isolate ONLY the subterranean Naraku Mawari-butai pivot hub, crossed carrier girders, collars & wedges!
            keep = (
                (np.hypot(cx - mx, cz - mz) < 2.2)
                & (cy < 1.35)
                & (cy > -2.3)
                & np.isin(roles, ["ishi", "shinbashira", "kanawa_a", "kanawa_b", "hoop", "kusabi"])
            )
            t_exp = tri.copy()
            # Clean orthogonal saw-cut on the long crossed carrier girders at ±1.95 m (zero radial pinching!)
            t_exp[keep & (roles == "kanawa_a"), :, 0] = np.clip(t_exp[keep & (roles == "kanawa_a"), :, 0], mx - 1.95, mx + 1.95)
            t_exp[keep & (roles == "kanawa_b"), :, 2] = np.clip(t_exp[keep & (roles == "kanawa_b"), :, 2], mz - 1.95, mz + 1.95)
            # Vertical explosion of the revolving-stage hub stack:
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.35
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.82
            t_exp[keep & (roles == "hoop") & (cy > my + 0.2), :, 1] += 1.24
            t_exp[keep & (roles == "kusabi"), :, 1] += 1.56
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
