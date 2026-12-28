"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Sanjusangendo 33-Bay Hall.

Run: python -m scripts.neon_jp_sanjusangendo_hall_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_sanjusangendo_hall as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "sanjusangendo_hall"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Sweeping 3/4 view capturing the breathtaking 120-metre 33-bay rhythmic hall & Toshiya veranda!
    # Panel 2: Dramatic interior cutaway revealing the central giant Senju Kannon flanked by stepped golden Kannon armies!
    # Panel 3: True orthogonal elevation-section slicing down the entire 33-bay hall showing all 5 tiers of golden Kannons!
    # Panel 4: Exploded Kamakura Koryo rainbow tie-beam + sculpted arched Kaerumata frog-leg strut + daito + hijiki + purlin!
    kx, ky, kz = monument.KAERUMATA_STATION
    views = [
        ("exterior", [0.42, 0.36, -1.0], [0.0, 6.5, 0.0], 112.0, None),
        ("interior", [-0.52, 0.36, -1.0], [0.0, 6.2, 1.5], 34.0, (2, -5.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 8.2, 0.0], 124.0, (2, 0.5)),
        ("joinery", [0.76, 0.28, -0.78], [kx, ky + 1.55, kz], 5.6, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -24.0)
                & (cx < 24.0)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "dark_wood", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate ONLY the explicit central Kamakura Koryo + Kaerumata frog-leg strut at (0.0, 8.60, 0.0)!
            keep = (
                (np.abs(cx - kx) < 1.6)
                & (np.abs(cz - kz) < 3.0)
                & (cy > ky - 0.1)
                & (cy < ky + 3.2)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "masu", "hijiki", "gold", "spine"])
            )
            t_exp = tri.copy()
            # Clean vertical explosion of the 5 Kamakura truss layers:
            # Koryo rainbow beam stays at base; sculpted Kaerumata frog-leg lifts +0.42; daito +0.86; hijiki+gold +1.12; spine +1.50!
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.42
            t_exp[keep & (roles == "masu"), :, 1] += 0.86
            t_exp[keep & (roles == "hijiki"), :, 1] += 1.12
            t_exp[keep & (roles == "gold"), :, 1] += 1.18
            t_exp[keep & (roles == "spine"), :, 1] += 1.52
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
