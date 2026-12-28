"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Duomo di Milano."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "milan_duomo"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.56, 0.34, -0.78], [0.0, 38.0, 2.0], 98.0, None),
        ("interior", [0.68, 0.24, -0.72], [0.0, 22.0, 0.0], 54.0, ("-x", 1.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 40.0, 0.0], 86.0, ("+z", -6.0)),
        ("detail", [0.58, 0.36, -0.74], [4.0, 50.0, 6.0], 34.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the five-aisled giant Candoglia marble tabernacle piers, stained glass & vaults
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return ~((cy > 40.2) & (cx > -1.0) & np.isin(roles, ["marble_white", "marble_pink"]))
        if i == 3:
            # Close-up of the iconic walkable Candoglia marble roof terraces, flying-buttress spire forest, Tiburio & golden Madonnina!
            cy = tri[:, :, 1].mean(1)
            return cy > 26.0
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Duomo di Milano", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
