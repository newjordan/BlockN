"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Aachen Palatine Chapel."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "aachen_palatine"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.34, 0.72], [0.0, 26.5, 2.0], 75.0, None),
        ("interior", [0.64, 0.16, 0.74], [0.0, 17.5, -0.5], 34.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 22.0, 0.0], 48.0, ("+z", 0.0)),
        ("detail", [0.56, 0.14, 0.82], [-1.5, 14.8, -5.5], 15.5, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway isolating Charlemagne's 16-sided Octagon, Golden Mosaic Cupola, Double-Tier Spolia Columns, Barbarossa Chandelier & Imperial Throne!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (np.hypot(cx, cz) < 13.8) & ~((roles == "copper") & (cx > -1.0))
        if i == 2:
            # Pure transverse section straight through Charlemagne's 16-sided Ambulatory, 8-sided Octagon, Spolia Columns & Golden Cupola!
            cz = tri[:, :, 2].mean(1)
            return (cz >= -0.4) & (cz <= 13.8)
        if i == 3:
            # Intimate closeup of the Upper Imperial Gallery: Double-Tier Ravenna Spolia Columns, Bronze Carolingian Railings, Striped Arches & Charlemagne's Throne!
            cx, cy, cz = tri.mean(1).T
            return (cz < -1.0) & (cz > -12.6) & (cy > 9.5) & (cy < 21.0) & (cx < 5.5) & (cx > -8.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Aachen Palatine Chapel", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
