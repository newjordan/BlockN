"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Beauvais Cathedral Choir."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "beauvais_choir"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.34, 0.72], [0.0, 31.0, 5.0], 86.0, None),
        ("interior", [0.58, 0.14, -0.80], [0.0, 26.0, 2.0], 56.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 33.0, -2.0], 72.0, ("+z", -2.5)),
        ("detail", [0.64, 0.24, 0.72], [14.5, 36.0, 2.0], 30.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the astonishing 48.5 m vault height, 21 m ground arcades, glazed triforium, 18 m clerestory & apse altar!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cz > -13.0) & ~((roles == "slate") & (cx > -1.0)) & ~((roles == "bronze") & (cx > -2.0))
        if i == 2:
            # Pure transverse section showcasing the 3.37:1 vault ratio, triple-tier double-leap giant flying buttresses & bronze tie-rods!
            cz = tri[:, :, 2].mean(1)
            return (cz >= -2.8) & (cz <= 9.5)
        if i == 3:
            # Close-up of the triple-tier double-leap flying buttresses, pinnacle forest & horizontal bronze tie-rods!
            cx, cy, cz = tri.mean(1).T
            return (cx > 5.0) & (cy > 18.0) & (cy < 56.0) & (cz > -10.0) & (cz < 16.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Beauvais Cathedral Choir", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
