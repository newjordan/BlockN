"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Chartres High-Gothic Choir."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "chartres_choir"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.68, 0.42, 0.72], [0.0, 22.0, 4.0], 78.0, None),
        ("interior", [0.62, 0.40, -0.76], [0.0, 15.5, -5.0], 48.0, ("-x", 2.2)),
        ("section", [0.0, 0.0, -1.0], [0.0, 24.5, 0.0], 56.0, ("+z", -6.0)),
        ("detail", [0.56, 0.30, 0.78], [13.5, 25.5, -2.0], 22.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway showing inlaid floor labyrinth, 3-storey elevation (arcade, triforium, rose clerestory), & vaults!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "copper") & (cx > -1.0))
        if i == 2:
            # Full transverse cross-section from z = -6.0 looking straight into the vaulted choir & apse hemicycle!
            cz = tri[:, :, 2].mean(1)
            return cz >= -6.2
        if i == 3:
            # Close-up of Chartres' iconic spoked-wheel double-tier flying buttresses, pinnacles & clerestory roses!
            cx, cy, cz = tri.mean(1).T
            return (cx > 5.0) & (cy > 12.0) & (cz > -14.0) & (cz < 12.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Chartres Cathedral Choir", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
