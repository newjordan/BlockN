"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Durham Cathedral Anglo-Norman Nave."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "durham_nave"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.34, -0.76], [0.0, 32.5, -3.0], 92.0, None),
        ("interior", [0.68, 0.16, -0.72], [0.0, 12.0, -3.0], 30.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 16.0, -3.0], 34.0, ("+z", -8.5)),
        ("detail", [0.64, 0.14, -0.75], [-5.4, 6.2, -3.0], 14.0, ("-x", 0.0)),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the alternating incised spiral/chevron/lozenge drum piers, chevron arches & ribbed vaults!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > -0.6))
        if i == 2:
            # Transverse nave cross-section straight through a compound pier revealing Durham's HIDDEN QUADRANT PROTO-FLYING ARCHES under the aisle roofs!
            cz = tri[:, :, 2].mean(1)
            return (cz >= -8.8) & (cz <= 10.0)
        if i == 3:
            # Close-up of Durham's world-famous 3D incised spiral, chevron & lozenge sandstone drum piers and chevron arcade arches!
            cx, cy, cz = tri.mean(1).T
            return (cx < -1.0) & (cy < 14.0) & (cz > -15.5) & (cz < 10.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Durham Cathedral Nave", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
