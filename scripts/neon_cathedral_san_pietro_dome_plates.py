"""Export GLB and render reloaded-GLB 4-panel architectural sheet for St. Peter's Dome & Colonnade."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "san_pietro_dome"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.54, 0.44, -0.76], [0.0, 41.0, -34.0], 148.0, None),
        ("interior", [0.60, 0.24, -0.78], [0.0, 42.0, 0.0], 78.0, ("+z", 0.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 48.0, 0.0], 102.0, ("+z", 0.0)),
        ("detail", [0.62, 0.22, -0.75], [0.0, 12.2, 0.0], 25.0, None),
    ]

    def filters(i):
        if i in (1, 2):
            # Focus cutaway & axial section cleanly on the Basilica crossing, double-shell coffered dome & Baldachin!
            cz = tri[:, :, 2].mean(1)
            return cz > -28.0
        if i == 3:
            # Close-up of Bernini's bronze Baldachin (4 helical Solomonic columns, volute canopy & papal altar)
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz) < 7.2) & (cy < 25.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "St. Peter's Basilica & Dome", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
