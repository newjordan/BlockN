"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Reims Coronation Cathedral."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "reims_coronation"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.58, 0.28, -0.76], [0.0, 41.0, -7.0], 98.0, None),
        ("interior", [0.64, 0.16, 0.74], [0.0, 20.0, -5.0], 44.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 25.0, -2.0], 54.0, ("+z", -4.5)),
        ("detail", [0.34, 0.10, -0.93], [0.0, 29.5, -21.5], 45.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway looking west down the Bar-Tracery Coronation Nave toward the backlit Great West Rose Window & ribbed vaults!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cz < 9.0) & ~((roles == "slate") & (cx > -1.0))
        if i == 2:
            # Pure transverse section showcasing Reims's piliers cantonnes, bar-tracery clerestory, double-tier flying buttresses & gilded Angel Tabernacles!
            cz = tri[:, :, 2].mean(1)
            return (cz >= -4.8) & (cz <= 9.2)
        if i == 3:
            # Close-up of the West Facade's triple Glazed Portal-Rose Tympana, crocketed wimpergs, 16-spoke Great Rose & elevated Gallery of Kings!
            cy, cz = tri[:, :, 1].mean(1), tri[:, :, 2].mean(1)
            return (cz < -15.5) & (cy > 2.0) & (cy < 54.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Reims Coronation Cathedral", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
