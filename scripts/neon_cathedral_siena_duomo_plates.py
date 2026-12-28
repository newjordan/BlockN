"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Duomo di Siena."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "siena_duomo"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.58, 0.34, -0.78], [2.5, 31.0, -1.0], 84.0, None),
        ("interior", [0.68, 0.22, -0.72], [0.0, 21.0, 2.0], 46.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 29.0, 0.0], 74.0, ("-x", 0.0)),
        ("detail", [0.22, 0.14, -0.96], [0.0, 19.5, -18.0], 34.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the zebra-striped nave piers, papal-bust frieze, starry azure vaults & hexagonal dome interior!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "terracotta") & (cx > -0.6))
        if i == 3:
            # Close-up of Giovanni Pisano's triple-gabled West Facade: round portals, rose window & golden mosaic gables!
            cz = tri[:, :, 2].mean(1)
            return cz < -12.0
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Duomo di Siena", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
