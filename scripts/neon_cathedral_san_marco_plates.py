"""Export GLB and render reloaded-GLB 4-panel architectural sheet for St. Mark's Basilica (Venice)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "san_marco"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.46, 0.36, -0.82], [0.0, 19.5, -2.0], 68.0, None),
        ("interior", [0.64, 0.24, -0.74], [0.0, 18.0, 2.0], 46.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 21.5, -1.0], 64.0, ("-x", 0.0)),
        ("detail", [0.22, 0.16, -0.96], [0.0, 14.5, -23.8], 26.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the 5 golden mosaic inner domes, timber cupola trusses, Iconostasis & Pala d'Oro!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > 0.2))
        if i == 3:
            # Close-up of the iconic Venetian West Facade: 5 mosaic portals, Four Gilded Horses & Flamboyant Ogee Gables!
            cz = tri[:, :, 2].mean(1)
            return cz < -18.0
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Basilica di San Marco", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
