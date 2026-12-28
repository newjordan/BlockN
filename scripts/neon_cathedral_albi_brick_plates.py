"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Albi Brick Fortress Cathedral."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "albi_brick"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.68, 0.34, -0.74], [1.0, 35.0, -2.0], 88.0, None),
        ("interior", [0.64, 0.24, -0.76], [0.0, 14.5, 2.0], 34.0, ("-x", 1.0)),
        ("section", [1.0, 0.0, 0.0], [0.0, 36.5, -2.0], 84.0, ("-x", 0.0)),
        ("detail", [0.36, 0.16, -0.92], [0.0, 7.2, -2.2], 21.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the astonishing contrast: red-brick fortress shell enclosing glowing blue-and-gold vaults & lacy white Jubé!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "terracotta") & (cx > -0.8))
        if i == 3:
            # Interior close-up of Albi's famous lacy white-limestone Flamboyant Jubé Rood Screen & gilded saint statues!
            cx, cy, cz = tri.mean(1).T
            return (np.abs(cx) < 8.2) & (cz > -3.5) & (cz < 11.8) & (cy < 14.5)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Albi Brick Fortress Cathedral", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
