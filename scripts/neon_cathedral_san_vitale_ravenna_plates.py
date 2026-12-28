"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Basilica of San Vitale, Ravenna."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "san_vitale_ravenna"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.60, 0.38, 0.70], [-1.0, 16.5, 0.0], 66.0, None),
        ("interior", [0.64, 0.18, -0.74], [0.0, 15.0, 2.0], 38.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 18.0, 0.0], 44.0, ("+z", 0.0)),
        ("detail", [0.56, 0.16, 0.80], [-2.5, 11.5, -6.0], 18.0, ("-x", 6.0)),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the billowing two-storey columnar exedrae, golden-emerald mosaic dome & Justinian Presbytery!
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return ~((roles == "terracotta") & (cy > 17.5) & (cx > -5.2))
        if i == 2:
            # Pure transverse section straight through the Double-Octagon, billowing exedrae, lightweight dome & glowing Justinian Presbytery!
            cz = tri[:, :, 2].mean(1)
            return (cz >= -0.4) & (cz <= 23.0)
        if i == 3:
            # Intimate closeup of San Vitale's billowing two-storey Proconnesian marble columnar exedrae, golden basket capitals & emerald mosaic conches!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz) < 12.2) & (cz < 1.5) & (cy > 0.6) & (cy < 20.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "San Vitale, Ravenna", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
