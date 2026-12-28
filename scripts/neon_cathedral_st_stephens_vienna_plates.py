"""Export GLB and render reloaded-GLB 4-panel architectural sheet for St. Stephen's Cathedral, Vienna (Stephansdom)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "st_stephens_vienna"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.34, -0.70], [4.0, 62.0, -3.0], 150.0, None),
        ("interior", [0.62, 0.16, -0.76], [0.0, 14.0, -2.0], 36.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 32.0, -3.0], 68.0, ("+z", -6.5)),
        ("detail", [0.76, 0.42, -0.50], [4.0, 44.0, -3.0], 42.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the equal-height 3-Aisled Austrian Hall Church, Viennese Diamond Net Vaults, Pilgram Pulpit & High Altar!
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return (cx > -13.5) & (cx < 13.5) & ~((cy > 28.0) & (cx > -2.0))
        if i == 2:
            # Pure transverse section showcasing the Hall Church, soaring 31 m-tall 68-degree chevron roof trusses & flanking towers!
            cz = tri[:, :, 2].mean(1)
            return (cz >= -6.8) & (cz <= 11.2)
        if i == 3:
            # Close-up of Vienna's 230,000-tile polychrome glazed-tile chevron roof, Habsburg Eagle mosaic & base of the 136 m Steffl Spire!
            cx, cy, cz = tri.mean(1).T
            return (cy > 22.0) & (cy < 78.0) & (cz > -19.0) & (cz < 13.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "St. Stephen's Vienna", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
