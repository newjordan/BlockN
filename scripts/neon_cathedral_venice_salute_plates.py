"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Santa Maria della Salute (Venice)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "venice_salute"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.34, -0.76], [0.0, 26.5, 6.0], 78.0, None),
        ("interior", [0.60, 0.24, -0.78], [0.0, 25.0, 0.0], 54.0, ("+z", 0.0)),
        ("section", [1.0, 0.0, 0.0], [0.0, 27.0, 6.5], 76.0, ("-x", 0.0)),
        ("detail", [0.68, 0.24, -0.70], [11.5, 22.0, -7.5], 24.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the octagonal sanctuary, coffered inner dome, double-shell cavity & Giant Spiral Volute Orecchioni!
            cz = tri[:, :, 2].mean(1)
            return cz < 18.0
        if i == 3:
            # Close-up of Longhena's iconic Giant Baroque Spiral Volute Buttresses (*Orecchioni*), prophet statues & drum windows!
            cy = tri[:, :, 1].mean(1)
            return (cy > 10.0) & (cy < 36.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Santa Maria della Salute", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
