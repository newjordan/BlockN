"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Florence Duomo."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "duomo_firenze"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.65, 0.36, -0.78], [0.0, 42.0, 0.0], 96.0, None),
        ("interior", [0.46, 0.26, -0.86], [0.0, 36.0, 4.0], 72.0, ("+z", 0.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 42.5, 0.0], 94.0, ("+z", 0.0)),
        ("detail", [0.62, 0.24, -0.74], [8.5, 48.0, -7.5], 26.0, None),
    ]

    def filters(i):
        if i == 1:
            # Interior cutaway: keep back half (cut +z >= 0) and peel front-right outer terracotta to show double shell
            cx, cy, cz = tri.mean(1).T
            peel = (roles == "terracotta") & (cy > 35.8) & (cx > 4.0) & (cz < 12.0)
            return ~peel
        if i == 3:
            # Close-up of Brunelleschi's double-shell cavity, herringbone inner masonry, tension chains & marble rib
            cx, cy, cz = tri.mean(1).T
            peel = (roles == "terracotta") & (cy > 35.8) & (cx > 0.0) & (cz < 4.0)
            return (cy > 32.0) & (cy < 65.0) & ~peel
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Florence Duomo", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
