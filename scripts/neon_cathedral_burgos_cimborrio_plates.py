"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Burgos Cathedral Cimborrio & Filigree Spires."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "burgos_cimborrio"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.56, 0.30, -0.78], [0.0, 36.0, 0.0], 86.0, None),
        ("interior", [0.64, -0.34, -0.72], [0.0, 34.0, 9.0], 28.0, ("+z", 4.0)),
        ("section", [1.0, 0.0, 0.0], [0.0, 37.0, 0.0], 82.0, ("-x", 0.0)),
        ("detail", [0.05, -0.96, -0.26], [0.0, 43.0, 9.0], 19.0, None),
    ]

    def filters(i):
        if i == 1:
            # Upward cutaway inside the Plateresque Cimborrio crossing lantern!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz - 9.0) < 10.5) & (cy > 18.0) & ~np.isin(roles, ["glass_gold"])
        if i == 3:
            # Straight-up worm's-eye architectural vault plan looking RIGHT UP into Juan de Vallejo's 8-Pointed Openwork Stone-Lace Star Vault!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz - 9.0) < 7.10) & (cy > 38.8) & (cy < 47.4) & ~np.isin(roles, ["glass_gold"])
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Burgos Cathedral Cimborrio", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
