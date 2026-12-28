"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Abbey of Fontenay (Cistercian Burgundy)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "fontenay_abbey"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.60, 0.38, -0.70], [8.0, 12.0, -4.0], 68.0, None),
        ("interior", [0.64, 0.16, -0.74], [0.0, 10.0, -2.0], 34.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 12.5, -7.0], 32.0, ("+z", -12.5)),
        ("detail", [0.58, 0.26, -0.76], [20.2, 4.5, -7.5], 26.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the austere Cistercian Pointed Barrel Vault, Transverse Aisle Barrel Vaults & 6-Window Bernardine Sanctuary!
            cx = tri[:, :, 0].mean(1)
            return (cx < 10.2) & ~((roles == "terracotta") & (cx > -0.8))
        if i == 2:
            # Pure transverse section showcasing Fontenay's continuous Pointed Barrel Vault braced by perpendicular Transverse Aisle Barrel Vaults!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cx < 10.6) & (cz >= -12.8) & (cz <= 7.5)
        if i == 3:
            # Close-up of the Romanesque Twin-Column Cloister Quadrangle, Lavabo Fountain, Herb Garden & Medieval Hydraulic Forge Waterwheel!
            cx, cy, cz = tri.mean(1).T
            return (cx > 10.4) & (cz < 4.8) & (cy > 0.2)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Abbey of Fontenay", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
