"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Gloucester Cathedral Choir & Fan-Vaulted Cloister."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "gloucester_cloister"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.62, 0.38, 0.70], [-2.0, 33.5, 4.0], 92.0, None),
        ("interior", [-0.64, 0.16, -0.74], [2.0, 14.0, -9.0], 34.0, ("+z", -14.8)),
        ("section", [0.0, 0.0, 1.0], [1.5, 16.5, -9.0], 38.0, ("-z", -8.8)),
        ("detail", [0.44, -0.64, -0.62], [0.0, 5.6, 20.0], 12.5, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the Perpendicular Choir showing the Dense Lierne Net Vault, colossal Great East Crecy Window & gilded High Altar!
            cy, cz = tri[:, :, 1].mean(1), tri[:, :, 2].mean(1)
            return (cz < -2.2) & ~((roles == "lead") & (cy > 26.5))
        if i == 2:
            # Pure longitudinal Choir section showing all 4 Perpendicular bays, Lierne Net Vault & Great East Crecy Window!
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return (cx > -8.6) & (cy < 35.0)
        if i == 3:
            # Dramatic worm's-eye closeup straight up into Gloucester's WORLD'S EARLIEST 3D CARVED FAN-VAULT TRUMPET CONOIDS & GILDED BOSSES (North Walk)!
            cx, cy, cz = tri.mean(1).T
            return (cz > 18.05) & (cz < 21.95) & (cx > -8.2) & (cx < 8.2) & (cy > 3.9) & (cy < 7.05) & (roles != "lead")
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Gloucester Choir & Cloister", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
