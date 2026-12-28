"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Sagrada Família (Gaudí)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "sagrada_nativity"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.48, 0.28, -0.84], [0.0, 52.0, -2.0], 118.0, None),
        ("interior", [0.68, 0.16, -0.72], [0.0, 18.0, 2.0], 42.0, ("-x", 1.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 52.0, 0.0], 116.0, ("-x", 0.0)),
        ("detail", [0.46, -0.44, -0.76], [0.0, 22.5, 1.0], 26.0, ("-x", 2.0)),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing Gaudí's interior forest of branching stone tree columns, hyperboloid vaults & rainbow glass!
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return (cy < 32.0) & ~((roles == "travertine") & (cy > 31.2) & (cx > -1.0))
        if i == 3:
            # Upward close-up right inside Gaudí's stone forest: branching porphyry tree limbs meeting perforated hyperboloid star-flower vaults!
            cx, cy, cz = tri.mean(1).T
            return (cy > 12.0) & (cy < 33.0) & (cz > -11.0) & (cz < 14.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Sagrada Familia (Gaudi)", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
