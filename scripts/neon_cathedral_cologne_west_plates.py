"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Cologne Cathedral (Kölner Dom)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "cologne_west"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.46, 0.24, -0.86], [0.0, 62.0, -4.0], 136.0, None),
        ("interior", [0.74, 0.22, -0.66], [0.0, 26.0, 2.0], 56.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 62.0, -3.0], 136.0, ("-x", 0.0)),
        ("detail", [0.38, 0.22, -0.90], [13.6, 100.5, -12.2], 52.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the soaring 38 m High-Gothic nave, double side aisles, flying buttresses & West Window!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "slate") & (cx > -0.8))
        if i == 3:
            # Close-up of Cologne's pierced openwork stone-lace spire (*Maßwerkhelm*), corner pinnacles & giant *Kreuzblume* finial!
            cy = tri[:, :, 1].mean(1)
            return cy > 64.0
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Cologne Cathedral (Kolner Dom)", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
