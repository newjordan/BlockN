"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Strasbourg Cathedral."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "strasbourg_spire"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.58, 0.22, -0.78], [-2.5, 69.0, -9.0], 150.0, None),
        ("interior", [0.64, 0.16, 0.74], [0.0, 16.5, -5.0], 39.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [-10.2, 102.0, -16.0], 84.0, ("+z", -16.0)),
        ("detail", [0.44, 0.14, -0.89], [0.0, 32.0, -21.0], 33.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway looking west down the rose-sandstone Rayonnant nave toward the Westwerk Narthex & ribbed vaults!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cz < 8.5) & ~((roles == "copper") & (cx > -1.0))
        if i == 2:
            # Frontal cutaway section isolating the 143 m North Octagon, 4 freestanding spiral-staircase turrets & stepped openwork pyramid spire!
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return (cx < -4.2) & (cy > 59.0)
        if i == 3:
            # Close-up of Erwin von Steinbach's freestanding harp-string tracery screen floating in front of the Great Rose Window & wimperg gables!
            cx, cy, cz = tri.mean(1).T
            return (cz < -15.0) & (cy > 10.0) & (cy < 54.0) & (np.abs(cx) < 16.5)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Strasbourg Cathedral Spire", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
