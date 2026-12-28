"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Seville Cathedral & La Giralda."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "seville_giralda"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [-0.56, 0.38, 0.74], [3.0, 48.0, 6.0], 124.0, None),
        ("interior", [0.60, 0.18, -0.78], [-2.0, 17.0, -4.0], 42.0, ("-x", 4.0)),
        ("section", [0.0, 0.0, -1.0], [20.5, 52.0, 10.0], 112.0, ("+z", 10.0)),
        ("detail", [0.62, 0.20, 0.74], [20.5, 81.5, 10.0], 54.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the Five-Aisled Gothic Hall revealing the 20 m Gilded Retablo Mayor, choir reja & soaring clustered piers!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cz < 6.0) & (cz > -17.5) & (cx < 12.0) & ~((roles == "travertine") & (tri[:, :, 1].mean(1) > 35.0))
        if i == 2:
            # Frontal cutaway section slicing right through La Giralda (x > 13.0) revealing the 7-turn internal equestrian ramp, bells & Giraldillo!
            cx = tri[:, :, 0].mean(1)
            return cx > 13.2
        if i == 3:
            # Close-up of La Giralda's Almohad Sebka diamond-lattice brickwork, 1568 Renaissance belfry with bronze bells, lily urns & Giraldillo!
            cx, cy = tri[:, :, 0].mean(1), tri[:, :, 1].mean(1)
            return (cx > 12.5) & (cy > 46.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Seville Cathedral & Giralda", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
