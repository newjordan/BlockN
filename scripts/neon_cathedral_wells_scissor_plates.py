"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Wells Cathedral Scissor Arches & Chapter House."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "wells_scissor"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.42, -0.76], [3.0, 24.5, 2.0], 72.0, None),
        ("interior", [0.68, 0.18, -0.72], [0.0, 13.0, 0.0], 24.0, ("+z", -6.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 26.5, 0.0], 62.0, ("+z", -6.0)),
        ("detail", [0.60, -0.22, -0.76], [17.5, 11.2, 13.5], 21.0, ("+z", 11.5)),
    ]

    def filters(i):
        if i == 1:
            # Interior cutaway focused right on the iconic St. Andrew's Cross Scissor Arches & circular spandrel oculi!
            cx, cy, cz = tri.mean(1).T
            return (np.abs(cx) < 12.0) & (cz > -6.5) & (cz < 12.0) & (cy < 29.5)
        if i == 2:
            # Axial crossing section cutting cleanly through the scissor arches, nave/choir & Somerset lantern!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cx > -23.0) & (cx < 16.8) & ((cx < 9.2) | (cz < 6.0))
        if i == 3:
            # Close-up inside the Octagonal Chapter House showcasing the central Purbeck-marble palm pier & 32-rib star vault!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx - 17.5, cz - 13.5) < 9.5) & (cy < 18.5) & ~np.isin(roles, ["lead", "buttress"])
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Wells Cathedral Scissor Arches", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
