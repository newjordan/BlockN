"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Notre-Dame de Paris."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "notre_dame_west"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.46, 0.28, -0.86], [0.0, 41.0, 0.0], 98.0, None),
        ("interior", [0.76, 0.24, -0.64], [0.0, 26.0, 2.0], 56.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 42.0, 0.0], 96.0, ("-x", 0.0)),
        ("detail", [0.22, 0.14, -0.96], [0.0, 25.5, -18.0], 34.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway exposing the cylindrical nave colonnade, Tribune gallery, high vaults, La Forêt trusses & Bourdon bell
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > -0.8))
        if i == 3:
            # Front-oblique closeup of the harmonic West Facade: triple splayed portals, 28-statue Gallery of Kings, West Rose & Grande Galerie!
            cz = tri[:, :, 2].mean(1)
            return cz < -12.0
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Notre-Dame de Paris", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
