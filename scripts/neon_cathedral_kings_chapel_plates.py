"""Export GLB and render reloaded-GLB 4-panel architectural sheet for King's College Chapel."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "kings_chapel"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.76, 0.34, -0.68], [0.0, 20.0, 0.0], 86.0, None),
        ("interior", [0.80, 0.20, -0.56], [0.0, 14.5, 4.0], 42.0, ("-x", 0.4)),
        ("section", [1.0, 0.0, 0.0], [0.0, 21.0, 0.0], 88.0, ("-x", 0.0)),
        ("detail", [0.64, -0.44, -0.62], [0.0, 20.6, 12.8], 19.5, ("-x", 0.2)),
    ]

    def filters(i):
        if i == 1:
            # Cutaway showing rood screen organ loft, choir stalls, stained glass, and carved fan vaults
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > -0.5))
        if i == 3:
            # Looking upward into the Perpendicular carved fan-vault conoids, concentric tracery rings & Tudor pendant bosses!
            cy = tri[:, :, 1].mean(1)
            cz = tri[:, :, 2].mean(1)
            return (cy > 15.2) & (cy < 25.2) & (cz > 1.0) & (cz < 25.0) & ~np.isin(roles, ["lead", "timber", "buttress", "oak"])
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "King's College Chapel", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
