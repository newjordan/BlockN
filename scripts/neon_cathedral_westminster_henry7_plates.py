"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Henry VII Lady Chapel (Westminster)."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "westminster_henry7"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.68, 0.36, -0.74], [0.0, 15.5, 2.0], 54.0, None),
        ("interior", [0.68, 0.16, -0.72], [0.0, 11.5, 2.0], 29.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 16.5, 0.0], 38.0, ("+z", -3.0)),
        ("detail", [0.56, -0.48, -0.68], [0.0, 16.8, 3.0], 17.0, ("-x", 3.4)),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing Knights' stalls, hanging heraldic banners, Henry VII's bronze tomb & hovering pendant fan vaults!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > -1.0))
        if i == 2:
            # Transverse section straight through the hovering stalactite pendant cones & pierced flying buttresses!
            cz = tri[:, :, 2].mean(1)
            return cz >= -3.5
        if i == 3:
            # Upward close-up right underneath the gravity-defying hovering carved stalactite pendant fan-vault umbrellas!
            cx, cy, cz = tri.mean(1).T
            return (np.abs(cx) < 6.0) & (cy > 13.0) & (cy < 20.5) & (cz > -6.0) & (cz < 12.0) & ~np.isin(roles, ["lead", "oak"])
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Henry VII Lady Chapel", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
