"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Ely Cathedral Timber Octagon."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "ely_octagon"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.44, -0.74], [0.0, 26.5, 0.0], 72.0, None),
        ("interior", [0.58, -0.34, -0.78], [0.0, 29.0, 0.0], 34.0, ("+z", 0.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 28.0, 0.0], 62.0, ("+z", 0.0)),
        ("detail", [0.62, 0.36, -0.72], [0.0, 32.5, 0.0], 30.0, None),
    ]

    def filters(i):
        if i == 1:
            # Upward cutaway inside the Great Octagon looking up into the gilded starry fan vault & sunlit Lantern!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz) < 15.0) & (cy > 8.0) & ~np.isin(roles, ["lead"])
        if i == 3:
            # Structural Engineering Close-up: peel lead skirt roof & vault panels to expose William Hurley's 8 cantilevered oak hammer-beam trusses suspending the rotated Lantern!
            cx, cy, cz = tri.mean(1).T
            peel = np.isin(roles, ["lead", "paint_blue"]) & (cy > 18.0) & (cy < 45.0)
            return (np.hypot(cx, cz) < 15.5) & (cy > 18.0) & ~peel
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Ely Cathedral Timber Octagon", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
