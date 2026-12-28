"""Export GLB and render reloaded-GLB 4-panel architectural sheet for St. Paul's Cathedral London."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "st_pauls_london"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.58, 0.34, -0.78], [0.0, 48.0, -4.0], 112.0, None),
        ("interior", [0.60, 0.24, -0.78], [0.0, 56.0, 0.0], 62.0, ("+z", 0.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 50.0, 0.0], 106.0, ("+z", 0.0)),
        ("detail", [0.58, 0.22, -0.78], [0.0, 58.0, 0.0], 38.0, ("+z", 0.0)),
    ]

    def filters(i):
        if i in (1, 2):
            # Axial section & cutaway through Wren's Triple-Shell Dome (Inner Coffered + Red Brick Cone + Lead Outer Dome)!
            cz = tri[:, :, 2].mean(1)
            return cz > -24.0
        if i == 3:
            # Structural Detail peeling back the front-right outer lead dome to expose all THREE nested shells simultaneously!
            cx, cy, cz = tri.mean(1).T
            peel_lead = (roles == "lead") & (cx > -2.0) & (cy > 53.0)
            return (np.hypot(cx, cz) < 20.5) & (cy > 30.0) & (cy < 84.0) & ~peel_lead
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "St. Paul's Cathedral London", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
