"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Pisa Piazza dei Miracoli."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "pisa_miracoli"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.68, 0.36, -0.70], [4.0, 22.0, -10.0], 98.0, None),
        ("interior", [0.60, 0.24, -0.78], [0.0, 25.0, -34.0], 46.0, ("+z", -34.0)),
        ("section", [0.0, 0.0, -1.0], [22.0, 27.5, 14.5], 58.0, None),
        ("detail", [0.58, 0.24, -0.78], [22.0, 31.0, 14.5], 34.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight through the Round Pisa Baptistery revealing its inner conical acoustic brick dome inside the two-tone outer dome!
            cz = tri[:, :, 2].mean(1)
            return cz < -18.0
        if i in (2, 3):
            # Clean front elevation & close-up of ONLY the Leaning Tower of Pisa (4.0-degree tilt + 6 open colonnade galleries!)
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return np.hypot(cx - 21.8, cz - 14.5) < 8.5
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Pisa Piazza dei Miracoli", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
