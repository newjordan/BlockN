"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Salisbury Cathedral Spire."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "salisbury_spire"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.28, -0.76], [0.0, 52.0, 2.0], 116.0, None),
        ("interior", [0.62, 0.20, -0.76], [0.0, 68.0, 0.0], 44.0, ("+z", 0.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 54.0, 0.0], 116.0, ("+z", 0.0)),
        ("detail", [0.60, 0.26, -0.76], [0.0, 56.0, 0.0], 28.0, ("+z", 0.0)),
    ]

    def filters(i):
        if i == 1:
            # Cutaway focused straight into the hollow octagonal stone spire revealing the 14th-century internal oak scaffolding & suspended mast!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz) < 10.5) & (cy > 44.0)
        if i == 3:
            # Structural Detail: tower-to-spire transition with corner flying buttresses, ballflower bands, thin hollow masonry shell & internal oak scaffolding!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz) < 11.5) & (cy > 40.0) & (cy < 76.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Salisbury Cathedral Spire", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
