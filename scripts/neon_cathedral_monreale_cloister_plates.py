"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Monreale Cathedral & Arab-Norman Cloister."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "monreale_cloister"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.58, 0.36, 0.72], [8.0, 16.0, 2.0], 72.0, None),
        ("interior", [0.64, 0.16, -0.74], [0.0, 13.0, 2.0], 38.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 16.0, -2.0], 38.0, ("+z", -8.5)),
        ("detail", [0.46, 0.22, 0.86], [0.0, 13.5, 19.0], 24.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the Golden Byzantine Mosaic Nave, Antique Marble Columns, Stilted Pointed Arches, Painted Timber Roof & Golden Pantocrator Conch!
            cx = tri[:, :, 0].mean(1)
            return (cx < 12.2) & ~((roles == "terracotta") & (cx > -1.0))
        if i == 2:
            # Pure transverse section showcasing the Golden Mosaic Clerestory, Antique Columns, Open Gilded Timber Trusses & Pantocrator Apse!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cx < 12.5) & (cz >= -8.8) & (cz <= 22.0)
        if i == 3:
            # Close-up of Monreale's world-famous Triple Polychrome East Apses woven in interlaced volcanic Etna lava & golden Sicilian limestone!
            cx, cy, cz = tri.mean(1).T
            return (cz > 12.5) & (cx > -13.0) & (cx < 13.0) & (cy > 0.5)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Monreale Cathedral & Cloister", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
