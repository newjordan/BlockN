"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Basilica of Santa Maria Novella, Florence."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "santa_maria_novella"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.58, 0.34, -0.74], [-2.0, 32.0, -4.0], 86.0, None),
        ("interior", [0.64, 0.16, -0.74], [0.0, 13.0, -3.0], 34.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 15.0, -4.0], 34.0, ("+z", -8.5)),
        ("detail", [0.0, 0.0, -1.0], [0.0, 14.5, -22.0], 30.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing the Florentine Dominican Gothic Nave, Prato-green & white striped arches, ribbed vaults & Tornabuoni Choir!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "terracotta") & (cx > -0.8))
        if i == 2:
            # Pure transverse nave section showcasing the striped Gothic vaults, clerestory oculi & terracotta roof trusses!
            cx, cz = tri[:, :, 0].mean(1), tri[:, :, 2].mean(1)
            return (cz >= -8.8) & (cz <= 6.2) & (cx > -12.6)
        if i == 3:
            # Pure orthographic elevation of LEON BATTISTA ALBERTI'S 1470 POLYCHROME MARBLE VOLUTE SCROLL FACADE!
            cz = tri[:, :, 2].mean(1)
            return cz < -19.5
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Santa Maria Novella, Florence", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
