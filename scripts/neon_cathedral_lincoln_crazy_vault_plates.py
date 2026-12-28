"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Lincoln Cathedral St. Hugh's Crazy Vault."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "lincoln_crazy_vault"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.60, 0.34, -0.74], [0.0, 42.5, -2.0], 110.0, None),
        ("interior", [0.64, 0.16, -0.74], [0.0, 14.0, -3.0], 34.0, ("-x", 0.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 18.0, -3.0], 38.0, ("+z", -6.5)),
        ("detail", [0.16, -0.96, 0.22], [0.0, 22.5, -3.0], 22.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing St. Hugh's Choir, Purbeck-shafted piers, syncopated aisle arcading & Crazy Vault!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > -0.8))
        if i == 2:
            # Pure transverse section showcasing the Early-English elevation, flying buttresses & St. Hugh's Crazy Vault!
            cy, cz = tri[:, :, 1].mean(1), tri[:, :, 2].mean(1)
            return (cz >= -6.8) & (cz <= 10.2) & (cy < 34.5)
        if i == 3:
            # PURE WORM'S-EYE CEILING PLAN looking straight up at St. Hugh's iconic **ASYMMETRIC SYNCOPATED 'CRAZY VAULT'** & gilded ridge rib!
            cx, cy, cz = tri.mean(1).T
            return (np.abs(cx) < 5.7) & (cy > 17.2) & (cy < 25.3) & (cz > -18.2) & (cz < 12.2) & (roles != "lead")
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Lincoln St. Hugh's Crazy Vault", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
