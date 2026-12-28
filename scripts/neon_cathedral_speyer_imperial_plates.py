"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Speyer Imperial Cathedral."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "speyer_imperial"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.62, 0.34, 0.72], [0.0, 35.5, 2.0], 93.0, None),
        ("interior", [0.64, 0.18, -0.74], [0.0, 14.0, 10.0], 42.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 35.0, 2.0], 86.0, ("-x", 0.5)),
        ("detail", [0.66, 0.22, 0.72], [0.0, 36.0, 20.0], 34.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway revealing BOTH the subterranean Salian Imperial Crypt (with 8 sarcophagi) AND the raised East Choir + giant-order Nave!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "copper") & (cx > -1.0))
        if i == 2:
            # Longitudinal East-West architectural section revealing the 4-tower double-cupola silhouette, Nave vaults, AND subterranean Imperial Crypt!
            return np.ones(len(tri), bool)
        if i == 3:
            # Close-up of the East Octagonal Cupola, continuous Rhenish Dwarf-Arcade Gallery (`Zwerggalerie`), semicircular Apse & twin East Towers!
            cy, cz = tri[:, :, 1].mean(1), tri[:, :, 2].mean(1)
            return (cz > 10.0) & (cy > 16.0)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Speyer Imperial Cathedral", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
