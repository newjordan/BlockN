"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Sainte-Chapelle."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "sainte_chapelle"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.68, 0.34, -0.82], [0.0, 26.5, 1.5], 64.0, None),
        ("interior", [0.76, 0.24, -0.68], [0.0, 16.5, 4.5], 27.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 26.8, 1.5], 60.0, ("-x", 0.0)),
        ("detail", [0.62, -0.22, -0.78], [0.0, 20.5, 9.2], 18.0, ("-x", 0.2)),
    ]

    def filters(i):
        if i == 1:
            # Interior cutaway: strip outer roof slate on near side so vaulted glass cage & reliquary shine
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "slate") & (cx > -0.2))
        if i == 3:
            # Closeup of apse stained glass, ribbed starry vault & gilt reliquary baldachin
            cz = tri[:, :, 2].mean(1)
            cy = tri[:, :, 1].mean(1)
            return (cz > 1.5) & (cy > 6.8) & ~np.isin(roles, ["slate", "timber", "lead", "buttress"])
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Sainte-Chapelle", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
