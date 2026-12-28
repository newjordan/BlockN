"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Batalha Monastery & Capelas Imperfeitas."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "batalha_capelas"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.62, 0.42, 0.66], [-2.0, 17.0, 2.0], 78.0, None),
        ("interior", [0.58, 0.36, 0.72], [0.0, 14.0, 19.5], 34.0, ("-x", 10.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 15.0, 19.5], 38.0, ("+z", 19.5)),
        ("detail", [0.36, 0.16, 0.92], [0.0, 13.5, 11.5], 24.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway straight into the roofless sky-open `Capelas Imperfeitas` Octagon revealing the 8 colossal bundled Manueline piers, 7 radiating chapels & star floor!
            cz = tri[:, :, 2].mean(1)
            return cz > 6.5
        if i == 2:
            # Pure transverse section slicing right through the open-sky `Capelas Imperfeitas` Rotunda, unfinished sky-open arches & royal tombs!
            cz = tri[:, :, 2].mean(1)
            return (cz >= 19.0) & (cz <= 38.0)
        if i == 3:
            # Close-up of Mateus Fernandes's 15 m Lace-Carved Manueline Portal & flanking giant bundled spiral-cable piers inside the open-sky rotunda!
            cx, cy, cz = tri.mean(1).T
            return (cz > 7.5) & (cz < 20.0) & (np.abs(cx) < 12.5) & (cy > 0.5)
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Batalha Capelas Imperfeitas", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
