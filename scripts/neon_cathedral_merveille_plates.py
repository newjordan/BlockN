"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Mont-Saint-Michel La Merveille."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "merveille"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [-0.52, 0.42, -0.84], [0.0, 19.5, 0.0], 78.0, None),
        ("interior", [-0.36, 0.30, -0.88], [-6.0, 19.0, 1.0], 48.0, ("+z", -8.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 20.5, 0.0], 72.0, ("+z", -2.5)),
        ("detail", [-0.58, 0.52, -0.70], [-14.0, 26.2, 1.8], 24.0, None),
    ]

    def filters(i):
        if i == 1:
            # Cutaway peeling north cliff wall & buttresses to reveal all 3 stacked tiers:
            # Crypt -> Triple-colonnade Knights' Hall -> Sunlit Cloister Garth & Refectory!
            cz = tri[:, :, 2].mean(1)
            return ~((cz < -7.6) & np.isin(roles, ["buttress", "granite", "ashlar", "glass_blue", "glass_gold", "glass_red", "tracery"]))
        if i == 3:
            # Close-up of the suspended sunlit Cloister Garth, staggered quinconce double colonnade & boxwood garden!
            cx, cy, cz = tri.mean(1).T
            # Strip north & west cloister roof slopes so the double colonnade & courtyard fountain shine clearly
            peel_roof = (roles == "slate") & ((cz < -4.0) | (cx < -23.0)) & (cx < 0.0)
            return (cx < 2.5) & ~peel_roof
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "La Merveille (Mont-Saint-Michel)", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
