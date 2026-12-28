"""Export GLB and render reloaded-GLB 4-panel architectural sheet for Hagia Sophia."""
import sys
import numpy as np

from core.architecture.neon_cathedral_monuments import builder
from .neon_cathedral_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    slug = "hagia_sophia"
    path = OUT / f"{slug}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, builder(slug))
    tri, rgb, roles, _ = reload_glb(path)

    views = [
        ("exterior", [0.64, 0.42, -0.76], [0.0, 26.0, 0.0], 102.0, None),
        ("interior", [0.64, 0.22, -0.76], [0.0, 26.5, 2.0], 66.0, ("-x", 0.5)),
        ("section", [1.0, 0.0, 0.0], [0.0, 28.0, 0.0], 92.0, ("-x", 0.0)),
        ("detail", [0.44, -0.58, -0.68], [0.0, 40.5, 0.0], 34.0, ("-x", 0.5)),
    ]

    def filters(i):
        if i == 1:
            # Longitudinal cutaway revealing the cascading 40-window golden dome -> Twin Great Half-Domes -> Exedrae & verde-antico colonnades!
            cx = tri[:, :, 0].mean(1)
            return ~((roles == "lead") & (cx > 0.2))
        if i == 3:
            # Upward close-up into the luminous 40-window halo ring, 40 golden dome ribs & curved spherical pendentives!
            cx, cy, cz = tri.mean(1).T
            return (np.hypot(cx, cz) < 22.0) & (cy > 21.0) & ~np.isin(roles, ["lead"])
        return np.ones(len(tri), bool)

    sheet = render_sheet(slug, "Hagia Sophia (537)", tri, rgb, views, filters)
    print("Saved:", sheet)


if __name__ == "__main__":
    main()
