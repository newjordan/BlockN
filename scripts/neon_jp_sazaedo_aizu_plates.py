"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Aizu Sazaedo Double-Helix Pagoda.

Run: python -m scripts.neon_jp_sazaedo_aizu_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_sazaedo_aizu as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "sazaedo_aizu"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior 3/4 view showcasing the hexagonal 3-tier pagoda, upturned copper roofs & ornate karahafu entrance portico!
    # Panel 2: MIND-BENDING Interior cutaway exposing the intertwined ascending (cedar/crimson) & descending (walnut) double-helix ramps!
    # Panel 3: True orthogonal section slicing straight through the hexagonal roofs, double-helix ramps & summit crossover bridge!
    # Panel 4: Exploded hexagonal radial-spine cantilever mortise joint (pierced core post + radial bearer + wedge + pin + rim stringer)!
    hx, hy, hz = monument.HELIX_JOINERY_STATION
    views = [
        ("exterior", [0.46, 0.32, -1.0], [0.0, 9.5, -1.0], 26.5, None),
        ("interior", [-0.55, 0.34, -1.0], [0.0, 7.2, 0.0], 15.5, None),
        ("section", [0.0, 0.0, -1.0], [0.0, 9.8, 0.0], 24.0, (2, 0.0)),
        ("joinery", [0.56, 0.36, -1.0], [hx + 1.25, hy + 0.15, hz], 4.4, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            # Strip ALL exterior hexagonal walls, wainscoting & copper roofs so the ENTIRE true double-helix ramp + summit bridge is 100% exposed!
            return (
                (cy > 0.5)
                & (cy < 15.0)
                & (cz > -4.6)
                & ~np.isin(roles, ["copper", "kawara_roll", "taruki", "fascia", "plaster", "shoji", "renji", "shitami", "hashira", "keta", "flagstone"])
            )
        if i == 3:
            # Isolate ONLY the explicit radial_spine_cantilever_joint at (1.35, 6.20, 0.0)!
            keep = (
                (cx > hx - 0.85)
                & (cx < hx + 3.2)
                & (np.abs(cz - hz) < 1.2)
                & (cy > hy - 1.25)
                & (cy < hy + 1.45)
                & np.isin(roles, ["hashira", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen"])
            )
            t_exp = tri.copy()
            # Pull the cantilevered radial bearer slightly outward (+X), lift the kusabi wedge & outer rim stringer, pull pin back!
            t_exp[keep & (roles == "kanawa_a"), :, 0] += 0.42
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.42
            t_exp[keep & (roles == "shachi_sen"), :, 0] -= 0.42
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.42
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.36
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
