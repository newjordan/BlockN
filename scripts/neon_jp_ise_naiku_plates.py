"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Ise Jingu Naiku Inner Sanctuary.

Run: python -m scripts.neon_jp_ise_naiku_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_ise_naiku as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "ise_naiku"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior serene 3/4 view showcasing Shoden, twin Hoden treasure houses, 10 Katsuogi, concentric Tamagaki & Shinmei Torii!
    # Panel 2: Interior cutaway of Shoden revealing earth-fast hottate-bashira pillars, freestanding munamochi gable masts & golden Shinza!
    # Panel 3: True orthogonal section slicing straight across the Shoden, freestanding munamochi-bashira & 10 golden Katsuogi!
    # Panel 4: Exploded freestanding Munamochi-bashira forked ridge-cradle joint + twin muchi-kake collar ties + shachi_sen pin!
    mx, my, mz = monument.MUNAMOCHI_STATION
    views = [
        ("exterior", [0.54, 0.42, -1.0], [0.0, 5.5, 0.0], 56.0, None),
        ("interior", [-0.54, 0.36, -1.0], [0.0, 5.5, 0.0], 21.0, (2, -2.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 7.2, 0.0], 26.0, (2, 0.0)),
        ("joinery", [0.62, 0.34, -1.0], [mx - 0.15, my + 0.15, mz], 3.85, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -10.5)
                & (cx < 10.5)
                & (cz > -8.0)
                & (cz < 6.5)
                & ~np.isin(roles, ["fascia", "approach"])
            )
        if i == 3:
            # Isolate ONLY the freestanding East Munamochi-bashira saddle-cradle joint at (7.4, 11.40, 0.0)!
            keep = (
                (cx > mx - 1.75)
                & (cx < mx + 1.25)
                & (np.abs(cz - mz) < 1.55)
                & (cy > my - 1.50)
                & (cy < my + 0.65)
                & np.isin(roles, ["hashira", "spine", "kanawa_a", "kanawa_b", "shachi_sen", "gold"])
            )
            # Exclude the full-length 16.4m main spine (keep only the 2.7m cradle segment!)
            x_span = tri[:, :, 0].max(1) - tri[:, :, 0].min(1)
            keep = keep & ~((roles == "spine") & (x_span > 4.0))
            # Exclude long lower column shaft below y = 9.95
            y_lo = tri[:, :, 1].min(1)
            keep = keep & ~((roles == "hashira") & (y_lo < my - 1.50))
            t_exp = tri.copy()
            # Lift the longitudinal ridge beam (spine) & gold end cap cleanly out of the forked munamochi cradle!
            t_exp[keep & np.isin(roles, ["spine", "gold"]), :, 1] += 0.68
            # Pull the twin muchi-kake collar-ties outward along ±X and draw the shachi_sen pin forward along -Z!
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.34
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.34
            t_exp[keep & (roles == "shachi_sen"), :, 2] -= 0.85
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.32
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
