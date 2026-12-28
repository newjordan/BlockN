"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Itsukushima-jinja & O-Torii.

Run: python -m scripts.neon_jp_itsukushima_torii_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_itsukushima_torii as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "itsukushima_torii"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Iconic Miyajima bay 3/4 view showcasing the grand floating O-Torii in the foreground & floating crimson shrine behind!
    # Panel 2: Interior cutaway of Honsha & Haiden revealing the slatted sea-stilts, golden inner shrine & king-post trusses
    # Panel 3: True orthogonal elevation-section slicing straight through the O-Torii, Hitasaki jetty, Takabutai, & Honsha!
    # Panel 4: Exploded Ryobu-torii pierced main pillar + twin chigo-bashira buttress cross-tenon joint + kusabi wedge & shachi-sen pins!
    tx, ty, tz = monument.TORII_JOINT_STATION
    views = [
        ("exterior", [0.48, 0.36, -1.0], [0.0, 5.0, -7.5], 74.0, None),
        ("interior", [-0.54, 0.38, -1.0], [0.0, 6.2, 5.5], 28.0, (2, -1.5)),
        ("section", [-1.0, 0.0, 0.0], [0.0, 8.2, -6.5], 54.0, (0, 0.0)),
        ("joinery", [0.85, 0.30, -0.58], [tx, ty + 0.30, tz], 6.4, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -13.5)
                & (cx < 13.5)
                & (cz > -8.0)
                & (cz < 14.5)
                & ~((roles == "vermilion") & (cy > 7.25))
                & ~((roles == "gold") & (cy > 13.5))
                & ~np.isin(roles, ["dark_wood", "soot", "taruki", "plaster", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate right main O-Torii pillar + both chigo-bashira buttress legs + continuous cross-tie + wedges & pins!
            # Keep vermilion pillars strictly within |x - tx| < 0.60 so miniature sho-yane roof fascia rings are excluded!
            y_lo = tri[:, :, 1].min(1)
            y_hi = tri[:, :, 1].max(1)
            keep = (
                (cx > tx - 0.62)
                & (cx < tx + 0.62)
                & (cz > tz - 3.6)
                & (cz < tz + 3.6)
                & (y_hi > 3.6)
                & (y_lo < 6.8)
                & ~((roles == "vermilion") & (y_hi > 7.22))
                & np.isin(roles, ["vermilion", "kanawa_a", "kusabi", "shachi_sen"])
            )
            t_exp = tri.copy()
            t_exp[keep, :, 1] = np.clip(t_exp[keep, :, 1], 3.7, 6.75)
            t_exp[keep & (roles == "kanawa_a"), :, 0] += 0.95
            t_exp[keep & (roles == "kusabi"), :, 0] += 0.95
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.55
            t_exp[keep & (roles == "shachi_sen"), :, 0] -= 0.72
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
