"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kumamoto Castle & Honmaru Goten.

Run: python -m scripts.neon_jp_kumamoto_honmaru_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kumamoto_honmaru as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kumamoto_honmaru"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing steep musha-gaeshi stone walls, black twin keeps, & Honmaru Goten
    # Panel 2: Interior cutaway of Honmaru Goten revealing gold-screened Shokun-no-ma spanning the sunken Kuragari-tsuro!
    # Panel 3: True orthogonal section slicing straight through Sho-tenshu, Dai-tenshu, Kuragari-tsuro tunnel, & Shokun-no-ma
    # Panel 4: Exploded wedged through-tenon (hozo + opposed tapered kusabi wedges + pierced hashira) closeup!
    jx, jy, jz = monument.NUKI_JOINERY_STATION
    # Right corner post of Dai-tenshu Tier-1 bent is at x = -8.5 + 8.8 = +0.3, z = -7.2, y = 10.5..14.12
    px, py, pz = -8.5 + 8.8, 13.72, -7.2
    views = [
        ("exterior", [0.46, 0.38, -1.0], [0.0, 13.0, 0.0], 74.0, None),
        ("interior", [-0.52, 0.42, -1.0], [16.5, 8.2, 0.0], 26.0, (2, -3.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 16.5, 0.0], 68.0, (2, 0.0)),
        ("joinery", [0.46, 0.32, -1.0], [px - 0.05, py + 0.12, pz], 2.25, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            # Cutaway into Honmaru Goten palace & sunken Kuragari-tsuro stone tunnel below!
            # Remove the solid upper gold ceiling cap so Shokun-no-ma screens, tokonoma & chigaidana shine through!
            return (
                (cx > 5.0)
                & (cx < 28.0)
                & (cy < 12.2)
                & ~((roles == "gold") & (cy > 11.55))
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "shitami", "shoji", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate Tier-1 pierced corner hashira + shouldered nuki through-tenon + twin opposed tapered kusabi wedges!
            # Tier-1 bent: y0=10.5, y1=14.12, seat=13.50, tie=13.50..13.73, wedges=13.73..13.82 (mid=13.775)
            y_hi = tri[:, :, 1].max(1)
            keep = (
                (cx > px - 1.35)
                & (cx < px + 0.70)
                & (cz > pz - 0.55)
                & (cz < pz + 0.55)
                & (y_hi < 14.20)
                & (y_hi > 13.20)
                & np.isin(roles, ["hashira", "nuki", "kusabi"])
            )
            t_exp = tri.copy()
            # Clean architectural cut on post bottom and tie left end
            t_exp[keep, :, 1] = np.maximum(t_exp[keep, :, 1], 12.85)
            t_exp[keep, :, 0] = np.maximum(t_exp[keep, :, 0], px - 1.15)
            # Slide the pierced hashira post +X so the rectangular through-mortise and the shouldered nuki tongue are both crystal clear!
            t_exp[keep & (roles == "hashira"), :, 0] += 0.42
            # Separate the twin opposed tapered kusabi wedges cleanly along their exact sloped mating plane!
            wedges = keep & (roles == "kusabi")
            plane_y = 13.775 + ((cx - px) / 0.36) * 0.0512
            upper_w = wedges & (cy > plane_y)
            lower_w = wedges & (cy <= plane_y)
            t_exp[upper_w, :, 1] += 0.68
            t_exp[upper_w, :, 0] += 0.16
            t_exp[lower_w, :, 1] += 0.38
            t_exp[lower_w, :, 0] -= 0.10
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
