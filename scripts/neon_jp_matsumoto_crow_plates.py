"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Matsumoto Crow Castle.

Run: python -m scripts.neon_jp_matsumoto_crow_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_matsumoto_crow as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "matsumoto_crow"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showing Dai-tenshu, Inui keep, & vermilion Tsukimi-yagura
    # Panel 2: Interior cutaway into Dai-tenshu showing 4 shinbashira, wedged bents, stairs & hidden 3rd mezzanine
    # Panel 3: True orthogonal section slicing through Dai-tenshu & Tsukimi-yagura revealing hidden mezzanine
    # Panel 4: Exploded Kanawa-tsugi keyed scarf joint & adjacent wedged through-tenon + tokyo brackets
    views = [
        ("exterior", [0.48, 0.42, -1.0], [-1.5, 13.0, -1.5], 68.0, None),
        ("interior", [-0.56, 0.40, -1.0], [0.0, 18.2, 0.0], 29.0, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [-1.0, 15.5, 0.0], 62.0, (2, -1.8)),
        ("joinery", [0.46, 0.34, -1.0], [0.0, 11.45, -7.80], 2.55, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -10.5)
                & (cx < 10.5)
                & (cy > 6.5)
                & (cy < 32.5)
                & ~np.isin(roles, [
                    "plaster", "shitami", "soot", "kawara", "kawara_roll",
                    "taruki", "fascia", "barge", "gable", "renji", "sill",
                    "dark_wood", "gold", "shachi", "ridge",
                ])
            )
        if i == 3:
            # Exploded closeup of the Dai-tenshu Tier-1 Kanawa-tsugi keyed scarf + shachi-sen pin + tokyo bracket
            keep = (
                (np.abs(cx) < 1.35)
                & (cy > 10.6)
                & (cy < 12.6)
                & (cz < -6.8)
                & (cz > -8.9)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "masu", "hijiki"])
            )
            t_exp = tri.copy()
            # Clean architectural explosion: separate kanawa halves horizontally, lift shachi-sen pin & tokyo bracket
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.18
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.18
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.12
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.38
            t_exp[keep & (roles == "masu"), :, 1] += 0.62
            t_exp[keep & (roles == "hijiki"), :, 1] += 0.72
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
