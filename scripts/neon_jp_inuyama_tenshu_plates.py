"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Inuyama Castle Cliff-Top Keep.

Run: python -m scripts.neon_jp_inuyama_tenshu_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_inuyama_tenshu as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "inuyama_tenshu"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Iconic Kiso River cliff-top 3/4 view showcasing rocky bluff, stone bastion, Boro-gata keep & panoramic Mawari-en!
    # Panel 2: Interior cutaway of the 4-storey Boro-gata timber keep revealing twin shinbashira masts & cantilevered balcony!
    # Panel 3: True orthogonal side section (along X!) slicing straight from Kiso River up the cliff bluff into the keep & balcony!
    # Panel 4: Exploded Mawari-en cantilevered balcony outrigger (hanegi), pierced wall post, diagonal hozue strut, wedge & ledger!
    hx, hy, hz = 0.0, 26.85, 1.8 - 4.1  # (0.0, 26.85, -2.3)
    views = [
        ("exterior", [0.46, 0.30, -1.0], [1.5, 16.5, -1.5], 54.0, None),
        ("interior", [-0.54, 0.34, -1.0], [0.0, 23.5, 1.8], 25.0, (2, -0.5)),
        ("section", [-1.0, 0.0, 0.0], [0.0, 18.0, -1.5], 48.0, (0, 0.0)),
        ("joinery", [0.74, 0.28, -0.82], [hx, hy + 0.10, hz - 0.45], 3.3, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -9.5)
                & (cx < 9.5)
                & (cy > 15.2)
                & (cy < 32.0)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "plaster", "shitami", "renji", "sill", "barge", "gable", "ridge", "gold", "shachi"])
            )
        if i == 3:
            # Isolate ONLY the explicit mawari_en_outrigger_joint at (0.0, 26.85, -2.3)!
            keep = (
                (np.abs(cx - hx) < 1.05)
                & (cz > hz - 1.50)
                & (cz < hz + 1.15)
                & (cy > hy - 1.35)
                & (cy < hy + 1.35)
                & np.isin(roles, ["hashira", "kanawa_a", "kanawa_b", "kusabi", "keta"])
            )
            t_exp = tri.copy()
            # Pull the cantilevered Hanegi outrigger & outer ledger forward (-Z), drop the diagonal Hozue knee-strut slightly,
            # and lift the golden tapered Kusabi wedge straight above the post mortise!
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.42
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.46
            t_exp[keep & (roles == "kanawa_b"), :, 2] -= 0.42
            t_exp[keep & (roles == "kanawa_b"), :, 1] -= 0.26
            t_exp[keep & (roles == "keta"), :, 2] -= 0.42
            t_exp[keep & (roles == "keta"), :, 1] += 0.34
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
