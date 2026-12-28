"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Todai-ji Shoso-in Treasury.

Run: python -m scripts.neon_jp_azekura_shosoin_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_azekura_shosoin as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "azekura_shosoin"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the 40 elevated stilts, 3-vault Azekura log/plank walls & sweeping Yosemune hip roof!
    # Panel 2: Interior cutaway exposing all 3 vaults, Silk Road crimson-and-gold Karabitsu treasure chests, 40 stilts & Nara roof truss!
    # Panel 3: True orthogonal section slicing straight across all 3 imperial vaults (North, Middle, South) & 40 elevated stilts!
    # Panel 4: Exploded Azekura-zukuri interlocking triangular-prism horizontal log corner (alternating X & Z triangular prisms!)
    ax, ay, az = monument.AZEKURA_CORNER_STATION
    views = [
        ("exterior", [0.46, 0.32, -1.0], [0.0, 6.8, 0.0], 46.0, None),
        ("interior", [-0.52, 0.36, -1.0], [0.0, 6.2, 0.0], 34.0, (2, -3.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 7.6, 0.0], 44.0, (2, 0.0)),
        ("joinery", [0.66, 0.36, -1.0], [ax - 0.55, ay + 1.05, az + 0.55], 4.2, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return ~((roles == "gold") & (cy > 14.2)) & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "ridge"])
        if i == 3:
            # Isolate ONLY the explicit 6-course Azekura triangular-prism corner interlock specimen (roles kanawa_a & kanawa_b)!
            keep = np.isin(roles, ["kanawa_a", "kanawa_b"])
            t_exp = tri.copy()
            # Explode each of the 6 alternating triangular-prism log courses vertically so the triangular-section
            # flat-inside / sharp-ridge-outside corner cross-interlock is unmistakably legible!
            step_y = 0.17
            for k in range(6):
                y_lo = ay + k * step_y - 0.02
                y_hi = ay + k * step_y + 0.34 + 0.02
                role_k = "kanawa_a" if k % 2 == 0 else "kanawa_b"
                m = keep & (roles == role_k) & (tri[:, :, 1].min(1) >= y_lo) & (tri[:, :, 1].max(1) <= y_hi)
                t_exp[m, :, 1] += k * 0.24
                if k % 2 == 0:
                    t_exp[m, :, 0] -= 0.12
                else:
                    t_exp[m, :, 2] += 0.12
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
