"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Chuson-ji Konjikido Hall of Gold.

Run: python -m scripts.neon_jp_chusonji_konjikido_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_chusonji_konjikido as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "chusonji_konjikido"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Dazzling 3/4 view of the all-gold Heian jewel-box sanctuary & gilded pyramidal shingle roof!
    # Panel 2: Opulent interior cutaway revealing the 4 pearl-banded Maki-bashira columns & 3 Fujiwara relic altars (33 deities)!
    # Panel 3: True orthogonal section slicing straight across all 3 Fujiwara altars, pearl columns & gilded hogyo roof!
    # Panel 4: Exploded Heian Gotenjo interlocking coffered ceiling grid + mother-of-pearl boss rosettes + gilded coffer panel!
    gx, gy, gz = monument.GOTENJO_STATION
    views = [
        ("exterior", [0.46, 0.34, -1.0], [0.0, 5.8, 0.0], 24.0, None),
        ("interior", [-0.52, 0.36, -1.0], [0.0, 3.8, 0.5], 13.5, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 6.4, 0.0], 21.0, (2, 0.5)),
        ("joinery", [0.50, 0.42, -1.0], [gx, gy + 0.52, gz], 3.3, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            # Strip golden roof shingles AND outer wall medallions/brackets outside the 4.25m interior cube!
            outside_wall = ((np.abs(cx) > 4.25) | (np.abs(cz) > 4.25)) & (cy > 1.8) & np.isin(roles, ["gold", "white_lacquer", "coffer", "black"])
            return (cy < 5.95) & ~outside_wall & ~np.isin(roles, ["taruki"])
        if i == 3:
            # Isolate ONLY the explicit central Gotenjo coffered ceiling module at (0.0, 5.15, 0.0)!
            keep = (
                (np.abs(cx - gx) < 1.25)
                & (np.abs(cz - gz) < 1.25)
                & (cy > gy - 0.15)
                & (cy < gy + 0.55)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "white_lacquer", "coffer", "gold"])
            )
            t_exp = tri.copy()
            # Clean vertical architectural explosion of the 5 Gotenjo coffer ceiling layers:
            # 1) mother-of-pearl boss pins drop -0.22; 2) X-ribs at base; 3) Z-ribs lift +0.26;
            # 4) inlaid coffer square lifts +0.58; 5) top gold ceiling board lifts +0.92!
            t_exp[keep & (roles == "white_lacquer"), :, 1] -= 0.22
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.26
            t_exp[keep & (roles == "coffer"), :, 1] += 0.58
            t_exp[keep & (roles == "gold"), :, 1] += 0.92
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
