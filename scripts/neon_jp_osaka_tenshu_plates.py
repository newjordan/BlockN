"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Osaka Castle Golden-Tiger Keep.

Run: python -m scripts.neon_jp_osaka_tenshu_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_osaka_tenshu as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "osaka_tenshu"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Dramatic 3/4 view across the moat showcasing megalithic ramparts, white tiers, copper roofs & black-gold tiger crown!
    # Panel 2: Interior cutaway of the 5-tier keep revealing all 4 towering shinbashira masts, wedged bents & golden veranda!
    # Panel 3: True orthogonal section slicing straight across the megalithic ramparts, 5 tiers & colossal golden Shachihoko!
    # Panel 4: Exploded Sumi-keta 90-degree corner eaves half-lap + vertical locking dowel + 45-deg diagonal hiuchi-bari corner brace!
    sx, sy, sz = monument.SUMI_KETA_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [-2.0, 17.5, -2.0], 62.0, None),
        ("interior", [-0.54, 0.38, -1.0], [0.0, 22.0, 0.0], 29.0, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [-2.0, 19.5, 0.0], 56.0, (2, 0.0)),
        ("joinery", [0.56, 0.42, -1.0], [sx - 0.55, sy + 0.25, sz + 0.55], 3.85, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -10.8)
                & (cx < 10.8)
                & (cy > 11.2)
                & (cy < 33.8)
                & ~((roles == "gold") & ((cy < 28.2) | (cy > 29.55) | (np.abs(cx) > 6.45) | (np.abs(cz) > 5.65)))
                & ~np.isin(roles, ["copper", "kawara_roll", "taruki", "white_lacquer", "renji", "barge", "gable", "ridge", "black"])
            )
        if i == 3:
            # Isolate ONLY the explicit sumi_keta_corner_joint at (8.8, 16.05, -7.4)!
            is_post = (
                (roles == "hashira")
                & (np.abs(cx - sx) < 0.22)
                & (np.abs(cz - sz) < 0.22)
                & (tri[:, :, 1].min(1) > sy - 1.25)
                & (tri[:, :, 1].max(1) < sy + 0.05)
            )
            is_joint = (
                (cx > sx - 2.15)
                & (cx < sx + 0.55)
                & (cz > sz - 0.55)
                & (cz < sz + 2.15)
                & (cy > sy - 0.25)
                & (cy < sy + 0.65)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "kusabi"])
            )
            keep = is_post | is_joint
            t_exp = tri.copy()
            # Clean vertical explosion of the 90-deg Sumi-keta half-lap, 45-deg Hiuchi-bari brace, & vertical locking dowel!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.24
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.64
            t_exp[keep & (roles == "kusabi"), :, 1] += 1.05
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.38
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
