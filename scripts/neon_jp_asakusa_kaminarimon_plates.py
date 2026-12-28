"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Sensō-ji Kaminarimon Thunder Gate.

Run: python -m scripts.neon_jp_asakusa_kaminarimon_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_asakusa_kaminarimon as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "asakusa_kaminarimon"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.CHOCHIN_YOKE_STATION
    views = [
        ("exterior", [0.46, 0.34, -1.0], [0.0, 5.2, 3.2], 32.0, None),
        ("interior", [-0.50, 0.34, -1.0], [0.0, 5.2, 0.0], 17.5, (2, -2.8)),
        ("section", [0.0, 0.0, -1.0], [0.0, 5.8, 0.0], 22.0, (2, -0.35)),
        ("joinery", [0.48, 0.32, -1.0], [sx, sy + 0.32, sz], 5.85, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (np.abs(cx) < 7.2)
                & (cz > -3.5)
                & (cz < 3.5)
                & (cy > 0.1)
                & (cy < 11.4)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "barge", "gable", "ridge", "plaster"])
                & ~((roles == "gold") & (cy > 9.5))
            )
        if i == 3:
            # Isolate ONLY the explicit central Kaminarimon Rainbow Beam + Giant Lantern Suspension Yoke!
            is_yoke = (
                (np.abs(cx - sx) < 2.75)
                & (np.abs(cz - sz) < 1.05)
                & (tri[:, :, 1].min(1) > sy - 1.42)
                & (tri[:, :, 1].max(1) < sy + 1.25)
                & np.isin(roles, ["hashira", "masu", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen", "hoop", "black", "gold"])
            )
            # Exclude outer wall nameplate plaque or unrelated black/gold outside the central lantern collar
            is_yoke &= ~((np.isin(roles, ["black", "gold"])) & (tri[:, :, 1].max(1) > sy - 0.15))
            keep = is_yoke
            t_exp = tri.copy()
            # Clean vertical explosion of the Rainbow Beam, Saddle Yoke, Shackle & Lantern Crown!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.28
            t_exp[keep & (roles == "kusabi"), :, 2] -= 0.34
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.62
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.72
            t_exp[keep & (roles == "hoop"), :, 1] += 0.28
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.26
            t_exp[keep & np.isin(roles, ["black", "gold"]), :, 1] -= 0.32
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
