"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Shuri-jo Seiden Royal Palace.

Run: python -m scripts.neon_jp_shuri_seiden_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_shuri_seiden as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet

# Authentic Okinawan Ryukyu terracotta-red barrel roof tiles with crisp white lime-mortar joints!
RYUKYU_PALETTE = dict(
    kawara="a43828",
    kawara_roll="c34e38",
    fascia="f2ece0",
    approach="dfd5c3",
    sangi="cbc0ac",
    vermilion="b8261c",
    kanawa_a="be2d20",
    kanawa_b="8e1e15",
)


def main():
    name = "shuri_seiden"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members, palette=RYUKYU_PALETTE)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Radiant 3/4 view across the striped Una plaza showcasing the crimson Seiden, Tohafu gable, dragon pillars & red tile roofs!
    # Panel 2: Interior cutaway revealing the TWO-STOREY gilded Usasuka royal throne rooms & crimson colonnade!
    # Panel 3: True orthogonal section slicing straight through both royal throne levels, Tohafu portico, & red-tiled irimoya roof!
    # Panel 4: Exploded Ryukyu Seiden lacquered Kanawa-tsugi eaves scarf + 2-tier gilded dragon bracket & odaruki tail-rafter!
    sx, sy, sz = monument.SEIDEN_JOINERY_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [0.0, 9.2, -2.5], 50.0, None),
        ("interior", [-0.52, 0.34, -1.0], [0.0, 8.8, 0.5], 30.0, (2, -5.0)),
        ("section", [0.0, 0.0, -1.0], [0.0, 10.6, 0.0], 42.0, (2, 1.0)),
        ("joinery", [0.52, 0.34, -1.0], [sx, sy + 1.05, sz - 0.35], 3.4, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -15.5)
                & (cx < 15.5)
                & (cz > -8.5)
                & (cz < 9.5)
                & ~((roles == "gold") & (cy > 18.5))
                & ~((roles == "vermilion") & (cy > 13.1))
                & ~np.isin(roles, ["kawara", "kawara_roll", "fascia", "barge", "gable", "ridge"])
            )
        if i == 3:
            # Isolate ONLY the explicit central south seiden_dragon_eave_joint at (0.0, 11.45, -7.2)!
            keep = (
                (np.abs(cx - sx) < 1.55)
                & (cy >= sy - 0.05)
                & (cy < sy + 2.05)
                & (cz > sz - 1.65)
                & (cz < sz + 0.85)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "gold", "vermilion"])
            )
            # Exclude upper-story crimson wall panels below sy + 0.40 and horizontal roof rafters
            keep = keep & ~((roles == "vermilion") & (cy < sy + 0.40))
            keep = keep & ~((roles == "vermilion") & (tri[:, :, 2].min(1) < sz - 1.35))
            t_exp = tri.copy()
            # Separate the crimson kanawa-tsugi scarf halves along X, lift golden shachi_sen draw-pin, & explode gilded bracket above!
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.18
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.18
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.08
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.34
            is_upper = keep & (cy >= sy + 0.39) & np.isin(roles, ["gold", "vermilion"])
            t_exp[is_upper, :, 1] += 0.56
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
