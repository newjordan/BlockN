"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Ishiyama-dera Tahoto Pagoda.

Run: python -m scripts.neon_jp_tahoto_ishiyama_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_tahoto_ishiyama as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "tahoto_ishiyama"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing square lower hall, pure-white Kamebara dome, cylindrical drum, square upper roof & sorin!
    # Panel 2: Interior cutaway exposing Dainichi Nyorai on lotus dais, 4 Shiten-bashira masts, circular crimson gallery & radiating brackets!
    # Panel 3: True orthogonal section slicing right through the square-to-round-to-square Tahoto transition & sorin spire!
    # Panel 4: Exploded circular ring-beam (maru-keta) scarf + shachi_sen pin + daito/hijiki + 5 diverging ogi-daruki fan rafters!
    ox, oy, oz = monument.OGI_JOINERY_STATION
    views = [
        ("exterior", [0.56, 0.28, -1.0], [0.0, 12.8, 0.0], 30.0, None),
        ("interior", [-0.55, 0.34, -1.0], [0.0, 9.5, 0.0], 20.0, (2, -1.2)),
        ("section", [0.0, 0.0, -1.0], [0.0, 13.0, 0.0], 29.0, (2, 0.0)),
        ("joinery", [0.54, 0.42, -1.0], [ox, oy + 0.72, oz - 0.35], 3.3, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return ~np.isin(roles, ["dark_wood", "soot", "taruki", "plaster", "white_lacquer"]) & ~((roles == "hashira") & (cy > 5.5))
        if i == 3:
            # Isolate ONLY the explicit tahoto_drum_ring_joint at (0.0, 12.10, -2.15)!
            keep = (
                (np.abs(cx - ox) < 1.35)
                & (cz < -1.1)
                & (cz > -4.0)
                & (cy > oy - 0.1)
                & (cy < oy + 1.45)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen", "masu", "hijiki", "odaruki"])
            )
            # Keep only the 5 diverging fan-rafters from tahoto_drum_ring_joint (they sit at cy in [oy+0.55, oy+1.10])
            # Exclude nearby drum mitesaki masu/odaruki at different angles (their cz > -2.35 and cy > oy+1.05 or |cx| > 0.7)
            is_local_masu = (roles == "masu") & (np.abs(cx) < 0.28) & (cy > oy + 0.22) & (cy < oy + 0.50)
            is_local_hijiki = (roles == "hijiki") & (np.abs(cx) < 0.20)
            is_local_fan = (roles == "odaruki") & (tri[:, :, 1].min(1) > oy + 0.50) & (tri[:, :, 1].max(1) < oy + 1.08) & (np.abs(cx) < 0.68) & (cz < -1.85)
            keep = keep & (np.isin(roles, ["kanawa_a", "kanawa_b", "shachi_sen"]) | is_local_masu | is_local_hijiki | is_local_fan)
            t_exp = tri.copy()
            # Separate the twin curved ring-beam halves slightly along X, pull draw-pin forward, lift masu/hijiki & fan rafters!
            t_exp[keep & (roles == "kanawa_a"), :, 0] -= 0.14
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.14
            t_exp[keep & (roles == "shachi_sen"), :, 2] -= 0.42
            t_exp[keep & (roles == "masu"), :, 1] += 0.30
            t_exp[keep & (roles == "hijiki"), :, 1] += 0.56
            t_exp[keep & (roles == "odaruki"), :, 1] += 0.88
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
