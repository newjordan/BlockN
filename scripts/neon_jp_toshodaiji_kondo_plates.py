"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Tōshōdai-ji Kondō Golden Hall.

Run: python -m scripts.neon_jp_toshodaiji_kondo_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_toshodaiji_kondo as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "toshodaiji_kondo"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.NIJU_KORYO_STATION
    views = [
        ("exterior", [0.46, 0.34, -1.0], [0.0, 6.4, 0.0], 35.5, None),
        ("interior", [-0.46, 0.36, -1.0], [0.0, 6.2, 0.4], 27.5, (2, -3.5)),
        ("section", [0.0, 0.0, -1.0], [0.0, 7.6, 0.0], 33.0, (2, 0.0)),
        ("joinery", [0.78, 0.26, -0.62], [sx, sy + 2.85, sz], 8.65, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cy > 0.1)
                & (cy < 12.8)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "fascia", "ridge", "plaster"])
                & ~((roles == "gold") & (cy > 11.5))
            )
        if i == 3:
            # Isolate ONLY the explicit central Tenpyo Niju-koryo double-tier rainbow truss at x=0!
            is_truss = (
                (np.abs(cx - sx) < 1.38)
                & (np.abs(cz - sz) < 3.65)
                & (tri[:, :, 1].min(1) > sy - 1.15)
                & (tri[:, :, 1].max(1) < sy + 4.85)
                & np.isin(roles, ["hashira", "kanawa_a", "kanawa_b", "ari_o", "kusabi", "shachi_sen", "masu", "hijiki", "makito", "spine"])
            )
            # Exclude outer wall girders or beams that might pass near x=0
            is_truss &= ~((roles == "masu") & (tri[:, :, 1].max(1) < sy - 0.10))
            keep = is_truss
            t_exp = tri.copy()
            # Clean architectural vertical explosion of the 2-tier rainbow truss & bottle-struts!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.26
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.56
            t_exp[keep & (roles == "masu") & (cy > sy + 0.5) & (cy < sy + 2.6), :, 1] += 0.56
            t_exp[keep & (roles == "hijiki") & (cy < sy + 2.6), :, 1] += 0.56
            t_exp[keep & (roles == "ari_o"), :, 1] += 0.96
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 1.32
            t_exp[keep & (roles == "masu") & (cy > sy + 2.6), :, 1] += 1.32
            t_exp[keep & (roles == "hijiki") & (cy > sy + 2.6), :, 1] += 1.32
            t_exp[keep & (roles == "makito"), :, 1] += 1.32
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 1.88
            t_exp[keep & (roles == "spine"), :, 1] += 1.72
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
