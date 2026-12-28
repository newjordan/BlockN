"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kurashiki Bikan Merchant Kura.

Run: python -m scripts.neon_jp_kura_kurashiki_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kura_kurashiki as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kura_kurashiki"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    sx, sy, sz = monument.KOYA_TRUSS_STATION
    views = [
        ("exterior", [0.46, 0.36, -1.0], [-0.4, 4.2, -1.4], 27.0, None),
        ("interior", [-0.52, 0.36, -1.0], [-2.0, 4.8, 2.5], 15.8, (2, -0.5)),
        ("section", [0.0, 0.0, -1.0], [-0.6, 4.5, 1.0], 24.5, (2, 1.2)),
        ("joinery", [0.76, 0.30, -0.64], [sx, sy + 1.55, sz], 7.45, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -7.6)
                & (cx < 3.6)
                & (cz > -1.2)
                & (cy > 1.25)
                & (cy < 9.9)
                & ~np.isin(roles, ["kawara", "kawara_roll", "taruki", "barge", "ridge", "plaster", "char", "white_lacquer", "black", "hoop"])
            )
        if i == 3:
            # Isolate ONLY the explicit central Koya-gumi heavy pine queen-post roof truss at x=-2.0!
            is_truss = (
                (np.abs(cx - sx) < 1.15)
                & (np.abs(cz - sz) < 3.15)
                & (tri[:, :, 1].min(1) > sy - 1.02)
                & (tri[:, :, 1].max(1) < sy + 3.25)
                & np.isin(roles, ["hashira", "keta", "kanawa_a", "kanawa_b", "ari_o", "kusabi", "king", "shachi_sen", "spine"])
            )
            # Exclude horizontal longitudinal beams/wall keta outside the ±0.45 truss bearing plates & interior center post
            is_truss &= ~((roles == "keta") & (np.abs(cx - sx) > 0.45))
            is_truss &= ~((roles == "hashira") & (np.abs(cz - sz) < 2.0))
            keep = is_truss
            t_exp = tri.copy()
            # Clean vertical explosion exposing the cambered tie-beam, queen-posts, collar-beam, wedges & king-post!
            t_exp[keep & (roles == "kanawa_a"), :, 1] += 0.24
            t_exp[keep & (roles == "kanawa_b"), :, 1] += 0.62
            t_exp[keep & (roles == "kusabi"), :, 0] -= 0.36
            t_exp[keep & (roles == "kusabi"), :, 1] += 0.62
            t_exp[keep & (roles == "ari_o"), :, 1] += 1.02
            t_exp[keep & (roles == "king"), :, 1] += 1.42
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 2.02
            t_exp[keep & (roles == "spine"), :, 1] += 1.82
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
