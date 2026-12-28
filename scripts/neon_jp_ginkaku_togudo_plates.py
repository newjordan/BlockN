"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Ginkaku-ji Silver Pavilion & Sand Garden.

Run: python -m scripts.neon_jp_ginkaku_togudo_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_ginkaku_togudo as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "ginkaku_togudo"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Iconic Kyoto 3/4 view showcasing dark-hinoki Ginkaku-ji, white-sand Kogetsudai cone, wave-raked Ginshadan, & Togudo!
    # Panel 2: Interior cutaway of Silver Pavilion exposing Shoin Floor 1, Zen Katomado Floor 2, Kannon altar & central phoenix spire!
    # Panel 3: True orthogonal section slicing straight through Silver Pavilion, Kogetsudai moon-viewing sand cone, & raked Ginshadan!
    # Panel 4: Exploded Higashiyama Shoin corner post + mitered Nageshi tie-rails + bronze Kugikakushi studs + upper keta tenon!
    sx, sy, sz = monument.SHOIN_CORNER_STATION
    views = [
        ("exterior", [0.46, 0.40, -1.0], [1.5, 4.5, 0.0], 46.0, None),
        ("interior", [-0.52, 0.36, -1.0], [-6.5, 6.2, 1.5], 17.5, (2, 0.5)),
        ("section", [0.0, 0.0, -1.0], [1.5, 6.8, 0.0], 39.0, (2, 0.0)),
        ("joinery", [0.58, 0.34, -1.0], [sx - 0.15, sy + 0.55, sz + 0.15], 3.1, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx < 1.0)
                & (cz > -4.5)
                & (cz < 7.5)
                & ~np.isin(roles, ["dark_wood", "soot", "taruki", "fascia", "plaster", "shoji"])
                & ~((roles == "hashira") & (cy > 5.0) & (np.abs(cx + 6.5) < 3.4) & (np.abs(cz - 1.5) < 2.9))
            )
        if i == 3:
            # Isolate ONLY the explicit shoin_nageshi_corner_joint at (-2.9, 4.75, -1.6)!
            is_post = (
                (roles == "hashira")
                & (np.abs(cx - sx) < 0.14)
                & (np.abs(cz - sz) < 0.14)
                & (tri[:, :, 1].min(1) > sy - 0.72)
                & (tri[:, :, 1].max(1) < sy + 1.62)
            )
            is_other = (
                (cx > sx - 1.6)
                & (cx < sx + 0.65)
                & (cz > sz - 0.65)
                & (cz < sz + 1.6)
                & (cy > sy - 0.20)
                & (cy < sy + 1.65)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "gold", "keta", "shachi_sen"])
            )
            keep = is_post | is_other
            t_exp = tri.copy()
            # Pull orthogonal Nageshi rails outward along -Z and +X, studs slightly further, & lift upper keta + pin!
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.34
            t_exp[keep & (roles == "kanawa_b"), :, 0] += 0.34
            t_exp[keep & (roles == "gold") & (cz < sz - 0.15), :, 2] -= 0.56
            t_exp[keep & (roles == "gold") & (cx > sx + 0.15), :, 0] += 0.56
            t_exp[keep & (roles == "keta"), :, 1] += 0.42
            t_exp[keep & (roles == "shachi_sen"), :, 1] += 0.42
            t_exp[keep & (roles == "shachi_sen"), :, 2] -= 0.52
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
