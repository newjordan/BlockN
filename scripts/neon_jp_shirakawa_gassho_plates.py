"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Shirakawa-go Gassho-zukuri Farmhouse.

Run: python -m scripts.neon_jp_shirakawa_gassho_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_shirakawa_gassho as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "shirakawa_gassho"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior dramatic 3/4 view showcasing the 60-degree thick layered reed thatch, tiered gable shoji, & spinning waterwheel!
    # Panel 2: Interior cutaway revealing the glowing irori hearth, curved chona-bari beams, 3 silkworm lofts & praying-hands A-frames!
    # Panel 3: True orthogonal section slicing straight across the 60-degree thatch, 4 storeys, irori hearth & mountain waterwheel!
    # Panel 4: Exploded Gassho ('praying hands') A-frame apex half-lap + ridge pole + collar tie + neso hazel lashings!
    gx, gy, gz = monument.GASSHO_APEX_STATION
    views = [
        ("exterior", [0.64, 0.34, -1.0], [1.0, 6.8, -0.5], 34.0, None),
        ("interior", [-0.58, 0.30, -1.0], [0.0, 6.8, 0.0], 22.0, (2, -2.5)),
        ("section", [0.0, 0.0, -1.0], [1.5, 7.6, 0.0], 29.0, (2, 0.0)),
        ("joinery", [0.52, 0.28, -1.0], [gx, gy - 0.80, gz], 5.6, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -7.2)
                & (cx < 7.2)
                & (cz > -10.5)
                & (cz < 10.5)
                & ~np.isin(roles, ["fascia", "approach", "sangi", "taruki", "plaster", "shoji", "renji"])
                & ~((roles == "dark_wood") & (cy > 3.55))
            )
        if i == 3:
            # Isolate ONLY the central Gassho A-frame apex joint at (0.0, 13.6, 0.0)!
            keep = (
                (np.abs(cz - gz) < 1.35)
                & (cy > gy - 3.6)
                & (cy < gy + 1.8)
                & np.isin(roles, ["kanawa_a", "kanawa_b", "spine", "nuki", "kusabi"])
            )
            # Exclude the full-length 22m main ridge spine (keep only the 2.3m local apex ridge pole!)
            z_span = tri[:, :, 2].max(1) - tri[:, :, 2].min(1)
            keep = keep & ~((roles == "spine") & (z_span > 3.0))
            t_exp = tri.copy()
            # Separate the twin half-lapped praying-hands rafters along Z, lift ridge pole up, pull collar tie & neso collars forward!
            t_exp[keep & (roles == "kanawa_a"), :, 2] -= 0.28
            t_exp[keep & (roles == "kanawa_b"), :, 2] += 0.28
            t_exp[keep & (roles == "spine"), :, 1] += 0.58
            t_exp[keep & (roles == "nuki"), :, 2] -= 0.68
            t_exp[keep & (roles == "kusabi"), :, 2] -= 1.05
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
