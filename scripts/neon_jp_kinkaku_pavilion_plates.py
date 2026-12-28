"""Generate GLB and reloaded-GLB 4-panel comparison sheet for Kinkaku-ji Golden Pavilion.

Run: python -m scripts.neon_jp_kinkaku_pavilion_plates [--reload]
"""
import sys
import numpy as np

from core.architecture import neon_jp_kinkaku_pavilion as monument
from .neon_jp_plates_common import OUT, export_glb, reload_glb, render_sheet


def main():
    name = "kinkaku_pavilion"
    path = OUT / f"{name}.glb"
    if "--reload" not in sys.argv:
        export_glb(path, monument.members)
    tri, rgb, roles = reload_glb(path)

    # Panel 1: Exterior 3/4 view across Kyoko-chi Mirror Pond showing all 3 styles, tsuridono, islets & arched bridge
    # Panel 2: Interior cutaway revealing stacked Shinden/Buke/Zen structural bays, Shaka & Kannon altars, roof truss
    # Panel 3: True orthogonal section slicing through all 3 storeys, tsuridono fishing deck, and phoenix apex
    # Panel 4: Exploded Ari-tsugi dovetail scarf joint & Mitesaki-tokyo bracket + odaruki tail-rafter closeup
    jx, jy, jz = monument.JOINERY_STATION
    views = [
        ("exterior", [-0.56, 0.34, -1.0], [-0.8, 6.2, -1.8], 42.0, None),
        ("interior", [-0.55, 0.36, -1.0], [0.0, 9.2, 0.0], 23.0, (2, -1.2)),
        ("section", [0.0, 0.0, -1.0], [-1.5, 9.5, 0.0], 31.0, (2, 0.0)),
        ("joinery", [0.40, 0.56, -1.0], [jx, jy + 0.72, jz - 0.15], 2.35, None),
    ]

    def filters(i):
        cx, cy, cz = tri.mean(1).T
        if i == 1:
            return (
                (cx > -8.5)
                & (cx < 8.5)
                & (cz > -6.5)
                & (cz < 6.5)
                & ~np.isin(roles, ["dark_wood", "soot", "taruki", "fascia", "plaster", "shoji"])
            )
        if i == 3:
            # Isolate central Ari-tsugi dovetail scarf + 2-tier Mitesaki bracket + odaruki tail-rafter
            keep = (
                (np.abs(cx - jx) < 0.78)
                & (cy > jy - 0.30)
                & (cy < jy + 2.20)
                & (cz > jz - 1.40)
                & (cz < jz + 1.00)
                & np.isin(roles, ["ari_o", "ari_me", "masu", "makito", "hijiki", "odaruki"])
            )
            t_exp = tri.copy()
            # Pull the dovetail scarf halves cleanly apart along X and lift the mitesaki + odaruki above!
            t_exp[keep & (roles == "ari_o"), :, 0] -= 0.22
            t_exp[keep & (roles == "ari_me"), :, 0] += 0.22
            t_exp[keep & (roles == "ari_me"), :, 1] += 0.10
            t_exp[keep & (roles == "masu"), :, 1] += 0.34
            t_exp[keep & (roles == "makito"), :, 1] += 0.44
            t_exp[keep & (roles == "hijiki"), :, 1] += 0.54
            t_exp[keep & (roles == "odaruki"), :, 1] += 0.72
            t_exp[keep & (roles == "odaruki"), :, 2] -= 0.16
            return keep, t_exp, rgb
        return np.ones(len(tri), dtype=bool)

    sheet = render_sheet(name, tri, rgb, views, filters)
    print(f"Wrote {sheet}")


if __name__ == "__main__":
    main()
