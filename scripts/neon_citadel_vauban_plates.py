"""Generate reloaded-GLB 4-panel architectural sheet for the Vauban Star Bastion Citadel.

Run: python -m scripts.neon_citadel_vauban_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_vauban as vaub
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='ceb793',
    limestone='e4dac6',
    ashlar='d3c2a4',
    quoin='ece2ce',
    trim='f0e8d7',
    coping='e0d4bc',
    voussoir='e5d9c0',
    keystone='efe6d2',
    vault='cbbba0',
    rib='e6dbc6',
    flagstone='a8a195',
    darkstone='726c64',
    blueslate='324863',
    terracotta='b05a3b',
    copper='4f8876',
    gold='dfb23b',
    timber='694426',
    oak='825732',
    iron='282b32',
    earth='6f7e4e',
    glacis='7a8a56',
    bedrock='615d57',
    moat='2d6882',
)


def main():
    path = OUT / 'vauban.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, vaub.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. High-angle hero aerial 3/4 view revealing the razor-sharp 5-fold Trace-Italienne star bastions, ravelins, flooded moat & glacis!
        ('exterior', [-0.42, 0.88, -0.78], [0.0, 2.0, 0.0], 128.0, None),
        # 2. Clean interior cutaway exposing Place d'Armes barracks, Porte Royale tunnel, exposed bomb-proof Powder Magazine vault & casemates!
        ('interior', [-0.46, 0.62, -0.84], [4.5, 3.0, 0.0], 56.0, (2, -23.0)),
        # 3. Full East-West architectural section slicing straight through outer glacis, ravelin, flooded moat, bastion, barracks, obelisk & powder magazine!
        ('section', [0.0, 0.0, -1.0], [0.0, 4.0, 0.0], 112.0, (2, 0.0)),
        # 4. Unobstructed detail closeup on the Porte Royale triumphal gatehouse, drawbridge, angled flank casemate gun embrasures, cannons & ravelin!
        ('detail', [0.46, 0.44, -0.88], [16.0, 4.2, -22.5], 34.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Hide ONLY the terracotta roof over the east powder magazine (sector 1) so its thick bomb-proof stone barrel vault is completely exposed!
            hide_mag_roof = (roles == 'terracotta') & (x > 10.0)
            return ~hide_mag_roof
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('vauban', 'Vauban Star Bastion Citadel', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
