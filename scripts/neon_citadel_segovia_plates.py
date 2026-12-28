"""Generate reloaded-GLB 4-panel architectural sheet for the Alcázar of Segovia.

Run: python -m scripts.neon_citadel_segovia_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_segovia as seg
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='d6bd93',
    limestone='e4d7be',
    ashlar='ceb894',
    quoin='ebdcca',
    trim='efe5d2',
    coping='e2d4ba',
    corbel='ae9a7c',
    voussoir='e6d8bd',
    keystone='f0e6d2',
    vault='cbb99a',
    rib='e7dbc4',
    flagstone='a89d8b',
    stair='dacbb0',
    blueslate='2c425e',
    copper='4e8978',
    gold='e0b238',
    timber='694426',
    oak='825732',
    iron='282b31',
    cliff='94836e',
    bedrock='665e55',
)


def main():
    path = OUT / 'segovia.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, seg.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing narrow ship-prow cliff crag, witch-hat blue-slate spires, Torre de Juan II & chasm bridge
        ('exterior', [-0.46, 0.36, -0.92], [0.0, 11.5, 0.0], 82.0, None),
        # 2. Clean unobstructed cutaway into the vaulted Hall of Kings, golden royal thrones, gilded Mudéjar frieze & Patio de Armas arcades
        ('interior', [-0.34, 0.42, -0.94], [-7.5, 8.2, 0.5], 29.0, (2, -4.3)),
        # 3. Longitudinal East-West architectural section slicing the entire ship-prow cliff, Hall of Kings, Patio, Torre de Juan II & drawbridge chasm!
        ('section', [0.0, 0.0, -1.0], [1.0, 11.0, 0.0], 78.0, (2, 0.0)),
        # 4. Detail closeup on Torre de Juan II crowned by its TWELVE corbeled bartizan watch-turrets & witch-hat spires!
        ('detail', [0.68, 0.34, -0.78], [14.8, 28.2, 0.0], 25.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove the palace roof & southern flanker towers so the vaulted Hall of Kings + golden thrones + Patio arcades shine cleanly!
            cut_roof = (x < -2.5) & (y > 13.6)
            return ~cut_roof & (x > -21.0) & (x < 10.5) & (z < 10.0)
        if i == 3:
            # Frame the upper crown of Torre de Juan II with all 12 bartizans cleanly
            return (x > 6.5) & (y > 12.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('segovia', 'Alcazar of Segovia', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
