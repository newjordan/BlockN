"""Generate reloaded-GLB 4-panel architectural sheet for Corvin Castle (Hunyadi Citadel).

Run: python -m scripts.neon_citadel_corvin_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_corvin as corv
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e5dcc8',
    talus='cec2aa',
    quoin='efe6d3',
    trim='f2ebdb',
    coping='e0d5be',
    corbel='b5a891',
    voussoir='e8ddc6',
    keystone='f4ede0',
    plaster='f0e9da',
    marble='f3efe6',
    flagstone='a69e90',
    stair='dfd3bc',
    darkstone='726c64',
    terracotta='ad4331',
    timber='694426',
    oak='825a34',
    iron='282b31',
    copper='4a8573',
    gold='e8bc3e',
    cliff='8c8478',
    bedrock='605b55',
    water='2d708a',
)


def main():
    path = OUT / 'corvin.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, corv.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing the Zlaști canyon, soaring 4-pier viaduct bridge, Mace & Capistrano crimson spires & Ne Boisa Keep!
        ('exterior', [-0.52, 0.36, -0.90], [-4.0, 11.0, 0.0], 92.0, None),
        # 2. Interior cutaway exposing the two-aisle Gothic vaulted Knights' Hall (5 marble columns), Diet Hall & Matthias Renaissance Loggia!
        ('interior', [-0.44, 0.44, -0.88], [-4.5, 9.5, 2.0], 38.0, (2, -7.5)),
        # 3. Full East-West architectural section slicing straight down the 4-pier viaduct bridge, Knights' Hall, Courtyard, 4-arch Gallery & Ne Boisa Keep!
        ('section', [0.0, 0.0, -1.0], [-3.0, 11.0, 0.0], 84.0, (2, 2.0)),
        # 4. Detail closeup on the iconic Mace Tower with 4 spirelet bartizans, soaring Gothic viaduct bridge & cantilevered Diet Hall oriels!
        ('detail', [-0.62, 0.28, -0.84], [-18.5, 11.5, -6.5], 34.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove upper terracotta roofs over the Knights' Hall, New Gate Tower & North Wing cleanly
            hide_roof = np.isin(roles, ['terracotta', 'copper']) & (y > 14.5) & (x > -20.5) & (x < 16.0)
            return ~hide_roof & (x > -19.5) & (x < 16.5) & (z < 16.5)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('corvin', 'Corvin Castle (Hunyadi Citadel)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
