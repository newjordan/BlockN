"""Generate reloaded-GLB 4-panel architectural sheet for Malbork Teutonic High Castle.

Run: python -m scripts.neon_citadel_malbork_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_malbork as malbork
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    brick='9f4634',
    terracotta='b8543a',
    darkstone='524b47',
    limestone='e0d6c2',
    plaster='ece5d4',
    trim='e8dfcc',
    coping='d9cdb8',
    voussoir='b85842',
    keystone='ebe2cf',
    flagstone='9b9487',
    stair='d6cab2',
    timber='694426',
    copper='4a8573',
    gold='e5b63c',
    bedrock='5b5651',
    moat='2e657d',
)


def main():
    path = OUT / 'malbork.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, malbork.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing the detached Dansker Tower, 5-arch brick bridge over Nogat moat, High Castle & full Belfry Keep!
        ('exterior', [-0.54, 0.42, -0.88], [-5.5, 17.5, 0.0], 92.0, None),
        # 2. Interior cutaway slicing cleanly into the two-tier Gothic Cloister Courtyard, well pavilion, vaulted West Refectory & St. Mary's Church!
        ('interior', [-0.46, 0.54, -0.86], [0.0, 9.5, 2.5], 36.0, (2, -5.5)),
        # 3. Full East-West architectural section slicing straight through Dansker Tower, 5-arch covered bridge, Refectory, Cloister Courtyard & St. Mary's Apse!
        ('section', [0.0, 0.0, -1.0], [-6.0, 16.5, 0.0], 82.0, (2, -2.0)),
        # 4. Detail closeup on the iconic Detached Dansker Tower & 5-arch covered defensive brick gallery bridge rising from the Nogat moat!
        ('detail', [-0.36, 0.28, -0.94], [-25.5, 10.5, -2.0], 26.5, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove upper terracotta roofs & apse finial over the quadrangle so the vaulted Refectory, Church & 2-tier Cloister Courtyard shine!
            hide_roofs = np.isin(roles, ['terracotta', 'copper']) & (y > 16.0) & (x > -17.0)
            return ~hide_roofs & (x > -18.5) & (x < 22.0) & (z < 18.0)
        if i == 3:
            # Frame the Dansker Tower, 5-arch brick bridge & West High Castle gable cleanly
            return (x < -12.0) & (z > -16.0) & (z < 14.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('malbork', 'Malbork Teutonic High Castle', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
