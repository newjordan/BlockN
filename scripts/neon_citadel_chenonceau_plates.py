"""Generate reloaded-GLB 4-panel architectural sheet for Château de Chenonceau.

Run: python -m scripts.neon_citadel_chenonceau_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_chenonceau as chen
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e8e1ce',
    quoin='efe9d8',
    trim='f4efe0',
    coping='e6decb',
    voussoir='ece4d1',
    keystone='f6f1e4',
    vault='d7ceb9',
    marble='f4f1e8',
    flagstone='b5ae9d',
    stair='e2d9c4',
    darkstone='49515c',
    blueslate='2d425e',
    timber='694426',
    oak='855b35',
    copper='4e8a77',
    gold='e8bc3e',
    earth='637d4c',
    bedrock='5c5853',
    water='327791',
)


def main():
    path = OUT / 'chenonceau.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, chen.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SE across the River Cher showing all 5 stone river arches, 2-storey Gallery, Royal Chapel Apse, Keep & Tour des Marques!
        ('exterior', [0.74, 0.36, -0.78], [0.0, 10.5, -14.0], 86.0, None),
        # 2. Clean interior cutaway looking FROM West (-X) INTO the x >= 0 half to reveal the checkered marble Ballroom floor, coffered oak ceiling & straight stair!
        ('interior', [-0.76, 0.48, -0.68], [0.0, 6.8, -11.0], 34.0, (0, 0.0)),
        # 3. Full North-South longitudinal architectural section slicing straight through the 5-arch River Gallery, Square Keep, straight stair, drawbridge & Tour des Marques!
        ('section', [-1.0, 0.0, 0.0], [0.0, 12.0, -14.0], 84.0, (0, 0.0)),
        # 4. Detail closeup on the Square Château des Bohier Keep, projecting Gothic-Renaissance Royal Chapel Apse, cantilevered corner bartizans & cutwater arches!
        ('detail', [0.72, 0.28, -0.82], [4.0, 11.5, -3.0], 32.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove upper roof & ridge above y = 13.8 so the Ballroom floor, coffered oak ceiling, rib-vaulted vestibule & straight stair open cleanly!
            return (y < 13.8) & (z > -48.0) & (z < 12.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('chenonceau', 'Chateau de Chenonceau', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
