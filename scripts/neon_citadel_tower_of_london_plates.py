"""Generate reloaded-GLB 4-panel architectural sheet for the Tower of London.

Run: python -m scripts.neon_citadel_tower_of_london_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_tower_of_london as tol
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e8e0cd',
    trim='f2ebda',
    quoin='efe7d5',
    voussoir='e5d9c0',
    keystone='f4ede0',
    vault='d5cbb6',
    ashlar='a69f92',
    darkstone='68645d',
    coping='bdb6a8',
    flagstone='9a9488',
    stair='dfd4bc',
    blueslate='28384d',
    iron='26292f',
    copper='4e8976',
    gold='e8bc3e',
    earth='62784a',
    bedrock='54514c',
    water='2c657d',
)


def main():
    path = OUT / 'tower_of_london.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, tol.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW over the River Thames showing Traitors' Gate water-arch, concentric walls & pale Caen-stone White Tower!
        ('exterior', [-0.52, 0.46, -0.88], [0.0, 10.5, -2.0], 98.0, None),
        # 2. Interior cutaway slicing cleanly into the White Tower to reveal the Romanesque colonnade & tunnel vault of St. John's Chapel + NE spiral stair!
        ('interior', [-0.54, 0.42, -0.84], [2.5, 13.5, 1.0], 34.0, (2, -5.2)),
        # 3. Full North-South architectural section slicing through the Thames, Traitors' Gate water-arch, Bloody Tower, White Tower & Royal Moat!
        ('section', [-1.0, 0.0, 0.0], [0.0, 13.0, -4.0], 88.0, (0, 2.5)),
        # 4. Detail closeup on the iconic wide single-span Traitors' Gate water-arch (St. Thomas's Tower) & iron water-portcullis over the Thames barge basin!
        ('detail', [-0.36, 0.24, -0.94], [0.0, 6.0, -25.5], 26.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (x > -14.5) & (x < 18.0) & (z < 15.0) & (y > -0.5)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('tower_of_london', 'Tower of London & White Tower', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
