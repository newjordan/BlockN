"""Generate reloaded-GLB 4-panel architectural sheet for Dover Castle ('Key to England').

Run: python -m scripts.neon_citadel_dover_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_dover as dov
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    chalk='f0ece0',
    limestone='e4dcc8',
    sandstone='d6c4a4',
    ashlar='b0a89a',
    darkstone='726e68',
    trim='efe8d6',
    coping='d4cbb8',
    voussoir='dfd3bc',
    keystone='f0e7d4',
    vault='cec3ac',
    flagstone='9c968a',
    stair='dfd4bc',
    brick='a84d3a',
    terracotta='b8583e',
    oak='825a34',
    iron='26292f',
    gold='e8bc3e',
    earth='627d49',
    bedrock='5b5752',
    water='2c6d87',
)


def main():
    path = OUT / 'dover.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, dov.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SE over the White Cliffs of Dover showing Roman Pharos, St. Mary in Castro, concentric curtains & Henry II's Great Tower Keep!
        ('exterior', [0.58, 0.44, -0.86], [2.0, 9.0, -3.0], 106.0, None),
        # 2. Interior cutaway exposing Henry II's Great Tower Keep (central spine wall, vaulted State Halls, spiral stairs) & East Forebuilding ceremonial staircase!
        ('interior', [0.54, 0.44, -0.84], [2.0, 13.5, 2.0], 38.0, (2, -5.5)),
        # 3. Full East-West architectural section slicing straight through Constable's Gate, Inner Bailey, Great Tower Keep, Forebuilding Staircase & East Curtain!
        ('section', [0.0, 0.0, -1.0], [0.0, 11.0, 0.0], 96.0, (2, 2.0)),
        # 4. Detail closeup on the surviving 43 AD Roman Pharos octagonal tile-banded lighthouse standing beside Anglo-Saxon St. Mary in Castro Church!
        ('detail', [0.46, 0.30, -0.90], [26.5, 10.5, -18.5], 32.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (x > -17.0) & (x < 19.0) & (z < 18.0) & (y > -0.5)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('dover', 'Dover Castle & Roman Pharos', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
