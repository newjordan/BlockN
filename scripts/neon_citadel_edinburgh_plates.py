"""Generate reloaded-GLB 4-panel architectural sheet for Edinburgh Castle.

Run: python -m scripts.neon_citadel_edinburgh_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_edinburgh as edin
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    basalt='3d3f42',
    darkstone='5d5e60',
    ashlar='8a877f',
    sandstone='c9b899',
    trim='dfd5c0',
    coping='a6a298',
    voussoir='bfb197',
    keystone='e2d8c3',
    vault='a8a194',
    marble='f0ece2',
    flagstone='82807a',
    blueslate='32465e',
    timber='694426',
    oak='875c35',
    iron='26292f',
    copper='4e8976',
    gold='e8bc3e',
    earth='5b7347',
)


def main():
    path = OUT / 'edinburgh.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, edin.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SE showing sheer black volcanic basalt Castle Rock, sweeping Half-Moon Battery with 7 cannons, Crown Square & Esplanade!
        ('exterior', [0.70, 0.42, -0.78], [2.0, 7.0, 0.0], 92.0, None),
        # 2. Interior cutaway exposing Crown Square, the Great Hall's 6 oak Hammerbeam Roof Trusses & the vaulted Scottish Crown Room!
        ('interior', [-0.42, 0.56, -0.84], [-4.0, 16.5, -5.0], 34.0, (2, -10.5)),
        # 3. Full East-West volcanic-crag architectural section slicing straight through Queen Anne, Crown Square, Royal Palace, buried David's Tower Vaults, Half-Moon Battery & Esplanade!
        ('section', [0.0, 0.0, -1.0], [2.0, 8.0, 0.0], 88.0, (2, 0.0)),
        # 4. Detail closeup on the iconic curved Half-Moon Artillery Battery with all 7 cast-iron cannons, Royal Palace Clock-Turret & St. Margaret's Chapel!
        ('detail', [0.84, 0.34, -0.58], [13.5, 16.5, 0.0], 30.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove Great Hall & Royal Palace roofs so all 6 Scottish oak Hammerbeam Trusses & vaulted Crown Room open with zero jagged edges!
            hide_roof = (roles == 'blueslate') & (z < 6.5) & (y > 19.5)
            return ~hide_roof & (y > 10.5) & (x > -22.0) & (x < 16.0) & (z < 12.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('edinburgh', 'Edinburgh Castle (Castle Rock)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
