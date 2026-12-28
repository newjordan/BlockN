"""Generate reloaded-GLB 4-panel architectural sheet for Château de Chillon (Lake Geneva).

Run: python -m scripts.neon_citadel_chillon_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_chillon as chil
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e5decb',
    trim='f0e9d9',
    quoin='ece5d2',
    coping='dcd4c0',
    voussoir='e5dcc6',
    keystone='f3ece0',
    vault='cbc2ae',
    rib='eae2cf',
    darkstone='6c6964',
    flagstone='a29b8e',
    stair='dfd4be',
    terracotta='9e4a36',
    timber='634024',
    oak='825a34',
    hoard='8f643e',
    iron='26292f',
    copper='4e8976',
    gold='e8bc3e',
    cliff='7d786f',
    bedrock='595652',
    earth='5c7848',
    water='266587',
)


def main():
    path = OUT / 'chillon.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, chil.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing Lake Geneva, iconic Covered Timber Bridge, 3 semicircular Savoyard land towers with hourds & Donjon!
        ('exterior', [-0.54, 0.38, -0.88], [-1.0, 9.5, -2.0], 86.0, None),
        # 2. Interior cutaway looking straight into the iconic 7-Bay Rib-Vaulted Subterranean Dungeons (Prison of Bonivard) & Upper Aula Nova Hall!
        ('interior', [-0.36, 0.24, 0.94], [0.0, 5.5, 6.2], 32.0, None),
        # 3. Full North-South cross-section slicing straight from Lake Geneva -> Vaulted Dungeons -> Aula Nova -> Central Donjon -> Land Tower -> Covered Bridge!
        ('section', [-1.0, 0.0, 0.0], [0.0, 10.5, -2.0], 56.0, (0, 2.5)),
        # 4. Detail closeup on the Covered Timber Approach Bridge (Pont Couvert), semicircular Savoyard tower, cantilevered timber hourds & central Donjon!
        ('detail', [-0.52, 0.28, -0.88], [-7.5, 9.5, -12.0], 30.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove the outer lakeside North wall (z > 9.4) so the 6 monumental stone columns & 14 rib-vaulted bays of Bonivard's Dungeon open right onto Lake Geneva!
            return (z < 9.4) & (z > 1.0) & (x > -19.0) & (x < 19.0) & (y > -0.5) & (y < 14.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('chillon', 'Chateau de Chillon (Lake Geneva)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
