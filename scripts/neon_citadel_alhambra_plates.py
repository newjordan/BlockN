"""Generate reloaded-GLB 4-panel architectural sheet for the Alhambra Citadel & Court of the Lions.

Run: python -m scripts.neon_citadel_alhambra_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_alhambra as alh
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    tapial='c47a56',
    sandstone='d6a374',
    limestone='e6dac4',
    marble='f2ede2',
    plaster='efe6d4',
    trim='f4eee0',
    coping='e2d4bc',
    voussoir='deb288',
    keystone='f3e9d2',
    flagstone='baad99',
    stair='dfd0b8',
    terracotta='b65a3c',
    timber='694426',
    gold='e5b63c',
    darkstone='726358',
    cliff='94775f',
    bedrock='6b5d52',
    earth='6e7e50',
    water='2f859c',
)


def main():
    path = OUT / 'alhambra.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, alh.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing Sabika cliff spur, red-ochre Alcazaba & Torre de la Vela, Court of the Lions & Torre de Comares!
        ('exterior', [-0.46, 0.56, -0.88], [-4.0, 9.0, 2.0], 86.0, None),
        # 2. Interior aerial cutaway straight into the marble-paved Court of the Lions, twin pavilions, 12-Lion Fountain, water channels & muqarnas halls!
        ('interior', [-0.42, 0.62, -0.84], [8.0, 3.8, 0.5], 34.0, (2, -8.5)),
        # 3. Full East-West architectural section through Torre de la Vela, Alcazaba Plaza de Armas, West & East Templetes & 12-Lion Fountain!
        ('section', [0.0, 0.0, -1.0], [-5.0, 10.5, 0.0], 78.0, (2, 0.0)),
        # 4. Detail closeup on the iconic Court of the Lions: 12-Lion Alabaster Fountain, marble water channels, coupled marble shafts & horseshoe arcades!
        ('detail', [-0.52, 0.34, -0.86], [10.5, 2.8, 0.5], 16.5, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove terracotta roofs of the South Hall & South Gallery so the gilded muqarnas cupola & marble colonnade open wide!
            hide_south = (z < -6.4) & (y > 4.5) & (x > -8.0)
            return ~hide_south & (x > -8.5) & (x < 24.5) & (z < 16.0)
        if i == 3:
            # Open the southern foreground colonnade cleanly to frame the 12-Lion Fountain, East Pavilion & coupled horseshoe arcades!
            return (x > 2.0) & (x < 23.0) & (z > -4.8) & (z < 10.5) & (y > -0.5) & (y < 12.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('alhambra', 'Alhambra Alcazaba & Court of the Lions', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
