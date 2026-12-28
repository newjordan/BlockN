"""Generate reloaded-GLB 4-panel architectural sheet for Conwy Castle (North Wales).

Run: python -m scripts.neon_citadel_conwy_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_conwy as con
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    gritstone='8f8b82',   # Authentic dark Welsh Carboniferous gritstone!
    trim='ccc5b6',        # Contrasting pale Welsh sandstone quoins & arch rings!
    coping='a8a397',
    corbel='9e998e',
    keystone='e2dccf',
    vault='bdb6a7',
    rib='d8d1c2',
    flagstone='827e76',
    stair='cbc4b5',
    timber='5e3c22',
    oak='825a34',
    iron='262a32',
    gold='e8bc3e',
    cliff='6c6a66',
    slate_rock='4e5054',
    earth='496a3e',
    water='216278',
)


def main():
    path = OUT / 'conwy.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, con.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SW over the Conwy River Estuary showcasing ALL EIGHT colossal cylindrical drum towers, the 4 soaring Inner Ward Watch Turrets, West Barbican & drawbridge!
        ('exterior', [-0.52, 0.36, -0.82], [-1.0, 11.0, 0.0], 92.0, None),
        # 2. Interior cutaway cleanly slicing off the South curtain (z >= -8.8) to reveal Conwy's iconic FIVE soaring transverse stone diaphragm arches of the Great Hall, vaulted cellars & Inner Royal Ward!
        ('interior', [-0.34, 0.30, -0.90], [-6.0, 10.0, -4.5], 40.0, (2, -8.8)),
        # 3. Full East-West architectural cross-section slicing straight from West Drawbridge & Barbican -> Great Hall's 5 Diaphragm Arches & Rib-Vaulted Cellars -> Middle Cross-Wall -> King's Hall & East Estuary Watergate!
        ('section', [0.0, 0.0, -1.0], [-1.0, 12.0, -4.0], 86.0, (2, -5.8)),
        # 4. Detail closeup on the Inner Royal Ward's soaring secondary Watch Turrets (`King's Tower` & `Stockhouse Tower`), Middle Cross-Wall machicolations & Great Hall transverse arches!
        ('detail', [-0.58, 0.28, -0.78], [13.5, 16.5, -5.0], 32.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('conwy', 'Conwy Castle / Castell Conwy (North Wales)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
