"""Generate reloaded-GLB 4-panel architectural sheet for Schloss Neuschwanstein (Bavaria).

Run: python -m scripts.neon_citadel_neuschwanstein_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_neuschwanstein as neu
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='f0ede5',
    trim='faf8f2',
    corbel='dfd9cb',
    keystone='f6f3eb',
    marble='f5f0e4',
    brick='9d4839',
    slate='33465d',
    copper='467f72',
    gold='e8bc3e',
    vault='d5cdbe',
    rib='ebe4d5',
    flagstone='a8a49c',
    stair='dcd5c7',
    timber='5e3f24',
    oak='7f5934',
    iron='2c3038',
    cliff='94928d',
    bedrock='6d6c68',
    earth='4a6640',
)


def main():
    path = OUT / 'neuschwanstein.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, neu.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 fairytale view from SE showing red-brick Gatehouse, Square Watch Tower, sheer white Palas & needle-sharp dark-blue slate spires!
        ('exterior', [0.58, 0.34, -0.82], [2.0, 12.5, 0.0], 86.0, None),
        # 2. Interior cutaway cleanly slicing off the South Palas wall & South Spire Tower (z >= -4.8) to reveal the 2-storey Byzantine Throne Hall (gilded apse, 9-step marble dais, porphyry colonnade & crown chandelier) and Singers' Hall!
        ('interior', [-0.26, 0.22, -0.94], [-10.0, 14.5, 0.5], 34.0, (2, -4.8)),
        # 3. Full East-West Alpine ridge cross-section slicing straight through West Loggia -> Byzantine Throne Hall -> Singers' Hall -> Upper/Lower Courtyard Stairs -> Red-Brick Gatehouse!
        ('section', [0.0, 0.0, -1.0], [2.0, 14.5, 0.0], 76.0, (2, -0.4)),
        # 4. Detail closeup on the iconic Red-Brick Bavarian Gatehouse (`Torbau`), Square Watch Tower cantilevered belvedere & soaring Palas bartizan spires!
        ('detail', [0.76, 0.30, -0.62], [18.0, 12.0, -2.5], 34.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('neuschwanstein', 'Schloss Neuschwanstein (Bavarian Alps)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
