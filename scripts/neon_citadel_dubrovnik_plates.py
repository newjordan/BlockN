"""Generate reloaded-GLB 4-panel architectural sheet for Dubrovnik Citadel (Fort Minčeta, Fort Bokar & Pile Gate).

Run: python -m scripts.neon_citadel_dubrovnik_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_dubrovnik as dub
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='ede7d8',
    trim='f6f1e4',
    coping='e2dac8',
    corbel='dcd3bf',
    voussoir='eee6d4',
    keystone='f8f3e8',
    vault='d2cab8',
    rib='f0e8d6',
    flagstone='b8b1a4',
    stair='e4dcc8',
    terracotta='bf5839',
    timber='694528',
    oak='8a6038',
    iron='2c3038',
    bronze='736642',
    copper='3c7d6b',
    gold='e8bc3e',
    cliff='c4beb2',
    bedrock='8d887e',
    earth='6a7d50',
    water='1d6e96',
)


def main():
    path = OUT / 'dubrovnik.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, dub.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW over the Adriatic showing Fort Bokar in the surf, Pile Gate viaduct, terracotta Old Town, Franciscan Campanile & towering Fort Minčeta!
        ('exterior', [-0.62, 0.54, -0.76], [-1.0, 8.2, 2.0], 86.0, None),
        # 2. Interior cutaway cleanly slicing off the South sea curtain (z >= -8.0) to reveal Onofrio's 16-sided Domed Fountain, Stradun terracotta palaces, Campanile & Fort Minčeta!
        ('interior', [-0.38, 0.46, -0.84], [4.0, 7.5, 4.5], 44.0, (2, -8.2)),
        # 3. True orthogonal cross-section slicing straight through Fort Minčeta's battered drum, radial vaulted artillery casemates, helical stair, Ragusan Palace & Adriatic sea cliff!
        ('section', [-1.0, 0.0, 0.0], [15.0, 9.5, 4.0], 58.0, (0, 14.8)),
        # 4. Detail closeup on Pile Gate's 3-arch stone viaduct, timber drawbridge with iron chains, St. Blaise gatehouse & cantilevered Gothic machicolation crown of Fort Minčeta!
        ('detail', [-0.78, 0.30, -0.58], [-16.0, 6.4, 9.5], 29.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('dubrovnik', 'Dubrovnik Citadel (Fort Minceta, Bokar & Pile Gate)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
