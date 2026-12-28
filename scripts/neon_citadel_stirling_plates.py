"""Generate reloaded-GLB 4-panel architectural sheet for Stirling Castle (Scotland).

Run: python -m scripts.neon_citadel_stirling_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_stirling as stir
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='c9beaa',
    trim='e0d7c5',
    coping='bdb19d',
    corbel='b2a692',
    keystone='ece4d4',
    harling='e6c278',   # Iconic warm golden-ochre Scottish Royal Harling limewash of Stirling Great Hall!
    slate='3e4b5c',
    vault='cec4b2',
    rib='e6ddc9',
    flagstone='9c968b',
    stair='d6ccb8',
    timber='5e3c22',
    oak='835b34',
    iron='2a2e36',
    bronze='736542',
    gold='e8bc3e',
    cliff='7c7872',
    basalt='555350',
    earth='4a6c3e',
)


def main():
    path = OUT / 'stirling.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, stir.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SW over Castle Hill showcasing the Forework Twin-Drum Gatehouse, King James V's Royal Palace, golden-harled Great Hall with crow-stepped gables & Chapel Royal!
        ('exterior', [-0.52, 0.42, -0.82], [0.0, 9.0, 0.0], 82.0, None),
        # 2. Interior cutaway cleanly slicing off the South gable of King James IV's Great Hall (z >= -7.2) to reveal all 7 soaring Oak Hammerbeam Roof Trusses, raised Royal Dais & vaulted cellars!
        ('interior', [-0.36, 0.22, -0.92], [11.0, 10.5, 2.0], 30.0, (2, -7.2)),
        # 3. Full East-West Castle Hill architectural cross-section slicing straight through King James V's Royal Palace -> Upper Close -> Golden-Harled Great Hall Hammerbeam Trusses & Vaulted Cellars!
        ('section', [0.0, 0.0, -1.0], [0.0, 10.0, 0.0], 54.0, (2, 0.2)),
        # 4. Detail closeup on King James IV's Forework Twin-Drum Gatehouse, iron portcullis, Royal Arms panel & King James V's Renaissance Palace Statue Niches!
        ('detail', [-0.46, 0.28, -0.88], [0.0, 9.5, -15.0], 30.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('stirling', 'Stirling Castle / Castle Hill (Scotland)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
