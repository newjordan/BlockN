"""Generate reloaded-GLB 4-panel architectural sheet for Predjama Castle (`Predjamski grad`, Slovenia).

Run: python -m scripts.neon_citadel_predjama_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_predjama as pred
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='f0e8d8',
    trim='f9f4ea',
    corbel='dfd6c5',
    keystone='faf6ee',
    vault='d4cbb9',
    rib='ede4d4',
    flagstone='a9a398',
    stair='dfd7c7',
    terracotta='b04f37',
    timber='5e3d24',
    oak='835b36',
    iron='2a2e36',
    gold='e8bc3e',
    cliff='a39e93',
    bedrock='888379',
    earth='4d6e41',
    water='23757a',
)


def main():
    path = OUT / 'predjama.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, pred.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SW looking straight into the yawning overhanging karst cavern mouth sheltering the 4-storey Renaissance castle, Lokva sinkhole stream & West cliffside viaduct!
        ('exterior', [-0.42, 0.24, -0.92], [-2.0, 14.5, 0.0], 78.0, None),
        # 2. Interior cutaway cleanly slicing off the front cliff-face facade (z >= 1.2) to reveal the 4-storey rib-vaulted Knights' Hall, barrel-vaulted Chapel, oak floors & Erazem's Secret Cave Gallery behind!
        ('interior', [-0.24, 0.18, -0.96], [0.0, 14.5, 6.0], 34.0, (2, 1.2)),
        # 3. Dramatic North-South cross-section slicing straight from the Lokva Sinkhole Stream -> Overhanging Karst Cavern Roof -> 4-Storey Renaissance Palace -> Erazem's Hidden Rear Cavern & Winding Escape Staircase!
        ('section', [-1.0, 0.0, 0.0], [0.0, 14.0, 4.5], 58.0, (0, 0.0)),
        # 4. Detail closeup on the proud central Renaissance facade, cantilevered machicolations, twin overhanging bartizan turrets & the West cliffside Entry Gatehouse with portcullis & drawbridge!
        ('detail', [-0.52, 0.20, -0.88], [-8.5, 13.5, -1.5], 30.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('predjama', 'Predjama Castle / Predjamski Grad (Slovenia)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
