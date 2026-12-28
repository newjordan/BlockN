"""Generate reloaded-GLB 4-panel architectural sheet for Bodiam Moated Castle.

Run: python -m scripts.neon_citadel_bodiam_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_bodiam as bod
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='c9b595',
    limestone='ded2ba',
    darkstone='756d63',
    trim='e6dcc8',
    coping='d9ccb4',
    corbel='9e917d',
    voussoir='e0d2b8',
    keystone='ebe0ca',
    rib='dfd2ba',
    vault='c4b59c',
    flagstone='9c9487',
    stair='d6c8ae',
    timber='694528',
    oak='825a34',
    iron='282b31',
    earth='667a4d',
    bedrock='5b5752',
    moat='2e657d',
)


def main():
    path = OUT / 'bodiam.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, bod.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from NW showing broad square lake moat, right-angled causeway, Octagon, Barbican, drawbridge & 4 drum towers!
        ('exterior', [-0.62, 0.50, -0.82], [-2.0, 6.0, -4.0], 92.0, None),
        # 2. Interior cutaway exposing the ruined courtyard domestic ranges: Great Hall diaphragm arches, triple screens arches, Chapel & Kitchen hearths!
        ('interior', [-0.46, 0.62, -0.82], [2.0, 6.5, 4.0], 42.0, (2, -13.5)),
        # 3. Full North-South longitudinal architectural section slicing through Octagon Island, Barbican, Drawbridge, North Gatehouse, Ward & Postern!
        ('section', [-1.0, 0.0, 0.0], [0.0, 8.0, -4.0], 82.0, (0, 0.0)),
        # 4. Detail closeup on the iconic twin-square-towered machicolated North Gatehouse, 3 heraldic shields, iron portcullis, drawbridge & Barbican!
        ('detail', [-0.56, 0.34, -0.86], [0.0, 9.6, -20.5], 28.5, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (x > -20.0) & (x < 21.0) & (z < 20.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('bodiam', 'Bodiam Moated Castle', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
