"""Generate reloaded-GLB 4-panel architectural sheet for Château Gaillard.

Run: python -m scripts.neon_citadel_gaillard_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_gaillard as gail
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e4dcc9',
    chalk='eee8d8',
    talus='d1c5ad',
    quoin='ede6d5',
    trim='f0eadb',
    coping='e0d7c3',
    corbel='c4b79e',
    voussoir='e8dfcb',
    keystone='f3ede0',
    vault='cec3ab',
    rib='e6ddc8',
    flagstone='a8a193',
    stair='dfd5be',
    timber='694426',
    oak='825a34',
    cliff='9c9484',
    bedrock='69645c',
    water='2d708a',
)


def main():
    path = OUT / 'gaillard.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, gail.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing white Normandy chalk cliffs above the Seine, triangular Outer Bailey, 16-lobe Scalloped Curtain & Donjon!
        ('exterior', [-0.62, 0.44, -0.88], [0.0, 5.0, -5.0], 86.0, None),
        # 2. Interior cutaway exposing the scalloped Inner Bailey ring, Beaked Donjon with spiral stair & vaulted Middle Bailey chapel!
        ('interior', [-0.52, 0.56, -0.84], [0.0, 10.5, 4.0], 42.0, (2, -9.5)),
        # 3. Full North-South longitudinal architectural section slicing from triangular Outer Bailey across chasm drawbridge through Scalloped Bailey & Donjon!
        ('section', [-1.0, 0.0, 0.0], [0.0, 6.5, -5.0], 78.0, (0, -1.8)),
        # 4. Detail closeup on Richard the Lionheart's Beaked Donjon crowned by 14 inverted-pyramid stone machicolation buttresses above the scalloped wall!
        ('detail', [-0.66, 0.30, -0.82], [-1.8, 16.5, 4.2], 22.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (z < 22.0) & (x > -22.0) & (x < 22.0)
        if i == 3:
            # Frame the Donjon inverted-pyramid machicolation crown & scalloped inner lobes cleanly
            return (z > -12.0) & (y > 2.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('gaillard', 'Chateau Gaillard', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
