"""Generate reloaded-GLB 4-panel architectural sheet for Rumeli Hisarı Bosphorus Citadel.

Run: python -m scripts.neon_citadel_rumeli_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_rumeli as rum
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='ded5c1',
    talus='c6bba4',
    trim='ece5d5',
    coping='e0d6c2',
    voussoir='e2d7c0',
    keystone='f0e8d6',
    vault='cbc0aa',
    marble='f2eee4',
    flagstone='a69f92',
    stair='dcd2bc',
    brick='ad533e',
    darkstone='68645e',
    blueslate='3b4d63',
    timber='694426',
    iron='282b31',
    gold='e8bc3e',
    cliff='868074',
    bedrock='5b5752',
    earth='6a7d4f',
    water='235e7d',
)


def main():
    path = OUT / 'rumeli.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, rum.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SE over the cobalt Bosphorus showing the 12-sided Halil Pasha Sea Keep, stepped climbing curtains & twin summit keeps!
        ('exterior', [0.78, 0.42, -0.74], [-2.0, 14.0, 0.0], 96.0, None),
        # 2. Interior cutaway exposing the terraced hillside amphitheatre, vaulted subterranean cistern, slender Citadel Minaret & colossal keeps!
        ('interior', [0.52, 0.56, -0.84], [-2.0, 13.0, 2.0], 54.0, (2, -13.0)),
        # 3. Full East-West hillside architectural section slicing from cobalt Bosphorus -> Hisarpeçe -> 12-sided Halil Pasha Keep -> Cistern -> Minaret -> Summit!
        ('section', [0.0, 0.0, -1.0], [0.0, 14.5, 0.0], 86.0, (2, 0.0)),
        # 4. Detail closeup on the 12-sided Dodecagonal Halil Pasha Sea Keep, Hisarpeçe cannon bastion & giant Ottoman bronze bombards facing the Bosphorus!
        ('detail', [0.84, 0.30, -0.62], [18.5, 11.5, 0.0], 39.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (x > -24.0) & (x < 24.0) & (z < 24.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('rumeli', 'Rumeli Hisari Bosphorus Citadel', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
