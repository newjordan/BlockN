"""Generate reloaded-GLB 4-panel architectural sheet for Castillo de Almodóvar del Río.

Run: python -m scripts.neon_citadel_almodovar_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_almodovar as almo
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='d6b47e',
    limestone='e6d3ae',
    talus='be9b68',
    quoin='eddcc0',
    trim='f2e5cb',
    coping='e0c79c',
    corbel='ae8e60',
    voussoir='e5ce9f',
    keystone='f4e9d0',
    vault='cbb692',
    marble='f3efe6',
    flagstone='b4a792',
    stair='dfd0b2',
    oak='825a34',
    iron='282b31',
    gold='e8bc3e',
    cliff='948066',
    earth='6b7d4c',
    water='2d6f8a',
)


def main():
    path = OUT / 'almodovar.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, almo.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SE showing the iconic detached octagonal Albarrana Tower, soaring single-arch chasm bridge & hilltop citadel!
        ('exterior', [0.58, 0.42, -0.86], [4.0, 9.5, 0.0], 84.0, None),
        # 2. Interior cutaway exposing the Patio de Armas, courtyard wellhead, subterranean Aljibe cistern & golden-boss rib-vaulted Gothic Royal Chapel!
        ('interior', [-0.36, 0.52, -0.88], [0.0, 6.5, 3.0], 38.0, (2, -7.5)),
        # 3. Full East-West architectural section slicing straight through the detached Albarrana Tower, soaring single-arch bridge, Aljibe cistern & West Gate!
        ('section', [0.0, 0.0, -1.0], [4.0, 9.5, -5.0], 78.0, (2, -5.0)),
        # 4. Unobstructed detail closeup from NE looking straight across the chasm at the detached octagonal Albarrana Tower & soaring single-arch drawbridge!
        ('detail', [0.22, 0.26, 0.94], [19.8, 12.5, -5.0], 29.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            hide_roof = (roles == 'flagstone') & (y > 9.2) & (z > 4.0) & (z < 12.5)
            return ~hide_roof & (x > -18.5) & (x < 17.0) & (z < 16.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('almodovar', 'Castillo de Almodovar del Rio', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
