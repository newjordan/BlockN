"""Generate reloaded-GLB 4-panel architectural sheet for Caernarfon Castle.

Run: python -m scripts.neon_citadel_caernarfon_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_caernarfon as caern
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='d6ceb9',
    sandstone='b89772',
    darkstone='6c6c6d',
    ashlar='cbc2ac',
    trim='e3dcc8',
    coping='dcd4c0',
    voussoir='dfd7c2',
    keystone='ebe4d2',
    rib='dfd6c0',
    flagstone='9c9689',
    stair='d2c9b4',
    timber='694528',
    iron='272a30',
    bedrock='65625d',
    earth='6b7a52',
    water='366982',
    moat='2f5d75',
)


def main():
    path = OUT / 'caernarfon.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, caern.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 from SW over River Seiont showing Eagle Tower triple turrets, banded polygonal towers & riverfront wall
        ('exterior', [-0.62, 0.44, -0.90], [-1.0, 11.5, 0.0], 88.0, None),
        # 2. Clean plane-cut interior cutaway slicing straight into the two-tier mural firing galleries & ruined Gothic Great Hall!
        ('interior', [0.34, 0.62, -0.84], [-13.5, 6.8, -5.0], 38.0, (2, -12.6)),
        # 3. Longitudinal East-West section slicing through Eagle Tower, Great Hall ruins, ward, King's Gate & Queen's Gate
        ('section', [0.0, 0.0, -1.0], [-1.0, 12.2, 0.0], 78.0, (2, 0.0)),
        # 4. Detail plane-cut of the twin-towered King's Gate revealing all FIVE sequential iron portcullises, rib vaults & windlasses!
        ('detail', [-0.88, 0.26, 0.46], [5.5, 5.8, 12.6], 18.5, (0, caern.KINGS_GATE_X)),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Keep western & central castle cleanly bounded (exact south wall-gallery slice done by cut=(2, -12.6))
            return (x < 6.0) & (z < 12.0)
        if i == 3:
            # Keep only King's Gatehouse + kings_east tower + northern bridge (zero sliced neighbor towers!)
            return (x < 14.5) & (z > 6.5) & (z < 26.5) & ~np.isin(roles, ['bedrock', 'earth'])
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('caernarfon', 'Caernarfon Eagle-Tower Fortress', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
