"""Generate reloaded-GLB 4-panel architectural sheet for Trakai Island Castle.

Run: python -m scripts.neon_citadel_trakai_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_trakai as trak
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    brick='a84a36',
    terracotta='c2593e',
    darkstone='68625b',
    limestone='e0d6c2',
    plaster='efe8d8',
    trim='e8dfcd',
    coping='d9cdb8',
    voussoir='bd5b44',
    keystone='ece2cf',
    vault='cbbba2',
    flagstone='9b9487',
    stair='d6cab2',
    timber='694426',
    oak='875c36',
    hoard='946840',
    iron='282b31',
    copper='4a8573',
    gold='e8bc3e',
    bedrock='5b5752',
    earth='667a4d',
    water='2d6c87',
)


def main():
    path = OUT / 'trakai.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, trak.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW across Lake Galvė showing timber footbridge, Fore-Castle circular artillery towers, inner moat & Ducal Keep!
        ('exterior', [-0.54, 0.44, -0.88], [0.0, 9.5, -2.0], 88.0, None),
        # 2. Clean interior cutaway slicing past the Donjon wall to expose BOTH Two-Tier Oak Timber Courtyard Galleries & vaulted Reception Halls!
        ('interior', [-0.44, 0.50, -0.84], [0.0, 9.5, 18.0], 29.0, (2, 12.6)),
        # 3. Full North-South longitudinal architectural section slicing down shore bridge, Fore-Castle, internal moat drawbridge, Donjon & Palace Courtyard!
        ('section', [-1.0, 0.0, 0.0], [0.0, 11.5, -2.0], 84.0, (0, 0.0)),
        # 4. Detail closeup on the Towering Square Ducal Donjon Gatehouse, internal moat oak drawbridge with chains, crow-stepped gables & corner tower!
        ('detail', [-0.54, 0.34, -0.86], [0.0, 14.2, 4.0], 40.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove east & west terracotta palace roofs so the white-plastered Gothic rib vaults & oak timber galleries shine!
            hide_roof = (roles == 'terracotta') & (y > 14.0) & (z > 10.0)
            return ~hide_roof & (x > -14.5) & (x < 14.5) & (z > 10.5)
        if i == 3:
            # Frame the internal moat drawbridge, Ducal Donjon & twin crow-stepped palace wings cleanly
            return (z > -6.0) & (z < 26.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('trakai', 'Trakai Island Castle (Lake Galve)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
