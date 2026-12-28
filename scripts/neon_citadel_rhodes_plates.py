"""Generate reloaded-GLB 4-panel architectural sheet for the Palace of the Grand Master of Rhodes.

Run: python -m scripts.neon_citadel_rhodes_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_rhodes as rhod
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='d8be92',
    limestone='e4d5b7',
    talus='c2a87e',
    quoin='ebdcb8',
    trim='f0e4cc',
    coping='e2cfa9',
    corbel='ae9773',
    voussoir='e5d4b2',
    keystone='f3e8d0',
    vault='cbb896',
    rib='e8dac0',
    marble='f3efe6',
    flagstone='b0a694',
    stair='dfd0b4',
    darkstone='5c5751',
    bedrock='696258',
    iron='282b31',
    gold='e8bc3e',
)


def main():
    path = OUT / 'rhodes.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, rhod.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing deep dry foss, 3-arch stone viaduct, outer artillery boulevard, twin horseshoe gate towers & palace keeps!
        ('exterior', [-0.52, 0.48, -0.88], [0.0, 8.0, -4.0], 96.0, None),
        # 2. Clean interior cutaway revealing the geometric black-and-white Rhodian marble courtyard, semicircular arcades, grand staircase & vaulted state halls!
        ('interior', [-0.46, 0.56, -0.84], [0.0, 8.5, 3.0], 46.0, (2, -8.0)),
        # 3. Full East-West architectural section slicing through the dry foss, subterranean bomb-proof magazines, mosaic courtyard, arcades & state hall rib vaults!
        ('section', [0.0, 0.0, -1.0], [0.0, 8.5, 0.0], 84.0, (2, 0.0)),
        # 4. Detail closeup on the twin machicolated horseshoe Gate Towers, Hospitaller heraldic cross plaque, portcullis & 3-arch foss bridge!
        ('detail', [-0.42, 0.34, -0.90], [0.0, 12.2, -21.5], 34.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove upper flat roof slabs over the north & side wings so the golden-boss rib vaults of the Grand Master's Halls shine!
            hide_roof = (roles == 'flagstone') & (y > 15.6) & (z > -12.0)
            return ~hide_roof & (x > -24.0) & (x < 24.0) & (z < 22.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('rhodes', 'Palace of the Grand Master of Rhodes', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
