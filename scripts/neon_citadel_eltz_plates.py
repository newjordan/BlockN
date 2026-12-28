"""Generate reloaded-GLB 4-panel architectural sheet for Burg Eltz.

Run: python -m scripts.neon_citadel_eltz_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_eltz as eltz
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    ashlar='969289',
    plaster='ece4d1',
    trim='f0e9d9',
    coping='b5afa2',
    voussoir='cbc2b0',
    keystone='e8e0cf',
    flagstone='8e8a81',
    stair='d6ccb7',
    blueslate='2c4059',
    timber='593920',
    copper='4e8976',
    gold='e8bc3e',
    cliff='66625c',
    bedrock='4f4c48',
    earth='587344',
    water='2c6e87',
)


def main():
    path = OUT / 'eltz.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, eltz.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing the oval slate crag above Elzbach river, 4-arch stone viaduct, Fachwerk upper storeys & fairytale spire cluster!
        ('exterior', [-0.56, 0.34, -0.90], [0.0, 14.5, -2.0], 78.0, None),
        # 2. Clean interior cutaway slicing cleanly past the gatehouse walls into the sunlit Inner Courtyard, stair turrets & vaulted Rübenach Knights' Hall!
        ('interior', [-0.46, 0.44, -0.86], [0.0, 12.5, 4.0], 36.0, (2, -3.0)),
        # 3. Full North-South longitudinal architectural section slicing down the 4-arch viaduct bridge, Gatehouse, Inner Courtyard & soaring Kempenich Peak!
        ('section', [-1.0, 0.0, 0.0], [0.0, 14.0, -4.0], 76.0, (0, 0.0)),
        # 4. Detail closeup on the cantilevered dark-oak Fachwerk upper storeys, corbeled Gothic Erker bay windows & fairytale witch-hat slate spires!
        ('detail', [-0.74, 0.24, -0.78], [-6.5, 22.5, 2.5], 28.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (z < 18.0) & (x > -18.0) & (x < 18.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('eltz', 'Burg Eltz (Rhineland Spire Castle)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
