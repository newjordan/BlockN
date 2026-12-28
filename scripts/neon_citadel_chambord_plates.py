"""Generate reloaded-GLB 4-panel architectural sheet for Château de Chambord.

Run: python -m scripts.neon_citadel_chambord_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_chambord as chambord
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e5decb',
    trim='efe9da',
    quoin='dcd3bd',
    stair='e8dfd0',
    coping='e9e2d2',
    voussoir='ebe3d1',
    keystone='f3ede0',
    vault='d5ccb6',
    rib='ede6d6',
    darkstone='49525e',
    blueslate='2d425c',
    slate='374b63',
    copper='4e8975',
    gold='e0b23c',
    moat='3a7896',
    flagstone='b5ae9d',
)


def main():
    path = OUT / 'chambord.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, chambord.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)
    r_cyl = np.hypot(centers[:, 0], centers[:, 2])

    views = [
        # 1. Exterior 3/4 view showing 4 massive drum towers, conical spires, chimney forest & soaring central Tour-Lanterne
        ('exterior', [-0.66, 0.42, -0.88], [0.0, 17.5, 0.0], 72.0, None),
        # 2. Interior cutaway exposing the Greek-cross vaulted halls and central interlocking double-helix staircase
        ('interior', [-0.68, 0.48, -0.80], [0.0, 10.2, 0.0], 35.0, None),
        # 3. Vertical architectural cross-section through the full keep, double-helix light well & central lantern tower
        ('section', [0.0, 0.0, -1.0], [0.0, 20.0, 0.0], 60.0, (2, 0.0)),
        # 4. Detail closeup on the interlocking double-helix stone staircase & pierced arched central light well
        ('detail', [-0.72, 0.34, -0.85], [0.0, 9.6, 0.0], 13.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Cut away the front SW quadrant (x < -3.8, z < -3.8) and upper roof to cleanly reveal the double-helix & Greek-cross vaults
            cut_sw = (x < 0.0) & (z < 0.0) & (r_cyl > 5.05)
            cut_roof = (y > 19.3) & (r_cyl > 5.1)
            return ~(cut_sw | cut_roof)
        if i == 3:
            # Isolate the iconic central double-helix staircase + pierced light well + 8 cage piers cleanly!
            return (r_cyl < 5.05) & (y >= 0.0) & (y <= 19.3) & ~np.isin(roles, ['flagstone', 'vault', 'rib'])
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('chambord', 'Chateau de Chambord', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
