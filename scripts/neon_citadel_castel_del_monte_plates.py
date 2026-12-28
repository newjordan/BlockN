"""Generate reloaded-GLB 4-panel architectural sheet for Castel del Monte.

Run: python -m scripts.neon_citadel_castel_del_monte_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_castel_del_monte as cdm
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e6dcc6',
    quoin='ede4d0',
    trim='f2ebdb',
    coping='e3d8c1',
    voussoir='eae0ca',
    keystone='f4eee0',
    vault='d2c6ae',
    rib='ede4cf',
    stair='dfd4bc',
    flagstone='b5ac9a',
    coral='c27e63',
    darkstone='756f66',
    bedrock='8b8273',
    water='36748f',
)


def main():
    path = OUT / 'castel_del_monte.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, cdm.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SE showing the pure 8-fold Apulian crown silhouette, 8 octagonal towers & coral-marble Triumphal Portal!
        ('exterior', [0.84, 0.56, -0.58], [0.0, 9.5, 0.0], 68.0, None),
        # 2. Clean geometric cutaway exposing the octagonal inner Courtyard (Cortile), two-storey Gothic rib-vaulted halls & spiral tower stair!
        ('interior', [0.54, 0.64, -0.78], [0.0, 10.0, 2.0], 42.0, (2, -8.5)),
        # 3. Full East-West architectural section through East Portal, vaulted chambers, octagonal Courtyard, subterranean rainwater cistern & West Trifora!
        ('section', [0.0, 0.0, -1.0], [0.0, 10.0, 0.0], 62.0, (2, 0.0)),
        # 4. Detail closeup on the iconic East Classical-Gothic Coral-Breccia Marble Triumphal Portal, twin stairs & upper Gothic Bifora!
        ('detail', [0.92, 0.24, -0.34], [19.8, 7.8, 0.0], 19.5, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove upper roof deck slabs over the northern half so the quadripartite Gothic rib vaults of the piano nobile shine open!
            hide_roof = (roles == 'flagstone') & (y > 19.5)
            return ~hide_roof
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('castel_del_monte', 'Castel del Monte', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
