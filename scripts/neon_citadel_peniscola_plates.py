"""Generate reloaded-GLB 4-panel architectural sheet for Peñíscola Templar Sea Citadel.

Run: python -m scripts.neon_citadel_peniscola_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_peniscola as pen
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='dcb985',
    limestone='ead7b4',
    talus='c4a16e',
    quoin='f0e1c2',
    trim='f4e8ce',
    coping='e6cfa6',
    corbel='b29368',
    voussoir='ebd7b2',
    keystone='f6ecd6',
    vault='d1bc96',
    rib='eedec0',
    marble='f4f0e6',
    flagstone='b8ac98',
    stair='e2d2b2',
    timber='694426',
    iron='282b31',
    copper='4e8976',
    gold='e8bc3e',
    cliff='9e886c',
    bedrock='665d53',
    water='22668a',
)


def main():
    path = OUT / 'peniscola.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, pen.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW over cobalt Mediterranean waves showing the sea-peninsula cliff, Philip II coastal bastions & severe Templar Citadel!
        ('exterior', [-0.58, 0.44, -0.88], [0.0, 9.0, 0.0], 88.0, None),
        # 2. Interior cutaway exposing the stacked pointed stone barrel vaults of the Templar Church (altar & cross), Papal Conclave Hall & sunlit Patio staircase!
        ('interior', [-0.52, 0.48, -0.84], [1.0, 12.0, 2.0], 42.0, (2, -8.5)),
        # 3. Full North-South cross-section slicing straight through coastal bastions, BOTH stacked pointed barrel-vaulted Templar wings, Patio & Homenaje Keep!
        ('section', [-1.0, 0.0, 0.0], [0.0, 10.0, 0.0], 78.0, (0, 2.0)),
        # 4. Detail closeup on the austere Templar Fortress portal, machicolated parapet, Torre del Homenaje beacon cupola & coastal artillery bastion!
        ('detail', [-0.62, 0.30, -0.82], [-5.0, 15.0, -4.0], 34.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Remove flat roof terrace flagstones over the Templar Church & Conclave Hall so all 12 soaring pointed stone barrel-vault bays shine!
            hide_roof = (roles == 'flagstone') & (y > 19.6)
            return ~hide_roof & (x > -16.5) & (x < 16.5) & (z < 14.5)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('peniscola', 'Peniscola Templar Sea Citadel', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
