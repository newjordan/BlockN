"""Generate reloaded-GLB 4-panel architectural sheet for Carcassonne Narbonnaise Gate.

Run: python -m scripts.neon_citadel_carcassonne_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_carcassonne as carc
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    ashlar='d3c4a6',
    talus='baa889',
    quoin='e2d6bc',
    trim='e5dac4',
    coping='dcd1b8',
    corbel='a5967d',
    voussoir='e1d4b8',
    keystone='ece1c8',
    vault='c8ba9f',
    rib='e3d8c1',
    flagstone='9b9384',
    stair='d5c8ae',
    blueslate='2f435a',
    terracotta='ae5b3c',
    timber='694426',
    hoard='8f643e',
    oak='7e5430',
    shingle='624833',
    copper='518773',
    iron='282b31',
    earth='6f7a52',
    bedrock='666159',
    moat='336880',
    darkstone='6c655c',
)


def main():
    path = OUT / 'carcassonne.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, carc.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view showing twin beaked Narbonnaise towers, drawbridge viaduct, double ramparts & timber hourds
        ('exterior', [-0.54, 0.44, -0.92], [0.0, 9.5, -6.5], 76.0, None),
        # 2. Clean geometric plane-cut interior cutaway exposing rib-vaulted gate passage, twin portcullises, windlass & viaduct
        ('interior', [-0.72, 0.34, -0.68], [3.5, 9.0, -3.5], 31.0, (0, 0.0)),
        # 3. Longitudinal North-South section right down the 4-arch viaduct, drawbridge & Narbonnaise gatehouse axis (x = 0)
        ('section', [-1.0, 0.0, 0.0], [0.0, 10.8, -9.5], 54.0, (0, 0.0)),
        # 4. Unobstructed detail closeup on the pointed beaked prow, drawbridge chains, iron portcullis & timber hoarding (hourds)
        ('detail', [-0.56, 0.28, -0.92], [-4.8, 9.6, -2.5], 21.5, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Keep east half cleanly framed (exact clipping at x=0 handled by cut=(0, 0.0))
            return (x < 22.0) & (z > -20.0) & (z < 10.0)
        if i == 3:
            # Remove outer curtain/barbican (z <= -10.5) so the inner beaked prow, drawbridge, portcullis & timber hourds are 100% unobstructed
            return (x > -20.5) & (x < 7.0) & (z > -10.5) & (z < 6.5) & (y > -1.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('carcassonne', 'Carcassonne Narbonnaise Gate', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
