"""Generate reloaded-GLB 4-panel architectural sheet for Spiš Castle (`Spišský hrad`, Slovakia).

Run: python -m scripts.neon_citadel_spis_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_spis as spis
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    travertine='eee9dc',
    trim='f7f3e8',
    coping='e2dbcb',
    corbel='dad2c0',
    keystone='f8f5ec',
    vault='d1c9b8',
    rib='ede5d4',
    flagstone='aba59a',
    stair='dfd7c6',
    shingle='7a4b34',
    timber='5e3c22',
    oak='835b36',
    iron='2a2e36',
    copper='407d6d',
    gold='e8bc3e',
    cliff='d8d3c6',
    bedrock='a8a397',
    earth='557546',
)


def main():
    path = OUT / 'spis.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, spis.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SE over the Carpathian travertine crag showing East Gatehouse & drawbridge, Middle Bailey, Gothic St. Elizabeth Chapel, Romanesque Palace & towering Cylindrical Donjon!
        ('exterior', [0.56, 0.36, -0.82], [4.0, 10.0, 0.0], 92.0, None),
        # 2. Interior cutaway cleanly slicing open the South wall of St. Elizabeth Chapel (z >= -6.4) to reveal its soaring quadripartite Gothic rib vaults, carved altar, Romanesque Palace bifora arcade & Donjon!
        ('interior', [0.36, 0.32, -0.88], [-4.0, 11.0, 0.5], 36.0, (2, -6.4)),
        # 3. Full East-West Carpathian ridge cross-section slicing straight from West Cliff Bastion -> Cylindrical Donjon & Helical Stair -> St. Elizabeth Chapel -> Upper Acropolis Stairs -> Middle Bailey -> Zápoľský Gatehouse & Drawbridge!
        ('section', [0.0, 0.0, -1.0], [5.0, 11.0, 0.5], 82.0, (2, 0.4)),
        # 4. Detail closeup on the fortified Eastern Gatehouse Tower (`Zápoľský Gate`), iron-shod portcullis grate, rock-cut moat & timber drawbridge!
        ('detail', [0.76, 0.32, -0.62], [25.5, 6.2, 0.0], 29.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('spis', 'Spis Castle / Spissky Hrad (Slovakia)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
