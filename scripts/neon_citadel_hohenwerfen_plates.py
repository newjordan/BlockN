"""Generate reloaded-GLB 4-panel architectural sheet for Burg Hohenwerfen (Salzburg Alps, Austria).

Run: python -m scripts.neon_citadel_hohenwerfen_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_hohenwerfen as hoh
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    plaster='f4f1e8',   # Iconic crisp whitewashed Salzburg Alpine walls!
    stone='b8b2a6',
    trim='ece7dc',
    coping='dcd6c8',
    corbel='cfc8ba',
    keystone='f6f2e8',
    shingle='5c3d2c',   # Deep Alpine wood-shingle roofs!
    copper='3c8370',    # Salzburg Baroque Copper Onion Dome!
    bronze='7d6c44',
    gold='e8bc3e',
    vault='d2cbbd',
    rib='ebe4d6',
    flagstone='a29d93',
    stair='dcd5c6',
    timber='593a22',
    oak='7e5834',
    iron='2a2e36',
    cliff='949088',
    bedrock='706e69',
    earth='476b3d',
)


def main():
    path = OUT / 'hohenwerfen.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, hoh.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SW soaring above the Salzach Alpine peak showing the battered Wallerturm bastion, Dunkle Stiege ramp, cantilevered wooden Wehrgang, whitewashed Palas & towering Copper Onion-Domed Glockenturm!
        ('exterior', [-0.62, 0.36, -0.78], [-1.0, 10.5, -1.0], 84.0, None),
        # 2. Interior cutaway cleanly slicing off the South wall of the Prince-Archbishop's Palas (z >= 4.4) to reveal the 2-tier columned Gothic rib-vaulted Armoury & Knights' Hall, oak chambers & Glockenturm helical stair!
        ('interior', [-0.28, 0.22, -0.94], [1.5, 11.5, 8.5], 34.0, (2, 4.4)),
        # 3. Full North-South Alpine Peak cross-section slicing straight from Wallerturm Southern Bastion -> Courtyard -> 2-Tier Rib-Vaulted Prince-Archbishop's Palas -> Sheer Alpine Cliff!
        ('section', [-1.0, 0.0, 0.0], [1.0, 11.0, -1.0], 66.0, (0, 0.2)),
        # 4. Detail closeup on the iconic Salzburg Baroque Copper Onion-Domed Glockenturm, open belfry housing the suspended bronze "Burgstall" bell, cantilevered oak Wehrgang hoarding & West portcullis gate!
        ('detail', [-0.74, 0.26, -0.66], [-9.5, 16.5, 3.0], 30.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('hohenwerfen', 'Burg Hohenwerfen (Salzburg Alps, Austria)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
