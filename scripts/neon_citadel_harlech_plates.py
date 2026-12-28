"""Generate reloaded-GLB 4-panel architectural sheet for Harlech Concentric Sea-Cliff Castle.

Run: python -m scripts.neon_citadel_harlech_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_harlech as harl
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    ashlar='8e8d86',
    darkstone='646460',
    sandstone='c9b595',
    coping='a8a59b',
    voussoir='bfb095',
    keystone='dcd0b8',
    vault='a29e94',
    flagstone='82817a',
    stair='b4ae9f',
    timber='694426',
    oak='825a34',
    iron='26292f',
    cliff='5a5a57',
    bedrock='464745',
    earth='63784a',
    water='2c6b85',
)


def main():
    path = OUT / 'harlech.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, harl.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW over Tremadog Bay showing sheer sea-crag, fortified 'Way from the Sea' ramp, concentric walls & 4-turret Gatehouse Keep!
        ('exterior', [-0.66, 0.44, -0.82], [-3.0, 5.0, 0.0], 96.0, None),
        # 2. Interior cutaway slicing cleanly through the monumental 3-Storey East Gatehouse Keep (3 portcullises, vaulted passage, state chambers & rear stair turrets)!
        ('interior', [0.58, 0.42, -0.84], [12.0, 9.5, 1.0], 34.0, (2, 0.0)),
        # 3. Full East-West architectural section from Tremadog Bay -> Water Gate -> Way from the Sea -> Great Hall -> Gatehouse Keep (3 portcullises) -> Dry Moat!
        ('section', [0.0, 0.0, -1.0], [-2.0, 5.5, 0.0], 90.0, (2, 0.0)),
        # 4. Detail closeup on the iconic fortified 'Way from the Sea' stepped stone stairway plunging 14m down the sheer western crag to the Water Gate!
        ('detail', [-0.74, 0.36, -0.76], [-24.5, -4.5, -1.0], 32.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            return (y > -3.5)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('harlech', 'Harlech Concentric Sea-Cliff Castle', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
