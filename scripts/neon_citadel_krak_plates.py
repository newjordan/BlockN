"""Generate reloaded-GLB 4-panel architectural sheet for Krak des Chevaliers.

Run: python -m scripts.neon_citadel_krak_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_krak as krak
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    ashlar='d5c5a5',
    limestone='e0d4ba',
    talus='bfa987',
    quoin='e6dac2',
    trim='eae0cb',
    coping='ddd0b4',
    corbel='a8987e',
    voussoir='e4d6b8',
    keystone='eee3cb',
    vault='c7b89c',
    rib='e5dac3',
    bedrock='5b5752',
    moat='2d6a82',
    water='3b85a1',
)


def main():
    path = OUT / 'krak.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, krak.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior elevated 3/4 from SW showing outer curtain, flooded Birket moat, vaulted aqueduct & massive inner talus
        ('exterior', [-0.52, 0.72, -0.84], [0.0, 8.5, -2.0], 78.0, None),
        # 2. Clean interior cutaway from SE looking NW into courtyard, 7-bay Gothic loggia, Great Hall rib vaults & subterranean stables
        ('interior', [0.76, 0.56, -0.64], [-2.5, 9.0, 0.5], 36.0, None),
        # 3. East-West cross-section slicing straight through outer curtains, subterranean stables, Great Hall, chapel & inner towers
        ('section', [0.0, 0.0, -1.0], [0.0, 10.5, 0.0], 70.0, (2, 0.0)),
        # 4. Detail closeup on the Gothic traceried loggia arches, pierced oculus tracery & rib-vaulted gallery
        ('detail', [0.90, 0.22, -0.38], [-5.2, 9.6, 1.5], 13.8, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Open the southeast quadrant cleanly so no sliced towers block the courtyard, loggia, or subterranean vaults
            cut_se = (x > 3.2) & (z < 1.8)
            cut_south_outer = (z < -11.5) & (x > -11.0)
            cut_hall_roof = (x < -4.2) & (y > 13.6) & (z > -10.5) & (z < 12.5)
            cut_east_outer = (x > 14.2)
            return ~(cut_se | cut_south_outer | cut_hall_roof | cut_east_outer)
        if i == 3:
            # Frame the Gothic loggia bays cleanly with unbroken courtyard flagstones
            return (x < 2.8) & (x > -15.5) & (y > 4.8) & (y < 14.2) & (z > -10.5) & (z < 12.2)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('krak', 'Krak des Chevaliers', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
