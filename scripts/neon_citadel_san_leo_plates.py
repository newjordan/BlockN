"""Generate reloaded-GLB 4-panel architectural sheet for Fortezza di San Leo (Italy).

Run: python -m scripts.neon_citadel_san_leo_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_san_leo as leo
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    sandstone='ddd0b6',   # Warm Montefeltro golden-tan Renaissance sandstone!
    trim='efe5d2',
    coping='d1c3a7',
    corbel='c6b79a',
    keystone='f5ede0',
    brick='a85038',       # Italian Renaissance red-brick beccatelli crowns & cordons!
    terracotta='bc5b3c',
    vault='cec2a8',
    rib='e8ddc7',
    flagstone='aba292',
    stair='dfd4bc',
    timber='5e3c22',
    oak='825a34',
    iron='282c34',
    bronze='756642',
    gold='e8bc3e',
    cliff='b2a998',
    bedrock='888175',
    earth='587544',
)


def main():
    path = OUT / 'san_leo.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, leo.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SW soaring above the vertical Montefeltro rock mesa showcasing the twin colossal battered Renaissance Torrioni, brick machicolations, Porta di San Leo drawbridge & northern Mastio Keep!
        ('exterior', [-0.54, 0.36, -0.82], [0.0, 9.0, -2.0], 84.0, None),
        # 2. Interior cutaway cleanly slicing off the South Entrance Curtain (z >= -6.2) to reveal the Piazza d'Armi, East vaulted garrison arcade & 2-tier rib-vaulted Mastio Keep & Cagliostro Prison Cells!
        ('interior', [-0.36, 0.32, -0.88], [1.0, 10.0, 5.0], 38.0, (2, -6.2)),
        # 3. Full North-South Montefeltro Mesa cross-section slicing straight from the Southern Chasm Drawbridge -> Porta di San Leo Vaulted Tunnel -> Piazza d'Armi -> Cagliostro Prison Vaults & Mastio Keep!
        ('section', [-1.0, 0.0, 0.0], [0.0, 9.5, -2.0], 68.0, (0, 0.2)),
        # 4. Detail closeup on the iconic Francesco di Giorgio Martini Twin Battered Torrioni, red-brick `beccatelli` machicolations, Montefeltro gilded Eagle shield, Porta di San Leo portcullis & drawbridge!
        ('detail', [-0.46, 0.28, -0.88], [0.0, 10.5, -12.0], 30.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('san_leo', 'Fortezza di San Leo (Montefeltro, Italy)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
