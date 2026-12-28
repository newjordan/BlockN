"""Generate reloaded-GLB 4-panel architectural sheet for Burghausen Castle (`Burg zu Burghausen`, Bavaria).

Run: python -m scripts.neon_citadel_burghausen_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_burghausen as burg
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    tuff='dfd4be',
    trim='efe7d6',
    coping='d3c7b0',
    corbel='c8bba4',
    keystone='f4eee0',
    vault='cbc0aa',
    rib='e8decb',
    flagstone='a59e92',
    stair='dad0bc',
    terracotta='a94833',
    timber='5e3d24',
    oak='835c36',
    iron='2a2e36',
    copper='3c7c6b',
    gold='e8bc3e',
    bedrock='888276',
    earth='4e7042',
    water='236e82',
)


def main():
    path = OUT / 'burghausen.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, burg.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SW over Wöhrsee Lake showcasing the world's longest linear ridge citadel: West Artillery Bastion, crow-stepped Ducal Palas, 3 moat-separated baileys, covered timber Wehrgang hoardings & conical Torture Tower!
        ('exterior', [-0.46, 0.36, -0.84], [-1.0, 9.0, 0.0], 106.0, None),
        # 2. Interior cutaway cleanly slicing off the South Palas wall (z >= -4.8) to reveal the columned 2-tier rib-vaulted Knights' Hall (`Rittersaal`), oak ducal chambers, stair turret & Hauptburg Gatehouse!
        ('interior', [-0.28, 0.26, -0.94], [-24.0, 11.5, 0.0], 34.0, (2, -4.8)),
        # 3. Full East-West linear ridge cross-section slicing straight from West Bastion -> Vaulted Ducal Palas -> 3 Consecutive Moat Drawbridges & Vaulted Gatehouses -> St. Hedwig Chapel -> Outer Armoury!
        ('section', [0.0, 0.0, -1.0], [-1.0, 10.5, 0.0], 98.0, (2, -0.2)),
        # 4. Detail closeup on the iconic Bavarian crow-stepped Ducal Palas (`Treppengiebel`), cylindrical stair turret, Hauptburg Inner Gatehouse with portcullis & Moat Drawbridge #1!
        ('detail', [0.52, 0.30, -0.84], [-19.5, 11.5, -1.0], 32.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('burghausen', 'Burghausen Castle / Burg zu Burghausen (Bavaria)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
