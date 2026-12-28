"""Generate reloaded-GLB 4-panel architectural sheet for Castel Nuovo (Maschio Angioino, Naples).

Run: python -m scripts.neon_citadel_castel_nuovo_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_castel_nuovo as cn
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    tuff='8e8170',
    basalt='56534f',
    quoin='a89c8b',
    trim='c2b7a6',
    coping='b4a895',
    corbel='9e9180',
    marble='f4f1ea',
    marble_trim='e4dfd4',
    vault='cabfa9',
    rib='dfd5c2',
    keystone='f2ece0',
    flagstone='aba295',
    stair='d2c7b6',
    terracotta='a64d36',
    gold='e8bc3e',
    water='1e5f80',
)


def main():
    path = OUT / 'castel_nuovo.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, cn.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from W-NW showcasing ALL 5 dark Aragonese round towers framing the blinding-white Carrara Marble Triumphal Arch & moat bridge!
        ('exterior', [-0.88, 0.44, 0.40], [-4.0, 10.5, 0.0], 84.0, None),
        # 2. Interior cutaway cleanly slicing off the South Wing (z >= -7.0) to open an unobstructed view into the Cortile, Grand Catalan Staircase, Palatine Chapel Rose Window & Hall of the Barons!
        ('interior', [-0.46, 0.42, -0.82], [2.0, 9.5, 3.0], 40.0, (2, -7.0)),
        # 3. Full East-West architectural cross-section slicing straight through the Moat Bridge -> White Marble Triumphal Arch -> Cortile Staircase -> Hall of the Barons Catalan Star Vault & Oculus!
        ('section', [0.0, 0.0, -1.0], [-3.0, 11.5, 6.5], 68.0, (2, 5.2)),
        # 4. Detail closeup on the iconic 4-storey White Carrara Marble Triumphal Arch (all 4 Corinthian/Ionic columns, Relief Frieze, 4 Virtues & Curved Pediment) between the dark volcanic towers!
        ('detail', [-0.94, 0.18, 0.30], [-20.8, 13.8, 0.0], 29.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('castel_nuovo', 'Castel Nuovo / Maschio Angioino (Naples)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
