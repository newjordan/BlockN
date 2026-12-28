"""Generate reloaded-GLB 4-panel architectural sheet for Castillo de Belmonte (Cuenca, Spain).

Run: python -m scripts.neon_citadel_belmonte_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_belmonte as bel
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    limestone='e4cfa6',   # Warm golden Castilian La Mancha limestone!
    trim='f2e3c4',
    coping='d5be92',
    corbel='ccb486',
    keystone='f6ebd2',
    brick='a8523a',       # Authentic Spanish Mudéjar red brick cloisters!
    terracotta='b85838',
    vault='d2c09e',
    rib='eadbc0',
    flagstone='b3a488',
    stair='dfd0b0',
    timber='5e3c22',
    oak='835b34',
    iron='2a2e36',
    gold='e8bc3e',
    cliff='c4b08b',
    bedrock='968568',
    earth='8a7f52',
    water='266e85',
)


def main():
    path = OUT / 'belmonte.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, bel.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)

    views = [
        # 1. Exterior hero 3/4 view from SE showcasing Belmonte's unmistakable 6-tower Star-Plan Citadel, zigzag outer Barrera curtain, Pilgrims' Gate & golden La Mancha limestone!
        ('exterior', [0.58, 0.50, -0.74], [0.0, 8.0, 0.0], 78.0, None),
        # 2. Interior cutaway cleanly slicing off the South wing (z >= -7.8) to reveal the warm Mudéjar red-brick & limestone arched Patio de Armas cloister galleries, central cistern wellhead & Gothic rib vaults!
        ('interior', [0.34, 0.44, -0.84], [0.0, 9.0, 2.0], 38.0, (2, -7.8)),
        # 3. Full North-South cross-section slicing straight from Pilgrims' Gate -> Outer Barrera -> South Keep Helical Stair -> Patio de Armas Wellhead -> Mudéjar Cloister -> Rib Vaults & Artesonado Ceiling -> North Keep!
        ('section', [-1.0, 0.0, 0.0], [0.0, 10.0, 0.0], 66.0, (0, 0.2)),
        # 4. Detail closeup on the South-East inner portal, Marquis of Villena gilded heraldic shield, sculpted Gothic Oriel Mirador, machicolated star drum towers & outer Pilgrims' Gate!
        ('detail', [0.68, 0.30, -0.72], [8.5, 9.5, -13.5], 30.0, None),
    ]

    def filters(i: int):
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('belmonte', 'Castillo de Belmonte (Cuenca, Spain)', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
