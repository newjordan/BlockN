"""Generate reloaded-GLB 4-panel architectural sheet for Castel Sant'Angelo & Ponte Sant'Angelo.

Run: python -m scripts.neon_citadel_sant_angelo_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_sant_angelo as sa
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    travertine='e2d6be',
    trim='efe6d3',
    marble='f4f0e6',
    brick='b4664a',
    terracotta='c26242',
    voussoir='e5d9c0',
    keystone='f2ead6',
    vault='cebda2',
    stair='dfd2b9',
    flagstone='a69d8e',
    copper='4a8573',
    gold='e8bc3e',
    bedrock='66615b',
    water='2d6d85',
)


def main():
    path = OUT / 'sant_angelo.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, sa.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW across the Tiber River showing 5-arch Ponte Sant'Angelo, 10 angels, star bastions, Hadrian's drum & Archangel!
        ('exterior', [-0.52, 0.44, -0.88], [0.0, 12.0, -14.0], 106.0, None),
        # 2. Interior cutaway exposing Hadrian's 360° Helical Roman Spiral Ramp (Rampa Elicoidale) & vaulted Imperial Burial Chamber inside the great drum!
        ('interior', [-0.54, 0.46, -0.82], [0.0, 11.5, 0.0], 42.0, (2, 0.0)),
        # 3. Full North-South longitudinal architectural section slicing straight down Ponte Sant'Angelo, South Gate, Helical Ramp, Burial Chamber & Archangel!
        ('section', [-1.0, 0.0, 0.0], [0.0, 14.0, -12.0], 96.0, (0, 0.0)),
        # 4. Detail closeup on the Papal Loggia of Julius II, machicolated Hadrianic drum, Papal Apartments & winged bronze Archangel Michael!
        ('detail', [-0.42, 0.28, -0.92], [0.0, 23.8, -5.0], 37.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Keep central Hadrianic drum cleanly focused to reveal the 360° Helical Roman Ramp & vaulted Burial Chamber!
            return (np.hypot(x, z) < 22.0) & (y > -0.5) & (y < 23.0)
        if i == 3:
            # Frame the front of Hadrian's drum, Papal Loggia, Papal Apartments & winged bronze Archangel Michael cleanly
            return (z > -22.0) & (y > 6.5)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('sant_angelo', "Castel Sant'Angelo & Ponte", tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
