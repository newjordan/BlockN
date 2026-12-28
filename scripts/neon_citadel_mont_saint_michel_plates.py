"""Generate reloaded-GLB 4-panel architectural sheet for Mont-Saint-Michel Abbey-Citadel.

Run: python -m scripts.neon_citadel_mont_saint_michel_plates [--reload]
"""
from __future__ import annotations

import sys
import numpy as np

from core.architecture import neon_citadel_mont_saint_michel as msm
from .neon_citadel_plate_utils import OUT, export_citadel, make_four_panel_sheet, reload_citadel

PALETTE = dict(
    ashlar='b8b0a1',
    limestone='cec6b4',
    sandstone='c8b496',
    quoin='dcd4c2',
    trim='e3dccb',
    coping='d4cbb8',
    corbel='9b9487',
    voussoir='dbd2bf',
    keystone='e8e0cf',
    vault='bfb6a3',
    rib='ded6c4',
    flagstone='958f85',
    darkstone='6c6965',
    blueslate='324760',
    terracotta='a6583d',
    copper='508776',
    gold='e8bc3e',
    cliff='787269',
    bedrock='5c5853',
    earth='6b7d50',
    water='397b91',
)


def main():
    path = OUT / 'mont_saint_michel.glb'
    if '--reload' not in sys.argv:
        export_citadel(path, msm.members, PALETTE)
    tri, rgb, roles = reload_citadel(path)
    centers = tri.mean(1)

    views = [
        # 1. Exterior hero 3/4 view from SW showing tidal bay, causeway, seaward ramparts, cascaded village, flying-buttress Abbey & soaring spire!
        ('exterior', [-0.52, 0.36, -0.90], [0.0, 22.0, 0.0], 88.0, None),
        # 2. North cliff cutaway exposing La Merveille's 3 stacked Gothic storeys (Cellar, rib-vaulted Knights' Hall & open-air Gothic Cloister)!
        ('interior', [-0.36, 0.44, 0.90], [-2.0, 15.0, 11.0], 34.0, None),
        # 3. Full North-South vertical architectural section slicing straight from southern ramparts through Abbey spire down through La Merveille's 3 storeys!
        ('section', [-1.0, 0.0, 0.0], [0.0, 25.5, 0.0], 86.0, (0, 0.0)),
        # 4. Detail closeup on the North face of La Merveille: towering stepped cliff buttresses, open-air Gothic Cloister & flamboyant Abbey choir above!
        ('detail', [0.58, 0.32, 0.84], [2.0, 19.5, 11.5], 34.0, None),
    ]

    def filters(i: int):
        x, y, z = centers.T
        if i == 1:
            # Slice open the north exterior wall & buttresses of La Merveille (z > 14.5) to expose the 3 stacked vaulted chambers + open-air Gothic Cloister!
            return (z < 14.5) & (z > 4.5) & (x > -15.0) & (x < 15.0) & (y > 3.5) & (y < 28.0)
        if i == 3:
            # Keep northern cliffside + La Merveille buttresses + Abbey spire cleanly framed
            return (z > -6.0) & (y > 0.0)
        return np.ones(len(tri), bool)

    sheet = make_four_panel_sheet('mont_saint_michel', 'Mont-Saint-Michel Abbey-Citadel', tri, rgb, views, filters)
    print('Wrote', sheet)


if __name__ == '__main__':
    main()
