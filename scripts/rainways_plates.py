"""OPENBLAS_NUM_THREADS=1 python -m scripts.rainways_plates [--reload]"""
import numpy as np
from core.architecture.rainways import flows
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.royal_portal import clear_doors
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'rainways.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'openwork':True,'royal_portal':True,'rainways':True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    assert clear_doors(c, boxes)
    stations = [*np.linspace(c.front+c.w*.20,c.cross-c.cross_width/2,c.bays+1)[:-1],
                *np.linspace(c.cross+c.cross_width/2,c.back,c.choir_bays+1)[1:-1]]
    for z in stations:
        for side in (-1,1):
            assert flows(tri,c,z,side), (z,side)
    print(len(stations)*2, 'falling gutters clear')
    z = stations[3]
    print(path, len(boxes), 'members', len(tri), 'faces; both doors clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.63, .32, -1], [0, 23, 0], 103, None),
        ('interior', [.08, -.17, -1], [0, 11, 0], 29, (2, -13)),
        ('section', [0, 0, -1], [9.7, 15.9, z], 12, (2, z)),
        ('spouts', [1, .77, -.62], [11.6, 16.75, z], 8, (2, z-1.4)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'rainways-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   RAINWAYS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'rainways.png')


if __name__ == '__main__':
    main()
