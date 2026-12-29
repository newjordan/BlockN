"""OPENBLAS_NUM_THREADS=1 python -m scripts.mensa_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.mensa import faults, site, routes
from core.architecture.io import export_mesh_artifact
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'mensa.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"mensa":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    c.b = 2.52
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'route samples clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.83,-.52], [X-15,14,Z+15], 274, None),
        ('cliff', [-1,.62,.54], [X,10,Z-39], 100, None),
        ('interior', [.26,.17,-1], [X,18,Z-45], 34, (2,Z-57)),
        ('section', [-1,.07,-.06], [X,11,Z-40], 79, (0,X+5.9)),
        ('pulpit', [-1,.35,-.52], [X+6,14,Z-44], 21, (0,X+1)),
        ('salt', [.24,.15,-1], [X,5,Z-44], 23, (2,Z-52)),
        ('lavatorium', [-1,.13,-.28], [X+6,11.6,Z-45.5], 7, (0,X+3.4)),
        ('stair', [-.42,.5,1], [X,8,Z-19], 44, None),
    ]):
        keep = slice(None)
        if name != 'exterior':
            t = Z-tri[:,:,2].mean(1)
            keep = t>0
            if name in ('lavatorium','pulpit'):
                keep &= (t>33)&(t<50)&(tri[:,:,1].mean(1)>9)
            if name == 'salt':
                keep &= tri[:,:,1].mean(1)<9.6
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1],center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'mensa-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   MENSA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'mensa.png')


if __name__ == '__main__':
    main()
