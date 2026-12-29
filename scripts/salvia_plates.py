"""OPENBLAS_NUM_THREADS=1 python -m scripts.salvia_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.salvia import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'salvia.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"salvia":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        ('exterior', [1,.83,-.52], [X-15,14,Z+10], 294, None),
        ('terraces', [-1,.77,.35], [X,6,Z-63], 135, None),
        ('interior', [.22,.18,-1], [X,10,Z-109], 24, (2,Z-116)),
        ('section', [-1,.06,-.06], [X,9,Z-102], 54, (0,X-.5)),
        ('spring', [-.26,.28,-1], [X,3,Z-116], 15, (2,Z-121)),
        ('garth', [1,1.2,-.45], [X,6,Z-44], 47, None),
        ('descent', [.24,.98,-1], [X,5,Z-90], 28, (2,Z-98)),
        ('dispensary', [-1,.54,-.67], [X,10,Z-110], 53, None),
    ]):
        keep = slice(None)
        if name != 'exterior':
            t = Z-tri[:,:,2].mean(1)
            keep = t>0
            if name == 'garth':
                keep &= abs(t-44)<13
            if name == 'spring':
                keep &= tri[:,:,1].mean(1)<6.6
            if name == 'interior':
                keep &= tri[:,:,1].mean(1)>6.55
            if name == 'descent':
                keep &= t>78
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1],center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'salvia-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   SALVIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'salvia.png')


if __name__ == '__main__':
    main()
