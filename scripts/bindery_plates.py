"""OPENBLAS_NUM_THREADS=1 python -m scripts.bindery_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.bindery import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'bindery.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"bindery":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        ('terraces', [-1,.74,.45], [X,9,Z-51], 115, None),
        ('interior', [.25,.17,-1], [X,14,Z-82], 26, (2,Z-88)),
        ('section', [-1,.07,-.06], [X,13,Z-60], 86, (0,X-.5)),
        ('press', [.35,.2,-1], [X+6,12,Z-81], 9, (2,Z-83)),
        ('yard', [1,.66,-.48], [X+13,6,Z-54], 25, None),
        ('crossing', [1,.36,.18], [X,10,Z-54], 46, None),
        ('scriptorium', [-.36,.28,-1], [X,13,Z-27], 25, (2,Z-32)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            t = Z-tri[:,:,2].mean(1)
            keep = t>0
            if name == 'yard':
                keep &= (abs(t-54)<6.5)&(tri[:,:,0].mean(1)>X+3)
            if name == 'crossing':
                keep &= (abs(t-54)<18.5)&(abs(tri[:,:,0].mean(1)-X)<3)
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1],center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'bindery-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   FOLIO    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'bindery.png')


if __name__ == '__main__':
    main()
