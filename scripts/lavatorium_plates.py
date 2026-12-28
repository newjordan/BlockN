"""OPENBLAS_NUM_THREADS=1 python -m scripts.lavatorium_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.lavatorium import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'lavatorium.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"lavatorium":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:500]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    boxes[:,:,1] -= 8-c.b
    tri[:,:,1] -= 8-c.b
    errors = list(faults(c, tri))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'wash route samples clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.92,-.8], [X-16,8,Z+33], 172, None),
        ('cloister', [.65,.58,-1], [X,5,Z], 43, None),
        ('interior', [.08,.32,-1], [X,4,Z], 19, (2,Z-3)),
        ('section', [-1,.12,-.06], [X,4,Z-6], 86, (0,X)),
        ('bridge', [.1,.19,-1], [X,2,Z+18], 8, (2,Z+11)),
        ('laundry', [.56,.85,-1], [X,-2,Z-28], 46, None),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = (abs(tri[:,:,0].mean(1)-X)<12)&(tri[:,:,2].mean(1)<Z+32)
            if name == 'laundry':
                keep &= tri[:,:,2].mean(1)<Z-9.99
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'lavatorium-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   FONTAINE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'lavatorium.png')


if __name__ == '__main__':
    main()
