"""OPENBLAS_NUM_THREADS=1 python -m scripts.charnel_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.charnel import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'charnel.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"charnel":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    print(path, len(boxes), 'members', len(tri), 'faces;', len(list(routes())), 'processional route samples clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.92,-.8], [X-16,8,Z+33], 172, None),
        ('cloister', [.82,.65,-1], [X,10,Z], 77, None),
        ('interior', [.12,.13,-1], [X,-3,Z], 13, (2,Z-9)),
        ('section', [-1,.08,-.08], [X,12,Z], 73, (0,X)),
        ('lantern', [.62,.24,-1], [X,21,Z], 44, None),
        ('descent', [-.45,.53,-1], [X-10,0,Z], 39, (0,X-10)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = (abs(tri[:,:,0].mean(1)-X)<13)&(tri[:,:,2].max(1)<Z+16.08)
            if name == 'descent':
                keep &= tri[:,:,0].mean(1)<X-7
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'charnel-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   REQUIEM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'charnel.png')


if __name__ == '__main__':
    main()
