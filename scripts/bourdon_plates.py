"""OPENBLAS_NUM_THREADS=1 python -m scripts.bourdon_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.bourdon import faults, site, routes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'bourdon.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"bourdon":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
        ('exterior', [1,.78,-.68], [19,12,Z+55], 208, None),
        ('hall', [.86,.65,-1], [X,15,Z-3], 70, None),
        ('interior', [.24,.22,-1], [X,7,Z], 26, (2,Z-9)),
        ('section', [-1,.1,-.08], [X,15,Z], 67, (0,X)),
        ('pour', [-.55,.64,-1], [X+8,3,Z+4], 18, (0,X+5)),
        ('trial', [-1,.08,-.18], [X,14,Z-16], 18, (0,X-3)),
        ('plan', [.02,1,-.13], [X,3,Z], 48, None),
        ('mould', [-.6,1,-.6], [X+8,2,Z+8], 11, (0,X+4)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = tri[:,:,2].mean(1)<Z+19
            if name in ('pour','plan','mould'):
                keep &= tri[:,:,1].mean(1)<8
            if name == 'mould':
                keep &= tri[:,:,2].mean(1)>Z+4
            if name == 'trial':
                keep &= tri[:,:,2].mean(1)<Z-11
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1],center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'bourdon-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   BOURDON    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'bourdon.png')


if __name__ == '__main__':
    main()
