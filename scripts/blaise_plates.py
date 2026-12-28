"""OPENBLAS_NUM_THREADS=1 python -m scripts.blaise_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.watermill import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'blaise.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"fullery":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(Cathedral(request), boxes, composed=True))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; race beds, stocks aisle, stairs and tenter walks clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.72,.9], [14,16,14], 160, None),
        ('fullery', [.48,.59,.95], [X,6,Z+22], 64, None),
        ('interior', [.14,.18,-1], [X,4,Z+13], 21, (2,Z+8)),
        ('section', [-1,.08,.04], [X,5,Z+18], 44, (0,X+1.25)),
        ('tenter', [-1,.12,-.23], [X+14,8,Z+33], 14, (0,X+9)),
        ('stocks', [-1,.42,-.45], [X+2,1,Z+13], 7, (0,X+1)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            u = abs(tri[:,:,0].mean(1)-X)
            v = tri[:,:,2].mean(1)-Z
            keep = ((u<11) & (v>-.61)) | ((u<25) & (v>29))
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+5,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'blaise-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   SAINT BLAISE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'blaise.png')


if __name__ == '__main__':
    main()
