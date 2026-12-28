"""OPENBLAS_NUM_THREADS=1 python -m scripts.emmaus_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.emmaus import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'emmaus.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"emmaus":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,str(c)[:500]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Cathedral(request)
    errors = list(faults(c, boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; common hall, stairs, cells and oratory clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.94,-.53], [X,13,Z-51], 205, None),
        ('court', [.86,.6,-1], [X,6,Z+16], 58, None),
        ('interior', [.13,.09,-1], [X,8,Z+23], 29, (2,Z+13)),
        ('section', [-1,.12,-.13], [X,8,Z+18], 54, (0,X-.32)),
        ('oratory', [-.4,.28,-1], [X,7,Z+37], 16, (2,Z+31)),
        ('cells', [.52,.86,-1], [X+7,4,Z+17], 20, (2,Z+11)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = tri[:,:,2].mean(1)>Z-13.4
            if name == 'cells':
                keep &= tri[:,:,1].mean(1)<c.b+5.5
        im = view(tri[keep], rgb[keep], eye, [center[0],center[1]+c.b,center[2]], span, (1800, 1200), cut)
        im.save(OUT / f'emmaus-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   EMMAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'emmaus.png')


if __name__ == '__main__':
    main()
