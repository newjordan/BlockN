"""OPENBLAS_NUM_THREADS=1 python -m scripts.james_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.pilgrim import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'james.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"pilgrim":True,"refectory":True,"dormitory":True,"great_chapter":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(Cathedral(request), boxes))
    assert not errors, errors
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; road, pallets, hearths, flues, stair and chapel clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.66,.64], [13,17,8], 147, None),
        ('longhouse', [1,.54,.62], [X,6,Z+45], 59, None),
        ('interior', [.13,.15,-1], [X,5.8,Z+34], 20, (2,Z+30)),
        ('section', [-1,.04,.04], [X,7,Z+34], 77, (0,X)),
        ('hearth', [-1,.12,.31], [X+4,5,Z+34], 23, (0,X)),
        ('chapel', [.05,.12,-1], [X,8,Z+8], 26, (2,Z+1)),
    ]):
        keep = slice(None)
        if name != 'exterior':
            keep = (abs(tri[:,:,0].mean(1)-X)<8) & (tri[:,:,2].mean(1)>Z-4)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'james-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   SAINT JAMES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'james.png')


if __name__ == '__main__':
    main()
