"""OPENBLAS_NUM_THREADS=1 python -m scripts.infirmary_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.infirmary import rounds, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'infirmary.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"infirmary":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert rounds(Cathedral(request), boxes)
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; link, nave and twelve bedside passages clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .56, .92], [10, 22, 1], 113, None),
        ('interior', [.05,.12,-1], [X,4,Z+8], 14, (2,Z+1)),
        ('section', [-1,.16,.08], [X,4,Z+11], 33, (0,X-.8)),
        ('bedside', [-1,.36,-.22], [X+3,2,Z+10], 9, (0,X+1.4)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'infirmary-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   HALL INFIRMARY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'infirmary.png')


if __name__ == '__main__':
    main()
