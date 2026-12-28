"""OPENBLAS_NUM_THREADS=1 python -m scripts.kitchen_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.kitchen import faults, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kitchen.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={"kitchen":True,"refectory":True,"dormitory":True,"great_chapter":True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; serving walk, hearth approaches, drains and smoke eye clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.57,.56,-1], [9,20,-7], 118, None),
        ('interior', [.14,.32,-1], [X,5,Z+1], 20, (2,Z-1)),
        ('section', [-1,.1,-.06], [X,7,Z+13], 46, (0,X-.1)),
        ('hearths', [.05,1,-.25], [X,1,Z], 22, None),
    ]):
        if name == 'hearths':
            keep = tri[:,:,1].max(axis=1)<6.5
            tri,rgb = tri[keep],rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kitchen-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   FOUR FIRES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kitchen.png')


if __name__ == '__main__':
    main()
