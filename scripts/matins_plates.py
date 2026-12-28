"""OPENBLAS_NUM_THREADS=1 python -m scripts.matins_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.abbey import clear_aisle, night_route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'matins.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'refectory':True,'dormitory':True,'matins':True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear_aisle(Cathedral(request), boxes)
    assert night_route(Cathedral(request), boxes)
    from core.architecture.matins import faults
    errors = list(faults(Cathedral(request),boxes))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces; aisle, dorter, passage and transept stair clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .49, -.87], [12, 17, -5], 106, None),
        ('interior', [.24, .16, -1], [42.1184, 6.65, -18], 8, (2, -21)),
        ('section', [0, 0, -1], [28, 5, 5.7], 32, (2, 5.7)),
        ('arcade', [1, .45, .51], [39, 5, -13], 49, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'matins-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   MATINS WALK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'matins.png')


if __name__ == '__main__':
    main()
