"""OPENBLAS_NUM_THREADS=1 python -m scripts.great_chapter_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.abbey import clear_aisle, night_route
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'great_chapter.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'refectory':True,'dormitory':True,'great_chapter':True})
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
    from core.architecture.great_chapter import faults
    errors = list(faults(Cathedral(request),boxes))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces; aisle, dorter, vestibule and council circuit clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .56, -.74], [13, 17, -5], 109, None),
        ('interior', [.23, .09, -1], [46.62, 5, -9.36], 16, (2, -12.8)),
        ('section', [0, 0, -1], [37, 7, -9.36], 39, (2, -9.37)),
        ('stalls', [.36, 1, -.42], [46.62, 1, -9.36], 21, None),
    ]):
        if name == "stalls":
            keep = tri[:,:,1].max(axis=1)<3.4
            tri,rgb = tri[keep],rgb[keep]
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'great_chapter-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   GREAT CHAPTER    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'great_chapter.png')


if __name__ == '__main__':
    main()
