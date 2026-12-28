"""OPENBLAS_NUM_THREADS=1 python -m scripts.abbey_tower_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.abbey import clear_aisle, night_route
from core.architecture.abbey_tower import accessible, site
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'abbey-tower.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'refectory':True,'dormitory':True,'campanile':True})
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
    assert accessible(Cathedral(request), boxes)
    X,Z = site(Cathedral(request))
    print(path, len(boxes), 'members', len(tri), 'faces; aisles, stairs and sound stages clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .49, -.87], [12, 19, -5], 111, None),
        ('interior', [.08,.14,-1], [X,18,Z], 12, (2,Z-.8)),
        ('section', [-1,.06,.05], [X,12,Z], 40, (0,X-2.65)),
        ('tower', [.65,.27,-1], [X,17,Z], 56, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'abbey-tower-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   DETACHED CAMPANILE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'abbey-tower.png')


if __name__ == '__main__':
    main()
