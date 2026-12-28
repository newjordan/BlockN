"""OPENBLAS_NUM_THREADS=1 python -m scripts.radiant_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from scripts.chevet_plates import passage
from core.architecture.radiant import entrances
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'radiant.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'chapels':True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert passage(boxes) and entrances(Cathedral(request),boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; ambulatory and chapel thresholds clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.52, .39, 1], [0, 23, 1], 108, None),
        ('interior', [.12, -.11, -1], [0, 4, 29], 11, (2, 27)),
        ('section', [-1, 0, 0], [0, 8, 24], 26, (0, 0)),
        ('conches', [.22, .35, 1], [0, 7, 26], 32, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'radiant-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'HIGH GOTHIC   /   RADIATING CHAPELS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'radiant.png')


if __name__ == '__main__':
    main()
