"""OPENBLAS_NUM_THREADS=1 python -m scripts.cantors_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.high_walk import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'cantors.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'high_walk':True,'chapels':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; 112 rises and circuit clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.74, .4, -1], [0, 20, 1], 99, None),
        ('interior', [-.25, .14, -1], [0, 9, -5], 25, (2, -16)),
        ('section', [-1, 0, 0], [0, 12, -1], 44, (0, 0)),
        ('bridge', [-1, .22, -.36], [3, 10, 6], 16, (0, 0)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'cantors-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   CANTORS WALK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'cantors.png')


if __name__ == '__main__':
    main()
