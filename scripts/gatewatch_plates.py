"""OPENBLAS_NUM_THREADS=1 python -m scripts.gatewatch_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.grammar import Bounds
from core.architecture.castleworks import chutes_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'gatewatch.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='norman-castle', variant='square-towers', seed=13, parameters={'variation':0}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert chutes_clear(bounds, -29.3, 12.44)
    print(path, len(boxes), 'members', len(tri), 'faces; six drops clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.54, .53, -1], [0, 11, -2], 81, None),
        ('interior', [-1, -.23, -.22], [0, 10, -26], 9, (0, -.1)),
        ('section', [-1, 0, 0], [0, 7, -26], 23, (0, .05)),
        ('portal', [.25, .15, -1], [0, 7, -29], 23, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'gatewatch-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'NORMAN   /   GATEWATCH    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'gatewatch.png')


if __name__ == '__main__':
    main()
