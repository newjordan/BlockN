"""OPENBLAS_NUM_THREADS=1 python -m scripts.kempenich_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.kempenich import passage
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'kempenich.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=EIFEL, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert passage(bounds)
    print(path, len(boxes), 'members', len(tri), 'faces; court and solar thresholds clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.65, .48, -1], [0, 17, -5], 103, None),
        ('interior', [-1, -.17, -.24], [10, 17.2, 7.3], 15, (0, 6.3)),
        ('section', [0, 0, -1], [8, 16, 7.8], 24, (2, 7.55)),
        ('vice', [-1, .32, -.38], [3.65, 11.9, 7.8], 10, (0, 2.25)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'kempenich-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   KEMPENICH    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'kempenich.png')


if __name__ == '__main__':
    main()
