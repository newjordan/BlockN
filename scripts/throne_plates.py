"""OPENBLAS_NUM_THREADS=1 python -m scripts.throne_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.grammar import Bounds
from core.architecture.throne import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'throne.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert clear(bounds)
    print(path, len(boxes), 'members', len(tri), 'faces; procession, 26 rises and gallery return clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.49, .36, -1], [0, 39, 0], 175, None),
        ('interior', [-1, .09, -.16], [56, 40, -1], 23, (0, 48)),
        ('section', [0, 0, -1], [-55, 40, -1], 29, (2, -1)),
        ('apse', [-1, -.12, -.13], [62, 40, 0], 19, (0, 59)),
    ]):
        data = tri * [-1, 1, 1] if name in ('interior','apse') else tri
        im = view(data, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'throne-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   THRONE HALL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'throne.png')


if __name__ == '__main__':
    main()
