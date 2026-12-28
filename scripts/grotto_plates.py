"""OPENBLAS_NUM_THREADS=1 python -m scripts.grotto_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.grammar import Bounds
from core.architecture.grotto import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'grotto.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:6]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert clear(bounds)
    print(path, len(boxes), 'members', len(tri), 'faces; Palas, cascade walk and garden clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.52, .42, 1], [0, 39, 0], 177, None),
        ('interior', [-1, .21, -.23], [-35, 37, 16.5], 13, (0, -38.8)),
        ('section', [-1, .05, -.06], [34, 28, 10], 47, (0, 33.2)),
        ('cascade', [-1, .25, -.25], [35, 36.3, 9.2], 10, (0, 31)),
    ]):
        data = tri * [-1, 1, 1] if name in ('cascade','section') else tri
        im = view(data, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'grotto-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   VENUS GROTTO    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'grotto.png')


if __name__ == '__main__':
    main()
