"""OPENBLAS_NUM_THREADS=1 python -m scripts.quay_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.river_kitchen import passage
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'quay.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; 40 rises, kitchen and twin flues clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.52, .35, 1], [0, 17, 4], 104, None),
        ('interior', [-1, -.12, .18], [7, 7.4, 28], 13, (0, 1)),
        ('section', [0, 0, -1], [0, 8.5, -28], 29, (2, -28)),
        ('wharf', [-.48, .32, 1], [0, 7, 29], 38, None),
    ]):
        im = view(tri * [1, 1, -1] if name == "section" else tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'quay-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   RIVER KITCHENS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'quay.png')


if __name__ == '__main__':
    main()
