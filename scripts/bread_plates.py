"""OPENBLAS_NUM_THREADS=1 python -m scripts.bread_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.eltz_bakery import passage
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'bread.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; 20 rises, both naves, flues and ovens clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.57, .47, 1], [0, 16, 13], 118, None),
        ('interior', [.14, .16, -1], [0, 7, 47], 25, (2, 44.2)),
        ('section', [-1, 0, 0], [5, 9, 45], 31, (0, 5)),
        ('oven', [-1, .18, -.34], [8, 5, 51], 10, (0, 8)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'bread-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   THE BREAD QUAY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'bread.png')


if __name__ == '__main__':
    main()
