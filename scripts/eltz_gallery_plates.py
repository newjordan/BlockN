"""OPENBLAS_NUM_THREADS=1 python -m scripts.eltz_gallery_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.river_gallery import passage
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'gallery.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; 45 rises, quay turn and vaulted walk clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .44, .74], [0, 16, 6], 108, None),
        ('interior', [-1, -.15, .48], [21, 12, 14], 24, (0, 20.5)),
        ('section', [0, 0, -1], [21, 9, -14], 30, (2, -14)),
        ('stair', [.7, .55, 1], [17, 7, 29], 36, None),
    ]):
        im = view(tri * [1, 1, -1] if name == "section" else tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'gallery-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   CLIFF LOGGIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'gallery.png')


if __name__ == '__main__':
    main()
