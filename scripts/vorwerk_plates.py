"""OPENBLAS_NUM_THREADS=1 python -m scripts.vorwerk_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.vorwerk import passage
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vorwerk.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=SWABIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert passage(bounds)
    print(path, len(boxes), 'members', len(tri), 'faces; bridge and transverse galleries clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.65, .44, 1], [3, 21, 9], 118, None),
        ('interior', [-1, -.18, -.37], [22, 17, 34], 13, (0, 20.2)),
        ('section', [-1, 0, 0], [17, 11, 36], 35, (0, 17)),
        ('salients', [-.52, .37, 1], [17, 12, 36], 49, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'vorwerk-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'HOHENZOLLERN   /   VORWERK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'vorwerk.png')


if __name__ == '__main__':
    main()
