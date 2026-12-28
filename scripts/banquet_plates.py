"""OPENBLAS_NUM_THREADS=1 python -m scripts.banquet_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import EIFEL
from core.architecture.grammar import Bounds
from core.architecture.eltz_banquet import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'banquet.glb'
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
    errors = list(faults(bounds))
    assert not errors, errors
    print(path, len(boxes), 'members', len(tri), 'faces; solar, bridge, kitchen aisles, well and both smoke paths clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1, .47, 1], [8, 15, 12], 133, None),
        ('interior', [.18, .27, -1], [36, 18, 10], 21, (2, 1.1)),
        ('section', [-1, 0, 0], [45, 15, 10], 48, (0, 45)),
        ('bridge', [.04, .1, -1], [28, 15, 10], 52, (2, 10)),
        ('hoods', [-1, .3, -.15], [45, 17, 10], 22, (0, 42.1)),
        ('well', [-1, 0, 0], [37, 13, 10], 42, (0, 37)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'banquet-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BURG ELTZ   /   HIGH KITCHEN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'banquet.png')


if __name__ == '__main__':
    main()
