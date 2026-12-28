"""OPENBLAS_NUM_THREADS=1 python -m scripts.arsenal_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.arsenal import clear
from core.architecture.salient import clear as battery_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'arsenal.glb'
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
    assert clear(bounds) and battery_clear(bounds)
    print(path, len(boxes), 'members', len(tri), 'faces; battery, switchback, magazines and court clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.61,.44], [12,20,32], 172, None),
        ('interior', [-.14,.12,-1], [40,6,66], 21, (2,64)),
        ('section', [-1,.08,-.12], [44,6,74], 55, (0,44)),
        ('ramp', [-.11,4,-1], [32,5,56], 37, (2,53.01)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'arsenal-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'HOHENZOLLERN   /   ZEUGHAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'arsenal.png')


if __name__ == '__main__':
    main()
