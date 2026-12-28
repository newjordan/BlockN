"""OPENBLAS_NUM_THREADS=1 python -m scripts.library_plates [--reload]"""
from pathlib import Path
from math import cos, sin, pi
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.royal_library import clear
from core.architecture.salient import clear as battery_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'library.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=SWABIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert clear(bounds) and battery_clear(bounds)
    for x in (49,61):
        turret = [b for b in bounds if x-3 <= b.low[0] and b.high[0] <= x+3 and b.high[2] <= 9]
        for i in range(32):
            a = (i-6.5)*pi/18
            u,v = x+1.65*cos(a),6-1.65*sin(a)
            top = 14+(i+1)*6/32
            assert any(abs(b.high[1]-top)<1e-5 and b.low[0]<u<b.high[0] and b.low[2]<v<b.high[2]
                       for b in turret), (x,i)
    print(path, len(boxes), 'members', len(tri), 'faces; battery, bridge and reading galleries clear; 64 tread elevations verified')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.55,.55], [15,19,31], 174, None),
        ('interior', [-.12,.15,-1], [55,22.7,21], 33, (2,15)),
        ('section', [-1,.1,-.12], [55,19,25], 68, (0,55)),
        ('spiral', [-1,.23,-.32], [49,18,6], 19, (0,49)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'library-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'HOHENZOLLERN   /   ADLERBIBLIOTHEK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'library.png')


if __name__ == '__main__':
    main()
