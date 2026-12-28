"""OPENBLAS_NUM_THREADS=1 python -m scripts.pilgrim_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.brueckenkapelle import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'pilgrim.glb'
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
    assert clear(bounds)
    print(path, len(boxes), 'members', len(tri), 'faces; portal, nave, 22 rises and organ loft clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.65, .44, 1], [3, 21, 12], 124, None),
        ("interior", [-1, -.12, -.22], [-2, 20, 47.5], 24, (0, -9)),
        ("section", [0, 0, -1], [4, 20, -47.5], 34, (2, -47.5)),
        ("loft", [-1, .13, -.18], [12, 20, 47.5], 22, (0, 7)),
    ]):
        im = view(tri * [-1,1,1] if name=='interior' else tri * [1,1,-1] if name=="section" else tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'pilgrim-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'HOHENZOLLERN   /   BRIDGE CHAPEL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'pilgrim.png')


if __name__ == '__main__':
    main()
