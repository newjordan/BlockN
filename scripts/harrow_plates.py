"""OPENBLAS_NUM_THREADS=1 python -m scripts.harrow_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.grammar import Bounds
from core.architecture.siege_gate import clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'harrow.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='rainbell-keep', variant='kingfisher', width=46, depth=53, seed=13, parameters={'variation': 0, 'foregate': 'siege'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert clear(bounds, 53)
    print(path, len(boxes), 'members', len(tri), 'faces; passage, guardrooms, stairs, murder slots and drops clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.52, .46, -1], [0, 13, -8], 92, None),
        ('interior', [-.28, .22, -1], [0, 6, -35], 23, (2, -38.9)),
        ('section', [-1, .04, -.06], [0, 5, -34], 21, (0, 0)),
        ("breastwork", [.28, .17, -1], [0, 5, -39], 26, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'harrow-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAINWRIGHT   /   THE HARROW    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'harrow.png')


if __name__ == '__main__':
    main()
