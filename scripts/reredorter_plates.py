"""OPENBLAS_NUM_THREADS=1 python -m scripts.reredorter_plates [--reload]"""
from core.architecture.reredorter import Bounds, build_document, faults, intact
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'reredorter.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        assert intact(doc.placements)
        expected = len(doc.placements)
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not list(faults(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; 60 rises, 21 cubicles, independent shafts and 48 m leat clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.48, .32, -1], [0, 8, 3], 51, None),
        ('interior', [-.37, .2, -1], [0, 8.6, 5], 14, (2, 1.25)),
        ('section', [-1, 0, 0], [1, 8, 3], 37, (0, 1)),
        ('leat', [-.18, .19, -1], [0, 4, 7], 25, (2, 7.4)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'reredorter-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAINWRIGHT  |  REREDORTER    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'reredorter.png')


if __name__ == '__main__':
    main()
