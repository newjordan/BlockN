"""OPENBLAS_NUM_THREADS=1 python -m scripts.citadel_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'concentric.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not list(patrols(bounds))
    assert not list(approach(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols continuous')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.52, .66, -1], [0, 9, -5], 122, None),
        ('interior', [-.32, .23, -1], [0, 16, 8], 54, (2, 4)),
        ('section', [-1, 0, 0], [0, 13, -10], 118, (0, 3)),
        ('chapel', [-.21, .22, -1], [13, 5.5, -10], 21, (2, -15)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'concentric-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'CONCENTRIC CITADEL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'concentric.png')


if __name__ == '__main__':
    main()
