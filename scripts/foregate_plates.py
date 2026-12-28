"""OPENBLAS_NUM_THREADS=1 python -m scripts.foregate_plates [--reload]"""
from core.architecture.foregate import faults
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'foregate.glb'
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
    assert not list(faults(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, guardrooms, 40 rises, 6 loops, twin flues and 16 chutes clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.34, .31, -1], [-17, 5, -83], 39, None),
        ('interior', [-.22, .15, -1], [-11, 3.8, -79], 13, (2, -84)),
        ('section', [0, 0, -1], [-18, 5, -82], 28, (2, -82)),
        ('approach', [.63, .93, -1], [-7, 4, -26], 178, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'foregate-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'NORMAN FOREGATE  |  COUNTERBANK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'foregate.png')


if __name__ == '__main__':
    main()
