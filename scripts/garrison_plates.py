"""OPENBLAS_NUM_THREADS=1 python -m scripts.garrison_plates [--reload]"""
from core.architecture.garrison import faults
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'garrison.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, covered way, nave, 18 rises and gallery clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.52, .82, -1], [0, 5, -14], 148, None),
        ('interior', [-.07, .09, -1], [13, 5, -10], 17, (2, -13.9)),
        ('section', [-1, 0, 0], [13, 6.8, -12.5], 24, (0, 13)),
        ('passage', [-.12, .17, -1], [9, 4, -17], 19, (2, -17.65)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'garrison-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ST MAURICE  |  SOLDIERS GALLERY    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'garrison.png')


if __name__ == '__main__':
    main()
