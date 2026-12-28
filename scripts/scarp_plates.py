"""OPENBLAS_NUM_THREADS=1 python -m scripts.scarp_plates [--reload]"""
from core.architecture.scarp import faults
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'scarp.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, winch floors, ditch and both lifting slots clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.52, .66, -1], [0, 5, -21], 139, None),
        ('interior', [-.18, .16, -1], [6.4, 3.5, -44], 13, (2, -44.99)),
        ('section', [0, 0, -1], [0, 3, -44], 28, (2, -44.7)),
        ('tackle', [-.3, .45, -1], [0, 2, -45], 21, (2, -48.1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'scarp-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'THE SCARP  |  TWIN WINCH HOUSES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'scarp.png')


if __name__ == '__main__':
    main()
