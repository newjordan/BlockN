"""OPENBLAS_NUM_THREADS=1 python -m scripts.donjon_plates [--reload]"""
from core.architecture.donjon import broken
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from core.architecture.concentric_castle import Bounds, approach, build_document, patrols
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'donjon.glb'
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
    assert not list(broken(bounds))
    print(path, len(boxes), 'members', len(tri), 'faces; both patrols, 220 rises, hall and chimney clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.52, .66, -1], [0, 9, -5], 122, None),
        ('interior', [-.18, .16, -1], [0, 16, 14], 20, (2, 9)),
        ('section', [0, 0, -1], [0, 13, 7], 60, (2, 6)),
        ('stairs', [-1, .08, .15], [8, 12, 7], 42, (0, 8)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'donjon-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'TWIN STAIR DONJON    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'donjon.png')


if __name__ == '__main__':
    main()
