"""OPENBLAS_NUM_THREADS=1 python -m scripts.water_palace_plates [--reload]"""
from core.architecture.water_palace import Bounds, faults, intact, build_document

from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'water_palace.glb'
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
    print(path, len(boxes), 'members', len(tri), 'faces; rills, cross passage, 60 rises and mirador clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.54, .74, -1], [0, 4, 0], 52, None),
        ('interior', [-.16, .06, -1], [0, 2.4, 11], 14, (2, 7.45)),
        ('section', [-1, 0, 0], [0, 6, 0], 36, (0, 0)),
        ('mirador', [.39, .26, -1], [0, 9, 10], 21, None),
    ]):
        mask = slice(None)
        if name == 'mirador':
            mask = tri[:,:,2].min(axis=1) >= 0
        im = view(tri[mask], rgb[mask], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'water_palace-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'AL-ANDALUS  |  TWO RILLS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'water_palace.png')


if __name__ == '__main__':
    main()
