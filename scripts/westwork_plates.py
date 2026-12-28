"""OPENBLAS_NUM_THREADS=1 python -m scripts.westwork_plates [--reload]"""
from core.architecture.westwork import Bounds, faults, intact
from core.architecture.cathedral import Cathedral, BuildRequest
from pathlib import Path
import sys

from core.architecture.compiler import compile_document
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'westwork.glb'
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept',
                               parameters={'westwork':True,'openwork':True}))
    expected = None
    if '--reload' not in sys.argv:
        doc = c.compose()
        assert intact(doc.placements)
        expected = len(doc.placements)
        export_mesh_artifact(compile_document(doc).scene, path)
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    assert not list(faults(bounds,c.front))
    print(path, len(boxes), 'members', len(tri), 'faces; paired portals, 48 rises and organ tribunes clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.52, .26, -1], [0, 23, -4], 89, None),
        ('interior', [0, .05, 1], [0, 4.4, -23], 15, (2, -27)),
        ('section', [-1, 0, 0], [0, 5, -22], 17, (0, 0)),
        ('kings', [-.23, .15, 1], [0, 6, -21], 9, None),
    ]):
        mask = tri[:,:,2].max(axis=1) < -17 if name in ('interior','kings') else slice(None)
        im = view(tri[mask], rgb[mask], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'westwork-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC  |  WEST CHOIR    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'westwork.png')


if __name__ == '__main__':
    main()
