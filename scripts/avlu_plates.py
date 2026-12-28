"""OPENBLAS_NUM_THREADS=1 python -m scripts.avlu_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.ottoman import Mosque, avlu_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'avlu.glb'
    expected = None
    request = BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                           width=42, height=60, depth=72, bays=20)
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Mosque(request)
    c.plan()
    assert avlu_clear(c, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; gate, fountain bypasses, vaulted galleries and prayer entrance clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.82,.81,-1], [0,21,0], 120, None),
        ('interior', [.28,.10,-1], [0,17,18], 59, (2,16)),
        ('section', [-1,0,0], [0,30,0], 97, (0,0)),
        ('revak', [-.35,.18,-1], [11,3,-20], 15, (2,-24)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'avlu-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'OTTOMAN   /   IMPERIAL AVLU    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'avlu.png')


if __name__ == '__main__':
    main()
