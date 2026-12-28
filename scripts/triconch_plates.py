"""OPENBLAS_NUM_THREADS=1 python -m scripts.triconch_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'triconch.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={'triconch': True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    c = Church(request)
    c.plan()
    assert choir_clear(c, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; transverse aisle and axial choir windows clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.48,1.18], [0,14,0], 65, None),
        ('interior', [.25,.04,-1], [1,11,2], 39, (2,-1)),
        ('section', [0,0,-1], [0,17,0], 56, (2,.8)),
        ('choir', [.83,.32,-1], [12,8,0], 25, (2,.8)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'triconch-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   FIVE-DOME TRICONCH    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'triconch.png')


if __name__ == '__main__':
    main()
