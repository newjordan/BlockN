"""OPENBLAS_NUM_THREADS=1 python -m scripts.harbour_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'harbour.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'harbour': True})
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
    from core.architecture.harbour import faults
    assert not list(faults(c, boxes))
    print(path, len(boxes), 'members', len(tri), 'faces; transverse aisle and choir windows, boat gate, stairs and galleries clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.65,.55,-1], [0,11,-19], 96, None),
        ('interior', [.36,.56,-1], [0,5,-49], 35, (2,-56)),
        ('section', [-1,0,0], [0,15,-20], 86, (0,.01)),
        ('landing', [-1,.85,-.45], [3,3,-30], 23, (0,-2.1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'harbour-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   GOLDEN CHAIN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'harbour.png')


if __name__ == '__main__':
    main()
