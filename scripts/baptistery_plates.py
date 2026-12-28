"""OPENBLAS_NUM_THREADS=1 python -m scripts.baptistery_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'baptistery.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'baptistery': True})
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
    from core.architecture.baptistery import faults
    assert not list(faults(c, boxes))
    print(path, len(boxes), 'members', len(tri), 'faces; transverse aisle and choir windows, font and walk clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.52,-.82], [0,12,-12], 84, None),
        ('interior', [.45,.42,-1], [0,9,-42], 36, (2,-45)),
        ('section', [-1,0,0], [0,15,-15], 77, (0,.01)),
        ('font', [-1,.68,-.45], [0,1,-42.62], 15, (0,-.001)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'baptistery-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PHOTISTERION    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'baptistery.png')


if __name__ == '__main__':
    main()
