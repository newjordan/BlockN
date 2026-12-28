"""OPENBLAS_NUM_THREADS=1 python -m scripts.reliquary_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from scripts.chevet_plates import passage
from core.architecture.crypt import accessible, DATUM
from core.architecture.reliquary import procession
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'reliquary.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', parameters={'chapels':True,"crypt":True,"reliquary":True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    boxes[:,:,1] -= DATUM
    tri[:,:,1] -= DATUM
    assert passage(boxes) and procession(Cathedral(request),boxes) and accessible(Cathedral(request),boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; ambulatory and stair flights clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.52, .39, 1], [0, 23, 1], 108, None),
        ('interior', [.12, -.11, -1], [0, -2, 25], 8, (2, 22.3)),
        ('section', [-1, 0, 0], [0, 2, 17], 26, (0, 0)),
        ('descent', [-1, .16, .17], [8.1, -1.4, 12.6], 12, (0, 8.1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'reliquary-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'HIGH GOTHIC   /   SEVEN SHRINES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'reliquary.png')


if __name__ == '__main__':
    main()
