"""OPENBLAS_NUM_THREADS=1 python -m scripts.tribune_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'tribune.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'tribune': True})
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
    from core.architecture.tribune import faults, graded
    assert graded(c, tri)
    assert not list(faults(c, boxes))
    print(path, len(boxes), 'members', len(tri), 'faces; transverse aisle and choir windows, ramp, loge and oratory clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.62,-.66], [-2,11,-21], 99, None),
        ('interior', [-.4,.43,-1], [0,12,-56], 31, (2,-58)),
        ('section', [-1,0,0], [0,15,-22], 92, (0,.01)),
        ('ascent', [-1,.12,.15], [-11,5,-37], 34, (0,-12)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'tribune-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   PORPHYRA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'tribune.png')


if __name__ == '__main__':
    main()
