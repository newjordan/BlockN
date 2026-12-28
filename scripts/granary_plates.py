"""OPENBLAS_NUM_THREADS=1 python -m scripts.granary_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'granary.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'harbour': True, 'granary': True})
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
    from core.architecture.granary import faults as store_faults
    assert not list(store_faults(c, boxes))
    print(path, len(boxes), 'members', len(tri), 'faces; transverse aisle and choir windows, boat gate, stairs and weighing galleries, five grain drops clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.66,-1], [5,10,-19], 100, None),
        ('interior', [-1,.4,-.46], [17,8,-41], 31, (0,12.2)),
        ('section', [0,0,-1], [17,8,-42], 29, (2,-41.62)),
        ('balance', [-1,.42,-.55], [17,12,-41], 19, (0,14)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'granary-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   SITOS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'granary.png')


if __name__ == '__main__':
    main()
