"""OPENBLAS_NUM_THREADS=1 python -m scripts.neorion_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.byzantine import Church, choir_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'neorion.glb'
    expected = None
    request = BuildRequest(product='byzantine-church', variant='five-dome', detail='concept',
                           width=26, height=35, depth=40, bays=16, parameters={"triconch": True, 'harbour': True, 'neorion': True})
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
    from core.architecture.neorion import faults as yard_faults, graded
    assert not list(yard_faults(c, boxes))
    assert graded(c,tri)
    print(path, len(boxes), 'members', len(tri), 'faces; transverse aisle and choir windows, boat gate, stairs, slips, catwalks and winch circuit clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.74,.62,-1], [-10,11,-24], 113, None),
        ('slips', [.26,.29,-1], [-27,8,-59], 47, None),
        ('interior', [.09,.08,-1], [-28,7,-53], 30, (2,-60)),
        ('section', [-1,0,0], [-34,9,-46], 59, (0,-34.1)),
        ('capstan', [.32,.4,-1], [-28,8,-22], 17, (2,-23)),
        ('drum', [-1,.16,-.3], [-28,12,-23], 31, (0,-28.2)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'neorion-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'BYZANTINE   /   NEORION    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'neorion.png')


if __name__ == '__main__':
    main()
