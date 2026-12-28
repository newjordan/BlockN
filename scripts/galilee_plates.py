"""OPENBLAS_NUM_THREADS=1 python -m scripts.galilee_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.galilee import faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'galilee.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', parameters={'galilee':True,'chapels':True}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    errors = list(faults(boxes))
    assert not errors, errors[:8]
    print(path, len(boxes), 'members', len(tri), 'faces; procession, chapels, twin stairs and organ loft clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.72, .48, -1], [0, 17, -8], 104, None),
        ('interior', [.15, .08, 1], [0, 10, -46], 27, (2,43)),
        ('section', [-1, 0, 0], [0, 9, -39], 32, (0,4.5)),
        ('chapel', [-1, .22, -.28], [9, 4, -35], 17, (0,8)),
    ]):
        scene = tri * [1,1,-1] if name == 'interior' else tri
        if name == 'interior':
            center[2] *= -1
            eye[2] *= -1
        im = view(scene, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'galilee-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'GOTHIC CATHEDRAL   /   MISERERE GALILEE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'galilee.png')


if __name__ == '__main__':
    main()
