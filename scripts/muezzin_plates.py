"""OPENBLAS_NUM_THREADS=1 python -m scripts.muezzin_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.ottoman import Mosque, avlu_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'muezzin.glb'
    expected = None
    request = BuildRequest(product='ottoman-mosque', variant='imperial', detail='concept',
                           width=42, height=60, depth=72, bays=20, parameters={"muezzin":True})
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
    from core.architecture.muezzin import clear
    assert clear(c, boxes)
    assert avlu_clear(c, boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; twin stairs, four balconies, fountain bypasses, vaulted galleries and prayer entrance clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.82,.81,-1], [0,21,0], 126, None),
        ('interior', [.25,.23,-1], [0,4,-16], 22, (2,-23)),
        ('section', [0,0,-1], [0,30,-32], 98, (2,-31.9)),
        ('gallery', [.34,.23,-1], [-16.9,24,-31.9], 14, (2,-31.9)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'muezzin-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'OTTOMAN   /   MUEZZIN WALK    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'muezzin.png')


if __name__ == '__main__':
    main()
