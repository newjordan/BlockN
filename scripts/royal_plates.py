"""OPENBLAS_NUM_THREADS=1 python -m scripts.royal_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cathedral import Cathedral
from core.architecture.royal_portal import clear_doors
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'royal.glb'
    expected = None
    request = BuildRequest(product='gothic-cathedral', detail='concept', variant='rayonnant', parameters={'openwork':True,'royal_portal':True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear_doors(Cathedral(request), boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; both doors clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.63, .32, -1], [0, 23, 0], 103, None),
        ('interior', [.08, -.17, -1], [0, 11, 0], 29, (2, -13)),
        ('section', [0, 0, -1], [0, 5, -27], 16, (2, -27.2)),
        ('kings', [.18, .06, -1], [0, 22.6, -27], 12, None),
        ("portal", [.16, .08, -1], [0, 5.8, -27], 18, None),
        ("tympanum", [0, 0, -1], [0, 6.8, -27], 9, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'royal-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'RAYONNANT   /   ROYAL PORTAL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'royal.png')


if __name__ == '__main__':
    main()
