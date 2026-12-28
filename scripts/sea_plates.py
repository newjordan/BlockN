"""OPENBLAS_NUM_THREADS=1 python -m scripts.sea_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.cliff_abbey import Abbey, PRODUCT, clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'sea.glb'
    expected = None
    request = BuildRequest(product=PRODUCT, detail='concept')
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [(c.code,c.message) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(Abbey(request), boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; 224 rises, almonry, cloister circuit, nave and five cellars clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.64,-1.25], [-7,16,1], 109, None),
        ('interior', [.09,.08,-1], [-23,23,10], 23, (2,6)),
        ('section', [0,.04,-1], [-9,21,8], 65, (2,7)),
        ('almonry', [.08,.06,-1], [-25.5,16,4], 14, (2,3.1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'sea-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'SAINT ORME   /   SEA CLOISTER    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'sea.png')


if __name__ == '__main__':
    main()
