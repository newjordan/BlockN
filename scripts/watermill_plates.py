"""OPENBLAS_NUM_THREADS=1 python -m scripts.watermill_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.citadel_bridge import Bridge, PRODUCT, clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'watermill.glb'
    expected = None
    request = BuildRequest(product=PRODUCT, variant="watermill", detail='concept')
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(Bridge(request), boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; road, leats, stairs, cascades, gallery and tailraces clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.46,.65], [0,16,24], 166, None),
        ('interior', [-.19,.12,-1], [0,14,102], 26, (2,100)),
        ('section', [-1,.09,.04], [4.5,18,91], 51, (0,4.5)),
        ('cascade', [-.85,.89,.65], [0,22,92], 37, None),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'watermill-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'THE CATARACTS   /   TWIN MILLS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'watermill.png')


if __name__ == '__main__':
    main()
