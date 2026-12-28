"""OPENBLAS_NUM_THREADS=1 python -m scripts.castellum_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.citadel_bridge import Bridge, PRODUCT, clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'castellum.glb'
    expected = None
    request = BuildRequest(product=PRODUCT, variant="castellum", detail='concept')
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(Bridge(request), boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; road, leats, stair and four outlets clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.45,.86], [0,17,12], 142, None),
        ('interior', [.15,.28,-1], [0,25,74], 27, (2,64)),
        ('section', [0,0,-1], [0,18,76], 60, (2,76)),
        ('settling', [-1,.58,.28], [4,23,74], 31, (0,4.1)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'castellum-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'CASTELLUM AQUAE   /   TWIN LEATS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'castellum.png')


if __name__ == '__main__':
    main()
