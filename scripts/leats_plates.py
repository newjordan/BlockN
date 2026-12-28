"""OPENBLAS_NUM_THREADS=1 python -m scripts.leats_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.citadel_bridge import Bridge, PRODUCT, clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'leats.glb'
    expected = None
    request = BuildRequest(product=PRODUCT, detail='concept')
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    assert clear(Bridge(request), boxes)
    print(path, len(boxes), 'members', len(tri), 'faces; roadway and both leats clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.42,-.69], [0,16,0], 118, None),
        ('interior', [.12,.08,-1], [0,19,-36], 13, (2,-47)),
        ('section', [0,0,-1], [0,18,-36], 56, (2,-36)),
        ('leats', [.58,.86,-1], [0,25,-36], 31, (2,-50)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'leats-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'TWIN LEATS   /   BRIDGE CITADEL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'leats.png')


if __name__ == '__main__':
    main()
