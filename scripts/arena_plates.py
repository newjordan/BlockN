"""OPENBLAS_NUM_THREADS=1 python -m scripts.arena_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.flavian import Arena, PRODUCT, passages
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'arena.glb'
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
    assert passages(Arena(request), tri)
    print(path, len(boxes), 'members', len(tri), 'faces; 24 radial entrances clear')
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.42,-.69], [0,5,0], 110, None),
        ('interior', [.32,.31,-1], [0,4,20], 65, (2,0)),
        ('section', [0,.06,-1], [29,5,0], 34, (2,0)),
        ('vaults', [.02,.03,-1], [0,2,26], 14, (2,20)),
    ]):
        # A thin radial slice prevents the far pier wall filling the barrel void.
        keep = (tri[:,:,2].min(1) < .45) if name == "section" else slice(None)
        im = view(tri[keep], rgb[keep], eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'arena-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'FLAVIAN CAVEA   /   RADIAL VAULTS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'arena.png')


if __name__ == '__main__':
    main()
