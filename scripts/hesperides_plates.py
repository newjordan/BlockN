"""OPENBLAS_NUM_THREADS=1 python -m scripts.hesperides_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.hesperides import clear, Bounds
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'hesperides.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[1]>32 and hi[2]>16]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; Venus link, stairs, promenade and four flues clear')
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-.64,.46,1], [15,34,0], 200, None),
        ('terrace', [.52,.21,1], [-34,27,32], 77, None),
        ('interior', [-1,.18,-.26], [-31,40,32], 24, (0,-36)),
        ('section', [0,0,-1], [-34,34,32], 52, (2,29.6)),
        ('hearth', [1,.13,.5], [-16,32,32], 23, None),
        ('citrus', [-1,.17,-.24], [-34,36,36], 11, (0,-36)),
    ]):
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'hesperides-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   HESPERIDES    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'hesperides.png')


if __name__ == '__main__':
    main()
