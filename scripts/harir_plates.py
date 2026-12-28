"""OPENBLAS_NUM_THREADS=1 python -m scripts.harir_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.harir import RISE, X, faults, origin
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'harir.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"harir": True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    errors = list(faults(m, boxes))
    assert not errors, errors
    Z = origin(m)
    print(path, len(boxes), 'members', len(tri), 'faces; flushing cascade, three vat circuits, lofts and both stairs clear')
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.85,-.72], [22,6,Z+11], 149, None),
        ('court', [-1,.86,-.42], [X+12,3,Z+25], 67, None),
        ('interior', [-1,.14,.18], [X+11,6.3,Z+26], 24, (0,X+11)),
        ('section', [-1,.08,0], [X+11,3,Z+26], 43, (0,X+11)),
        ('cascade', [-1,.8,-.55], [X,2,Z+22], 39, None),
        ('terrace', [1,.46,-.65], [X+24,3,Z+26], 49, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-5.1) & (v>Z+5)
            if name in ('interior','section'):
                keep &= (x<X+18) & (v>Z+8)
            if name == 'interior':
                keep &= (v>Z+20) & (v<Z+32)
            if name == 'cascade':
                keep &= (x<X+5) & (v<Z+39)
            if name == 'terrace':
                keep &= x>X+18
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'harir-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   HARIR    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'harir.png')


if __name__ == '__main__':
    main()
