"""OPENBLAS_NUM_THREADS=1 python -m scripts.xativa_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.xativa import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'xativa.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"xativa": True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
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
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(lanes())), 'routes clear')
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.85,-1.3], [46,5,Z+8], 191, None),
        ('citadel', [.45,.82,-1], [X+39,3,Z+24], 104, None),
        ('interior', [-1,.16,.32], [X+69,6,Z+24], 29, (0,X+68)),
        ('section', [.01,.04,-1], [X+56,3,Z+24], 54, (2,Z+24)),
        ('drive', [-1,.47,.73], [X+6,2,Z+28], 22, None),
        ('bridge', [.25,.25,-1], [X+45,0,Z+24], 33, None),
        ('vents', [.21,1,.3], [X+69,10,Z+24], 26, None),
        ('folios', [.46,.68,-1], [X+69,2,Z+24], 19, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-5.1) & (v>Z+5)
            if name in ('interior','vents','folios'):
                keep &= (x>X+57)
            if name == 'folios':
                keep &= (y<RISE+5.3) & ((x-X-69)**2+(v-Z-24)**2<64)
            if name in ('bridge','section'):
                keep &= (x>X+31)
            if name == 'drive':
                keep &= (x<X+15.8) & (x>X-2.5) & (v>Z+23) & (y<RISE+4.4) & (y>RISE-.6) & (v<Z+31.5)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'xativa-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   XATIVA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'xativa.png')


if __name__ == '__main__':
    main()
