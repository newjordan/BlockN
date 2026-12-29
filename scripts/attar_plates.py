"""OPENBLAS_NUM_THREADS=1 python -m scripts.attar_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.attar import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'attar.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"attar": True})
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
    x,y,v = tri.mean(1).T
    centers = x,y,v
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.96,.68], [50,6,Z+16], 175, None),
        ('exchange', [.5,.76,1], [X+60,9,Z+24], 64, None),
        ('interior', [-1,.25,.3], [X+60,11,Z+24], 37, (0,X+60)),
        ('section', [.04,.1,1], [X+43,6,Z+24], 94, (2,Z+24)),
        ('stills', [.6,.6,1], [X+33,2,Z+24], 44, None),
        ('star', [0,-1,.01], [X+60,10,Z+24], 43, None),
        ('lock', [.3,.76,-1], [X+60,-2,Z+15], 27, None),
        ('gardens', [.5,.84,1], [X+6,3,Z+23], 44, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X+47.6) & (x<X+74)
            if name=='section':
                keep = x>X+9
            if name=='gardens':
                keep = (x>X-4)&(x<X+18)&(v>Z+4)&(y<m.y_f+5.9)
            if name=='stills':
                keep = (x>X+18.5)&(x<X+47.5)&(y>m.y_f-.01)&(y<m.y_f+5.9)
            if name=='lock':
                keep &= (y<m.y_f+1)&(v<Z+25)&(x<X+66)&(x>X+54)
            if name=='star':
                keep &= (y>m.y_f+9.94)&((x-X-60)**2+(v-Z-24)**2<121)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'attar-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   ATTAR    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'attar.png')


if __name__ == '__main__':
    main()
