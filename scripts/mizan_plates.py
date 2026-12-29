"""OPENBLAS_NUM_THREADS=1 python -m scripts.mizan_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.mizan import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'mizan.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"mizan": 4})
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
        ('exterior', [1,.96,.68], [44,6,Z+9], 165, None),
        ('keep', [.5,.64,1], [X+51,13,Z+26], 62, None),
        ('interior', [.24,.22,-1], [X+52,14,Z+26], 38, (2,Z+25)),
        ('section', [.04,.1,-1], [X+34,9,Z+26], 79, (2,Z+25.4)),
        ('gallery', [.4,.56,-1], [X+24,10,Z+26], 41, (2,Z+23)),
        ('star', [0,-1,.01], [X+52,19,Z+26], 38, None),
        ('clock', [.18,.18,1], [X+52,11,Z+26], 17, None),
        ('meridian', [.68,.75,-1], [X+5,5,Z+17], 39, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = x>X+39.9
            if name=='section':
                keep = x>X+2
            if name=='meridian':
                keep = (x>X-4)&(x<X+14)&(v>Z+4)
            if name=='gallery':
                keep = (x>X+7)&(x<X+41)&(y>m.y_f+4)
            if name=='clock':
                keep &= (v<Z+29)&(v>Z+20)&(y<m.y_f+17)&(abs(x-X-52)<7)
            if name=='star':
                keep &= (y>m.y_f+18.94)&((x-X-52)**2+(v-Z-26)**2<121)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'mizan-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   MIZAN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'mizan.png')


if __name__ == '__main__':
    main()
