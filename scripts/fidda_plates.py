"""OPENBLAS_NUM_THREADS=1 python -m scripts.fidda_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.fidda import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'fidda.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"fidda": True})
    if '--reload' not in sys.argv:
        result = build(request)
        assert result.quality.status == 'pass', [str(c)[:500] for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    m = Mosque(request)
    m.plan()
    m.y_f += RISE
    errors = list(faults(m, boxes))
    assert not errors, errors
    Z = origin(m)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(lanes())), 'routes clear')
    x,y,v = boxes.mean(1).repeat(counts,axis=0).T
    centers = x,y,v
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.9,1], [31,5,Z+29], 183, None),
        ('bridge', [1,.38,.46], [X+14,5,Z+56], 78, None),
        ('interior', [.23,.32,-1], [X+14,10,Z+56], 39, (2,Z+55)),
        ('section', [-1,.08,.03], [X+14,5,Z+54], 91, (0,X+13.9)),
        ('launders', [-.9,.95,.36], [X+1,0,Z+40], 48, None),
        ('star', [0,-1,.01], [X+14,15,Z+56], 30, None),
        ('crusher', [-.36,.4,-1], [X+7,4,Z+17], 27, (2,Z+16)),
        ('balances', [.42,.62,-1], [X+14,2,Z+56], 16, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X+2.6)&(v>Z+24)
            if name=='bridge':
                keep |= (x>X+2.6)&(v>Z+21.5)&(v<=Z+24)&(y<m.y_f+1.36)
            if name=='section':
                keep = (x>X+2.6)&(v>Z+10)
            if name=='launders':
                keep = (x>X-3)&(x<X+3)&(v>Z+23.99)&(v<Z+61)
            if name=='crusher':
                keep = (x>X-2)&(v>Z+11)&(v<Z+22)&(y<m.y_f+6.3)&(y>m.y_f+.5)
            if name=='balances':
                keep &= (y<m.y_f+4)&(y>m.y_f+.5)&(abs(x-X-14)<5.7)&(abs(v-Z-56)<5)
            if name=='star':
                keep &= (y>m.y_f+13.75)&((x-X-14)**2+(v-Z-56)**2<81)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'fidda-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   FIDDA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'fidda.png')


if __name__ == '__main__':
    main()
