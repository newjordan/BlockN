"""OPENBLAS_NUM_THREADS=1 python -m scripts.qalam_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.qalam import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'qalam.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"qalam": True})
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
        ('exterior', [1,.92,1], [29,4,Z+23], 159, None),
        ('keep', [-.74,.51,1], [X+9,5,Z+58], 59, None),
        ('interior', [.14,.31,-1], [X+9,6,Z+58], 42, (2,Z+57)),
        ('section', [-1,.1,.04], [X+7,5,Z+39], 82, (0,X+8)),
        ('cascade', [-1,.74,.36], [X+7,2,Z+26], 51, None),
        ('star', [0,-1,.01], [X+9,11,Z+58], 30, None),
        ('mill', [-.36,.4,-1], [X+7,4,Z+18], 27, (2,Z+17)),
        ('folios', [.26,.9,-1], [X+9,.5,Z+58], 18, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X-5)&(v>Z+45.99)
            if name=='section':
                keep = (x>X-5)&(v>Z+3)
            if name=='cascade':
                keep = (x>X-5)&(v>Z+5)&(v<Z+46)
            if name=='mill':
                keep = (x>X-2)&(v>Z+12)&(v<Z+23)&(y<m.y_f+6.3)&(y>m.y_f+.5)
            if name=='folios':
                keep &= (y<m.y_f+2)&(y>m.y_f-.6)&(abs(x-X-9)<6)&(abs(v-Z-58)<5)
            if name=='star':
                keep &= (y>m.y_f+9.99)&((x-X-9)**2+(v-Z-58)**2<81)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'qalam-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   QALAM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'qalam.png')


if __name__ == '__main__':
    main()
