"""OPENBLAS_NUM_THREADS=1 python -m scripts.zayt_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.zayt import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'zayt.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"zayt": True})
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
        ('exterior', [1,.87,.6], [28,5,Z+17], 157, None),
        ('port', [.38,.75,1], [X+22,5,Z+27], 78, None),
        ('interior', [-1,.22,.28], [X+33,10,Z+24], 36, (0,X+33)),
        ('section', [1,.08,.01], [X+12,5,Z+25], 47, (0,X+10)),
        ('mill', [.18,.17,-1], [X+12,5,Z+14], 24, None),
        ('ferry', [.65,.64,1], [X+33,4,Z+45], 30, None),
        ('cascade', [-1,.7,-.45], [X,2,Z+23], 43, None),
        ('runners', [.5,.68,-1], [X+9,1,Z+13], 8, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X-5.1) & (v>Z+3)
            if name == 'interior':
                keep &= (x>X+21) & (v<Z+36)
            if name in ('section','mill','runners'):
                keep &= (x<X+19) & (x>X+5) & (v>Z+9)
            if name == 'runners':
                keep &= (y<m.y_f+3) & (v<Z+16) & (x<X+12)
            if name == 'cascade':
                keep &= (x<X+5)
            if name == 'ferry':
                keep &= (x>X+24) & (v>Z+36)
            keep &= (abs(x-center[0])<span) & (abs(v-center[2])<span)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'zayt-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   ZAYT    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'zayt.png')


if __name__ == '__main__':
    main()
