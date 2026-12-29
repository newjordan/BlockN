"""OPENBLAS_NUM_THREADS=1 python -m scripts.rukham_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.rukham import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'rukham.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"rukham": True})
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
        ('exterior', [1,.85,-.72], [22,6,Z+11], 149, None),
        ('cascade', [1,.86,.35], [X+14,0,Z+26], 82, None),
        ('interior', [-1,.07,.16], [X+28,2,Z+36], 33, (0,X+28)),
        ('section', [-1,.14,.08], [X,0,Z+25], 51, (0,X)),
        ('drive', [-.7,.6,.65], [X+3,1.4,Z+14], 22, None),
        ('oculus', [.02,-1,.06], [X+28,6,Z+36], 35, None),
        ('gang', [.5,.74,-.68], [X+4,-2,Z+26], 20, None),
        ('stairs', [1,.46,-.22], [X+8,-2,Z+26], 56, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-5.1) & (v>Z+5)
            if name in ('interior','oculus'):
                keep &= (x>X+16.8) & (x<X+39.2) & (v>Z+25) & (v<Z+47)
            if name == 'oculus':
                keep &= y>RISE+3.54
            if name in ('drive','gang'):
                a = 12 if name=='gang' else 0
                keep &= (x>X-2) & (x<X+9) & (v>Z+8+a) & (v<Z+21+a) & (y>RISE-.5-a*3.2/12)
            if name == 'stairs':
                keep &= x<X+13.9
            if name == 'section':
                keep &= x<X+9
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'rukham-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   RUKHAM    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'rukham.png')


if __name__ == '__main__':
    main()
