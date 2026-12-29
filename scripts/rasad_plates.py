"""OPENBLAS_NUM_THREADS=1 python -m scripts.rasad_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.rasad import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'rasad.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"rasad": True})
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
        ('citadel', [1,.93,.58], [X+3,8,Z+23], 64, None),
        ('interior', [-1,.07,.16], [X+3,10,Z+23], 35, (0,X+2.95)),
        ('section', [-1,.06,.02], [X+3,10,Z+23], 40, (0,X+3)),
        ('drive', [-.6,.84,-.52], [X+2,4,Z+20], 18, None),
        ('meridian', [.14,1,.06], [X+3,12,Z+23], 38, None),
        ('sphere', [.4,.22,-.68], [X+3,10.5,Z+23], 15, None),
        ('quadrants', [1,.28,-.42], [X+16,3,Z+23], 24, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            r = ((x-X-3)**2+(v-Z-23)**2)**.5
            keep = (x>X-14.1) & (v>Z+5.4)
            if name == 'interior':
                keep &= r<11
            if name == 'meridian':
                keep &= r<11.2
            if name == 'drive':
                keep &= (r<9) & (y<RISE+6.3)
            if name == 'sphere':
                keep &= (r<5) & (y>RISE+5.6)
            if name == 'quadrants':
                keep &= (x<X+18.8) & (x>X+5) & (v>Z+11) & (v<Z+35)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'rasad-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   RASAD    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'rasad.png')


if __name__ == '__main__':
    main()
