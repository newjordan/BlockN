"""OPENBLAS_NUM_THREADS=1 python -m scripts.aljibe_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.aljibe import RISE, X, faults, origin
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'aljibe.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"aljibe": True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; feeder, filters, shaft, stair and cistern aisles clear')
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.82,-.66], [19,3,Z+18], 148, None),
        ('ramparts', [1,.8,1], [X,0,Z+22], 61, None),
        ('interior', [.24,-.09,-1], [X-1,-3,Z+22], 20, (2,Z+17)),
        ('section', [-1,.15,.06], [X,0,Z+20], 44, (0,X)),
        ('filters', [1,1,.55], [X,3,Z+20], 32, None),
        ('descent', [-1,1,.36], [X-11,-2,Z+21], 33, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-16) & (tri[:,:,2].min(1)>Z+2.9999) & (v>Z+3.01) & (y<RISE+6.6) & ((v>Z+10) | (x<X+2.1)) & (x<X+15.9)
            if name == 'interior':
                keep &= (y<RISE+.2) & (v<Z+31)
            if name == 'descent':
                keep &= (x<X-5) & (x>X-14.5)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'aljibe-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   ALJIBE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'aljibe.png')


if __name__ == '__main__':
    main()
