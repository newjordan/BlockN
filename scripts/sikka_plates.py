"""OPENBLAS_NUM_THREADS=1 python -m scripts.sikka_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.sikka import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'sikka.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"sikka": True})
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
        ('mint', [-1,.88,-.5], [X+17,6,Z+22], 72, None),
        ('interior', [-1,.06,.14], [X+27,10,Z+26], 37, (0,X+27)),
        ('section', [-1,.04,0], [X+27,7,Z+26], 43, (0,X+27)),
        ('drive', [-.58,.52,.9], [X+8,2,Z+13], 26, None),
        ('star', [.05,-1,.03], [X+27,13,Z+26], 33, None),
        ('treasury', [-1,.16,.18], [X+24,-3,Z+26], 26, (0,X+24)),
        ('descent', [-1,.26,.38], [X+13,-2,Z+26], 26, (0,X+13)),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-5.1) & (v>Z+5)
            if name in ('interior','section','star','treasury'):
                keep &= (x<X+38) & (v>Z+15) & (v<Z+37)
            if name == 'interior':
                keep &= y>RISE
            if name == 'star':
                keep &= (x>X+16) & (y>RISE+9.8)
            if name == 'drive':
                keep &= (y>RISE-.5) & (x>X-2) & (x<X+19) & (v<Z+18) & (v>Z+7)
            if name == 'treasury':
                keep &= y<RISE
            if name == 'descent':
                keep &= (x<X+22) & (v>Z+16) & (v<Z+36) & (y<RISE+.2)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'sikka-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   SIKKA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'sikka.png')


if __name__ == '__main__':
    main()
