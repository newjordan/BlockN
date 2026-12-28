"""OPENBLAS_NUM_THREADS=1 python -m scripts.azud_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.azud import RISE, X, faults, origin
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'azud.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"azud": True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; three courts, six benches, scour channels and stair loggias clear')
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.82,-.66], [19,3,Z+18], 148, None),
        ('court', [1,1.35,.55], [X,3,Z+29], 83, None),
        ('interior', [.3,-.13,-1], [X-7,6,Z+30], 19, (2,Z+26)),
        ('section', [-1,.22,.06], [X,3,Z+28], 59, (0,X)),
        ('scour', [-1,.1,.12], [X+10,3.6,Z+30], 12, (0,X+10)),
        ('loggia', [-1,.36,-.4], [X-6,4,Z+30], 57, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-12.1) & (v>Z+6.99)
            if name == 'interior':
                keep &= (x<X-4) & (v<Z+35)
            if name == 'scour':
                keep &= (v<Z+35) & (x>X-4)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'azud-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   AZUD    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'azud.png')


if __name__ == '__main__':
    main()
