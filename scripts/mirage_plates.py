"""OPENBLAS_NUM_THREADS=1 python -m scripts.mirage_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.mirage import RISE, X, C, faults, origin
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'mirage.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"mirage": True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; garden stairs, two lily beds, nineteen falls, mirror and pavilions clear')
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.84,-.69], [26,3,Z+30], 152, None),
        ('court', [1,1,.35], [C-3,3,Z+45], 98, None),
        ('interior', [-.35,-.26,-1], [C,7,Z+70], 24, (2,Z+65)),
        ('section', [-1,.15,.1], [C,4,Z+45], 82, (0,C)),
        ('gardens', [-1,1,-.34], [X+3,3,Z+30], 52, (0,X-5)),
        ('chadar', [.75,.64,-1], [X+6,3,Z+44], 24, (2,Z+37)),
    ]):
        tri, rgb = original
        if name != 'exterior':
            keep = (tri[:,:,0].mean(1)>X-5.01) & (tri[:,:,2].mean(1)>Z+5.01)
            if name == 'interior':
                keep &= tri[:,:,2].mean(1)<Z+78
            if name in ('gardens','chadar'):
                keep &= (tri[:,:,0].mean(1)<X+10 if name == 'gardens' else tri[:,:,0].mean(1)<X+12)
                keep &= tri[:,:,1].mean(1)>RISE+.11
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'mirage-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   MIRAGE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'mirage.png')


if __name__ == '__main__':
    main()
