"""OPENBLAS_NUM_THREADS=1 python -m scripts.indigo_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.dyeworks import RISE, X, faults, origin
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'indigo.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"dyeworks": True})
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
    print(path, len(boxes), 'members', len(tri), 'faces; inlet, four tanks, overflow steps and both drying aisles clear')
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 1260), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.86,.78,-1], [18,5,-12], 118, None),
        ('interior', [-.53,.10,-1], [48,5.3,Z+17], 23, (2,Z+10)),
        ('section', [-1,.13,-.14], [X,1,Z+20], 49, (0,X)),
        ('cascade', [-.96,.83,.43], [44,3,Z+24], 46, (0,32)),
    ]):
        tri, rgb = original
        if name != 'exterior':
            keep = (tri[:,:,0].mean(1)>31.99)
            if name == 'interior':
                keep &= (tri[:,:,0].mean(1)>42) & (tri[:,:,2].mean(1)<Z+25)
            if name == 'section':
                keep &= (tri[:,:,0].mean(1)<42) & (tri[:,:,2].mean(1)>Z+1)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'indigo-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   INDIGO    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'indigo.png')


if __name__ == '__main__':
    main()
