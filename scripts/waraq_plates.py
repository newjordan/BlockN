"""OPENBLAS_NUM_THREADS=1 python -m scripts.waraq_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.waraq import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'waraq.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"waraq": True})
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
    sheet = Image.new('RGB', (1800, 1890), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [1,.85,-.72], [22,6,Z+11], 149, None),
        ('court', [-1,.83,-.45], [X+14,4,Z+23], 65, None),
        ('interior', [-1,.13,.36], [X+24,5,Z+15], 21, (0,X+24)),
        ('section', [-1,.09,0], [X+24,3,Z+24], 39, (0,X+24)),
        ('drive', [-1,.47,.73], [X+6,2,Z+28], 22, None),
        ('gallery', [.26,.13,-1], [X+8,4,Z+28], 20, (2,Z+27.8)),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = tri.mean(1).T
            keep = (x>X-5.1) & (v>Z+5)
            if name in ('interior','section'):
                keep &= (x<X+31.5) & (v>Z+7) & (v<Z+41)
            if name == 'interior':
                keep &= v<Z+22
            if name in ('drive','gallery'):
                keep &= (x<X+15.8) & (x>X-2.5) & (v>Z+23) & (v<Z+32.5)
            if name == 'drive':
                keep &= (y<RISE+4.4) & (y>RISE-.6) & (v<Z+31.5)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += RISE
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'waraq-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   WARAQ    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'waraq.png')


if __name__ == '__main__':
    main()
