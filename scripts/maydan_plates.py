"""OPENBLAS_NUM_THREADS=1 python -m scripts.maydan_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque
from core.architecture.maydan import RISE, X, faults, origin, lanes
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'maydan.glb'
    expected = None
    request = BuildRequest(product="andalusi-mosque", variant="maqsura", detail="concept", parameters={"maydan": True})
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
    # Section ink for the water surfaces, independent of the export palette.
    wet = (((x-X-52)/1.3)**2+(v-Z-10)**2<100) | ((abs(v-Z-10)<.4)&(x>X+.6)&(x<X+39))
    rgb[wet & (abs(y-m.y_f-.32)<.001)] = [32,158,164]
    centers = x,y,v
    original = tri, rgb
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [.5,.95,-1], [59,4,Z+10], 190, None),
        ('cavea', [.3,1.6,.55], [X+52,4,Z+10], 105, None),
        ('interior', [-1,.26,.36], [X+94,15,Z+10], 19, (0,X+93)),
        ('section', [.01,.05,-1], [X+52,6,Z+10], 98, (2,Z+10)),
        ('sluice', [.6,.56,-1], [X+4,3,Z+10], 19, None),
        ('gate', [1,.22,.4], [X+94,9,Z+10], 37, None),
        ('passage', [.16,.14,1], [X+52,4,Z+36], 19, None),
        ('stairs', [-.65,.56,1], [X+52,5,Z+46], 40, None),
    ]):
        tri, rgb = original
        if name != 'exterior':
            x,y,v = centers
            keep = (x>X-5.1)
            if name == 'interior':
                keep &= (x>X+89.6)
            if name == 'sluice':
                keep &= (x<X+14) & (v>Z+3)
            if name == 'passage':
                keep &= (v>Z+28) & (v<Z+38.99)
            keep &= (abs(x-center[0])<span) & (abs(v-center[2])<span)
            tri,rgb = tri[keep],rgb[keep]
        center[1] += m.y_f
        im = view(tri, rgb, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'maydan-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'ANDALUSI   /   MAYDAN    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'maydan.png')


if __name__ == '__main__':
    main()
