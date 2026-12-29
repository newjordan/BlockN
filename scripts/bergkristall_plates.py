"""OPENBLAS_NUM_THREADS=1 python -m scripts.bergkristall_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.bergkristall import clear, Bounds, route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'bergkristall.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status == 'fail']
        expected = len(result.document.placements)
        export_instances(result.document, path)
        print("Exported",expected,"members")
        del result
    tri, rgb, boxes = geometry(path, inks={
        'pane': (110,196,212), 'gate': (164,64,43), 'gold': (230,161,55),
        'lapis': (47,88,139), 'serpent': (63,132,104), 'rib': (210,173,122),
    })
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[1]>14 and hi[2]>247]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'opera garden routes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.68,.5], [-12,32,124], 366, None),
        ('ridge', [1,.57,.78], [-34,21,274], 90, None),
        ('interior', [.13,.16,-1], [-34,21,277], 28, None),
        ('section', [-1,.05,.03], [-34,21,274], 76, (0,-34.3)),
        ('orange', [-.22,.27,-1], [-34,38,285], 25, None),
        ('flights', [1,.78,-.55], [-25,25,275], 62, None),
        ('stage', [.18,.12,-1], [-34,22,286], 19, None),
        ('loge', [.49,.5,1], [-34,19,266], 23, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = z>252.01
            if name=='interior':
                keep &= (z>264) & (y<25) & (y>15) & (abs(x+34.3)<6)
            if name=='orange':
                keep &= (z>280) & (y>33.25) & (abs(x+34.3)<6.9)
            if name=='flights':
                keep &= (x>-29) & (y>15)
            if name=='stage':
                keep &= (z>280) & (y>15) & (abs(x+34.3)<6)
            if name=='loge':
                keep &= (z<276) & (z>256) & (y>15) & (y<22) & (abs(x+34.3)<6)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'bergkristall-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   BERGKRISTALL    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'bergkristall.png')


if __name__ == '__main__':
    main()
