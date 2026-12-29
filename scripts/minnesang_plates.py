"""OPENBLAS_NUM_THREADS=1 python -m scripts.minnesang_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.minnesang import clear, Bounds, route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'minnesang.glb'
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
    check = [Bounds(lo,hi) for lo,hi in boxes if hi[2]>292]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'choir routes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.73,.46], [-12,32,151], 428, None),
        ('ridge', [1,.48,.8], [-34,21,326], 86, None),
        ('interior', [.15,.31,-1], [-34,18,344], 42, None),
        ('section', [-1,.07,.03], [-34,21,326], 74, (0,-34.3)),
        ('crossing', [-.26,.14,-1], [-34,19,310], 10, None),
        ('choir', [-1,.75,.58], [-24,15,344], 26, None),
        ('royal', [.35,.41,1], [-34,16,327], 24, None),
        ('pit', [.06,1,.01], [-34,14,338], 56, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = z>296
            if name=='interior':
                keep &= (z>332) & (y>11.7) & (y<30)
            if name=='crossing':
                keep &= (z>306) & (z<320) & (y>15) & (x>-36)
            if name=='choir':
                keep &= (z>333) & (x>-31) & (x<-18.3) & (y>11.7) & (y<20)
            if name=='royal':
                keep &= (z<334) & (z>321) & (y>11.7) & (y<21) & (abs(x+34.3)<9)
            if name=='pit':
                keep &= (z>320) & (y<18)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'minnesang-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   MINNESANG    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'minnesang.png')


if __name__ == '__main__':
    main()
