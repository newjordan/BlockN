"""OPENBLAS_NUM_THREADS=1 python -m scripts.festspiel_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.festspiel import clear, Bounds, route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'festspiel.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_instances(result.document, path)
        print("Exported",expected,"members")
        del result
    tri, rgb, boxes = geometry(path, inks={
        'pane': (110,196,212), 'gate': (164,64,43), 'gold': (230,161,55),
        'lapis': (47,88,139), 'serpent': (63,132,104), 'rib': (210,173,122),
    })
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if lo[0]<-5 and hi[0]>-34 and hi[1]>31 and lo[2]<0]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'stage routes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.65,-.5], [-12,30,132], 510, None),
        ('palace', [.8,.53,-.58], [-19,30,-48], 108, None),
        ('interior', [.12,.26,1], [-19,42,-57], 35, None),
        ('section', [-1,.13,-.18], [-19,30,-49], 99, (0,-19.1)),
        ('cavea', [-.46,.76,-1], [-19,37,-44], 33, None),
        ('flies', [.25,.22,1], [-19,46,-67], 35, None),
        ('rigging', [-.38,.18,1], [-28,46,-64], 23, None),
        ('bridge', [.85,.44,.31], [-19,29,-21], 34, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = (x>-34)&(x<-4)&(z<-12)
            if name=='interior':
                keep &= (z<-45)&(y>33.5)&(y<54)
            if name=='cavea':
                keep &= (z>-58)&(z<-31)&(y>33.5)&(y<43)&(x>-32)
            if name=='flies':
                keep &= (z<-63)&(y>33.5)&(y<53)&(x<-6)&(x>-32)
            if name=='rigging':
                keep &= (z<-63)&(z>-65)&(y>39)&(y<53)&(x<-19)&(x>-32)
            if name=='bridge':
                keep &= (z>-30)&(x>-22)&(x<-16)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'festspiel-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   FESTSPIELHAUS    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'festspiel.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / 'festspiel-preview.png')


if __name__ == '__main__':
    main()
