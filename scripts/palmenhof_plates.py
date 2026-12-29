"""OPENBLAS_NUM_THREADS=1 python -m scripts.palmenhof_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA
from core.architecture.palmenhof import clear, Bounds, route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'palmenhof.glb'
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
    check = [Bounds(lo,hi) for lo,hi in boxes if lo[0]<-48 and hi[1]>31 and lo[2]<3]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces; ', len(list(route())), 'garden routes clear')
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    for i, (name, eye, center, span, cut) in enumerate([
        ('exterior', [-1,.65,-.5], [-12,30,132], 510, None),
        ('garden', [1,.55,-.57], [-62,26,-47], 103, None),
        ('interior', [.13,.27,1], [-62,41,-49], 29, None),
        ('section', [-1,.12,-.29], [-62,26,-48], 94, (0,-62.1)),
        ('promenade', [.32,.28,-1], [-62,37,-24], 11, None),
        ('hypocaust', [1,.67,.28], [-62,33,-48], 31, None),
        ('oranges', [.42,.72,-1], [-62,39,-72], 35, None),
        ('gate', [-.55,.5,-1], [-62,35,-10], 19, None),
    ]):
        if i:
            x,y,z = tri.mean(axis=1).T
            keep = (x<-48)&(z<-12)
            if name=='interior':
                keep &= (z<-38)&(y>33.6)&(y<48)&(x<-56)
            if name=='promenade':
                keep &= (z>-29)&(y>33)&(x<-60.2)
            if name=='hypocaust':
                keep &= (z<-36)&(z>-60)&(y>31.9)&(y<33.58)
            if name=='oranges':
                keep &= (z<-60)&(y>32)
            if name=='gate':
                keep = (z>-17)&(z<0)&(y>33.5)&(y<38)&(x<-55)
            t, colors = tri[keep],rgb[keep]
        else:
            t, colors = tri,rgb
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'palmenhof-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   PALMENHOF    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'palmenhof.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / 'palmenhof-preview.png')


if __name__ == '__main__':
    main()
