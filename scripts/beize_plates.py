"""OPENBLAS_NUM_THREADS=1 python -m scripts.beize_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import BAVARIA, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.beize import clear, Bounds
from core.architecture.beize import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'beize.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document(BuildRequest(product=BAVARIA, seed=41, parameters={'roofline':'dormered-ridge'}))
        for code,ok,*_ in rule_checks(doc,FORMS[BAVARIA]):
            assert ok, code
        for check in ashlar_checks(doc):
            assert check.status == 'pass', (check.code,check.primitive_ids[:5])
        expected = len(doc.placements)
        export_instances(doc, path)
        print(expected, 'members exported', flush=True)
        del doc
    tri, rgb, boxes = geometry(path)
    # Shared GLB instances store linear PBR factors; convert shaded values for the PNG.
    rgb = 255 * np.clip(rgb / 255, 0, 1) ** (1 / 2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if lo[0]<-19 and hi[0]>-57 and hi[1]>20 and lo[2]<0]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear envelopes',flush=True)
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    x,y,z = tri.mean(axis=1).T
    north = (z<-87)&(x>-57)&(x<-19)
    mews = (x>-42.6)&(x<-33.3)&(z<-12)&(z>-88)
    for i, (name, eye, center, span, cut, keep) in enumerate([
        ('exterior', [-1,.65,-.5], [-12,30,117], 550, None, slice(None)),
        ('court', [.8,.53,-.58], [-38,27,-106], 104, None,north),
        ('interior', [.15,.23,1], [-38,31,-110], 39, None,north&(z<-98)&(y>23)),
        ('section', [-1,.13,-.18], [-38,27,-68], 129, (0,-38),north|mews),
        ('mews', [-.85,.5,-.36], [-38,21,-56], 59, None,mews&(z<-31)&(z>-81)),
        ('perches', [-1,.45,.23], [-35,29,-54], 15, None,mews&(z<-48)&(z>-60)&(x>-36.1)&(y>27)&(y<32)),
        ('lures', [.66,.38,1], [-38,29,-109], 26, None,north&(z<-98)&(y>23)),
        ('bridge', [.65,.72,-.85], [-38,29,-23], 31, None,mews&(z>-32)&(x>-40)&(x<-36)),
    ]):
        t, colors = tri[keep],rgb[keep]
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'beize-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   DIE BEIZE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'beize.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / 'beize-preview.png')


if __name__ == '__main__':
    main()
