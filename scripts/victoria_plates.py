"""OPENBLAS_NUM_THREADS=1 python -m scripts.victoria_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import BAVARIA, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.victoria import clear, Bounds
from core.architecture.victoria import route
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'victoria.glb'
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
    counts = []
    tri, rgb, boxes = geometry(path, face_counts=counts)
    # Shared GLB instances store linear PBR factors; convert shaded values for the PNG.
    rgb = 255 * np.clip(rgb / 255, 0, 1) ** (1 / 2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    check = [Bounds(lo,hi) for lo,hi in boxes if lo[0]<-56 and hi[0]>-82 and hi[1]>20 and lo[2]<0]
    assert clear(check)
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(route())), 'clear envelopes',flush=True)
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    x,y,z = np.repeat(boxes.mean(axis=1),counts,axis=0).T
    garden = (z<-84)&(x>-81)&(x<-56.5)
    nave = garden&(z>-120)
    citrus = garden&(z<-120)
    for i, (name, eye, center, span, cut, keep) in enumerate([
        ('exterior', [-1,.65,-.5], [-12,30,105], 560, None, slice(None)),
        ('bridge', [-1,.38,.58], [-69,29,-119], 116, None,garden),
        ('interior', [.18,.22,1], [-69,48,-107], 38, None,nave&(z<-96)&(y>39)),
        ('section', [-1,.1,-.16], [-68.75,29,-120], 98, (0,-68.75),garden),
        ('orangery', [-.72,.57,1], [-69,42,-138], 49, None,citrus&(y>36)),
        ('hearth', [-.55,.66,1], [-75,40,-126], 22, None,citrus&(z>-132)&(y<40.8)&(y>39)&(x<-70)),
        ('bows', [.65,.48,1], [-69,53,-101], 40, None,nave&(y>47)),
        ('grove', [.3,.42,1], [-75,44,-129], 21, None,citrus&(x<-70)&(z>-136)&(y<46)&(y>39)),
    ]):
        t, colors = tri[keep],rgb[keep]
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'victoria-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   VICTORIA    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'victoria.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / 'victoria-preview.png')


if __name__ == '__main__':
    main()
