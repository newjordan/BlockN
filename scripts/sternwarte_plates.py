"""OPENBLAS_NUM_THREADS=1 python -m scripts.sternwarte_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest
from core.architecture.germancastles import BAVARIA, build_document, rule_checks, FORMS
from core.architecture.masonry import ashlar_checks
from core.architecture.sternwarte import faults, Bounds
from core.architecture.sternwarte import routes
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'sternwarte.glb'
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
    bad = list(faults(Bounds(lo,hi) for lo,hi in boxes))
    assert not bad, bad[:5]
    print(path, len(boxes), 'members', len(tri), 'faces;',len(list(routes())), 'clear envelopes',flush=True)
    sheet = Image.new('RGB', (1800, 2520), '#282b31')
    x,y,z = np.repeat(boxes.mean(axis=1),counts,axis=0).T
    site = z<-156
    dome = (z<-204)&(y>55)
    library = site&(z>-180)&(y>44)
    for i, (name, eye, center, span, cut, keep) in enumerate([
        ('exterior', [-1,.56,-.44], [-69,35,-192], 140, None,z<-145),
        ('palace', [-1,.84,-.51], [-12,30,62], 660, None,slice(None)),
        ('interior', [.14,.19,1], [-69,52,-169], 31, None,library&(z<-158)),
        ('section', [-1,.08,-.1], [-69,36,-192], 124, (0,-68.75),site),
        ('meridian', [-.6,.62,.86], [-69,51,-192], 42, None,site&(z<-180)&(y>39)),
        ('transit', [-1,.2,.25], [-69,64,-216], 32, (0,-70),dome),
        ('charts', [-1,.24,.46], [-64,49,-169], 21, None,library&(x>-66.4)&(z<-161)&(y<54)),
        ('copper', [.48,.67,1], [-69,66,-216], 36, None,dome),
    ]):
        t, colors = tri[keep],rgb[keep]
        im = view(t, colors, eye, center, span, (1800, 1200), cut)
        im.save(OUT / f'sternwarte-{name}.png')
        x, y = i % 2 * 900, i // 2 * 630
        sheet.paste(im.resize((900, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+16, y+603), f'PALAS   /   STERNWARTE    /    {name.upper()}', font_size=17)
    sheet.save(OUT / 'sternwarte.png')
    sheet.resize((630,882),Image.Resampling.LANCZOS).save(OUT / 'sternwarte-preview.png')


if __name__ == '__main__':
    main()
