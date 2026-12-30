"""OPENBLAS_NUM_THREADS=1 python -m scripts.greifenring_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA, build_document, FORMS, rule_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.grammar import Bounds
from core.architecture.greifenring import faults, routes
from core.architecture.zugturm import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'greifenring.glb'
    expected = None
    if '--reload' not in sys.argv:
        request = BuildRequest(product=SWABIA, detail='concept', seed=41, parameters={'roofline':'dormered-ridge'})
        if '--compile' in sys.argv:
            result = build(request)
            assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
            doc = result.document
            del result
        else:
            # Instance export consumes placements directly; no legacy scene required.
            doc = build_document(request)
            for code,ok,*_ in rule_checks(doc,FORMS[SWABIA]):
                assert ok, code
            for check in ashlar_checks(doc):
                assert check.status == 'pass', (check.code,check.primitive_ids[:5])
        expected = len(doc.placements)
        export_instances(doc, path)
        del doc
    counts = []
    tri, rgb, boxes = geometry(path,face_counts=counts)
    # Instance materials store linear RGB; restore display values for the plates.
    rgb = 255 * (rgb.clip(0,255) / 255) ** (1/2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors[:5]
    assert not list(hall_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; flight axis and batteries clear', sum(b.low[0]>=910 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = np.repeat(boxes[:,0,0]>909.99,counts)
    x,y,z = np.repeat(boxes.mean(1),counts,axis=0)[near].T
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[1,.56,.32],[922,19,53],145,None),
        ('summit',[.5,1,-.4],[922,25,28],95,None),
        ('interior',[.16,.15,1],[922,29,3],28,None),
        ('section',[-1,0,0],[922,22,30],86,(0,922)),
        ('mews',[.3,1.4,.2],[922,24,54],40,None),
        ('bridge',[1,.23,-.5],[922,17,30],58,None),
        ('lures',[.58,.7,1],[922,17,91],67,None),
        ('gallery',[-.6,.28,1],[923,26,31],23,None),
    ]):
        t,r = local if i else (tri,rgb)
        if i>1:
            mask = {
                'interior': (z<10)&(y<39),
                'section': z<67,
                'mews': (z>42)&(z<66)&(y<27.4),
                'bridge': (z>=18)&(z<42),
                'lures': z>66,
                'gallery': (x>919)&(z>18)&(z<37)&(y<29),
            }[name]
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'greifenring-{name}.png')
        left,top = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(left,top))
        ImageDraw.Draw(sheet).text((left+16,top+603),f'HOHENZOLLERN   /   GREIFENRING    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'greifenring.png')
    sheet.resize((720,1008)).save(OUT / 'greifenring-preview.png')


if __name__ == '__main__':
    main()
