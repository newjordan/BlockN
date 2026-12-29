"""OPENBLAS_NUM_THREADS=1 python -m scripts.gusswerk_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA, build_document, FORMS, rule_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.grammar import Bounds
from core.architecture.gusswerk import faults, routes
from core.architecture.reitfels import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'gusswerk.glb'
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
    print(path,len(boxes),'members',len(tri),'faces; incline and riding school clear', sum(b.low[0]>=756 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = np.repeat(boxes[:,0,0]>755.99,counts)
    x,y,z = np.repeat(boxes.mean(1),counts,axis=0)[near].T
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.35,1.4,-1],[400,20,75],940,None),
        ('foundry',[-.56,.68,1],[802,16,109],117,None),
        ('interior',[-1,.15,.37],[827,21,107],41,(0,813)),
        ('section',[0,.08,-1],[801,16,108],94,(2,102)),
        ('incline',[.35,.85,-1],[786,19,105],39,None),
        ('moulds',[.42,1.6,1],[787,16,117],64,None),
        ('carriage',[-.6,.44,-1],[786,20,104],14,None),
        ('barrel',[-1,.02,0],[826,22,107],32,(0,812)),
    ]):
        t,r = local if i else (tri,rgb)
        if i>1:
            mask = {
                'interior': (y<30)&(y>12)&(x>810)&(z>97)&(z<115.5),
                'incline': (x<810)&(z<114)&(y>11),
                'moulds': (x<810)&(z>109)&(y>8),
                'carriage': (x>778)&(x<794)&(y>15)&(z<108),
                'barrel': (y<30)&(y>12)&(z>97)&(z<115.5),
                'section': (y>1),
            }[name]
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'gusswerk-{name}.png')
        left,top = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(left,top))
        ImageDraw.Draw(sheet).text((left+16,top+603),f'HOHENZOLLERN   /   GUSSWERK    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'gusswerk.png')


if __name__ == '__main__':
    main()
