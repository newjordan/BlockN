"""OPENBLAS_NUM_THREADS=1 python -m scripts.zugturm_plates [--reload]"""
from pathlib import Path
import sys
import numpy as np

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA, build_document, FORMS, rule_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.grammar import Bounds
from core.architecture.zugturm import faults, routes
from core.architecture.gusswerk import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'zugturm.glb'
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
    print(path,len(boxes),'members',len(tri),'faces; batteries and foundry clear', sum(b.low[0]>=844 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = np.repeat(boxes[:,0,0]>843.99,counts)
    x,y,z = np.repeat(boxes.mean(1),counts,axis=0)[near].T
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.46,1.45,-1],[430,20,75],980,None),
        ('batteries',[.52,.65,1],[877,19,114],98,None),
        ('interior',[-1,.18,.22],[855,17,104],19,(0,845)),
        ('section',[-1,0,0],[871,16,111],42,(0,871)),
        ('lift',[.85,.15,.55],[903,23,112],36,None),
        ('magazines',[.35,1.2,1],[871,14,117],65,None),
        ('parade',[-.44,.8,1],[871,22,117],68,None),
        ('sheaves',[1,.22,-.32],[903,29,112],17,None),
    ]):
        t,r = local if i else (tri,rgb)
        if i>1:
            mask = {
                'interior': (x<862)&(y<22.1)&(z<110),
                'lift': (x>=898)&(x<909)&(z<120)&(y<36)&(y>12),
                'magazines': (x<898)&(y<17.5)&(y>12),
                'parade': (x<898)&(y>20),
                'sheaves': (x>899)&(x<909)&(z>105)&(z<119)&(y>22)&(y<35),
                'section': (x<880)&(y>4),
            }[name]
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'zugturm-{name}.png')
        left,top = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(left,top))
        ImageDraw.Draw(sheet).text((left+16,top+603),f'HOHENZOLLERN   /   ZUGTURM    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'zugturm.png')


if __name__ == '__main__':
    main()
