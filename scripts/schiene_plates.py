"""OPENBLAS_NUM_THREADS=1 python -m scripts.schiene_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA, build_document, FORMS, rule_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.grammar import Bounds
from core.architecture.schiene import faults, routes
from core.architecture.brunnen import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'schiene.glb'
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
    tri, rgb, boxes = geometry(path)
    # Instance materials store linear RGB; restore display values for the plates.
    rgb = 255 * (rgb.clip(0,255) / 255) ** (1/2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors[:5]
    assert not list(hall_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; railway, batteries, trophy hall and well clear', sum(b.low[0]>=606 and b.high[2]<=129.001 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = (tri[:,:,2].max(1)<129.01) & (tri[:,:,0].min(1)>605.5)
    near &= (tri[:,:,0].mean(1)<626.3) | (tri[:,:,2].mean(1)<124)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.35,1.4,-1],[334,20,75],780,None),
        ('batteries',[.55,.65,1],[656,24,112],124,None),
        ('interior',[-1,.24,-.34],[616,39,114],36,(0,615)),
        ('section',[.03,.08,-1],[656,28,109],107,(2,99.6)),
        ('incline',[.45,.7,1],[666,27,120],64,None),
        ('car',[-.64,.35,1],[648,30,120],11,None),
        ('magazines',[.24,1.5,1],[676,27,103],35,None),
        ('guns',[.27,.44,1],[636,34,108],25,None),
    ]):
        t,r = local if i else (tri,rgb)
        if name in ('incline','car','magazines','guns','interior','section'):
            x,y,z = t.mean(1).T
            mask = {
                'incline': (x>635)&(z>112)&(y>17),
                'car': (x>641)&(x<655)&(z>116)&(z<122.2)&(y>27),
                'magazines': (x>666)&(x<686)&(y<29)&(y>24)&(z<113),
                'guns': (x>626)&(x<646)&(y>30)&(z<113.4),
                'interior': (x<626)&(y>30),
                'section': (y>11),
            }[name]
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'schiene-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   SCHIENENBURG    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'schiene.png')


if __name__ == '__main__':
    main()
