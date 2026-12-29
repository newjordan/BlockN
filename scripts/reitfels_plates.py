"""OPENBLAS_NUM_THREADS=1 python -m scripts.schiene_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA, build_document, FORMS, rule_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.grammar import Bounds
from core.architecture.reitfels import faults, routes
from core.architecture.schiene import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'reitfels.glb'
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
    print(path,len(boxes),'members',len(tri),'faces; railway and riding school clear', sum(b.low[0]>=706 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = tri[:,:,0].min(1)>705.99
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.35,1.4,-1],[355,20,75],825,None),
        ('terrace',[-1,.77,.54],[731,16,132],86,None),
        ('interior',[-1,.22,.32],[728,17,141],29,(0,717)),
        ('section',[-1,.06,0],[731,16,132],62,(0,727)),
        ('switchback',[.25,1.7,-1],[728,17,122],53,None),
        ('stalls',[.35,.65,-1],[728,14,151],26,(2,145)),
        ('loggia',[.45,.45,-1],[728,27,152],47,None),
        ('barrel',[.12,.12,-1],[728,15,143],52,(2,139)),
    ]):
        t,r = local if i else (tri,rgb)
        if i>1:
            x,y,z = t.mean(1).T
            mask = {
                'interior': (y>10)&(y<22.1)&(z>130)&(x<737),
                'switchback': (z<132)&(z>112)&(x<750)&(y>7),
                'loggia': (y>21)&(z>133),
                'stalls': (x>715)&(x<741)&(y<16)&(y>10),
                'barrel': (y<22.1)&(y>6),
                'section': (y>2),
            }[name]
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'reitfels-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   REITFELS    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'reitfels.png')


if __name__ == '__main__':
    main()
