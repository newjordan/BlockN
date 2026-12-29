"""OPENBLAS_NUM_THREADS=1 python -m scripts.rossburg_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.rossburg import faults, routes
from core.architecture.falkenhof import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'rossburg.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=SWABIA, detail='concept', seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_instances(result.document, path)
        del result
    tri, rgb, boxes = geometry(path)
    # Instance materials store linear RGB; restore display values for the plates.
    rgb = 255 * (rgb.clip(0,255) / 255) ** (1/2.2)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors[:5]
    assert not list(hall_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; switchback, stables, hall, tribune and mews clear', sum(b.low[0]>=540 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = (tri[:,:,2].min(1)>125) & (tri[:,:,0].min(1)>539.99)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.65,1.3,1],[280,20,75],666,None),
        ('palace',[.7,.56,-1],[568,29,144],109,None),
        ('interior',[-1,.19,-.28],[568,42,152],36,(0,552)),
        ('section',[.04,.08,-1],[567,40,152],76,(2,152)),
        ('switchback',[-.32,1.6,-1],[567,31,133],67,None),
        ('stables',[-1,.12,-.24],[565,31,152],22,(0,557)),
        ('tribune',[-1,.41,.32],[581,39,152],26,(0,574)),
        ('tracery',[.34,.18,1],[568,43,162],24,None),
    ]):
        t,r = local if i else (tri,rgb)
        if name in ('interior','tribune','stables','switchback'):
            mask = t[:,:,1].min(1)<{'stables':35,'switchback':36}.get(name,46.6)
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'rossburg-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   ROSSBURG    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'rossburg.png')


if __name__ == '__main__':
    main()
