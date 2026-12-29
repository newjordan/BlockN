"""OPENBLAS_NUM_THREADS=1 python -m scripts.falkenhof_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.falkenhof import faults, routes
from core.architecture.hirsch import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'falkenhof.glb'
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
    assert not errors, errors[:3]
    assert not list(hall_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; mews, drum, bridge and hunt hall clear', sum(b.low[0]>=408 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = (tri[:,:,2].min(1)>125) & (tri[:,:,0].min(1)>407.99)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.68,1.32,1],[246,15,75],580,None),
        ('ascent',[.4,.54,1],[472,21,138],153,None),
        ('interior',[-1,.11,.32],[447,26,143],13,(0,444)),
        ('section',[-.06,.13,-1],[473,24,138],142,(2,138)),
        ('flight',[.27,1.3,1],[492,31,138],57,None),
        ('release',[.35,.5,-1],[521,25,138],87,None),
        ('arcade',[-.64,.24,-1],[471,30,140],24,(2,138)),
        ('nests',[.27,.18,-1],[446,26,144],10,(2,141)),
    ]):
        t,r = local if i else (tri,rgb)
        if name in ('interior','nests'):
            mask = (t[:,:,0].min(1)<456.1) & (t[:,:,0].max(1)>439.9)
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'falkenhof-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   FALKENHOF    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'falkenhof.png')


if __name__ == '__main__':
    main()
