"""OPENBLAS_NUM_THREADS=1 python -m scripts.brunnen_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.brunnen import faults, routes
from core.architecture.rossburg import faults as hall_faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'brunnen.glb'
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
    print(path,len(boxes),'members',len(tri),'faces; well, leat, cistern and riding hall clear', sum(b.low[0]>=596 for b in bounds), 'east members',len(list(routes())),'routes')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = (tri[:,:,2].min(1)>125) & (tri[:,:,0].min(1)>595.99)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.5,1.3,1],[308,20,75],710,None),
        ('tower',[-.54,.38,-1],[624,29,134],93,None),
        ('interior',[.34,.18,-1],[638,35,134],19,(2,131.5)),
        ('section',[.02,.05,-1],[629,29,134],76,(2,133.8)),
        ('helix',[-.5,1.5,-1],[638,19,134],19,(2,131)),
        ('leat',[.38,1,-1],[617,32,134],36,None),
        ('cistern',[.35,1.6,1],[602,31,134],19,None),
        ('bucket',[-.24,.32,-1],[638,5,134],14,(2,132.7)),
    ]):
        t,r = local if i else (tri,rgb)
        if name in ('helix','leat','cistern','bucket'):
            mask = t[:,:,1].min(1)<{'helix':22,'bucket':9}.get(name,34)
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'brunnen-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   BRUNNENSTEIN    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'brunnen.png')


if __name__ == '__main__':
    main()
