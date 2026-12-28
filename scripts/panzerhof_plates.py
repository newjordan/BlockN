"""OPENBLAS_NUM_THREADS=1 python -m scripts.panzerhof_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.panzerhof import faults
from core.architecture.falkenstein import faults as battery_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'panzerhof.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=SWABIA, detail='concept', seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [(c.code,c.primitive_ids[:5]) for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors
    assert not list(battery_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; gun stores, trophy galleries, switchback, stairs and battery routes clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = (tri[:,:,2].min(1)>100) & (tri[:,:,0].min(1)>68)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.74,.62,1],[33,16,54],234,None),
        ('cliff',[.6,.33,-1],[87,20,121],78,None),
        ('interior',[-1,.1,.28],[89,23,126],28,(0,81)),
        ('section',[.05,.04,-1],[88,21,126],68,(2,126)),
        ('stores',[-1,.12,-.1],[82,12,126],21,(0,78)),
        ('road',[-.38,.85,-1],[85,12,113],63,None),
    ]):
        t,r = local if i else (tri,rgb)
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'panzerhof-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   PANZERHOF    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'panzerhof.png')


if __name__ == '__main__':
    main()
