"""OPENBLAS_NUM_THREADS=1 python -m scripts.hirsch_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.hirsch import faults
from core.architecture.lazarett import faults as hall_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'hirsch.glb'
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
    assert not errors, errors[:3]
    assert not list(hall_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; hunt hall, kennels, drawspan and wards clear')
    sheet = Image.new('RGB', (1800,2520), '#282b31')
    near = (tri[:,:,2].min(1)>129) & (tri[:,:,0].min(1)>297.99)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.56,.94,1],[184,16,72],500,None),
        ('lodge',[.44,.42,1],[351,21,144],127,None),
        ('interior',[-1,.12,.23],[336,29,137],18,(0,326)),
        ('section',[-1,.02,.03],[335,22,149],76,(0,334)),
        ('bearpit',[.29,1.1,1],[334,15,153],55,None),
        ('drawspan',[-.35,.48,-1],[308,24,138],28,None),
        ('packs',[.45,.7,-1],[381,17,138],67,None),
        ('antlers',[-.34,.09,1],[331,29,133],15,None),
    ]):
        t,r = local if i else (tri,rgb)
        if name == 'antlers':
            mask = (t[:,:,2].max(1)<134) & (t[:,:,1].min(1)>24)
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'hirsch-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   HIRSCHSPRUNG    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'hirsch.png')


if __name__ == '__main__':
    main()
