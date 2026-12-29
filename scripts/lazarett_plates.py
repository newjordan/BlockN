"""OPENBLAS_NUM_THREADS=1 python -m scripts.lazarett_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.lazarett import faults
from core.architecture.schildrad import faults as hall_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'lazarett.glb'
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
    assert not list(hall_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; wards, ramp, bridge and harness hall clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = (tri[:,:,2].min(1)>145) & (tri[:,:,0].min(1)>225.99)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.7,1,1],[129,14,78],405,None),
        ('wards',[.51,.27,1],[265,23,160],94,None),
        ('interior',[-1,.21,.12],[275,21,160],22,(0,265)),
        ('section',[-1,.04,.09],[274,23,159],80,(0,272)),
        ('cistern',[-1,.12,.11],[276,10,160],25,(0,264)),
        ('ramp',[.2,.6,-1],[274,20,150],68,None),
    ]):
        t,r = local if i else (tri,rgb)
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'lazarett-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   LAZARETT    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'lazarett.png')


if __name__ == '__main__':
    main()
