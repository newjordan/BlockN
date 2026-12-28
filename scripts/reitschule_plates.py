"""OPENBLAS_NUM_THREADS=1 python -m scripts.reitschule_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.reitschule import faults
from core.architecture.panzerhof import faults as armoury_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'reitschule.glb'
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
    assert not list(armoury_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; horse ramp, arena, courts, stalls, tribune and armoury routes clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = (tri[:,:,2].min(1)>86) & (tri[:,:,0].min(1)>105)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.61,.78,1],[73,13,62],293,None),
        ('cliff',[.58,.49,-1],[144,17,113],112,None),
        ('interior',[-1,.14,.15],[164,23,113],33,(0,139)),
        ('section',[.04,.04,-1],[142,21,113],85,(2,113)),
        ('stables',[-.65,.37,-1],[152,20,133],32,(2,127)),
        ('ramp',[-1,.04,.13],[118,18,113],14,(0,110)),
    ]):
        t,r = local if i else (tri,rgb)
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'reitschule-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   REITSCHULE    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'reitschule.png')


if __name__ == '__main__':
    main()
