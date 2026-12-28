"""OPENBLAS_NUM_THREADS=1 python -m scripts.falkenstein_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.falkenstein import faults
from core.architecture.arsenal import clear as battery_clear
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'falkenstein.glb'
    expected = None
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product=SWABIA, detail='concept', seed=41, parameters={'roofline':'dormered-ridge'}))
        assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status != 'pass']
        expected = len(result.document.placements)
        export_mesh_artifact(result.scene, path)
        del result
    tri, rgb, boxes = geometry(path)
    assert len(boxes) >= 10000 and expected in (None, len(boxes))
    bounds = [Bounds(*b) for b in boxes]
    errors = list(faults(bounds))
    assert not errors, errors
    assert battery_clear(bounds)
    print(path,len(boxes),'members',len(tri),'faces; arsenal, switchback, powder stores and gun routes clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = tri[:,:,2].min(1)>97.99
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[1,.73,.46],[16,17,54],204,None),
        ('battery',[.48,.44,1],[40,8,119],78,None),
        ('interior',[-.035,.09,-1],[40,11.5,125],11,(2,119)),
        ('section',[-1,.26,-.16],[40,8,116],52,(0,40)),
        ('powder',[.08,.11,1],[28,11,103],21,None),
        ('ramp',[.42,.92,-1],[50,5,104],45,None),
    ]):
        t,r = local if i else (tri,rgb)
        if name=='powder':
            keep = t[:,:,2].max(1)<107.01
            t,r = t[keep],r[keep]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'falkenstein-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   FALKENSTEIN    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'falkenstein.png')


if __name__ == '__main__':
    main()
