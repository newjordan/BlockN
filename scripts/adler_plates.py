"""OPENBLAS_NUM_THREADS=1 python -m scripts.adler_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.adler import faults
from core.architecture.falkenstein import faults as battery_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'adler.glb'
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
    assert not list(battery_faults(bounds))
    print(path,len(boxes),'members',len(tri),'faces; crypts, tribunes, six flights and battery routes clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = (tri[:,:,2].min(1)>100) & (tri[:,:,0].max(1)<19.99)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[-1,.67,.54],[14,15,54],214,None),
        ('cliff',[-.65,.37,1],[-2,18,112],72,None),
        ('interior',[-1,.13,.24],[1,18,112],34,(0,-9)),
        ('section',[.06,.07,-1],[-2,19,112],65,(2,112)),
        ('crypt',[-1,.14,.09],[-10,4,112],15,(0,-13)),
        ('stair',[-.34,.18,-1],[12,13,109],42,(2,107.2)),
    ]):
        t,r = local if i else (tri,rgb)
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'adler-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   ADLERKAPELLE    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'adler.png')


if __name__ == '__main__':
    main()
