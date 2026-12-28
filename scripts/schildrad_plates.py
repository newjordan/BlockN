"""OPENBLAS_NUM_THREADS=1 python -m scripts.schildrad_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.schildrad import faults
from core.architecture.donner import faults as battery_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'schildrad.glb'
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
    print(path,len(boxes),'members',len(tri),'faces; proof ranges, stairs, nave and adjoining battery clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = (tri[:,:,2].min(1)>145) & (tri[:,:,0].min(1)>175)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.78,.93,1],[95,13,76],358,None),
        ('hall',[.42,.29,1],[202,20,159],79,None),
        ('interior',[-1,.12,.17],[202,24,160],19,(0,192)),
        ('section',[-1,.03,.08],[202,21,159],74,(0,201)),
        ('range',[1,.05,.03],[182,6,156],12,None),
        ('descent',[.1,.35,-1],[202,12,149],57,(2,147.3)),
    ]):
        t,r = local if i else (tri,rgb)
        if name == 'range':
            mask = t[:,:,0].max(1) <= 189.01
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'schildrad-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   SCHILDRAD    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'schildrad.png')


if __name__ == '__main__':
    main()
