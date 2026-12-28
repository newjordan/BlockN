"""OPENBLAS_NUM_THREADS=1 python -m scripts.donner_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture import BuildRequest, build
from core.architecture.germancastles import SWABIA
from core.architecture.grammar import Bounds
from core.architecture.donner import faults
from core.architecture.panzerhof import faults as armoury_faults
from scripts.castle_plates import export_mesh_artifact, geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'donner.glb'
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
    print(path,len(boxes),'members',len(tri),'faces; gun decks, lift doors, stairs, listening passage and armoury routes clear')
    sheet = Image.new('RGB', (1800,1890), '#282b31')
    near = (tri[:,:,2].min(1)>133) & (tri[:,:,0].min(1)>115)
    local = tri[near],rgb[near]
    for i,(name,eye,center,span,cut) in enumerate([
        ('exterior',[.63,.78,1],[74,13,69],307,None),
        ('battery',[.42,.32,1],[154,12,147],91,None),
        ('interior',[.11,.09,1],[150,8.7,151],14,None),
        ('section',[-1,.06,.19],[150,10,146],36,(0,149.9)),
        ('gallery',[-1,.06,.1],[142,8.7,142.5],13,(0,141)),
        ('lift',[-1,.06,-.18],[128,8,138],26,(0,127)),
    ]):
        t,r = local if i else (tri,rgb)
        if name == 'interior':
            mask = t[:,:,2].max(1) <= 154.01
            t,r = t[mask],r[mask]
        im = view(t,r,eye,center,span,(1800,1200),cut)
        im.save(OUT / f'donner-{name}.png')
        x,y = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(x,y))
        ImageDraw.Draw(sheet).text((x+16,y+603),f'HOHENZOLLERN   /   DONNER    /    {name.upper()}',font_size=17)
    sheet.save(OUT / 'donner.png')


if __name__ == '__main__':
    main()
