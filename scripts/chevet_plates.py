"""python -m scripts.chevet_plates [--reload] — east end and last choir bay."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view


def passage(boxes):
    stones = [Bounds(*b) for b in boxes if b[0,1] < 2.65]
    # Overlapping swept envelopes from one choir aisle to the other.
    arc = [(7.5*np.cos(a),19.2+7.5*np.sin(a)) for a in np.linspace(0,np.pi,49)]
    path = [(7.5,16.8), *arc, (-7.5,16.8)]
    for (x,z),(u,v) in zip(path,path[1:]):
        lane = Bounds((min(x,u)-.55,.45,min(z,v)-.55),
                      (max(x,u)+.55,2.65,max(z,v)+.55))
        if not paved_below(lane,stones) or any(lane.intersects(b) for b in stones):
            return False
    return True


def export():
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept'))
    c.foundation()
    c.longitudinal()
    c.apse()
    excerpt = [p for p in c.placements if Bounds.of(p).high[2] >= 15.9]
    for name in ('before','arcade'):
        parts = [p for p in excerpt if name=='arcade' or not
                 p.parameters.get('register','').startswith('choir_')]
        export_mesh_artifact(compile_document(BuildDocument(ARCHITECT,c.request,parts)).scene,
                             OUT/f'chevet-{name}.glb')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if '--reload' not in sys.argv:
        export()
    sheet = Image.new('RGB',(1200,1380),'#23272a')
    for i,name in enumerate(('before','arcade')):
        tri,rgb,boxes = geometry(OUT/f'chevet-{name}.glb')
        print(name,len(boxes),len(tri),'ambulatory',passage(boxes),flush=True)
        assert passage(boxes)
        for j,(label,eye,center,span,cut) in enumerate([
            ('exterior',[.65,.42,1],[0,14,23],49,None),
            ('choir interior',[.16,-.12,-1],[0,6,23],17,(2,19)),
            ('longitudinal section',[-1,.04,.08],[0,9,23],26,(0,0))]):
            im = view(tri,rgb,eye,center,span,(900,645),cut)
            sheet.paste(im.resize((600,430),Image.Resampling.LANCZOS),(600*i,460*j))
            ImageDraw.Draw(sheet).text((600*i+10,460*j+433),f'{name} / {label}',font_size=17)
    sheet.save(OUT/'chevet.png')


if __name__=='__main__':
    main()
