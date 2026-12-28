"""python -m scripts.crossing_plates [--reload] — transept and crossing."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view


def clear(boxes,z):
    stones = [Bounds(*b) for b in boxes if b[0,1]<2.65]
    for x,d in [(1,6),(10,1)]:
        lane = Bounds((-x,.45,z-d),(x,2.65,z+d))
        if not paved_below(lane,stones) or any(lane.intersects(b) for b in stones):
            return False
    return True


def bearings(boxes,c):
    # Vertical bearing lines through each corner, then diagonal steps
    # across overlapping curb courses to the underside of the tambour.
    for sx in (-1,1):
        for sz in (-1,1):
            r = c.t*6
            y = c.b
            while y < c.h*.428-1e-4:
                point = np.array([sx*r,c.cross+sz*r])
                hits = boxes[(abs(boxes[:,0,1]-y)<1e-4) &
                             (boxes[:,0,::2]<point).all(1) & (boxes[:,1,::2]>point).all(1)]
                if len(hits)!=1:
                    return False
                y = hits[0,1,1]
            target = c.ridge_h-c.n*.36*(c.ridge_h-c.eave)/(c.cross_width/2)-c.t*.3
            while y < target-1e-4:
                layer = boxes[abs(boxes[:,0,1]-y)<1e-4]
                corners = layer[(layer[:,0,::2]*[sx,sz]-[0,sz*c.cross]>0).all(1)]
                if not len(corners):
                    return False
                edges = (corners[:,:,::2]-[0,c.cross])*[sx,sz]
                spans = edges.max(1).min(1)
                i = spans.argmax()
                if spans[i] < r or edges[i].min(0).max() > r:
                    return False
                r = spans[i]-.8*c.t
                y = corners[i,1,1]
            if not np.isclose(r,c.n*.36-.8*c.t,atol=1e-4):
                return False
    return True


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sheet = Image.new('RGB',(1200,1380),'#23272a')
    for i,name in enumerate(('cross-before','cross-frame')):
        c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',
                                   parameters={'crossing_frame':bool(i)}))
        z = c.cross
        path = OUT/f'{name}.glb'
        if '--reload' not in sys.argv:
            c.foundation()
            c.longitudinal()
            c.transept()
            parts = [p for p in c.placements if abs(p.position[2]-z)<8]
            export_mesh_artifact(compile_document(BuildDocument(ARCHITECT,c.request,parts)).scene,path)
        tri,rgb,boxes = geometry(path)
        print(name,len(boxes),len(tri),'clear',clear(boxes,z),'bearings',bearings(boxes,c))
        assert clear(boxes,z) and bearings(boxes,c)==bool(i)
        for j,(label,eye,center,span,cut) in enumerate([
            ('exterior',[1,.36,-.48],[0,19,z],64,None),
            ('interior',[.16,-.2,-1],[0,11,z],30,(2,z-3.9)),
            ('section',[-1,0,0],[0,15,z],46,(0,0))]):
            im = view(tri,rgb,eye,center,span,(900,645),cut)
            im.save(OUT/f'{name}-{label}.png')
            sheet.paste(im.resize((600,430),Image.Resampling.LANCZOS),(600*i,460*j))
            ImageDraw.Draw(sheet).text((600*i+10,460*j+433),f'{name} / {label}',font_size=17)
    sheet.save(OUT/'crossing.png')
    sheet.resize((800,920)).save(OUT/'cross-review.png')


if __name__=='__main__':
    main()
