"""python -m scripts.gallery_plates [--reload] — two bays over the aisle."""
import sys
from PIL import Image, ImageDraw
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view
from .lancet_plates import PITCH, Z


A, B = Z-PITCH/2, Z+1.5*PITCH


def export(path,walk):
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'gallery':walk}))
    c.longitudinal()
    excerpt = [p for p in c.placements if A-.28 <= p.position[2] <= B+.28 and
               Bounds.of(p).high[0]>4.7 and Bounds.of(p).low[0]<7.5 and
               Bounds.of(p).high[1]>12.64 and Bounds.of(p).low[1]<15.58 and p.role not in ("glazing","window_tracery","facade_mullion")]
    export_mesh_artifact(compile_document(BuildDocument(ARCHITECT,c.request,excerpt)).scene,path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sheet = Image.new('RGB',(1080,1200),'#23272a')
    for i,name in enumerate(('bare','walk')):
        path = OUT/f'triforium-{name}.glb'
        if '--reload' not in sys.argv:
            export(path,bool(i))
        tri,rgb,boxes = geometry(path)
        lane = Bounds((5.82,13.57,A),(6.48,15.57,B))
        stones = [Bounds(*b) for b in boxes]
        hits = [b for b in stones if lane.intersects(b)]
        print(name,len(boxes),len(tri),'paved',paved_below(lane,stones),'hits',hits[:3])
        assert paved_below(lane,stones)==bool(i) and not hits
        for j,(label,eye,center,span,cut) in enumerate([
            ('exterior',[1,-.27,-.42],[6,13.9,Z+1.5],8,None),
            ('interior / walk',[.32,.55,-1],[6,14,Z+1],5,(2,A+.42)),
            ('section',[.12,0,-1],[6,14,Z],5,(2,Z-.05))]):
            im = view(tri,rgb,eye,center,span,(810,555),cut)
            sheet.paste(im.resize((540,370),Image.Resampling.LANCZOS),(540*i,400*j))
            ImageDraw.Draw(sheet).text((540*i+10,400*j+373),f'{name} / {label}',font_size=17)
    sheet.save(OUT/'triforium.png')


if __name__=='__main__':
    main()
