"""python -m scripts.ward_plates [--reload] — Eltz undercroft ascent."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, projection
from core.architecture.compiler import compile_document
from core.architecture.germancastles import EIFEL, build_document
from core.architecture.burgeltz import ward_route
from core.architecture.grammar import Bounds, paved_below
from core.architecture.io import export_mesh_artifact
from .castle_plates import OUT, geometry, view
from .carriage_plates import audit


def ascent(tri, boxes):
    flags = [Bounds(a,b) for a,b in boxes if a[0]<-3 and b[0]>-10 and a[1]<9]
    lo, hi = tri.min(1), tri.max(1)
    for lane in ward_route():
        assert paved_below(lane, flags), lane
        a, b = np.array(lane.low)+1e-5, np.array(lane.high)-1e-5
        faces = tri[((hi > a) & (lo < b)).all(1)]
        for axis in range(3):
            faces = np.roll(faces, -1, axis=2)
            faces, _ = projection._clip_near(faces, a[axis])
            faces, _ = projection._clip_near(-faces, -b[axis])
            faces = -faces
        assert not len(faces), (lane, faces[:1])
    print('clear and paved:', len(list(ward_route())), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if '--reload' not in sys.argv:
        doc = build_document(BuildRequest(product=EIFEL, detail='concept', seed=41))
        export_mesh_artifact(compile_document(doc).scene, OUT/'ward.glb')
    sheet = Image.new('RGB',(1200,1360),'#23272a')
    for i,name in enumerate(('ward','carriage')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        print(name,len(boxes),len(tri),flush=True)
        if not i:
            audit(tri, boxes)
            ascent(tri, boxes)
        for j,(label,eye,center,span,cut) in enumerate([
            ('exterior',[-.55,.55,-1],[0,19,-5],121,None),
            ('interior',[-.15,.39,-1],[-3.65,8.4,-10],13,(2,-13.1)),
            ('section',[-1,0,0],[-3.65,9,-8],19,(0,-3.65)),
            ('gatehouse',[.04,.06,-1],[-3.65,8,-13.5],9,(2,-14.9)),
        ]):
            im=view(tri,rgb,eye,center,span,(1200,620),cut)
            im.save(OUT/f'{name}-ward-{label}.png')
            x,y=600*(1-i),j*340
            sheet.paste(im.resize((600,310),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+15,y+315),f'{name.upper()} / {label.upper()}',font_size=15)
    sheet.save(OUT/'ward.png')


if __name__ == '__main__':
    main()
