"""python -m scripts.slype_plates [--reload] — aisle and covered passage."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from core.architecture import projection
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.grammar import Bounds, paved_below
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view

Z = -9.3648


def clear(boxes):
    lane = Bounds((8,.45,Z-.65),(16.6,2.55,Z+.65))
    stones = [Bounds(*b) for b in boxes]
    return paved_below(lane,stones) and not any(lane.intersects(b) for b in stones)


def supported(boxes):
    for x in np.linspace(10.7,14.41,49):
        for z in (Z-.87,Z+.87):
            column = boxes[(boxes[:,0,0]<=x)&(boxes[:,1,0]>=x)&
                           (boxes[:,0,2]<=z)&(boxes[:,1,2]>=z)]
            top = .45
            for bottom,high in sorted(column[:,:,1].tolist()):
                if bottom > top+1e-5:
                    break
                top = max(high,top)
            if top < 3.1:
                return False
    return True


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sheet = Image.new('RGB',(1440,1560),'#252931')
    for i,name in enumerate(('slype-open','slype-vault')):
        path = OUT/f'{name}.glb'
        if '--reload' not in sys.argv:
            c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'cloister':True}))
            c.foundation()
            c.longitudinal()
            parts = [p for p in c.placements if 6<p.position[0]<18 and abs(p.position[2]-Z)<4
                     and p.position[1]<8 and (i or p.parameters.get('register')!='slype')]
            export_mesh_artifact(compile_document(BuildDocument(ARCHITECT,c.request,parts)).scene,path)
        tri,rgb,boxes = geometry(path)
        print(name,len(boxes),len(tri),'clear',clear(boxes),'supported',supported(boxes))
        assert clear(boxes) and supported(boxes)==bool(i)
        size = (1080,720)
        ext = view(tri,rgb,[.24,1,-.53],[12.6,3,Z],12,size)
        section = view(tri,rgb,[-1,0,0],[12,2.9,Z],9,size,(0,12.5))
        d,ids = projection.perspective(tri,[9.6,1.95,Z],[14,2.65,Z],*size,hfov=91)
        color = rgb[ids]*(.55+.63*np.exp(-d/7))[:,:,None]
        color[ids<0] = (236,231,217)
        inside = Image.fromarray(color.clip(0,255).astype('uint8'))
        for j,(label,im) in enumerate([('exterior',ext),('interior',inside),('section',section)]):
            im.save(OUT/f'{name}-{label}.png')
            sheet.paste(im.resize((720,480),Image.Resampling.LANCZOS),(720*i,520*j))
            ImageDraw.Draw(sheet).text((720*i+12,520*j+487),f'{name.upper()} / {label.upper()}',font_size=19)
    sheet.save(OUT/'slype.png')
    sheet.resize((720,780)).save(OUT/'slype-review.png')


if __name__=='__main__':
    main()
