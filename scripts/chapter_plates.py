"""python -m scripts.chapter_plates [--reload]"""
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, build, projection
from core.architecture.io import export_mesh_artifact
from core.architecture.grammar import Bounds, paved_below
from .cathedral_plates import OUT, geometry, view

Z = -9.3648
EDGE = 30.6184


def passage(boxes):
    route = Bounds((28,.45,Z-.68),(EDGE+8,2.55,Z+.68))
    return paved_below(route,boxes) and not any(route.intersects(b) for b in boxes)


def compare():
    plate = Image.new('RGB',(1440,1560),'#252931')
    for col,name in enumerate(('garth','chapter')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        clear = passage([Bounds(*b) for b in boxes if b[0,1]<2.55])
        print(name,len(boxes),len(tri),'chapter passage',clear)
        assert clear == bool(col)
        keep = tri[:,:,0].min(axis=1)>13.9
        tri,rgb = tri[keep],rgb[keep]
        size = (1200,800)
        ext = view(tri,rgb,[.64,.56,-1],[27,2,Z],30,size)
        section = view(tri,rgb,[0,0,-1],[31,3,Z],19,size,(2,Z))
        eye,target = ([EDGE+.9,1.65,Z],[EDGE+5,4.5,Z]) if col else ([28.1,1.65,Z-6],[28.1,2.8,Z])
        d,ids = projection.perspective(tri,eye,target,*size,hfov=93)
        color = rgb[ids]*(.52+.77*np.exp(-d/8))[:,:,None]
        color[ids<0] = (236,231,217)
        inside = Image.fromarray(color.clip(0,255).astype('uint8'))
        for i,(label,im) in enumerate([('exterior',ext),('interior',inside),('section',section)]):
            im.save(OUT/f'{name}-chapter-{label}.png')
            x,y = col*720,i*520
            plate.paste(im.resize((720,480),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+16,y+490),f'{name.upper()} / {label.upper()}',font_size=18)
    plate.save(OUT/'chapter.png')
    plate.resize((864,936)).save(OUT/'chapter-review.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral',detail='concept',seed=41,
                                    parameters={'cloister':True}))
        assert result.quality.status=='pass', [c for c in result.quality.checks if c.status=='fail'][:4]
        court = [b for b in result.scene.blocks if b.mesh.centroid[0]>14]
        export_mesh_artifact(SimpleNamespace(blocks=court),OUT/'chapter.glb')
    compare()
