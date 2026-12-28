"""python -m scripts.garth_plates [--reload]"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, build, projection
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view, clear_nave


def compare():
    plate = Image.new('RGB', (1600, 1632), '#262932')
    for col,name in enumerate(('web','garth')):
        tri, rgb, boxes = geometry(OUT / f'{name}.glb')
        print(name, len(boxes), len(tri), clear_nave(boxes))
        assert clear_nave(boxes)
        mid = tri.mean(axis=1)
        size = (1280,800)
        exterior = view(tri,rgb,[.82,.65,-.55],[7,17,-3],100,size)
        mask = (mid[:,0]>16.1184) & (mid[:,0]<18) & (mid[:,1]<8)
        section = view(tri[mask],rgb[mask],[-1,0,0],[16,2.5,-9.3648],20,size)
        d,ids = projection.perspective(tri,[8,2,-9.3648],[16,2.55,-9.3648],*size,hfov=78)
        color = rgb[ids]*(.65+.5*np.exp(-d/20))[:,:,None]
        color[ids<0] = (236,231,217)
        inside = Image.fromarray(color.clip(0,255).astype('uint8'))
        for row,(label,im) in enumerate([('exterior',exterior),('aisle',inside),('section',section)]):
            im.save(OUT / f'{name}-court-{label}.png')
            x,y = 800*col,544*row
            plate.paste(im.resize((800,500),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+16,y+510),f'{name.upper()} / {label.upper()}',font_size=19)
    plate.save(OUT/'garth.png')
    plate.resize((900,918)).save(OUT/'garth-review.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', seed=41,
                                    parameters={'cloister':True}))
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene,OUT/'garth.glb')
    compare()
