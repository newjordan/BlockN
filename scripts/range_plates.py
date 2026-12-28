"""python -m scripts.range_plates [--reload]; preserve range-before.glb."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, build, projection
from core.architecture.io import export_mesh_artifact
from core.architecture.grammar import Bounds, paved_below
from .cathedral_plates import OUT, geometry, view


def compare():
    sheet = Image.new('RGB',(1440,1560),'#252931')
    for col,name in enumerate(('range-before','range')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        route = Bounds((-.75,.13,-5.98),(.75,2.43,5.98))
        blocks = [Bounds(*b) for b in boxes]
        assert paved_below(route,blocks) and not any(route.intersects(b) for b in blocks)
        print(name,len(boxes),'members',len(tri),'faces; paved clear route')
        size = (1200,800)
        ext = view(tri,rgb,[-1,.42,-.58],[0,3,0],16,size)
        section = view(tri,rgb,[0,0,-1],[0,4.6,0],8,size,(2,-.22))
        d,ids = projection.perspective(tri,[.2,1.65,-5.9],[.4,4.3,-1],*size,hfov=94)
        color = rgb[ids]*(.62+.68*np.exp(-d/8))[:,:,None]
        color[ids<0] = (236,231,217)
        inside = Image.fromarray(color.clip(0,255).astype('uint8'))
        for i,(label,im) in enumerate([('exterior',ext),('interior',inside),('section',section)]):
            im.save(OUT/f'{name}-{label}.png')
            x,y = col*720,i*520
            sheet.paste(im.resize((720,480),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+16,y+490),f'{name.upper()} / {label.upper()}',font_size=18)
    sheet.save(OUT/'range.png')
    sheet.resize((864,936)).save(OUT/'range-review.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cloister-walk',seed=23,width=5.6,height=6.5,depth=12))
        assert result.quality.status=='pass'
        export_mesh_artifact(result.scene,OUT/'range.glb')
    compare()
