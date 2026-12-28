"""python -m scripts.truss_plates [--reload] — chapter house roof."""
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.grammar import Bounds
from .chapter_plates import OUT, EDGE, Z, geometry, passage, view


def compare():
    sheet = Image.new('RGB',(1440,1560),'#252931')
    for col,name in enumerate(('chapter','truss')):
        path = OUT/f'{name}.glb'
        tri,rgb,boxes = geometry(path)
        assert passage([Bounds(*b) for b in boxes if b[0,1]<2.55])
        print(name,len(boxes),'members',len(tri),'faces; clear passage')
        for i,(label,eye,span,cut) in enumerate([
            ('exterior',[1,.65,-.8],18,None),
            ('interior',[-1,.35,-.57],13,(0,EDGE+2)),
            ('section',[-1,0,0],15,(0,EDGE+4.5))]):
            if i==1:
                tri,rgb,_ = geometry(path,('chapter_slate','chapter_frame') if not col else ('chapter_slate',))
            if i==2:
                tri,rgb,_ = geometry(path)
            mask = tri[:,:,0].min(1)>EDGE-.41
            if i==1:
                mask &= tri[:,:,1].min(1)>4.2
            im = view(tri[mask],rgb[mask],eye,[EDGE+4.5,6.55 if i==1 else 4.8,Z],span,(1200,800),cut)
            im.save(OUT/f'{name}-truss-{label}.png')
            x,y = col*720,i*520
            sheet.paste(im.resize((720,480),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+16,y+490),f'{name.upper()} / {label.upper()}',font_size=18)
    sheet.save(OUT/'truss.png')
    sheet.resize((864,936)).save(OUT/'truss-review.png')


if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral',detail='concept',seed=41,
                                    parameters={'cloister':True}))
        assert result.quality.status=='pass', [c for c in result.quality.checks if c.status=='fail'][:4]
        court = [b for b in result.scene.blocks if b.mesh.centroid[0]>14]
        export_mesh_artifact(SimpleNamespace(blocks=court),OUT/'truss.glb')
    compare()
