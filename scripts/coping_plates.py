"""python -m scripts.coping_plates [--reload]"""
import sys
from PIL import Image, ImageDraw
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view


if __name__ == '__main__':
    station = -20.352 + 3*3.1392
    if '--reload' not in sys.argv:
        c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept', seed=41))
        c.pier(c.n,station,c.b,c.h*.158)
        c.buttress(c.n,station,1)
        result = compile_document(BuildDocument(ARCHITECT,c.request,c.placements))
        export_mesh_artifact(result.scene,OUT/'saddles.glb')
    sheet = Image.new('RGB',(1200,1470),'#252931')
    for col,name in enumerate(('flyers','saddles')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        print(name,len(boxes),len(tri))
        mid = tri.mean(axis=1)
        mask = (abs(mid[:,2]-station)<.34)&(mid[:,0]>5.49)&(mid[:,0]<12.06)&(mid[:,1]>12.8)
        for row,(title,eye,center,span,cut) in enumerate([
            ('exterior',[.75,.75,-1],[8.8,16.2,station],14,None),
            ('interior',[-.45,-.55,1],[8.8,16.2,station],14,None),
            ('section',[-1,.19,-.32],[8,19.5,station],2,(0,8)),
        ]):
            im = view(tri[mask],rgb[mask],eye,center,span,(1200,900),cut)
            im.save(OUT/f'{name}-bond-{title}.png')
            x,y = col*600,row*490
            sheet.paste(im.resize((600,450),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+16,y+458),f'{name.upper()} / {title.upper()}',font_size=17)
    sheet.save(OUT/'saddles.png')
    sheet.resize((720,882)).save(OUT/'saddles-review.png')
