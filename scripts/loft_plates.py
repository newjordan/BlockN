"""python -m scripts.loft_plates [--reload]"""
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.machiya import PRODUCT
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def verify(path, boxes):
    nodes = trimesh.load_scene(path, process=False).graph.nodes_geometry
    steps = sorted((b for n,b in zip(nodes, boxes) if '.tread.' in n), key=lambda b:b[1,1])
    assert len(steps) == 10
    x, _, z = steps[0][0]
    for i in range(13):
        h = min(.45+.20*i, 2.45)
        lo = np.array([x+.08,h,z+.26*i])
        hi = lo+[.80,1.70,.26]
        overlap = np.minimum(hi, boxes[:,1])-np.maximum(lo, boxes[:,0])
        assert not (overlap>1e-5).all(axis=1).any(), i
        assert ((np.abs(boxes[:,1,1]-h)<1e-5) & (overlap[:,0]>.79999) & (overlap[:,2]>.25999)).any()
    print('13 paved clear prisms through landing')


def main():
    sheet = Image.new('RGB', (1200,1290), '#27222a')
    for col,name in enumerate(('loft-before','loft')):
        path = OUT/f'{name}.glb'
        if '--reload' not in sys.argv:
            r = build(BuildRequest(product=PRODUCT,height=6,seed=17,parameters={'loft':bool(col)}))
            assert r.quality.status == 'pass'
            export_mesh_artifact(r.scene,path)
        tri,rgb,boxes = geometry(path)
        print(name,len(boxes),'members',len(tri),'faces')
        if col:
            verify(path, boxes)
        for i,(label,eye,center,span,cut) in enumerate([
                ('exterior',[.65,.6,-1],[0,2.7,0],18,None),
                ('interior',[1,.43,-.58],[-1.3,2,-4.0],8,None),
                ('section',[-1,0,0],[-2.2,2.55,-4.8],8.3,(0,-2.65))]):
            if i == 1:
                tri,rgb,_ = geometry(path,('tile','gable','plaster','lath','lattice','rafter'))
            if i == 2:
                keep = tri[:,:,0].min(axis=1) < -1.701
                keep |= tri[:,:,0].max(axis=1) < -1.699
                tri,rgb = tri[keep],rgb[keep]
            image = view(tri,rgb,eye,center,span,(1200,800),cut)
            image.save(OUT/f'{name}-{label}.png')
            x,y = col*600,i*430
            sheet.paste(image.resize((600,400),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+12,y+404),f'{name} / {label}',font_size=17)
    sheet.save(OUT/'loft.png')


if __name__ == '__main__':
    main()
