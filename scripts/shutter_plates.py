"""python -m scripts.shutter_plates [--reload] — compare both travel limits."""
import sys

import numpy as np
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.kura import PRODUCT
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def inspect(boxes, state):
    lo, hi = boxes.transpose(1,0,2)
    shoes = boxes[np.isclose(lo[:,1],.28) & np.isclose(hi[:,1],.36)]
    assert len(shoes) == 2
    for a,b in shoes:
        assert np.any(np.isclose(hi[:,1],a[1]) & (lo[:,0] <= a[0]) & (hi[:,0] >= b[0])
                      & (lo[:,2] <= a[2]) & (hi[:,2] >= b[2]))
        seated = np.isclose(lo[:,1],b[1]) & (lo[:,0] >= a[0]) & (hi[:,0] <= b[0])
        assert seated.sum() == 5 and np.allclose(hi[seated,1],2.57)
    overlap = np.minimum(hi,[.65,2.51,-2.67])-np.maximum(lo,[-.65,.28,-3.46])
    hits = (overlap > 1e-5).all(axis=1).sum()
    assert hits == (0 if state == 'open' else 18)
    print(state, 'seated shoes', len(shoes), 'passage intersections', hits)


def main():
    plate = Image.new('RGB',(1280,1335),'#27242a')
    for col,state in enumerate(('shut','open')):
        path = OUT / f'shutters-{state}.glb'
        if '--reload' not in sys.argv:
            result = build(BuildRequest(product=PRODUCT,seed=17,parameters={'sliding-doors':state}))
            assert result.quality.status == 'pass', result.quality
            export_mesh_artifact(result.scene,path)
        tri,rgb,boxes = geometry(path)
        print(len(boxes),'members',len(tri),'faces')
        inspect(boxes,state)
        frame,color,_ = geometry(path,('tile','core','plaster','diamond','joint_bed'))
        for row,(label,t,c,eye,center,span,cut) in enumerate([
                ('exterior',tri,rgb,[.54,.28,-1],[0,2.55,0],12,None),
                ('interior',frame,color,[.12,.17,1],[0,1.7,-3],6,None),
                ('threshold section',tri,rgb,[-1,.19,-.65],[0,1.37,-3.14],4.8,(0,0))]):
            image = view(t,c,eye,center,span,(1280,820),cut)
            x,y = col*640,row*445
            plate.paste(image.resize((640,410),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+14,y+415),f'{state} / {label}',font_size=18)
    plate.save(OUT/'shutters.png')


if __name__ == '__main__':
    main()
