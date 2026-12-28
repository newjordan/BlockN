"""python -m scripts.amado_plates [--reload]"""
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build, export_mesh_artifact
from core.architecture.machiya import PRODUCT
from .castle_plates import geometry, view
from .pagoda_plates import OUT
from .street_plates import inspect


def verify(path, boxes, state):
    nodes = trimesh.load_scene(path, process=False).graph.nodes_geometry
    roles = np.array([n.split('.')[-2] for n in nodes])
    boards = boxes[roles == 'shutter']
    assert len(boards) == (72 if state == 'closed' else 0)
    for lo, hi in boards:
        # Lift, tip the foot out about the top centre, then lower free.
        # Bound each 10 mm strip over the whole tilt (sin=0.054).
        frame = boxes[np.isin(roles, ["mullion", "track", "guide"])]
        def clear(a, b):
            overlap = np.minimum(frame[:,1], b)-np.maximum(frame[:,0], a)
            assert not (overlap > 2e-6).all(axis=1).any()
        clear(lo, hi+[0,.04,0])
        top = hi[1]+.04
        for d in np.arange(0,1.8,.01):
            back = hi[2]-.054*d
            front = lo[2]-.054*(d+.01)
            low, high = top-d-.012, top-.996*d+.002
            clear([lo[0],low,front], [hi[0],high,hi[2]])
            clear([lo[0],low-.09,front], [hi[0],high,back])
        tracks = boxes[roles == 'track']
        overlap = np.minimum(tracks[:,1],hi)-np.maximum(tracks[:,0],lo)
        assert ((overlap[:,0] > hi[0]-lo[0]-2e-6) & (overlap[:,2] > .03999)
                & (abs(tracks[:,1,1]-lo[1]) < 2e-6)).any()
    print(len(boards), 'seated boards with clear lift, tilt and drop')


def main():
    sheet = Image.new('RGB', (1200,1290), '#27222a')
    for col,state in enumerate(('open','closed')):
        name = 'amado-'+state
        path = OUT/f'{name}.glb'
        if '--reload' not in sys.argv:
            r = build(BuildRequest(product=PRODUCT,seed=17,parameters={'row':True,'shutters':state}))
            assert r.quality.status == 'pass', r.quality
            export_mesh_artifact(r.scene,path)
        tri,rgb,boxes = geometry(path)
        print(name,len(boxes),'members',len(tri),'faces')
        inspect(path)
        verify(path,boxes,state)
        for i,(label,eye,center,span,cut) in enumerate([
                ('exterior',[.45,.35,-1],[0,2,-6],22,None),
                ('interior',[.29,.24,1],[-.55,1.6,-8],6.5,None),
                ('section',[-1,.12,-.28],[-2.25,1.35,-8.25],4.3,(0,-2.25))]):
            faces, colors = tri, rgb
            if i:
                keep = (tri[:,:,2].min(axis=1) < -7.1) & (tri[:,:,0].max(axis=1)<3)
                keep &= tri[:,:,0].min(axis=1)>-3
                faces, colors = tri[keep],rgb[keep]
            image = view(faces,colors,eye,center,span,(1200,800),cut)
            image.save(OUT/f'{name}-{label}.png')
            x,y = col*600,i*430
            sheet.paste(image.resize((600,400),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+12,y+404),f'{name} / {label}',font_size=17)
    sheet.save(OUT/'amado.png')


if __name__ == '__main__':
    main()
