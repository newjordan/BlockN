"""python -m scripts.azekura_access_plates [--reload]"""
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.azekura import PRODUCT
from .castle_plates import geometry, view
from .pagoda_plates import OUT


def verify(path, boxes):
    nodes = trimesh.load_scene(path, process=False).graph.nodes_geometry
    low, high = boxes.transpose(1,0,2)
    # Measure paving area including the multiple boards inside the door.
    for i in range(12):
        h = min(i+1,8)*1.46/8
        lo = np.array([-.4,h,-6.36+.30*i])
        hi = lo+[.8,1.80,.30]
        overlap = np.minimum(high,hi)-np.maximum(low,lo)
        assert not (overlap>1e-5).all(axis=1).any(), i
        beds = overlap[np.abs(high[:,1]-h)<1e-5]
        assert np.isclose(np.maximum(beds[:,[0,2]],0).prod(axis=1).sum(),.24), i
    scene = trimesh.load_scene(path, process=False)
    count = 0
    for n in nodes:
        if '.stringer.' not in n:
            continue
        m,key = scene.graph[n]
        mesh = scene.geometry[key].copy().apply_transform(m)
        mesh = trimesh.Trimesh(mesh.vertices, mesh.faces)
        assert mesh.is_volume
        for i in range(7):
            top = (i+1)*1.46/8-.06
            seat = (mesh.face_normals[:,1]>.999) & (abs(mesh.triangles_center[:,1]-top)<1e-5)
            assert np.isclose(mesh.area_faces[seat].sum(),.16*.30)
            count += 1
    assert count == 14
    print('12 paved clear prisms; 14 tread seats')


def main():
    sheet = Image.new('RGB', (1200,1290), '#27222a')
    for col,name in enumerate(('access-before','access')):
        path = OUT/f'{name}.glb'
        if '--reload' not in sys.argv:
            r = build(BuildRequest(product=PRODUCT,seed=17,parameters={'access_stair':bool(col)}))
            assert r.quality.status == 'pass'
            export_mesh_artifact(r.scene,path)
        tri,rgb,boxes = geometry(path)
        print(name,len(boxes),'members',len(tri),'faces')
        if col:
            verify(path, boxes)
        for i,(label,eye,center,span,cut) in enumerate([
                ('exterior',[.72,.42,-1],[0,3,-.9],16,None),
                ('interior',[-.55,.8,-1],[0,1.7,-3],8,(0,-.45)),
                ('section',[-1,.03,0],[0,1.85,-3.9],6.4,(0,.46))]):
            if i == 1:
                tri,rgb,_ = geometry(path,('tile','gable','rafter','tie'))
            image = view(tri,rgb,eye,center,span,(1200,800),cut)
            image.save(OUT/f'{name}-{label}.png')
            x,y = col*600,i*430
            sheet.paste(image.resize((600,400),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+12,y+404),f'{name} / {label}',font_size=17)
    sheet.save(OUT/'access.png')


if __name__ == '__main__':
    main()
