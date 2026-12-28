"""python -m scripts.mon_plates [--reload]"""
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from core.architecture import build, export_mesh_artifact
from .precinct_plates import REQUEST, OUT, geometry, view


def verify(path,boxes):
    scene = trimesh.load_scene(path,process=False)
    groups = {}
    for node in scene.graph.nodes_geometry:
        if not node.startswith('mon.'):
            continue
        matrix,key = scene.graph[node]
        raw = scene.geometry[key]
        mesh = trimesh.Trimesh(trimesh.transform_points(raw.vertices,matrix),raw.faces)
        assert mesh.is_volume, node
        role = node.split('.')[-2]
        if role == 'monpost':
            assert mesh.euler_number == 0
        groups.setdefault(role,[]).append(mesh)
    assert len(groups['monpost']) == 4
    for role,base,n in [('monpost','pad',1),('capbeam','monpost',2),('king','capbeam',1),
                        ('munagi','king',2),('keta','capbeam',2)]:
        for m in groups[role]:
            def seated(b):
                overlap = np.minimum(m.bounds[1],b.bounds[1])-np.maximum(m.bounds[0],b.bounds[0])
                return abs(m.bounds[0,1]-b.bounds[1,1])<1e-5 and min(overlap[::2])>.1
            assert sum(map(seated,groups[base])) == n, role
    for m in groups['common']:
        # Two full-width landing strips on the same soffit plane.
        x = m.centroid[0]
        for role in ('munagi','keta'):
            b = min(groups[role],key=lambda b:abs(b.centroid[2]-m.centroid[2]))
            assert b.bounds[0,0]<x-.06<x+.06<b.bounds[1,0]
            def heights(mesh):
                v = mesh.vertices
                return v[:,1]+.5*abs(v[:,2]+17)
            assert abs(heights(m).min()-heights(b).max())<1e-5
    lo,hi = boxes.transpose(1,0,2)
    overlap = np.minimum(hi,[-14.75,2.445,-14.4])-np.maximum(lo,[-16.25,.045,-20])
    assert not (overlap>1e-5).all(1).any()
    paving = overlap[abs(hi[:,1]-.045)<1e-5]
    assert np.isclose(np.maximum(paving[:,::2],0).prod(1).sum(),8.4)
    print(sum(map(len,groups.values())),'solids;',len(groups['common'])*2,'rafter seats; clear paved approach')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if '--reload' not in sys.argv:
        result = build(REQUEST)
        assert result.quality.status=='pass'
        export_mesh_artifact(result.scene,OUT/'mon.glb')
    plate = Image.new('RGB',(1200,1290),'#282633')
    for col,name in enumerate(('screens-open','mon')):
        path = OUT/f'{name}.glb'
        tri,rgb,boxes = geometry(path)
        print(name,len(boxes),len(tri))
        if col:
            verify(path,boxes)
        for i,(label,eye,center,span,cut) in enumerate([
                ('exterior',[.66,.48,-1],[-15.5,2.5,-14],14,None),
                ('interior',[.4,-.32,-1],[-15.5,2.6,-17],8,None),
                ('section',[-1,0,0],[-15.5,2.5,-15],10,(0,-17.31))]):
            if i==1:
                tri,rgb,_ = geometry(path,('pantile',))
                keep = tri[:,:,2].mean(1)<-14.35
                tri,rgb = tri[keep],rgb[keep]
                if not col:
                    continue
            if i==2:
                tri,rgb,_ = geometry(path)
            im = view(tri,rgb,eye,center,span,(1200,800),cut)
            im.save(OUT/f'{name}-mon-{label}.png')
            x,y = col*600,i*430
            plate.paste(im.resize((600,400),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+12,y+404),name+' / '+label,font_size=17)
            if col and i==1:
                detail = view(tri,rgb,[.7,.45,-1],[-13.7,3.5,-18.2],3.6,(600,400))
                plate.paste(detail,(0,y))
                ImageDraw.Draw(plate).text((12,y+404),'through tie / eave seat',font_size=17)
    plate.save(OUT/'mon.png')


if __name__=='__main__':
    main()
