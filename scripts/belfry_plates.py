"""python -m scripts.belfry_plates [--reload]"""
import sys
from types import SimpleNamespace
import trimesh
from PIL import Image, ImageDraw
from core.architecture import build, export_mesh_artifact
from core.architecture.precinct import bell_supported
from .precinct_plates import REQUEST, OUT, geometry, view


def inspect(path):
    scene = trimesh.load_scene(path, process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        if not node.startswith('bell.'):
            continue
        matrix,key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(matrix)
        mesh.merge_vertices(merge_norm=True,merge_tex=True)
        assert mesh.is_volume, (node,mesh.volume)
        role = node.split('.')[-2]
        if role == 'bellpost':
            assert mesh.euler_number == 0
        parts.append(SimpleNamespace(id=node,role=role,position=mesh.bounds.mean(0),dimensions=mesh.extents))
    assert bell_supported(parts)
    print(len(parts),'belfry solids; suspension seated')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'belfry.glb'
    if '--reload' not in sys.argv:
        result = build(REQUEST)
        assert result.quality.status=='pass', [c for c in result.quality.checks if c.status=='fail']
        export_mesh_artifact(result.scene,path)
    inspect(path)
    plate = Image.new('RGB',(1120,1260),'#242732')
    for col,name in enumerate(('hips','belfry')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        print(name,len(boxes),len(tri))
        for row,(label,eye,center,span,cut) in enumerate([
                ('court',[-.4,.52,-1],[-19,3,-5],22,None),
                ('exterior',[.63,.28,-1],[-23.5,2.72,-9],10,None),
                ('interior',[.54,-.26,-1],[-23.5,2.4,-9],6,(2,-10.25)),
                ('section',[0,0,-1],[-23.5,2.72,-9],10,(2,-9.01))]):
            if col==0 and row:
                continue
            im = view(tri,rgb,eye,center,span,(1120,780),cut)
            x,y = (560*col,0) if not row else ((row-1)%2*560,420*((row+1)//2))
            plate.paste(im.resize((560,390),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(plate).text((x+12,y+394),name+' / '+label,font_size=17)
    frame,paint,_ = geometry(path,('bellroof',))
    im = view(frame,paint,[.6,.56,-1],[-23.5,3.5,-9],5,(1120,780),(2,-10.35))
    plate.paste(im.resize((560,390),Image.Resampling.LANCZOS),(560,840))
    ImageDraw.Draw(plate).text((572,1234),'exposed saddle and yoke',font_size=17)
    plate.save(OUT/'belfry.png')


if __name__=='__main__':
    main()
