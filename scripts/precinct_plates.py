"""python -m scripts.precinct_plates [--reload]"""
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw
import trimesh

from core.architecture import BuildRequest, build, export_mesh_artifact
from core.architecture.precinct import defects
from .castle_plates import geometry, view
from .pagoda_plates import OUT

REQUEST = BuildRequest(product='japanese-pagoda', seed=41, parameters={'precinct': True})


def inspect(path, setting="open"):
    scene = trimesh.load_scene(path, process=False)
    parts = []
    pierced = 0
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        v = trimesh.transform_points(mesh.vertices, transform)
        lo, hi = v.min(0), v.max(0)
        role = node.split('.')[-2]
        if node.startswith('hall.'):
            solid = trimesh.Trimesh(v, mesh.faces)
            assert solid.is_volume, node
            if role == 'hashira':
                assert solid.euler_number == 0
                pierced += 1
        parts.append(SimpleNamespace(id=node, role=role, vertices=v, position=(lo+hi)/2, dimensions=hi-lo))
    assert pierced == 6
    issues = list(defects(parts,-15.5,setting=setting))
    assert not issues, issues[:5]
    print(sum(p.id.startswith('hall.') for p in parts), 'hall solids;', pierced, 'pierced posts')
    return parts


def compare(hips=True):
    prefix = 'hips' if hips else 'precinct'
    plate = Image.new('RGB', (1200, 1640), '#282633')
    for i,name in enumerate(('precinct','hips') if hips else ('frame','precinct')):
        path = OUT / f'{name}.glb'
        tri, rgb, boxes = geometry(path)
        print(name, len(boxes), 'members;', len(tri), 'faces')
        frame, paint, _ = geometry(path, ('pantile','crest','shoji','kumiko','eave_roof','panel','door','lattice'))
        offset = 1 if hips else i
        x = -15.5*offset
        low = (frame[:,:,1].mean(1)<8) & (abs(frame[:,:,0].mean(1)-x)<8) & (frame[:,:,2].mean(1)>-7)
        size = (1200,760)
        views = [
            ('exterior', view(tri,rgb,[-.55,.36,-1],[-8*offset,14,0],67,size)),
            ('approach', view(tri,rgb,[-.48,.26,-1],[x,3.7,-2*offset],23,size)),
            ('interior', view(frame[low],paint[low],[.44,.33,-1],[x,3.4,0],17,size)),
            ('section', view(tri,rgb,[0,0,-1],[x,4,0],15,size,(2,-.01))),
        ]
        for row,(label,image) in enumerate(views):
            image.save(OUT / f'{prefix}-{name}-{label}.png')
            a,b = i*600,row*410
            plate.paste(image.resize((600,380), Image.Resampling.LANCZOS),(a,b))
            ImageDraw.Draw(plate).text((a+12,b+383),f'{name} / {label}',font_size=18)
    plate.save(OUT / f'{prefix}.png')


if __name__ == '__main__':
    path = OUT / 'hips.glb'
    if '--reload' not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        result = build(REQUEST)
        assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
        export_mesh_artifact(result.scene,path)
    inspect(path)
    compare()
