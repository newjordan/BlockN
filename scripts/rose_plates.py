"""python -m scripts.rose_plates [--reload] — west front study."""
import sys
from types import SimpleNamespace
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view


def inspect(path):
    scene = trimesh.load_scene(path, process=False)
    area = 0
    counts = [0,0]
    for node in scene.graph.nodes_geometry:
        if not any(f'.{role}.' in node for role in ('rose_tracery','glazing')):
            continue
        mat,key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(mat)
        if np.max(abs(mesh.bounds - [0,16.625,-26.752]) / [3.63,3.63,.225]) > 1:
            continue
        mesh.merge_vertices(merge_norm=True, merge_tex=True)
        assert mesh.is_volume, node
        counts['.glazing.' in node] += 1
        area += mesh.volume / mesh.extents[2]
    print('west wheel stone/glass', counts, 'projected area', area)
    assert np.isclose(area,40*3.6288**2*np.sin(np.pi/40))


def compare():
    sheet = Image.new('RGB',(1500,1812),'#262932')
    for col,name in enumerate(('garth','rose')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        print(name,len(boxes),len(tri))
        mid = tri.mean(axis=1)
        center = [0,16.625,-26.752]
        # Highlight the two glass faces by their physical recess.
        glass = np.isclose(abs(mid[:,2]-center[2]), .00784, atol=2e-6)
        rgb[glass] *= [.42,.86,1.43]
        for row,(label,mask,eye,span,cut) in enumerate([
            ('exterior',mid[:,2]<-19,[-.24,.1,-1],17,None),
            ('interior',mid[:,2]<-26.3,[0,0,1],11,None),
            ('section',abs(mid[:,2]+26.752)<.6,[-1,0,.59],10,(0,0)),
        ]):
            im = view(tri[mask],rgb[mask],eye,center,span,(1250,930),cut)
            im.save(OUT/f'{name}-wheel-{label}.png')
            x,y = col*750,row*604
            sheet.paste(im.resize((750,558),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+16,y+569),f'{name.upper()} / WEST ROSE / {label.upper()}',font_size=18)
    sheet.save(OUT/'rose.png')
    sheet.resize((750,906)).save(OUT/'rose-review.png')


if __name__ == '__main__':
    path = OUT/'rose.glb'
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral',detail='concept',seed=41,
                                    parameters={'cloister':True}))
        assert result.quality.status=='pass', [c for c in result.quality.checks if c.status=='fail']
        front = [b for b in result.scene.blocks if b.mesh.bounds[0,2]<-19]
        export_mesh_artifact(SimpleNamespace(blocks=front),path)
    inspect(path)
    compare()
