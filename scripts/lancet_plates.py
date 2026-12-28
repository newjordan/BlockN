"""python -m scripts.lancet_plates [--reload] — three nave bays."""
import sys
from types import SimpleNamespace
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from core.architecture import BuildRequest, build
from core.architecture.cathedral import pointed_arc
from core.architecture.io import export_mesh_artifact
from .cathedral_plates import OUT, geometry, view


PITCH = (19.2+20.352-8.16)/10
Z = -20.352+2.5*PITCH


def inspect(path):
    scene = trimesh.load_scene(path, process=False)
    area = 0
    counts = [0,0,0]
    for node in scene.graph.nodes_geometry:
        for i,role in enumerate(('facade_mullion','window_tracery','glazing')):
            if f'.{role}.' in node:
                break
        else:
            continue
        mat,key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(mat)
        if np.max(abs(mesh.bounds-[5.184,17.5,Z])/[.12,3.26,1.36]) > 1:
            continue
        mesh.merge_vertices(merge_norm=True, merge_tex=True)
        assert mesh.is_volume, node
        counts[i] += 1
        area += mesh.volume/mesh.extents[0]
    half = PITCH*.43
    arc = pointed_arc(half-.448*.44,half*1.58-.448*.44,8)+[0,6.5-half*1.58]
    print('central bay shaft/fork/glass', counts, 'projected area', area)
    assert all(counts) and np.isclose(area,np.trapezoid(arc[:,1],arc[:,0]))


def compare():
    sheet = Image.new('RGB',(1500,1812),'#262932')
    for col,name in enumerate(('garth','lancets')):
        tri,rgb,boxes = geometry(OUT/f'{name}.glb')
        print(name,len(boxes),len(tri))
        mid = tri.mean(axis=1)
        glass = np.isclose(abs(mid[:,0]-5.184), .00784, atol=2e-6)
        rgb[glass] *= [.42,.86,1.43]
        for row,(label,mask,eye,span,cut) in enumerate([
            ('exterior',mid[:,0]>3,[1,.22,-.36],14,None),
            ('interior',mid[:,0]>1,[-1,0,.09],10,None),
            ('section',np.max(abs(tri[:,:,0]-5.184),axis=1)<.24,[.65,0,-1],5.6,(2,Z)),
        ]):
            im = view(tri[mask],rgb[mask],eye,[5.184,18.9 if row==2 else 17.5,Z],span,(1250,930),cut)
            im.save(OUT/f'{name}-lights-{label}.png')
            x,y = col*750,row*604
            sheet.paste(im.resize((750,558),Image.Resampling.LANCZOS),(x,y))
            ImageDraw.Draw(sheet).text((x+16,y+569),f'{name.upper()} / CLERESTORY / {label.upper()}',font_size=18)
    sheet.save(OUT/'lancets.png')
    sheet.resize((750,906)).save(OUT/'lancets-review.png')


if __name__ == '__main__':
    path = OUT/'lancets.glb'
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral',detail='concept',seed=41,
                                    parameters={'cloister':True}))
        assert result.quality.status=='pass', [c for c in result.quality.checks if c.status=='fail']
        bays = [b for b in result.scene.blocks if abs(b.mesh.centroid[2]-Z)<1.6*PITCH
                and b.mesh.centroid[0]>0 and 10<b.mesh.centroid[1]<26]
        export_mesh_artifact(SimpleNamespace(blocks=bays),path)
    inspect(path)
    compare()
