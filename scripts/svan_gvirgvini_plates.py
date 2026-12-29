"""python -m scripts.svan_gvirgvini_plates [--reload]"""
import sys
import numpy as np
from core.architecture.svan_gvirgvini import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tongue='d87e29',socket='8b3520',drift='1fb6ad',snow='eef6ff',slate='3e5163',
                  log='894426',honey='c27238',ivory='fff3d9',ochre='ffc031',red='b32110',
                  coal='271614',seat='dfa349',post='9d4718',brace='e7a745',hearth='443e39')
    name = 'svan_gvirgvini'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    # Separate coincident bearing faces by selecting complete exported members.
    import trimesh
    scene = trimesh.load_scene(path,process=False)
    crown = []
    for node in scene.graph.nodes_geometry:
        matrix,key = scene.graph[node]
        mesh = scene.geometry[key]
        crown.extend([matrix[1,3]+mesh.bounds[0,1]>32.25]*len(mesh.faces))
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    center = (abs(x)<22.4)&(z>-.5)
    views = [('exterior',[.35,.66,-1],[0,10,4],131,None),
             ('interior',[.35,.42,-1],[0,14,22],51,None),
             ('section',[0,0,-1],[0,17,22],52,None),
             ('joinery',[.52,.86,-1],[0,34,22],19,None)]
    def filters(i):
        if i==3:
            mask = center&np.array(crown)&np.isin(r,['tongue','socket','drift'])
            for role,lift in [('socket',0),('drift',2.5)]:
                take = mask&(r==role)
                tri[take] += np.column_stack((1.5*np.sign(x[take]),np.full(take.sum(),lift),1.5*np.sign(z[take]-22)))[:,None,:]
            return mask
        if i==2:
            return center&(z>21.99)
        if i==1:
            return center&(z>14+.42*x)&(y<31)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
