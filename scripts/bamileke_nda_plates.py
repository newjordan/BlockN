"""python -m scripts.bamileke_nda_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bamileke_nda import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='ad5628',jamb='753922',lock='ffbd32',clay='b46339',earth='ad8252',
                  straw='e4b061',honey='d89249',reed='f5c57b',umber='72391f',red='c2321e',
                  ivory='ffedc1',ink='231b20',brass='ffc236',cane='e1a857',rib='7a3820')
    name = 'bamileke_nda'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.52,-1],[0,12,0],122,None),
             ('interior',[.46,.37,-1],[0,8,6],34,(2,-4)),
             ('section',[0,0,-1],[0,23,0],54,(2,0)),
             ('joinery',[.55,.62,-1],[0,14,-17],12,None)]
    x,y,z = tri.mean(1).T.copy()
    central = np.hypot(x,z)<23.1
    front = np.zeros(len(r),bool)
    # Reload preserves contiguous triangles of each node, not node order.
    import trimesh
    scene = trimesh.load_scene(path,process=False)
    start = 0
    for node in scene.graph.nodes_geometry:
        end = start+len(scene.geometry[scene.graph[node][1]].faces)
        if 2 <= int(node.split(".")[-1]) <= 8:
            front[start:end] = True
        start = end
    def filters(i):
        if i==3:
            tri[r=='head',:,1] += 2.6
            tri[r=='lock',:,2] -= 2.8
            return front&np.isin(r,['head','jamb','lock'])
        if i==2:
            return central
        if i==1:
            return central&~np.isin(r,['reed','straw','honey','umber','rib'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
