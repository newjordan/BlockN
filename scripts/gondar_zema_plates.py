"""python -m scripts.gondar_zema_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_zema import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(upper='ad5628',lower='713420',juniper='da8144',wedge='ffbd32',lapis='22448c',milk='fff1cc',gold='ffbf28',clay='b46339',earth='ad8252',
                  straw='e4b061',honey='d89249',reed='f5c57b',umber='72391f',red='c2321e',
                  ivory='ffedc1',ink='231b20',brass='ffc236',cane='e1a857',rib='7a3820')
    name = 'gondar_zema'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.28,.54,-1],[0,19,-5],182,None),
             ('interior',[.42,.38,-1],[0,27,7],62,(2,-5)),
             ('section',[0,0,-1],[0,38,0],83,(2,0)),
             ('joinery',[.5,.48,-1],[0,32,-24],17,None)]
    x,y,z = tri.mean(1).T.copy()
    central = np.hypot(x,z)<31
    front = np.zeros(len(r),bool)
    # Reload preserves contiguous triangles of each node, not node order.
    import trimesh
    scene = trimesh.load_scene(path,process=False)
    start = 0
    for node in scene.graph.nodes_geometry:
        end = start+len(scene.geometry[scene.graph[node][1]].faces)
        if 81 <= int(node.split(".")[-1]) <= 84:
            front[start:end] = True
        start = end
    def filters(i):
        if i==3:
            tri[r=='upper',:,1] += 4
            tri[r=='lower',:,0] -= 3
            tri[r=='wedge',:,2] -= 4
            return front&np.isin(r,['upper','lower','juniper','wedge'])
        if i==2:
            return central
        if i==1:
            return central&(y<41)&~np.isin(r,['earth','clay','tread','reed','straw','honey','umber','rib'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
