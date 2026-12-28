"""python -m scripts.daito_plates [--reload]"""
import sys
import numpy as np
import trimesh
from core.architecture import daito
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mandala='dc3224',lacquer='cf3021',hashira='c4291a',panel='ec7142',
                  belt='ffb53a',pillar='ed512c',baluster='e83418',rail='b42915',gilt='ffc14f',
                  jewel='ffd557',spoke='ce4624',hoop='e6aa52',daito='523324',altar='efac45',
                  makito='ef5e34',masu='f3d19e',hijiki='b63623',plate='d8341a')
    path = OUT/'daito.glb'
    if '--reload' not in sys.argv:
        export(path,daito.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.28,-1],[0,21,0],56,None),
             ('interior',[.39,.62,-1],[0,7,0],28,(2,-5)),
             ('section',[0,0,-1],[0,21,0],55,(2,0)),
             ('joinery',[.77,.51,-1],[0,15.9,-7.35],4.8,None)]

    def filters(i):
        if i==1:
            return ((tri[:,:,1].max(1)<16.1)) & ~np.isin(roles,['kawara','taruki','fascia','plaster','saddle'])
        if i==3:
            rot = trimesh.transformations.rotation_matrix(-np.pi/16,[0,1,0])[:3,:3]
            tri[:] = tri @ rot.T
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,['spoke','hoop','daito','mandala']) & (abs(x)<1.5) & (z<-5) & (y<17)
            tri[roles=='hoop',:,1] += .88
            return keep
        return np.ones(len(tri),bool)
    compare('daito',tri,rgb,views,filters)


if __name__=='__main__':
    main()
