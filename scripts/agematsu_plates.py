"""python -m scripts.agematsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.agematsu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jamb='ba391e',lintel='df8433',kusabi='31c7b0',pillar='ae381f',tie='ce5127',
                  roll='658299',gate='f4ad4b',strap='293947',wall='ac4924',binder='c98950',
                  arm='ee9933',rafter='c47335',crib='913b22',deck='d9924d')
    path = OUT/'agematsu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.73,.62,-1],[7,10,0],116,None),
             ('interior',[1,.48,-.52],[12,10,0],23,None),
             ('section',[1,0,0],[12,8,0],41,(0,12)),
             ('joinery',[-.84,.50,-1],[12,15,3.6],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x-12)<10)&(z>-5)&~np.isin(roles,['rafter','roll','kawara','ridge','purlin','king','principal','brace','tie','arm'])
        if i==2:
            return abs(x-12)<8
        if i==3:
            keep = (abs(x-12)<2)&np.isin(roles,['jamb','lintel','kusabi'])
            tri[keep&(roles=='kusabi')] += [-1.65,.3,0]
            tri[keep&(roles=='lintel')] += [0,1.65,0]
            return keep
        return np.ones(len(tri),bool)
    compare('agematsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
