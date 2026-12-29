"""python -m scripts.samoa_malae_plates [--reload]"""
import sys
import numpy as np
from core.architecture.samoa_malae import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket="b65027",hook="ffb443",sennit="23a999",mast="883b27",braid="fd692b",ink="4b2920",rush="e3ac68",weave="db8e50",straw="ffc46c",reed="bd7334",palm="df963f",coral="887663",sand="b7a882",rib="a84322",batten="d38b54",cap="a55328")
    name = "samoa_malae"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.68,-1],[0,6,-11],119,None),
             ('interior',[.25,.36,-1],[0,9,4],43,(2,-4)),
             ('section',[0,0,-1],[0,11,0],50,(2,-.01)),
             ('joinery',[.85,.58,1],[0,18.35,5.8],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i in (1,2):
            return (x*x+z*z<24**2)&(r!='sand')
        if i==3:
            tri[r=='hook'] += [0,1,0]
            tri[r=='sennit'] += [1.95,0,0]
            return (z>4)&(z<7.2)&(abs(x)<.132*z)&np.isin(r,['socket','hook','sennit'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
