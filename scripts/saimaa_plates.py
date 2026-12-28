"""python -m scripts.saimaa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.saimaa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='b53625',ivory='fff1cb',slate='3e5561',tar='354650',blue='526b77',
                  gold='ffca46',lake='70aebc',pine='d08240',mast='93412a',davit='df943d',
                  rope='ffe297',oak='268e90',birch='ffda42',thwart='fcd79d',brace='bc713c')
    path = OUT/'saimaa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.46,1],[0,10,0],67,None),
             ('interior',[1,.65,.46],[0,4,0],39,None),
             ('section',[0,0,1],[0,12,6],31,None),
             ('joinery',[.58,.42,1],[-3.4,7.35,6],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<7)&np.isin(roles,['mast','davit','oak','birch','rope','sling','keel','pine','rib','thwart','board','joist','pile']) | ((abs(x)<2)&(roles=='ivory')&(y<8))
        if i==2:
            return (abs(x)<7.1)&(z<6.6)&(z>2)&(roles!='lake')
        if i==3:
            keep = (x<0)&(x>-7)&(z>4)&np.isin(roles,['mast','davit','oak','birch'])
            tri[keep&(roles=='oak')] += [0,0,1.6]
            tri[keep&(roles=='birch')] -= [0,0,1.6]
            return keep
        return np.ones(len(tri),bool)
    compare('saimaa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
