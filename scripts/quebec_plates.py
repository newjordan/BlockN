"""python -m scripts.quebec_plates [--reload]"""
import sys
import numpy as np
from core.architecture.quebec import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='376b80',pine='d6a069',cargo='b35a32',cedar='a05c38',shake='573934',
                  heart='845142',bunk='f4cb84',crib='744a34',fork='d08e49',tongue='207f89',
                  pin='c5441c',head='edb337',stringer='c99452',rafter='ba672d')
    path = OUT/'quebec.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.91,1],[0,3,0],142,None),
             ('interior',[.46,.68,1],[0,2,0],13,None),
             ('section',[1,0,0],[0,3.4,0],11,None),
             ('joinery',[.37,.61,1],[8,1.2,0],5,None)]
    x,y,z = tri.mean(1).T
    local = (abs(x)<6.15)&(abs(z)<5)&(roles!='river')
    def filters(i):
        if i==1:
            return local&((z<1.4)|(y<1.18))&(y<4.28)&~np.isin(roles,['shake','heart','rafter'])
        if i==2:
            return local&(x<.2)
        if i==3:
            keep = (abs(x-8)<2)&(abs(z)<1)&np.isin(roles,['fork','tongue','head','pin'])
            odd = (roles=='tongue').astype(float)
            layers = 2*np.rint((y-.3-.16*odd)/.32)+odd
            leaves = keep&np.isin(roles,['fork','tongue'])
            tri[leaves,:,1] += .24*layers[leaves,None]
            tri[keep&~leaves] += [0,1.87,-.85]
            return keep
        return np.ones(len(tri),bool)
    compare('quebec',tri,rgb,views,filters)


if __name__=='__main__':
    main()
