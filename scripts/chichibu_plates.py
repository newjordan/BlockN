"""python -m scripts.chichibu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='242539',gold='ffbd42',flame='ff5627',amber='ffdc72',ink='321c29',
                  paper='dc9953',red='bb2921',jade='137f72',plum='872157',blue='344ea2',
                  foot='bc7443',ram='eeba65',cotter='ec4523',race='228b92',journal='f29216',
                  thrust='9b5832',bolster='d89762',wheel='603526')
    path = OUT/'chichibu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.86,1],[0,5,0],61,None),
             ('interior',[.36,.48,1],[6,4.6,-13],12,None),
             ('section',[0,0,1],[6,5.7,-13],13,None),
             ('joinery',[.64,.58,1],[6,1.72,-13],5,None)]
    x,y,z = (tri.mean(1)-[6,0,-13]).T
    local = (abs(x)<4)&(abs(z)<5)&(y>0)
    def filters(i):
        if i==1:
            return local&(z<1.7)&(y<8.6)&~np.isin(roles,["taruki","kawara"])
        if i==2:
            return local&(z<.25)
        if i==3:
            keep = local&np.isin(roles,['foot','ram','cotter','thrust','journal','race','bolster'])
            for role,h in [('ram',.57),('thrust',.83),('journal',.83),('race',1.22),('bolster',1.65)]:
                tri[keep&(roles==role)] += [0,h,0]
            tri[keep&(roles=='cotter')] += [1.42,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('chichibu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
