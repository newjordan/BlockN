"""python -m scripts.chichibu_yoru_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_yoru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='242539',gold='ffbd42',flame='ff5627',amber='ffdc72',ink='321c29',
                  paper='dc9953',red='bb2921',jade='137f72',plum='872157',blue='344ea2',
                  slide='e88823',shoe='f9cb66',stop='e33821',horn='a5351d',mat='ce6646',capbeam='c18252',race='228b92',journal='f29216',
                  thrust='9b5832',bolster='d89762',wheel='603526')
    path = OUT/'chichibu_yoru.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.76,-1],[0,6,10],87,None),
             ('interior',[.48,.47,1],[6,4.5,-21],12,None),
             ('section',[0,0,-1],[0,7,7],49,(2,7)),
             ('joinery',[.63,.59,1],[6,2.04,7],5.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-6)<4)&(abs(z+21)<5)&(z<-19.4)&(y<8.6)&~np.isin(roles,['kawara','taruki'])
        if i==2:
            return (z<11)&(z>3)
        if i==3:
            keep = (abs(x-6)<2.2)&(abs(z-7)<2.2)&np.isin(roles,
                'bed spine fence horn abutment slide shoe stop capbeam thrust journal race bolster'.split())
            for r,h in [('shoe',.53),('capbeam',1),('thrust',1.26),('journal',1.26),('race',1.65),('bolster',2.05)]:
                tri[keep&(roles==r)] += [0,h,0]
            for sign in [-1,1]:
                tri[keep&(roles=='stop')&((x-6)*sign>0)] += [1.24*sign,.48,.2*sign]
            return keep
        return np.ones(len(tri),bool)
    compare('chichibu_yoru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
