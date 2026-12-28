"""python -m scripts.wakimachi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.wakimachi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ai='163e75',crest='fff1c9',earth='ab9982',back='965535',rail='ce8540',
                  cheek='cb6735',strap='368b97',jamb='885029',pintle='ffcc48',stile='b5572b')
    path = OUT/'wakimachi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.43,1],[0,12,0],78,None),
             ('interior',[-.65,.48,1],[3,5,4],16,None),
             ('section',[1,0,0],[0,15,0],34,None),
             ('joinery',[.86,.55,1],[.45,6.5,8],2.55,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<10)&(tri[:,:,1].max(1)<=9.61)&np.isin(roles,['board','tie','pillar','back','tread','string'])
        if i==2:
            return ((x>=-2)&(x<5.3))|((abs(x)<10)&np.isin(roles,['purlin','ridge']))
        if i==3:
            keep = (abs(x-.45)<.45)&(abs(y-6.5)<.54)&np.isin(roles,['jamb','cheek','strap','kusabi','pintle'])
            tri[keep&(roles=='kusabi')] += [.72,0,.12]
            tri[keep&(roles=='pintle')] += [0,.68,0]
            tri[keep&(roles=='strap')] += [0,0,.35]
            return keep
        return np.ones(len(tri),bool)
    compare('wakimachi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
