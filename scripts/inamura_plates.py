"""python -m scripts.inamura_plates [--reload]"""
import sys
import numpy as np
from core.architecture import inamura
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc543',pier='b94a27',arm='e19551',peg='ffcf40',rail='c94123',dou='219287',gong='b7361e',brace='aa6937',pile='89472a')
    path = OUT/'inamura.glb'
    if '--reload' not in sys.argv:
        export(path,inamura.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.32,-1],[0,17,0],53,None),
             ('interior',[.45,.53,-1],[0,23,0],30,(2,-9)),
             ('section',[0,0,-1],[0,18,0],45,(2,0)),
             ('joinery',[.5,.38,-1],[11.9,8,-14.5],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>13)&(y<31.7)&(z<12)
        if i==2:
            return (z>=0)&(z<11)
        if i==3:
            keep = (z<-13.8)&(x>9.8)&(y>2.5)&(y<8.51)&np.isin(roles,['pier','arm','peg'])
            tri[keep&(roles=='arm'),:,0] += 1.2
            tri[keep&(roles=='peg'),:,2] -= 1.2
            return keep
        return np.ones(len(tri),bool)
    compare('inamura',tri,rgb,views,filters)


if __name__=='__main__':
    main()
