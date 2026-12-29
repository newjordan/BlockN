"""python -m scripts.shizuoka_tako_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shizuoka_tako import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='8b3724',collar='9d251d',fork='cd632e',rib='efad62',peg='ffcb43',
                  gold='ffc343',red='d6391d',indigo='214678',jade='10856e',paper='fff2ce',
                  lantern='ff7322',bamboo='e4b851',hoop='874226',kawara='355662')
    path = OUT/'shizuoka_tako.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.81,-1],[0,10,0],132,None),
             ('interior',[.61,-.55,-1],[0,20,-14],25,(2,-20)),
             ('section',[0,0,-1],[0,14,0],116,(2,-14)),
             ('joinery',[.56,.62,-1],[2.3,22.4,-14],4.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<14)&(z<0)&(y>1)&~np.isin(roles,['red','paper','indigo','gold'])
        if i==2:
            return (z<0)|(roles=='ishi')
        if i==3:
            keep = (x>1.59)&(x<13)&(np.abs(tri[:,:,2]+14).max(1)<.81)&np.isin(roles,['fork','peg','rib'])
            tri[keep&(roles=='fork')&(z<-14)] -= [0,0,.92]
            tri[keep&(roles=='peg')] += [0,1.15,0]
            return keep
        return np.ones(len(tri),bool)
    compare('shizuoka_tako',tri,rgb,views,filters)


if __name__=='__main__':
    main()
