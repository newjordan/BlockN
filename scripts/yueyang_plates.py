"""python -m scripts.yueyang_plates [--reload]"""
import sys
import numpy as np
from core.architecture import yueyang
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold="ffc543",lake="588997",post="b43220",rail="c64323",dou="21736d",gong="bd4422",saddle="873e22",key="ffcd42",fan="da8856",ridge="ffaf31",kawara="d99123")
    path = OUT/'yueyang.glb'
    if '--reload' not in sys.argv:
        export(path,yueyang.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.34,-1],[0,16,0],54,None),
             ('interior',[.43,.42,-1],[0,8,1],23,(2,-5)),
             ('section',[0,0,-1],[0,17,0],43,(2,0)),
             ('joinery',[1,.55,-.25],[10,10,-13],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles!='ishi')&(y>3.7)&(y<11.7)&(abs(x)<10)&(z<9)&~np.isin(roles,['kawara','plaster'])
        if i==2:
            return (z>0)&(roles!='lake')
        if i==3:
            keep = (z<-11)&(y<12)&np.isin(roles,['saddle','fan','key'])&(x>-.75*z)&(x<-.875*z)
            tri[keep&(roles=='fan'),:,1] += .52
            tri[keep&(roles=='key'),:,1] += 1.3
            return keep
        return np.ones(len(tri),bool)
    compare('yueyang',tri,rgb,views,filters)


if __name__=='__main__':
    main()
