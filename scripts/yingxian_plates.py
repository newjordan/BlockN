"""python -m scripts.yingxian_plates [--reload]"""
import sys
import numpy as np
from core.architecture import yingxian
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold="ffcf50",rail="e94521",baluster="be361f",brace="f9ac48",
                  hashira="b62d1e",dou="229384",ang="e7ae4b",gong="ce4121",wing="ce4121",
                  cheek="e7ae4b",ear="4c9681",ring="b63620",hip="d9a14a",sill="b53d20")
    path = OUT/'yingxian.glb'
    if '--reload' not in sys.argv:
        export(path,yingxian.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.19,-1],[0,32,0],71,None),
             ('interior',[-.36,.33,-1],[0,17,0],19,(2,-4.5)),
             ('section',[0,0,-1],[0,32,0],70,(2,0)),
             ('joinery',[.64,.36,-1],[2.6,7.98,-10.86],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            return (z<-8)&(x>0)&(x<4.2)&(y>5)&(y<9.25)&~np.isin(roles,['plaster','kawara','taruki','hip'])
        if i==1:
            return (y<21.68)&(y>11)&~np.isin(roles,['kawara','taruki','fascia','hip','plaster'])
        return np.ones(len(tri),bool)
    compare('yingxian',tri,rgb,views,filters)


if __name__=='__main__':
    main()
