"""python -m scripts.ryusui_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ryusui import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stave='e1a65e',hoop='934323',drive='ffd247',jaw='269c99',walk='ca8449',
                  cap='b52f1e',mast='984524',brace='dd9552',rail='d64622',knee='c17339')
    path = OUT/'ryusui.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.68,-1],[0,21,32],185,None),
             ('interior',[-1,.65,-.48],[0,40,0],13,None),
             ('section',[-1,0,0],[0,35,0],17,None),
             ('joinery',[-1,.42,-.85],[.6,40.7,-1.95],1.95,None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i==1:
            cx,cy,cz = tri.reshape(-1,36,3).mean(1).T
            keep = (abs(cx)<7.8)&(cy>37)&((cz>-2.6)|(cx>2))
            return keep.repeat(12)
        if i==2:
            return (x>=0)&(x<5)&(y>24)
        if i==3:
            keep = (x>0)&(x<1.2)&(z<0)&np.isin(roles,['jaw','drive','hoop'])
            tri[keep&(roles=='drive'),:,0] -= .56
            return keep
        return np.ones(len(tri),bool)
    compare('ryusui',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
