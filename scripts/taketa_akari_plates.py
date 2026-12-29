"""python -m scripts.taketa_akari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.taketa_akari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(upper="d97a30",lower="a34021",spoke="efb75c",tusk="bf2120",take="ae4220",bamboo="d35a22",amber="ffc12e",washi="fffbbc",curb="8b3019",taruki="e68235",hood="234655",ridge="c89142")
    path = OUT/'taketa_akari.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.49,.47,1],[0,19,0],100,None),
             ("interior",[.42,.94,1],[0,3,0],21,None),
             ("section",[0,0,1],[0,30,0],67,None),
             ("joinery",[1,.55,.7],[5.7,.7,0],5.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(abs(z)<10)&(y<7)&((z<abs(x)*.268)|(y<1.2))&(roles!="ishi")
        if i==2:
            return (abs(x)<10)&(z<abs(x)*.268)&(z>-10)
        if i==3:
            keep = (y<1.21)&(x>2)&(abs(z)<x*.268)&np.isin(roles,["lower","upper","spoke","tusk"])
            tri[keep&(roles=="upper"),:,1] += 1.1
            tri[keep&(roles=="lower"),:,1] -= .75
            tri[keep&(roles=="tusk"),:,1] += 1.35
            return keep
        return np.ones(len(x),bool)
    compare("taketa_akari",tri,rgb,views,filters)


if __name__=='__main__':
    main()
