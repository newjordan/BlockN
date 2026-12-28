"""python -m scripts.gangi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gangi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(snow="ecf7ff",road="af9681",siding="914b30",paper="fff2cc",mat="cec47b",walk="c39263",lattice="ab562a",plate="b85b32",purlin="c88e49")
    path = OUT/'gangi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.65,.75,1],[0,4,0],78,None),
             ("interior",[.4,2,1],[10,4,-25],17,None),
             ("section",[0,0,-1],[0,5,0],34,(2,-.1)),
             ("joinery",[1,.5,-1],[15,6.95,0],1.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>2)&(z<-21)&(y<6.6)&~np.isin(roles,["summer","partition","siding","paper","lattice"])
        if i==2:
            return (abs(z)<2)
        if i==3:
            return (abs(z)<1)&(x>12)&np.isin(roles,["hashira","kusabi","nuki","beam"])
        return np.ones(len(tri),bool)
    compare("gangi",tri,rgb,views,filters)


if __name__=='__main__':
    main()
