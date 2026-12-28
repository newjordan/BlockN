"""python -m scripts.tatara_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tatara import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(bark="685542", cedar="917153", clay="bb6543", bloom="ffaf21",
                  coal="36343b", floor="948474", hide="592f20", rocker="b95c29",
                  tuyere="ef992e", siding="a36b41", jack="ca8956", duct="48404a")
    path = OUT/"tatara.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior", [.68,.52,-1], [0,6,0], 65, None),
             ("interior", [.45,.65,-1], [0,1,0], 12, None),
             ("section", [0,0,-1], [0,8,3], 28, (2,2.6)),
             ("joinery", [.48,.28,-1], [1.8,13.8,3], 6, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<5)&(abs(x)<5) | (roles=="floor")
        if i==2:
            return (z<5) | np.isin(roles,["floor","keta","louvre","ridge"])
        if i==3:
            return (abs(z-3)<1)&np.isin(roles,["hashira","nuki","kusabi","jack","principal","crown"])
        return np.ones(len(tri),bool)
    compare("tatara",tri,rgb,views,filters)


if __name__=='__main__':
    main()
