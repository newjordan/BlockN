"""python -m scripts.aotearoa_tai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aotearoa_tai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(spine="b96931",rib="c82e18",flax="ffbf3e",heart="802815",red="a9331e",bone="fff2c8",ink="241d24",reed="bc893d",rush="c9944e",gold="d19f58",mat="f3cc83",ground="78845a",sea="308591")
    name = 'aotearoa_tai'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[.39,.69,-1],[0,5,-19],118,None),
             ("interior",[.23,.36,-1],[0,7,4],34,(2,-10)),
             ("section",[0,0,-1],[0,7,0],29,(2,0)),
             ("joinery",[.52,.67,-1],[0,12.5,-1],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=="rib",:,0] += np.sign(x[r=="rib"])[:,None]*.8
            tri[r=="flax",:,1] += .85
            return (abs(z+1)<=1.00001)&(abs(x)<13)&np.isin(r,["spine","rib","flax"])
        if i==2:
            return (abs(z-1)<1.01)&(r!="ground")
        if i==1:
            roof = np.isin(r,["reed","rush","gold"])
            return (abs(x)<13)&(z>-25)&(~roof|(z>12))&(r!="ground")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
