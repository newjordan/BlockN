"""python -m scripts.punakha_sangam_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha_sangam import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine="b35420",amber="ea992e",clamp="793622",tusk="ffca34",river="397c89",
                  red="a72716",jade="27877a",gold="f8b429",slate="3f545e",blue="597783",
                  copper="bc4b24",mast="aa3217",post="ae3d1f",ballast="978774",span="b76424")
    name = 'punakha_sangam'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [("exterior",[.47,.68,1],[0,5,8],141,None),
             ("interior",[-1,.46,.62],[0,5,27],31,(0,-3.5)),
             ("section",[-1,0,0],[0,12,27],83,(0,0)),
             ("joinery",[.68,.43,1],[0,-1.5,50],13,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<.49)&(z>25)&np.isin(r,["pine","amber","tusk","clamp"])
            leaves = keep&np.isin(r,["pine","amber"])
            odd = (r[leaves]=="amber").astype(int)
            level = 2*np.floor((y[leaves]+6.4-.8*odd+.01)/1.6)+odd
            tri[leaves,:,1] += .24*level[:,None]
            tri[keep&(r=="tusk"),:,1] += 2.6
            tri[keep&(r=="tusk"),:,2] += 2
            tri[keep&(r=="clamp"),:,0] += 3
            return keep
        if i:
            return (z>-12)&(abs(x)<14)&(r!="river")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
