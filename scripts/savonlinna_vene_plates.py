"""python -m scripts.savonlinna_vene_plates [--reload]"""
import sys
import numpy as np
from core.architecture.savonlinna_vene import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(keel="aa5624",port="20b498",starboard="dd4520",peg="ffce2a",snow="fff6db",
                  copper="217a91",blue="203659",gold="ffbb19",rib="cc5620",mast="ac4118",bench="edb871")
    path = OUT/"savonlinna_vene.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.34,.52,-1],[0,13,-8],163,None),
             ("interior",[.38,.32,-1],[0,8,6],31,(2,-3)),
             ("section",[0,0,-1],[0,16,0],43,None),
             ("joinery",[.53,.58,-1],[0,.95,0],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(y<18)&(z<18)
        if i==2:
            return (abs(x)<13)&(abs(z)<1.95)
        if i==3:
            keep = (abs(x)<2)&(abs(z)<=1.0+1e-6)&np.isin(roles,["keel","port","starboard","peg"])
            keep &= (np.abs(tri[:,:,2])<1.00001).all(axis=1)
            tri[keep&(roles=="port"),:,1] += .72
            tri[keep&(roles=="starboard"),:,1] += 1.58
            tri[keep&(roles=="peg"),:,2] -= 1.65
            rgb[keep] *= 1.23
            return keep
        return np.ones(len(x),bool)
    compare("savonlinna_vene",tri,rgb,views,filters)


if __name__=='__main__':
    main()
