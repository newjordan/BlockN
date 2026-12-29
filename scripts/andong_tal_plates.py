"""python -m scripts.andong_tal_plates [--reload]"""
import sys
import numpy as np
from core.architecture.andong_tal import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket="15867e",arm="be4929",key="ffb52c",jade="117a73",verm="d34328",mast="ab3024",mask="e39242",eye="221c21",lip="962820",nose="bc5223",gold="f9af3f",paper="ffe4ab",lattice="136c64",bench="b56932",rafter="c64a21")
    path = OUT/'andong_tal.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.72,1],[0,13,3],137,None),
             ('interior',[.5,.33,1],[0,6,40],37,None),
             ('section',[0,0,1],[0,21,0],49,None),
             ('joinery',[.8,.64,1],[0,11.15,1.5],3.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z>23)&((z<47)|np.isin(roles,["ishi","board","arm"]))&(z<58)&(abs(x)<16)&(y<11.21)&~np.isin(roles,["kawara","rafter","ridge","gold","strut"])
        if i==2:
            return (abs(x)<17.2)&(z<.2)&(z>-18)
        if i==3:
            keep = (abs(x)<.414214*z)&(z>.49)&(z<16)&(abs(y-10.5)<1)&np.isin(roles,['socket','arm','key'])
            # Crop long fan arms before projecting the extracted sector.
            tri[keep&(roles=='arm'),:,2] = np.minimum(tri[keep&(roles=='arm'),:,2],2)
            tri[keep&(roles=='arm')] += [0,0,.92]
            tri[keep&(roles=='key')] += [0,1.17,0]
            return keep
        return np.ones(len(x),bool)
    compare('andong_tal',tri,rgb,views,filters)


if __name__=='__main__':
    main()
