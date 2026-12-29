"""python -m scripts.mandalay_hti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mandalay_hti import collar, members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='b52215',gold='ffbc39',lacquer='16645b',rib='40af96',bell='ffc746',
                  band='ae4220',spoke='20b9bf',drift='ffbf29',base='dfb684',court='bc9873',
                  teak='9a4626',spire='ffbf29',mast='772610')
    name = 'mandalay_hti'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.34,.47,-1],[0,22,0],137,None),
             ('interior',[.31,.18,-1],[0,9,-6],26,None),
             ('section',[1,0,0],[0,30,0],68,None),
             ('joinery',[1,.57,.55],[0,18.9,2.1],4.1,None)]

    def filters(i):
        if i==3:
            # Select complete reloaded solids, including shared mitre faces.
            mask = np.zeros(len(r),bool)
            for role,m in collar():
                ids = np.flatnonzero(r==role).reshape(-1,len(m.faces))
                cx,cy,cz = tri[ids].mean((1,2)).T
                mask[ids[(abs(cx)<.1)&(abs(cy-18.5)<1)&(cz>0)]] = True
            tri[r=='drift',:,1] += 1.24
            tri[r=='spoke',:,2] += 1.15
            return mask
        if i==2:
            return (abs(x)<3.5)&(r!="court") | ((abs(x)<12)&(y>13.39)&(y<14.21)&(r=="teak")) | ((abs(x)<12)&(y<=3)&(r=="base"))
        if i==1:
            return (abs(x)<16)&(z>-13)&(z<13)&(y<15.14)&(r!='court')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
