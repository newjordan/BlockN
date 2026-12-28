"""python -m scripts.rantepao_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rantepao import members, SEAT
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='878a54',plaza='bf9968',step='b7a98c',reed='53382c',straw='815032',
                  ridge='261b17',buffalo='ffde98',horn='ffc543',mast='3a241d',jaw='bc4225',blade='e2933d',
                  drift='ffcd37',wall='ba652d',ochre='ffbb25',lacquer='de3421',panel='51251c')
    path = OUT/'rantepao.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    y0 = 8+1.3*SEAT
    views = [('exterior',[.26,.62,-1],[0,10,16],135,None),
             ('interior',[.45,.35,-1],[0,17,40],17,None),
             ('section',[0,0,-1],[0,21,39],34,(2,38.98)),
             ('joinery',[.65,.48,-1],[0,y0+1.9,24.05],8.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<8)&(z>33)&(y<23)&(y>8)
        if i==2:
            return (abs(x)<10)&(z>31)&(z<47)
        if i==3:
            keep = (abs(x)<1)&(abs(z-24.05)<1)&np.isin(roles,['jaw','blade','drift'])
            tri[keep&(roles=='blade')] += [0,1.8,0]
            tri[keep&(roles=='drift')&(y<y0+.8)] += [-1.75,0,0]
            tri[keep&(roles=='drift')&(y>y0+.8)] += [1.75,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('rantepao',tri,rgb,views,filters)


if __name__=='__main__':
    main()
