"""python -m scripts.sado_kin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sado_kin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(terrace='526063',shell='cb6934',spline='ffbc21',shaft='278e85',
                  rim='e44520',step='ffca62',spoke='db8931',hashira='c33820',
                  kawara='20465a',gold='ffd120',finial='ffb528',fall='fff4cf',rail='ec4421')
    path = OUT/'sado_kin.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1.55,.65,1],[0,24,0],126,None),
             ('interior',[.85,.36,1],[0,24,0],17,None),
             ('section',[1,0,0],[0,27,0],35,None),
             ('joinery',[.65,.44,1],[0,25,0],8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<7.6)&(y<30)&(roles!='terrace')&~((x>6)&(roles!='board'))
        if i==2:
            return (x<1.1)&(x>-11)
        if i==3:
            keep = (abs(x)<3)&np.isin(roles,['shaft','shell','spline'])
            c,s = np.cos(.32),np.sin(.32)
            tri[keep] = (tri[keep]-[0,25,0])@np.array([[c,-s,0],[s,c,0],[0,0,1]])+[0,25,0]
            for r,d in [('shell',2),('spline',.95)]:
                k = keep&(roles==r)
                tri[k,:,1] += d*np.sign(tri[k,:,1].mean(1)[:,None]-25)
            return keep
        return np.ones(len(tri),bool)
    compare('sado_kin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
