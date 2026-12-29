"""python -m scripts.paro_tsechu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_tsechu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(vermilion='bb3221',jade='168480',gold='ffbf34',court='a79574',
                  mat='e9ba72',shake='534853',leftwing='ae3922',rightwing='297877',
                  spine='c2844c',packer='e8aa53',bolt='ebaa2e',tusk='632a20')
    path = OUT/'paro_tsechu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.47,-1],[0,22,20],166,None),
             ('interior',[.45,.53,-1],[0,21,16],23,(2,10)),
             ('section',[-1,0,0],[0,30,29],74,(0,0)),
             ('joinery',[.64,.6,-1],[0,18,13.5],10,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<25.65)&(z<27)&(abs(x)<14)
        if i==2:
            return ((x<6)&(x>-.35)) | ((abs(x)<14.1)&(y<17)&np.isin(roles,["plaster","ishi","landing"]))
        if i==3:
            keep = np.isin(roles,['leftwing','rightwing','spine','bolt','tusk','packer'])&(abs(x)<2)
            for r,h in [('rightwing',.6),('spine',1.2),('bolt',3.05)]:
                tri[keep&(roles==r),:,1] += h
            tri[keep&(roles=='tusk'),:,0] += 1.6
            return keep&(roles!='packer')
        return np.ones(len(tri),bool)
    compare('paro_tsechu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
