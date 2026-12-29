"""python -m scripts.gdansk_bursztyn_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gdansk_bursztyn import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(felloe='cf6925',wedge='14bdb2',gold='ffcc47',tile='ad4124',pier='af371c',
                  glass='ffb72c',panel='392124',spoke='ed9d44',boom='993415',amber='ff8712')
    path = OUT/'gdansk_bursztyn.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'glass':[.72,.25,.03]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.34,1],[0,24,0],124,None),
             ('interior',[.68,.38,1],[0,25,4],19,None),
             ('section',[1,0,0],[0,27,0],63,None),
             ('joinery',[.55,.6,1],[.37,31.3,8.6],6.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(y<33)&(z<9.2)&~np.isin(roles,['plaster','glass','panel','brace'])
        if i==2:
            return (x<2)&(x>-10.6)&~np.isin(roles,["glass","panel","plaster","tile"])
        if i==3:
            # Move whole reloaded sectors, never individual faces at the lap.
            keep = (abs(x)<.4)&(y>30)&(z>8)&(roles=='wedge')
            tri[keep,:,2] += 1.2
            sectors = (roles=='felloe')
            edges = np.flatnonzero(np.diff(np.r_[False,sectors,False]))
            for a,b in edges.reshape(-1,2):
                u,v,w = tri[a:b].mean((0,1))
                if abs(u)<1.5 and v>30 and w>8:
                    keep[a:b] = True
                    if u>0:
                        tri[a:b,:,0] += .74
                        tri[a:b,:,2] -= .43
                    else:
                        rgb[a:b] *= 1.4
            return keep
        return np.ones(len(x),bool)
    compare('gdansk_bursztyn',tri,rgb,views,filters)


if __name__=='__main__':
    main()
