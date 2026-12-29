"""python -m scripts.torshavn_olav_plates [--reload]"""
import sys
import numpy as np
from core.architecture.torshavn_olav import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(thwart='d78339',knee='913e22',wedge='ffcf32',mast='ce7132',stripe='fff1bd',
                  moss='617630',sod='869635',grass='77903d',sea='467890',clinker='c44125',
                  horn='ffc446',barge='f4dec3',pale='342928',light='ffc866',board='ba905e')
    path = OUT/'torshavn_olav.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.51,.59,-1],[0,6,-10],149,None),
             ('interior',[.6,.47,-1],[0,6,-20],23,(2,-26)),
             ('section',[0,0,-1],[0,10,-20],30,(2,-20)),
             ('joinery',[.75,.57,-1],[8,9.65,-20],7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==3:
            keep = (abs(x)<10)&(abs(z+20)<.7)&np.isin(roles,['knee','thwart','wedge','strut'])
            tri[keep&(roles=='wedge')] += [.1,2,0]
            tri[keep&(roles=='thwart')] += [-.45,.55,0]
            tri[keep&np.isin(roles,["knee","strut"])] += [1.9,-.5,0]
            return keep
        if i in (1,2):
            return (abs(x)<10)&(roles!='sea')&((i==2)|~np.isin(roles,["spur","mast","plate","rib","sarking","barge","king","collar","scissor","horn","moss","sod","grass"]))
        return np.ones(len(tri),bool)
    compare('torshavn_olav',tri,rgb,views,filters)


if __name__=='__main__':
    main()
