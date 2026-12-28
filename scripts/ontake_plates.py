"""python -m scripts.ontake_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ontake import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(spline='f5b331',step='edbd80',tooth='a73922',saw='643523',
                  post='b12f16',rail='e45526',picket='a6341a',landing='dc9857',
                  ishi='646d72',brace='c37a43',pile='925730',kawara='314e65')
    path = OUT/'ontake.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.65,.39,-1],[-7,32,24],137,None),
             ('interior',[-.84,.44,-1],[0,6,0],9,(2,-1.78)),
             ('section',[-1,0,0],[0,36,25],122,(0,-12.9)),
             ('joinery',[.35,.43,-1],[.18,5.56,-1.35],1.15,None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i==1:
            return (z<2.5)&~np.isin(roles,['kawara','rafter','ridge'])
        if i==2:
            return np.ones(len(tri),bool)
        if i==3:
            keep = np.isin(roles,['step','tooth','spline'])&(z<2)&(tri[:,:,0].min(1)>-1e-6)&(tri[:,:,0].max(1)<.360001)
            tri[keep&(roles=='step'),:,1]+=.31
            tri[keep&(roles=='spline'),:,1]+=.15
            return keep
        return np.ones(len(tri),bool)
    compare('ontake',tri,rgb,views,filters)


if __name__=='__main__':
    main()
