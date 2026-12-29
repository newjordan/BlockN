"""python -m scripts.osaka_danjiri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_danjiri import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='225873',quay='92816d',gold='ffbd42',red='c6381e',paper='ffe598',
                  indigo='224786',plum='80305a',jade='208478',tyre='442324',spoke='efa141',
                  strap='c66729',bolster='239087',drawkey='fbd158',axle='913120',king='ffad40')
    path = OUT/'osaka_danjiri.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.46,-1],[0,12,-3],195,None),
             ('interior',[.65,.39,-1],[0,6,-24],19,None),
             ('section',[1,0,0],[0,20,-8],57,None),
             ('joinery',[.76,.56,-1],[1.8,1.45,-26.8],4.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return ((x<6)&(x>-11)&(z<-15)&(y<16)&(roles!="water")) | (roles=="quay")
        if i==2:
            return (x<.1)&(x>-12)&(roles!='water')
        if i==3:
            keep = (abs(z+26.8)<1)&(x>0)&np.isin(roles,['strap','bolster','drawkey'])
            tri[keep&(roles=='strap')] -= [0,.95,0]
            for s in (-1,1):
                tri[keep&(roles=='drawkey')&((z+26.8)*s>0)] += [s*.92,.45,0]
            return keep
        return np.ones(len(x),bool)
    compare('osaka_danjiri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
