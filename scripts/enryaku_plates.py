"""python -m scripts.enryaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.enryaku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='ffba38',silk='fff4aa',bronze='235854',cotter='ff9a24',pendant='c64b26',
                  pillar='af311c',cheek='daa869',rail='986238',earth='736354',hijiki='c44a2a')
    path = OUT/'enryaku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.52,-1],[0,7,-12],87,None),
             ('interior',[.32,.42,-1],[0,4,1],29,None),
             ('section',[-1,0,0],[0,11,0],36,(0,0)),
             ('joinery',[.65,.62,-1],[0,10.4,-6],2,None)]
    def filters(i):
        if i==1:
            return (tri[:,:,1].max(1)<12) & ((tri[:,:,2].min(1)>-11) | (roles=="earth"))
        if i==3:
            tri[roles=='cotter',:,2] -= .56
            tri[(roles=='cheek') & (tri[:,:,2].max(1)<-6),:,2] -= .32
            return np.isin(roles,['rail','cheek','cotter','pendant','collar']) & (tri[:,:,2].max(1)<-5)
        return np.ones(len(tri),bool)
    compare('enryaku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
