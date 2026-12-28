"""python -m scripts.echizen_su_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echizen_su import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='318595',washi='fff8de',seal='db371d',rail='df4223',pillar='bc4325',
                  bamboo='ffda83',thread='966539',bed='b65929',pin='ffd449',knife='ff9332',
                  handle='892e1b',stile='ce935b',pulp='ece7c7',vat='91462b',makito='cf5728')
    path = OUT/'echizen_su.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.63,-1],[0,10,0],132,None),
             ('interior',[.32,.58,-1],[19,4,-13],23,(2,-18)),
             ('section',[0,0,-1],[0,15,-13],71,(2,-13)),
             ('joinery',[.57,.46,-1],[14.85,2.76,-15.5],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-19)<13)&(abs(z+13)<12)&(y<10)&~np.isin(roles,["river","ishi"])
        if i==2:
            return (z<-9)|(roles=='board')
        if i==3:
            keep = (abs(x-15)<1)&(abs(z+15.5)<.5)&np.isin(roles,['stile','pin','bed','knife'])
            tri[keep&(roles=='knife')] += [0,.89,0]
            tri[keep&(roles=='bed')] += [0,.45,0]
            tri[keep&(roles=='pin')] -= [1.16,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('echizen_su',tri,rgb,views,filters)


if __name__=='__main__':
    main()
