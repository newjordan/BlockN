"""python -m scripts.gamo_sora_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gamo_sora import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='b27548',curb='c25c20',eucalyptus='87432b',pin='ffcc43',
                  rib='67331a',cream='fff1be',black='302334',red='b62519',
                  straw='e7a840',capwood='563021',bench='df8541',dais='f8cb68')
    name = 'gamo_sora'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.51,-1],[0,12,4],81,None),
             ('interior',[.32,.37,-1],[0,6,0],24,(2,-3)),
             ('section',[0,0,-1],[0,18,0],41,(2,0)),
             ('joinery',[.59,.43,1],[0,7.65,17],3.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>15)&(abs(x)<4)&np.isin(r,['curb','eucalyptus','pin'])
            tri[keep&(r=='curb'),:,1] += 1.22
            tri[keep&(r=='pin'),:,2] += 1.56
            return keep
        if i==1:
            return ((x*x+z*z<19**2)&(y<18))|(r=="clay")
        if i==2:
            return (x*x+z*z<19**2)&(r!='clay')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
