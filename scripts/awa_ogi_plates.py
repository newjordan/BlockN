"""python -m scripts.awa_ogi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_ogi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(indigo='156084',sun='ffbf32',red='db361a',silk='ffdb6d',pivot='fc9421',
                  cheek='399889',boss='fbb541',rail='b54921',stage='dd9961',bench='982c1b',court='958777')
    path = OUT/'awa_ogi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.62,-.63],[0,6,0],103,None),
             ('interior',[.42,.08,-1],[0,9,14],29,None),
             ('section',[1,0,0],[0,10,17],25,None),
             ('joinery',[.85,.4,-1],[0,12.25,12],3.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>5)&(abs(x)<14)&~np.isin(roles,['kawara','fascia'])&~((roles=='hashira')&(z<12))
        if i==2:
            return (z>6)&((abs(x)<1.2)|((abs(x)<14)&np.isin(roles,['rail','ridge','ishi','plate','red'])))
        if i==3:
            keep = (abs(x)<4)&(z>10)&(z<14)&np.isin(roles,['pivot','cheek','boss','sun','red','indigo'])&(y<15.1)
            for role,d in [('cheek',.32),('boss',.53)]:
                mask = roles==role
                tri[mask,:,2] += d*np.sign(z[mask,None]-12)
            return keep
        return np.ones(len(tri),bool)
    compare('awa_ogi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
