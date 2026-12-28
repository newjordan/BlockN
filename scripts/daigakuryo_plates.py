"""python -m scripts.daigakuryo_plates [--reload]"""
import sys
import numpy as np
from core.architecture import daigakuryo
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(koryo='e49b48',key='dc3829',hashira='a23523',pad='ac9e91',
                  masu='dbad63',hijiki='ad3324',makito='b85125',tier='9a4926',
                  desk='c85322',mat='dac986',scroll='eed3a2',dais='be4423')
    path = OUT/'daigakuryo.glb'
    if '--reload' not in sys.argv:
        export(path,daigakuryo.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.56,-1],[0,7,-3],89,None),
             ('interior',[.32,.85,-1],[0,4,4],41,(2,-13)),
             ('section',[0,0,-1],[0,9,0],67,(2,-.62)),
             ('joinery',[.8,.53,-1],[11.65,9.4,-20],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['kawara','taruki','fascia','ridge','king','keta'])
        if i==2:
            return (z<4)|np.isin(roles,['ridge','keta'])
        if i==3:
            keep = (z<-19)&(x>-1)&np.isin(roles,['hashira','koryo','key'])
            tri[keep&(roles=='key'),:,2] -= 1.05
            tri[keep&(roles=='koryo'),:,0] -= 1.6
            return keep
        return np.ones(len(tri),bool)
    compare('daigakuryo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
