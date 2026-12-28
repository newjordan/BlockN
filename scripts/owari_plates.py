"""python -m scripts.owari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.owari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='77685e',gold='ffbf44',post='cd3922',arm='00867f',heart='e07c31',
                  soffit='982616',back='b04424',drift='ffcc40',paper='ff742c',rim='281c1b',
                  hijiki='ed5528',masu='ffca62',fascia='283546',tread='ab9881')
    path = OUT/'owari.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.23,-1],[0,15,0],47,None),
             ('interior',[.63,-.35,-1],[0,7,2],19,None),
             ('section',[0,0,-1],[0,16,0],40,None),
             ('joinery',[.54,.64,-1],[1.5,14.6,0],7.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-.6)&(y<15)&(abs(x)<9)&~np.isin(roles,['court','tread','kawara','shoe','ridge','gold','paper','rim','cord'])
        if i==2:
            return ((abs(z)<1.55)|np.isin(roles,['keta','ridge']))&(roles!='court')
        if i==3:
            keep = (abs(z)<.36)&(y<16)&np.isin(roles,['heart','back','soffit','drift'])
            tri[keep&(roles=='heart')] += [0,.85,0]
            tri[keep&(roles=='back')] += [0,1.7,0]
            tri[keep&(roles=='drift')] -= [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('owari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
