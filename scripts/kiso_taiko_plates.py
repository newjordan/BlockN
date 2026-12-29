"""python -m scripts.kiso_taiko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_taiko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(curb='a84624',blade='f0b459',peg='16a79d',pale='bb532d',rail='762418',
                  runner='a1532b',bearer='bf6728',lamp='ffe17b',bracket='eb7033',
                  post='803a22',gold='ffbd36',paper='ffdf96',skin='ffedc1',stave='be391d')
    path = OUT/'kiso_taiko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.37,-1],[0,30,0],74,None),
             ('interior',[.46,.59,-1],[5,23,1],23,(2,-3)),
             ('section',[0,0,-1],[0,31,0],74,(2,0)),
             ('joinery',[.47,.78,-1],[12.4,24,.34],6.25,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<28)&~np.isin(roles,['paper','renji','kawara','cap'])
        if i==2:
            return (z<4)&~np.isin(roles,['paper','renji'])
        if i==3:
            keep = (x>9)&(z>=0)&(z<x*np.tan(np.pi/48))&(abs(y-24)<1)&np.isin(roles,['curb','blade','peg'])
            tri[keep&(roles=='blade')] += [0,.81,0]
            tri[keep&(roles=='peg')] += [0,1.94,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kiso_taiko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
