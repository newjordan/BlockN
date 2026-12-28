"""python -m scripts.negoro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.negoro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbe33',scarlet='c62c13',mast='9c2915',sen='ffbe24',cantilever='e78537',
                  terrace='9e947d',court='cabc9e',plaster='fff5dd',lacquer='ab2714',gilt='ffcb41',
                  masu='e1411d',hijiki='a42411',pad='867a69')
    path = OUT/'negoro.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.52,-1],[0,14,0],126,None),
             ('interior',[.38,.36,-1],[0,8,3],23,(2,-2)),
             ('section',[0,0,-1],[0,31,0],74,(2,0)),
             ('joinery',[1,.85,.36],[.55,14,9],4.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<14)&(abs(z)<17)&((y<14.6)|(roles=="shinbashira"))&~np.isin(roles,["kawara","taruki","fascia"])
        if i==2:
            return (abs(x)<21)&(abs(z)<21)
        if i==3:
            keep = (abs(x)<1)&(z>3)&np.isin(roles,['mast','sen','cantilever'])
            tri[keep&(roles=='sen')&(z>9)] += [1,0,0]
            tri[keep&(roles=='sen')&(z<9)] += [1,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('negoro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
