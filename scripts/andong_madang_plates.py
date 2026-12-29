"""python -m scripts.andong_madang_plates [--reload]"""
import sys
import numpy as np
from core.architecture.andong_madang import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='218576',rouge='c43d29',ink='281a1c',nose='df9154',ivory='fbe5bb',
                  ochre='df9634',earth='908264',pine='ae3821',tie='ba602b',ray='eeac53',
                  pendant='d88743',key='ffcb31')
    name = 'andong_madang'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.24,.74,-1],[0,7,4],88,None),
             ('interior',[.32,.17,-1],[0,8,19],18,(2,17)),
             ('section',[-1,0,0],[0,11,28],26,(0,-.5)),
             ('joinery',[1,.64,-.72],[0,10.9,28],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<1)&(z>17)&np.isin(r,['pendant','tie','key'])
            tri[keep&(r=='pendant'),:,1] += 1.7
            tri[keep&(r=='key'),:,0] += 1.4
            tri[keep&(r=="key"),:,2] += (.168*np.sign(z[keep&(r=="key")]-28))[:,None]
            return keep
        if i==2:
            return (abs(x)<.05241*z)&(z>16.5)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
