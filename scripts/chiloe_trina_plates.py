"""python -m scripts.chiloe_trina_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_trina import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground='597662',sea='397780',fog='6b9191',kawara='345368',
                  slate='2e465d',gold='ffbd39',glass='ffdc87',blue='a83a23',
                  cream='ffeab9',rib='ec9c4b',socket='a13c20',post='aa6233',
                  runner='ab261c',seat='df8848',deck='c48e58')
    name = 'chiloe_trina'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.86,.54,-1],[0,13,-5],98,None),
             ('interior',[.22,.24,-1],[0,10,3],29,None),
             ('section',[0,0,-1],[0,11,0],53,None),
             ('joinery',[.87,.52,-1],[10,8,-1.3],4.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.51)&(x<11)&np.isin(r,['socket','post','rib'])
            tri[keep&(r=='rib'),:,2] -= 2.65
            return keep
        if i==1:
            return z>-1.5
        if i==2:
            return ((z>-.6)&(z<1.5))|(r=='deck')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
